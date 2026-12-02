#!/usr/bin/env python3
"""Build 100% leak-free offline KD replay cache from `artifacts/models/sm72e25/master.pth`
(13-layer Small `w64`, 331,511 params, trained 25 epochs ONLY on `final8k`, zero overlap with `eval_732`)
for ALL 8,000 training users in `tiers["final"]["train_users"]` (581.9M unbroken reviews),
and evaluate `sm72e25` on ALL 732 unseen whole-history users (`eval_732`, 42.73M Instant labels).

Uses `rwkv.model.state_carry_chunks` exact carried-state chunking (`chunk_reviews=65536`, verified
to FP32 `max_diff=1.10e-5, mean_diff=4.63e-7` vs unbroken full-history), so even the largest user
(`uid=6810`, 3.91M reviews = 7.74M rows) runs at >400k rev/s in ~2.0 GiB VRAM without OOM.

For each training user `uid`, saves `p_imm_4` (`[n_qry, 4]`, float16 softmax probabilities on
`is_query & has_label` rows, computed with `EXPERTIUM_END_TO_START=1`) to
`artifacts/cache/kd-replay/sm72e25-final8k-e2s/{uid}.npy` (atomic write, resumable).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

os.environ["EXPERTIUM_END_TO_START"] = "1"
os.environ["RWKV_NO_JIT"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F

torch.multiprocessing.set_sharing_strategy("file_system")

from expertium import variants
from rwkv.model.state_carry_chunks import (
    SimpleCarryTable,
    build_chunk_batch,
    featurize_user_full,
    forward_chunk_stock,
    review_aligned_chunk_ranges,
)
from scripts.exp009_self_replace_lab import (
    DATA_PATH,
    GAP_BINS,
    load_pools,
    paired_bootstrap,
    prefetch_map,
)

TEACHER_CKPT = ROOT / "artifacts/models/sm72e25/master.pth"
CACHE_DIR_DEFAULT = ROOT / "artifacts/cache/kd-replay/sm72e25-final8k-e2s"
TIERS_PATH = ROOT / "artifacts/accuracy/tiers.json"


def _worker_prepare_user(job):
    os.environ["EXPERTIUM_END_TO_START"] = "1"
    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.set_num_threads(1)

    uid, seed, chunk_reviews, need_gaps = job
    u = featurize_user_full(DATA_PATH, uid, seed=seed + uid, need_gaps=need_gaps, dtype=torch.bfloat16)
    if u is None:
        return uid, None, None, None
    ranges = review_aligned_chunk_ranges(u, chunk_reviews)
    # Build ChunkBatches on CPU worker if moderate size; for huge multi-million users pass ranges lazily
    if len(ranges) <= 8:
        chunks = [build_chunk_batch([(u, r0, r1)]) for (r0, r1) in ranges]
        meta = {
            "uid": u.uid,
            "n_raw": u.n_raw,
            "n_qry": int(u.qry_prefix[-1]),
            "entities": u.stream_n_entities,
            "gaps_qry": u.gaps_qry,
        }
        return uid, chunks, None, meta
    meta = {
        "uid": u.uid,
        "n_raw": u.n_raw,
        "n_qry": int(u.qry_prefix[-1]),
        "entities": u.stream_n_entities,
        "gaps_qry": u.gaps_qry,
        "ranges": ranges,
    }
    return uid, None, u, meta


@torch.no_grad()
def infer_user_logits_and_targets(model, chunks, u_lazy, meta, device, gpu_budget_mib: float = 12288.0):
    """Run exact carried-state teacher across all chunks of a user.
    Returns `(logits_q [n_qry, 4] fp32 on GPU, q_rating [n_qry] long on GPU, q_y [n_qry] fp32 on GPU)`.
    """
    tm0 = model.rwkv_modules[0].blocks[0].time_mixer
    H, K = tm0.H, tm0.K
    n_chunks = len(chunks) if chunks is not None else len(meta["ranges"])
    ct = (
        None
        if n_chunks == 1
        else SimpleCarryTable(
            meta["entities"], model.layer_steps, model.d_model, H, K, device, gpu_budget_mib=gpu_budget_mib
        )
    )
    q_logits_parts = []
    q_rat_parts = []
    q_y_parts = []
    if chunks is not None:
        for cb_cpu in chunks:
            cb = cb_cpu.to(device)
            lg = forward_chunk_stock(model, cb, carry_table=ct, commit_carry=(ct is not None))
            if cb.qry_rows.numel() > 0:
                q_logits_parts.append(lg.index_select(0, cb.qry_rows).float())
                q_rat_parts.append(cb.q_rating)
                q_y_parts.append(cb.q_y)
            del cb, lg
    else:
        for (r0, r1) in meta["ranges"]:
            cb = build_chunk_batch([(u_lazy, r0, r1)]).to(device)
            lg = forward_chunk_stock(model, cb, carry_table=ct, commit_carry=(ct is not None))
            if cb.qry_rows.numel() > 0:
                q_logits_parts.append(lg.index_select(0, cb.qry_rows).float())
                q_rat_parts.append(cb.q_rating)
                q_y_parts.append(cb.q_y)
            del cb, lg
    del ct
    if not q_logits_parts:
        empty_f = torch.empty((0, 4), dtype=torch.float32, device=device)
        empty_l = torch.empty((0,), dtype=torch.long, device=device)
        empty_y = torch.empty((0,), dtype=torch.float32, device=device)
        return empty_f, empty_l, empty_y
    return torch.cat(q_logits_parts, dim=0), torch.cat(q_rat_parts, dim=0), torch.cat(q_y_parts, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-preset", default="w64", help="variants.build preset (e.g. 'w64' for sm72e25, 'fork' for sm99)")
    ap.add_argument("--teacher-ckpt", default=str(TEACHER_CKPT))
    ap.add_argument("--teacher-tag", default="sm72e25")
    ap.add_argument("--cache-dir", default=str(CACHE_DIR_DEFAULT))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk-reviews", type=int, default=65536)
    ap.add_argument("--gpu-budget-mib", type=float, default=12288.0)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--smoke-users", type=int, default=0, help="If >0, only process first N train users as smoke test.")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    teacher_ckpt = Path(args.teacher_ckpt)

    tiers = json.loads(TIERS_PATH.read_text(encoding="utf-8"))
    final_train = [int(u) for u in tiers["tiers"]["final"]["train_users"]]
    pools = load_pools()
    eval_732 = pools["eval_732"]
    assert len(set(final_train) & set(eval_732)) == 0, "Train/eval overlap!"

    print(f"Loading leak-free teacher {args.teacher_tag} ({args.teacher_preset}, {teacher_ckpt})...", flush=True)
    m_f32 = variants.build(args.teacher_preset).float()
    m_f32.load_state_dict(torch.load(teacher_ckpt, map_location="cpu", weights_only=False), strict=True)
    n_params = sum(p.numel() for p in m_f32.parameters())
    model = variants.build(args.teacher_preset).to(device).selective_cast(torch.bfloat16)
    model.copy_downcast_(m_f32.to(device), dtype=torch.bfloat16)
    del m_f32
    model.eval()
    print(f"Teacher ready: {args.teacher_tag} ({n_params:,} params, d={model.d_model}, layers={len(model.layer_steps)})", flush=True)

    ctx = mp.get_context("spawn")

    # 1) Evaluate teacher on ALL 732 unseen whole-history users
    eval_summary_path = cache_dir / f"teacher_{args.teacher_tag}_eval_732.json"
    eval_jsonl_path = cache_dir / f"eval_eval_732_{args.teacher_tag}.jsonl"
    if (not args.skip_eval) and (args.smoke_users == 0) and (not eval_summary_path.exists()):
        print(f"\n=== EVALUATING TEACHER {args.teacher_tag} ON ALL {len(eval_732)} UNSEEN USERS (eval_732) ===", flush=True)
        t0 = time.perf_counter()
        rows = []
        ev_raw = 0
        jobs = [(u, args.seed, args.chunk_reviews, True) for u in eval_732]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for idx, (uid, chunks, u_lazy, meta) in enumerate(
                prefetch_map(ex, _worker_prepare_user, jobs, depth=args.workers), 1
            ):
                if meta is None:
                    continue
                sel, qr, qy = infer_user_logits_and_targets(model, chunks, u_lazy, meta, device, gpu_budget_mib=args.gpu_budget_mib)
                del chunks, u_lazy
                gq = torch.from_numpy(meta["gaps_qry"]).to(device)
                ce_sum = float(F.cross_entropy(sel, qr, reduction="sum").item())
                pr = torch.clamp(1.0 - F.softmax(sel, dim=-1)[:, 0], min=1e-5, max=1.0 - 1e-5)
                bce_v = F.binary_cross_entropy(pr, qy, reduction="none")
                bce_sum = float(bce_v.sum().item())
                gaps = {}
                for gname, lo, hi in GAP_BINS:
                    gm = (gq >= lo) & (gq < hi)
                    gn = int(gm.sum().item())
                    gaps[gname] = {"n": gn, "bce": float(bce_v[gm].sum().item()) if gn > 0 else 0.0}
                ys_np = qy.cpu().numpy()
                yp_np = pr.cpu().numpy()
                q_tot = len(ys_np)
                auc = float(roc_auc_score(ys_np, yp_np)) if (q_tot > 0 and ys_np.min() < ys_np.max()) else None
                rows.append({
                    "user_id": uid, "raw_reviews": meta["n_raw"], "n_imm": q_tot,
                    "bce_sum": bce_sum, "ce_sum": ce_sum, "auc": auc, "gaps": gaps,
                })
                ev_raw += meta["n_raw"]
                del sel, qr, qy, gq, pr, bce_v
                if idx % 100 == 0 or idx == len(eval_732):
                    dt = time.perf_counter() - t0
                    rw_b = sum(r["bce_sum"] for r in rows) / sum(r["n_imm"] for r in rows)
                    print(f"  [TeacherEval {idx}/{len(eval_732)} | {ev_raw/dt:,.0f} rev/s | {dt:.0f}s] rw_BCE={rw_b:.6f}", flush=True)

        eval_jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        tot_n = sum(r["n_imm"] for r in rows)
        rw_b = sum(r["bce_sum"] for r in rows) / tot_n
        ua_b = float(np.mean([r["bce_sum"] / r["n_imm"] for r in rows]))
        rw_c = sum(r["ce_sum"] for r in rows) / tot_n
        ua_a = float(np.nanmean([r["auc"] for r in rows if r["auc"] is not None]))
        base_path = ROOT / "artifacts/cross-card-wb/exp010-scale5k/eval_eval_732_base.jsonl"
        vs_sm130 = None
        if base_path.exists():
            base_rows = [json.loads(l) for l in base_path.read_text().splitlines() if l.strip()]
            vs_sm130 = paired_bootstrap(rows, base_rows)
        summary = {
            "teacher": f"{args.teacher_tag} ({args.teacher_preset}, {n_params:,} params)",
            "chunk_reviews": args.chunk_reviews,
            "eval_seconds": time.perf_counter() - t0,
            "metrics": {"rw_bce": rw_b, "ua_bce": ua_b, "rw_ce": rw_c, "ua_auc": ua_a, "n_imm": tot_n},
            "vs_sm130io": vs_sm130,
        }
        eval_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"=== TEACHER {args.teacher_tag} eval_732: rw_BCE={rw_b:.6f} | ua_BCE={ua_b:.6f} | rw_CE={rw_c:.6f} | AUC={ua_a:.5f} ===", flush=True)
        if vs_sm130:
            print(f"  vs sm130io: rw={vs_sm130['rw_bce_pct']:+.4f}% CI=[{vs_sm130['rw_bce_ci95'][0]:+.4f},{vs_sm130['rw_bce_ci95'][1]:+.4f}] | wins={vs_sm130['wins']}", flush=True)

    # 2) Build offline KD replay cache for ALL 8,000 final_train users
    target_users = final_train[: args.smoke_users] if args.smoke_users > 0 else final_train
    todo = [u for u in target_users if not (cache_dir / f"{u}.npy").exists()]
    print(f"\n=== BUILDING {args.teacher_tag} KD CACHE FOR {len(target_users)} USERS ({len(target_users)-len(todo)} cached, {len(todo)} todo) ===", flush=True)

    t0 = time.perf_counter()
    tot_raw = 0
    tot_qry = 0
    tot_bytes = 0
    if todo:
        jobs = [(u, args.seed, args.chunk_reviews, False) for u in todo]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for idx, (uid, chunks, u_lazy, meta) in enumerate(
                prefetch_map(ex, _worker_prepare_user, jobs, depth=args.workers), 1
            ):
                if meta is None:
                    probs = np.empty((0, 4), dtype=np.float16)
                    n_raw = 0
                else:
                    sel, _, _ = infer_user_logits_and_targets(model, chunks, u_lazy, meta, device, gpu_budget_mib=args.gpu_budget_mib)
                    del chunks, u_lazy
                    probs = F.softmax(sel, dim=-1).to(torch.float16).cpu().numpy()
                    del sel
                    n_raw = meta["n_raw"]
                    assert len(probs) == meta["n_qry"], f"Query count mismatch on uid={uid}"
                    assert np.isfinite(probs).all(), f"Non-finite teacher probs on uid={uid}"
                tmp_p = cache_dir / f"{uid}.tmp.npy"
                dst_p = cache_dir / f"{uid}.npy"
                np.save(tmp_p, probs)
                tmp_p.replace(dst_p)
                tot_raw += n_raw
                tot_qry += len(probs)
                tot_bytes += dst_p.stat().st_size
                if idx % 200 == 0 or idx == len(todo):
                    dt = time.perf_counter() - t0
                    print(
                        f"  [KDCache {idx}/{len(todo)} | {tot_raw/max(dt,1e-6):,.0f} rev/s | {dt:.0f}s] "
                        f"qry={tot_qry:,} | written={tot_bytes/(1024**3):.2f} GiB",
                        flush=True,
                    )

    if args.smoke_users == 0:
        n_present = sum(1 for u in final_train if (cache_dir / f"{u}.npy").exists())
        manifest = {
            "teacher": str(teacher_ckpt),
            "teacher_preset": args.teacher_preset,
            "teacher_tag": args.teacher_tag,
            "n_train_users": len(final_train),
            "n_cached": n_present,
            "chunk_reviews": args.chunk_reviews,
            "seed": args.seed,
            "dtype": "float16",
            "elapsed_s": time.perf_counter() - t0,
        }
        (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"=== KD CACHE COMPLETE: {n_present}/{len(final_train)} users cached in {cache_dir} ===", flush=True)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
