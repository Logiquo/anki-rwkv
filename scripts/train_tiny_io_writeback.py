#!/usr/bin/env python3
"""Training & evaluation runner for Cross-Card Eager Write-Back on 6-layer Tiny Instant-Only (sm130io).

Modes:
  eval-base : Evaluate frozen sm130io baseline on held-out eval pool (464 / 732 / 1500).
  stage1    : Train Stage 1 Dense Window Teacher + WriteIndexer on frozen sm130io, then evaluate Teacher.
  stage2    : Train Stage 2 Push Eager Write-Back (WriteIndexer + WriteGenerator, optional trunk unfreeze),
              then evaluate at inference thresholds (k_rand=0).
  eval-s2   : Evaluate a saved Stage 2 checkpoint across thresholds (or ablations).

All runs use show-time intervals (`EXPERTIUM_END_TO_START=1`), `RWKV_NO_JIT=1`, Instant-Only loss
(`curve_loss_weight=0.0`), and official leak-free user splits from `artifacts/accuracy/tiers.json`.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from typing import Optional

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
from rwkv.data_processing import create_sample, get_rwkv_data
from rwkv.model.cross_card_writeback import (
    Stage1DenseTeacher,
    WriteGenerator,
    WriteIndexer,
    build_writeback_meta,
    compute_instant_losses,
    forward_variant_with_eager_writeback,
    forward_variant_with_hidden,
    instant_head_logits,
)
from rwkv.prepare_batch import prepare

DATA_PATH = ROOT / "data" / "anki-revlogs-10k"
TIERS_PATH = ROOT / "artifacts" / "accuracy" / "tiers.json"
DEFAULT_CKPT = ROOT / "artifacts" / "models" / "rwkv-tiny-io-2026-11-28" / "rwkv-tiny-instant-only" / "master.pth"


def git_provenance() -> dict:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    return {"git_commit": head, "git_dirty": dirty}


def load_pools() -> dict:
    tiers = json.loads(TIERS_PATH.read_text())
    return {
        "screen_train": tiers["tiers"]["screen"]["train_users"],
        "gate_train": tiers["tiers"]["gate"]["train_users"],
        "final_train": tiers["tiers"]["final"]["train_users"],
        "eval_464": sorted(u for u in tiers["tiers"]["screen"]["eval_users"] if u < 5000),
        "eval_732": sorted(u for u in tiers["tiers"]["gate"]["eval_users"] if u < 5000),
        "eval_1500": sorted(tiers["tiers"]["gate"]["eval_users"]),
    }


def load_sm130io(ckpt_path: Path, device="cuda", dtype=torch.bfloat16):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    master = variants.build("w64-c1-d2p1u1").to(device)
    master.load_state_dict(sd, strict=True)
    master.curve_loss_weight = 0.0
    if dtype == torch.bfloat16:
        model = variants.build("w64-c1-d2p1u1").to(device).selective_cast(torch.bfloat16)
        model.copy_downcast_(master, dtype=torch.bfloat16)
        model.curve_loss_weight = 0.0
        return master, model
    return master, master


# ---- Worker functions (must be top-level for spawn multiprocessing) ----

def _streaming_train_worker(worker_id, user_shard, chunk_reviews, batch_users, W, seed, dtype_str,
                            exclude_same_note, max_chunks_per_user, out_queue, stop_event):
    """Stream batches from a disjoint user shard, reading get_rwkv_data(uid) EXACTLY ONCE per user."""
    os.environ["EXPERTIUM_END_TO_START"] = "1"
    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.set_num_threads(1)
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float32
    rng = random.Random(seed + worker_id * 100003)

    user_iter = iter(user_shard)
    # Active slots: list of (uid, df, chunk_starts_deque)
    active = []

    def _refill():
        while len(active) < batch_users:
            uid = next(user_iter, None)
            if uid is None:
                break
            df = get_rwkv_data(DATA_PATH, uid)
            n = len(df)
            starts = [st for st in range(0, n, chunk_reviews) if min(n, st + chunk_reviews) - st >= 64]
            if not starts:
                continue
            if max_chunks_per_user > 0 and len(starts) > max_chunks_per_user:
                starts = rng.sample(starts, max_chunks_per_user)
                starts.sort()
            rng.shuffle(starts)
            active.append((uid, df, deque(starts)))

    try:
        _refill()
        batch_idx = 0
        min_active = max(1, batch_users // 2)
        while len(active) >= min_active and not stop_event.is_set():
            samples = []
            raw_reviews = 0
            next_active = []
            for uid, df, q in active:
                st = q.popleft()
                ed = min(len(df), st + chunk_reviews)
                seg = df.iloc[st:ed].copy()
                raw_reviews += len(seg)
                samples.append(create_sample(uid, seg, [], dtype, torch.device("cpu")))
                if q:
                    next_active.append((uid, df, q))
            active = next_active
            _refill()
            if not samples:
                continue
            batch = prepare(samples, seed=seed + worker_id * 1000000 + batch_idx)
            meta = build_writeback_meta(samples, W=W, exclude_same_note=exclude_same_note)
            batch_idx += 1
            while not stop_event.is_set():
                try:
                    out_queue.put((batch, meta, raw_reviews), timeout=1.0)
                    break
                except Exception:
                    continue
    finally:
        try:
            out_queue.put(None, timeout=5.0)
        except Exception:
            pass


def iter_streaming_train_batches(
    train_users: list[int],
    chunk_reviews: int,
    batch_users: int,
    W: int,
    seed: int,
    dtype_str: str,
    exclude_same_note: bool,
    workers: int,
    max_chunks_per_user: int = 0,
    max_steps: int = 0,
):
    """Yield (batch, meta, raw_reviews) reading each user's parquet/features ONCE across parallel workers."""
    rng = random.Random(seed)
    users = list(train_users)
    rng.shuffle(users)
    n_workers = max(1, min(workers, len(users)))
    shards = [users[i::n_workers] for i in range(n_workers)]

    ctx = mp.get_context("spawn")
    out_q = ctx.Queue(maxsize=max(8, n_workers * 2))
    stop_ev = ctx.Event()
    procs = [
        ctx.Process(
            target=_streaming_train_worker,
            args=(wid, shards[wid], chunk_reviews, batch_users, W, seed, dtype_str,
                  exclude_same_note, max_chunks_per_user, out_q, stop_ev),
            daemon=True,
        )
        for wid in range(n_workers)
    ]
    for p in procs:
        p.start()

    done_workers = 0
    yielded = 0
    try:
        while done_workers < n_workers:
            item = out_q.get()
            if item is None:
                done_workers += 1
                continue
            yield item
            yielded += 1
            if max_steps > 0 and yielded >= max_steps:
                stop_ev.set()
                break
    finally:
        stop_ev.set()
        for p in procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()


def estimate_train_steps(train_users: list[int], chunk_reviews: int, batch_users: int, max_chunks_per_user: int = 0, max_steps: int = 0) -> int:
    lengths = _scan_user_lengths(train_users)
    tot_chunks = 0
    for u in train_users:
        n_c = sum(1 for st in range(0, lengths[u], chunk_reviews) if min(lengths[u], st + chunk_reviews) - st >= 64)
        if max_chunks_per_user > 0:
            n_c = min(n_c, max_chunks_per_user)
        tot_chunks += n_c
    est = max(1, math.ceil(tot_chunks / max(batch_users, 1)))
    return min(est, max_steps) if max_steps > 0 else est


def _worker_prepare_eval_user(job):
    """Build all segments for one held-out evaluation user on CPU worker."""
    os.environ["EXPERTIUM_END_TO_START"] = "1"
    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.set_num_threads(1)
    uid, eval_chunk, W, seed, dtype_str, exclude_same_note, need_meta = job
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float32
    df = get_rwkv_data(DATA_PATH, uid)
    n = len(df)
    segs = []
    for start in range(0, n, eval_chunk):
        end = min(n, start + eval_chunk)
        seg = df.iloc[start:end].copy()
        if len(seg) < 2:
            continue
        sample = create_sample(uid, seg, [], dtype, torch.device("cpu"))
        batch = prepare([sample], seed=seed + start)
        meta = build_writeback_meta([sample], W=W, exclude_same_note=exclude_same_note) if need_meta else None
        segs.append((batch, meta, len(seg)))
    return uid, n, segs


def _scan_user_lengths(user_ids: list[int]) -> dict[int, int]:
    import pyarrow.parquet as pq
    rev_dir = DATA_PATH / "revlogs"
    out = {}
    for u in user_ids:
        p = next((rev_dir / f"user_id={u}").glob("*.parquet"))
        out[u] = pq.read_metadata(p).num_rows
    return out


def build_train_jobs(
    train_users: list[int],
    chunk_reviews: int,
    batch_users: int,
    W: int,
    seed: int,
    dtype_str: str,
    exclude_same_note: bool,
    max_chunks_per_user: int = 0,
    max_steps: int = 0,
) -> list:
    """Create shuffled length-matched training batches of (uid, start, end) slices."""
    lengths = _scan_user_lengths(train_users)
    rng = random.Random(seed)
    slices = []
    for u in train_users:
        n = lengths[u]
        starts = list(range(0, n, chunk_reviews))
        if max_chunks_per_user > 0 and len(starts) > max_chunks_per_user:
            starts = rng.sample(starts, max_chunks_per_user)
            starts.sort()
        for st in starts:
            ed = min(n, st + chunk_reviews)
            if ed - st >= 64:
                slices.append((u, st, ed))

    rng.shuffle(slices)
    # Mild length bucketing (sort within blocks of 64 slices) to cut padding waste while keeping diversity
    block = max(batch_users * 16, 64)
    for i in range(0, len(slices), block):
        slices[i : i + block] = sorted(slices[i : i + block], key=lambda x: x[2] - x[1], reverse=True)

    jobs = []
    for i in range(0, len(slices), batch_users):
        grp = slices[i : i + batch_users]
        jobs.append((grp, W, seed + i, dtype_str, exclude_same_note))
    rng.shuffle(jobs)
    if max_steps > 0:
        jobs = jobs[:max_steps]
    return jobs


def prefetch_map(pool: ProcessPoolExecutor, fn, items, depth: int = 10):
    """Ordered bounded prefetch iterator over a ProcessPoolExecutor."""
    it = iter(items)
    pending = deque()
    for _ in range(depth):
        x = next(it, None)
        if x is None:
            break
        pending.append(pool.submit(fn, x))
    while pending:
        fut = pending.popleft()
        res = fut.result()
        x = next(it, None)
        if x is not None:
            pending.append(pool.submit(fn, x))
        yield res


def paired_bootstrap_compare(arm_rows: list[dict], ctl_rows: list[dict], n_boot: int = 2000, seed: int = 42) -> dict:
    """Compute exact review-weighted & user-averaged deltas + 95% paired user-bootstrap CIs."""
    ctl_map = {r["user_id"]: r for r in ctl_rows}
    common = [r for r in arm_rows if r["user_id"] in ctl_map]
    assert len(common) > 0, "No overlapping users for paired comparison"

    n_u = len(common)
    a_n = np.array([r["n_imm"] for r in common], dtype=np.float64)
    c_n = np.array([ctl_map[r["user_id"]]["n_imm"] for r in common], dtype=np.float64)
    assert np.array_equal(a_n, c_n), "Label counts differ between arm and control!"

    a_bce = np.array([r["bce_sum"] for r in common], dtype=np.float64)
    c_bce = np.array([ctl_map[r["user_id"]]["bce_sum"] for r in common], dtype=np.float64)
    a_ce = np.array([r["ce_sum"] for r in common], dtype=np.float64)
    c_ce = np.array([ctl_map[r["user_id"]]["ce_sum"] for r in common], dtype=np.float64)

    a_auc = np.array([r["auc"] if r["auc"] is not None else np.nan for r in common], dtype=np.float64)
    c_auc = np.array([ctl_map[r["user_id"]]["auc"] if ctl_map[r["user_id"]]["auc"] is not None else np.nan for r in common], dtype=np.float64)
    auc_ok = (~np.isnan(a_auc)) & (~np.isnan(c_auc))

    def _pct(a_s, c_s):
        return (a_s - c_s) / c_s * 100.0

    # Point estimates
    rw_bce_arm = a_bce.sum() / a_n.sum()
    rw_bce_ctl = c_bce.sum() / c_n.sum()
    rw_bce_pct = _pct(rw_bce_arm, rw_bce_ctl)

    ua_bce_arm = np.mean(a_bce / a_n)
    ua_bce_ctl = np.mean(c_bce / c_n)
    ua_bce_pct = _pct(ua_bce_arm, ua_bce_ctl)

    rw_ce_arm = a_ce.sum() / a_n.sum()
    rw_ce_ctl = c_ce.sum() / c_n.sum()
    rw_ce_pct = _pct(rw_ce_arm, rw_ce_ctl)

    ua_auc_arm = float(np.mean(a_auc[auc_ok])) if auc_ok.any() else float("nan")
    ua_auc_ctl = float(np.mean(c_auc[auc_ok])) if auc_ok.any() else float("nan")
    ua_auc_diff = ua_auc_arm - ua_auc_ctl

    # Paired bootstrap
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    b_rw_bce = _pct(a_bce[idx].sum(axis=1) / a_n[idx].sum(axis=1), c_bce[idx].sum(axis=1) / c_n[idx].sum(axis=1))
    b_ua_bce = _pct((a_bce[idx] / a_n[idx]).mean(axis=1), (c_bce[idx] / c_n[idx]).mean(axis=1))
    b_rw_ce = _pct(a_ce[idx].sum(axis=1) / a_n[idx].sum(axis=1), c_ce[idx].sum(axis=1) / c_n[idx].sum(axis=1))

    if auc_ok.any():
        ok_idx = np.nonzero(auc_ok)[0]
        b_i = rng.integers(0, len(ok_idx), size=(n_boot, len(ok_idx)))
        b_auc = (a_auc[ok_idx][b_i] - c_auc[ok_idx][b_i]).mean(axis=1)
        auc_ci = [float(np.percentile(b_auc, 2.5)), float(np.percentile(b_auc, 97.5))]
    else:
        auc_ci = [float("nan"), float("nan")]

    return {
        "n_users": n_u,
        "total_imm_labels": int(a_n.sum()),
        "rw_instant_bce": {"arm": float(rw_bce_arm), "ctl": float(rw_bce_ctl), "delta_pct": float(rw_bce_pct),
                           "ci95_pct": [float(np.percentile(b_rw_bce, 2.5)), float(np.percentile(b_rw_bce, 97.5))]},
        "ua_instant_bce": {"arm": float(ua_bce_arm), "ctl": float(ua_bce_ctl), "delta_pct": float(ua_bce_pct),
                           "ci95_pct": [float(np.percentile(b_ua_bce, 2.5)), float(np.percentile(b_ua_bce, 97.5))]},
        "rw_instant_4cls_ce": {"arm": float(rw_ce_arm), "ctl": float(rw_ce_ctl), "delta_pct": float(rw_ce_pct),
                               "ci95_pct": [float(np.percentile(b_rw_ce, 2.5)), float(np.percentile(b_rw_ce, 97.5))]},
        "ua_instant_auc": {"arm": ua_auc_arm, "ctl": ua_auc_ctl, "delta": float(ua_auc_diff), "ci95": auc_ci},
    }


def summarize_per_user(rows: list[dict]) -> dict:
    tot_n = sum(r["n_imm"] for r in rows)
    tot_bce = sum(r["bce_sum"] for r in rows)
    tot_ce = sum(r["ce_sum"] for r in rows)
    aucs = [r["auc"] for r in rows if r["auc"] is not None]
    return {
        "n_users": len(rows),
        "total_imm_labels": tot_n,
        "rw_instant_bce": tot_bce / max(tot_n, 1),
        "ua_instant_bce": float(np.mean([r["bce_sum"] / r["n_imm"] for r in rows if r["n_imm"] > 0])),
        "rw_instant_4cls_ce": tot_ce / max(tot_n, 1),
        "ua_instant_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "total_edges": sum(r.get("n_edges", 0) for r in rows),
    }


@torch.no_grad()
def evaluate_users(
    mode: str,
    model,
    eval_users: list[int],
    eval_chunk: int,
    W: int,
    dtype_str: str,
    workers: int,
    out_jsonl: Path,
    teacher: Optional[Stage1DenseTeacher] = None,
    indexer: Optional[WriteIndexer] = None,
    writer: Optional[WriteGenerator] = None,
    k_top: int = 3,
    threshold: Optional[float] = 0.5,
    exclude_same_note: bool = False,
    seed: int = 2025,
) -> tuple[list[dict], dict]:
    """Evaluate `base`, `stage1`, or `stage2` on held-out users, saving per_user.jsonl."""
    model.eval()
    if teacher is not None:
        teacher.eval()
    if indexer is not None:
        indexer.eval()
    if writer is not None:
        writer.eval()

    need_meta = mode in ("stage1", "stage2")
    jobs = [(u, eval_chunk, W, seed + u, dtype_str, exclude_same_note, need_meta) for u in eval_users]
    rows = []
    t0 = time.perf_counter()
    tot_raw = 0

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for i, (uid, n_raw, segs) in enumerate(prefetch_map(pool, _worker_prepare_eval_user, jobs, depth=workers * 2)):
            tot_raw += n_raw
            u_bce_sum = 0.0
            u_ce_sum = 0.0
            u_n = 0
            u_edges = 0
            u_gate_sum = 0.0
            u_null_sum = 0.0
            u_r3_sum = 0.0
            u_sn_sum = 0.0
            u_sd_sum = 0.0
            u_dd_sum = 0.0
            u_null_q = 0
            u_probs = []
            u_ys = []

            for batch_cpu, meta_cpu, _ in segs:
                batch = batch_cpu.to("cuda")
                if mode == "base":
                    _, p_logits = forward_variant_with_hidden(model, batch)
                elif mode == "stage1":
                    meta = meta_cpu.to("cuda", non_blocking=True)
                    h_canon, _ = forward_variant_with_hidden(model, batch)
                    delta_h, alpha, _, diag = teacher(h_canon, meta, indexer)
                    h_mod = h_canon.index_add(0, meta.s1_qry_canon, delta_h.to(h_canon.dtype))
                    p_logits = instant_head_logits(model, h_mod.view(batch.num_data, -1, model.d_model))
                    if diag:
                        nq = diag["n_valid_q"]
                        u_null_sum += diag["null_alpha"] * nq
                        u_r3_sum += diag["recall_at_3"] * nq
                        u_sn_sum += diag["same_note_alpha"] * nq
                        u_sd_sum += diag["same_deck_only_alpha"] * nq
                        u_dd_sum += diag["diff_deck_alpha"] * nq
                        u_null_q += nq
                elif mode == "stage2":
                    meta = meta_cpu.to("cuda", non_blocking=True)
                    h_pass1, _ = forward_variant_with_hidden(model, batch)
                    p_logits, info = forward_variant_with_eager_writeback(
                        model, batch, meta, h_pass1, indexer, writer,
                        k_top=k_top, k_rand=0, training=False, threshold=threshold,
                    )
                    u_edges += info["num_edges"]
                    u_gate_sum += info["gate_mean"] * info["num_edges"]
                else:
                    raise ValueError(mode)

                flat_logits = p_logits.float().reshape(-1, 4)
                flat_labels = batch.labels.float().reshape(-1, 7)
                imm_mask = (flat_labels[:, 6] > 0.5) & (flat_labels[:, 4] > 0.5)
                n_seg = int(imm_mask.sum().item())
                if n_seg > 0:
                    sl = flat_logits[imm_mask]
                    sr = torch.clamp(flat_labels[imm_mask, 3] - 1, min=0).long()
                    sy = flat_labels[imm_mask, 2]
                    ce_s = F.cross_entropy(sl, sr, reduction="sum").item()
                    probs = F.softmax(sl, dim=-1)
                    p_bin = torch.clamp(1.0 - probs[:, 0], min=1e-5, max=1.0 - 1e-5)
                    bce_s = F.binary_cross_entropy(p_bin, sy, reduction="sum").item()
                    u_ce_sum += ce_s
                    u_bce_sum += bce_s
                    u_n += n_seg
                    u_probs.append(p_bin.cpu().numpy())
                    u_ys.append(sy.cpu().numpy())

            auc_val = None
            if u_n > 0:
                yp = np.concatenate(u_probs)
                yt = np.concatenate(u_ys)
                if yt.min() < yt.max():
                    auc_val = float(roc_auc_score(yt, yp))

            row = {
                "user_id": uid,
                "raw_reviews": n_raw,
                "n_imm": u_n,
                "bce_sum": u_bce_sum,
                "ce_sum": u_ce_sum,
                "auc": auc_val,
                "n_edges": u_edges,
                "mean_gate": (u_gate_sum / u_edges) if u_edges > 0 else 0.0,
            }
            if u_null_q > 0:
                row["null_alpha"] = u_null_sum / u_null_q
                row["recall_at_3"] = u_r3_sum / u_null_q
                row["same_note_alpha"] = u_sn_sum / u_null_q
                row["same_deck_only_alpha"] = u_sd_sum / u_null_q
                row["diff_deck_alpha"] = u_dd_sum / u_null_q
                row["n_valid_q"] = u_null_q
            rows.append(row)

            if (i + 1) % 100 == 0 or (i + 1) == len(eval_users):
                dt = time.perf_counter() - t0
                s_now = summarize_per_user(rows)
                print(
                    f"  [eval:{mode}] {i+1}/{len(eval_users)} users | {tot_raw/dt:,.0f} rev/s | "
                    f"rw_BCE={s_now['rw_instant_bce']:.6f} rw_CE={s_now['rw_instant_4cls_ce']:.6f} "
                    f"AUC={s_now['ua_instant_auc']:.5f} edges={s_now['total_edges']:,}",
                    flush=True,
                )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = summarize_per_user(rows)
    if any("n_valid_q" in r for r in rows):
        tot_vq = sum(r.get("n_valid_q", 0) for r in rows)
        if tot_vq > 0:
            for k in ("null_alpha", "recall_at_3", "same_note_alpha", "same_deck_only_alpha", "diff_deck_alpha"):
                summary[k] = sum(r.get(k, 0.0) * r.get("n_valid_q", 0) for r in rows) / tot_vq
    summary["elapsed_seconds"] = time.perf_counter() - t0
    summary["raw_reviews_total"] = tot_raw
    summary["raw_reviews_per_sec"] = tot_raw / max(summary["elapsed_seconds"], 1e-6)
    return rows, summary


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def cosine_lr(step: int, total: int, base_lr: float, warmup: int = 50, min_ratio: float = 0.05) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / max(warmup, 1)
    prog = float(step - warmup) / max(total - warmup, 1)
    prog = min(max(prog, 0.0), 1.0)
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


def run_stage1(args, pools):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    _, model = load_sm130io(Path(args.ckpt), device="cuda", dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    indexer = WriteIndexer(d_model=64, hidden=args.idx_hidden, logit_cap=args.logit_cap).cuda()
    teacher = Stage1DenseTeacher(d_model=64, d_attn=args.d_attn).cuda()

    params = list(teacher.parameters()) + list(indexer.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    train_users = pools[args.train_pool][: args.train_limit] if args.train_limit > 0 else pools[args.train_pool]
    est_steps_per_ep = estimate_train_steps(train_users, args.chunk_reviews, args.batch_users, args.max_chunks_per_user, args.max_steps)
    total_steps = est_steps_per_ep * args.epochs
    print(f"[Stage 1] train_users={len(train_users)}, est_steps/epoch={est_steps_per_ep}, total_steps={total_steps}, W={args.W}, lr={args.lr}, workers={args.workers}", flush=True)

    t_start = time.perf_counter()
    step = 0
    tot_raw = 0
    log_hist = []

    for ep in range(args.epochs):
        stream = iter_streaming_train_batches(
            train_users, args.chunk_reviews, args.batch_users, args.W, args.seed + ep * 1000,
            args.dtype, args.exclude_same_note, args.workers, args.max_chunks_per_user, args.max_steps,
        )
        for batch_cpu, meta_cpu, n_raw in stream:
                batch = batch_cpu.to("cuda")
                meta = meta_cpu.to("cuda", non_blocking=True)
                del batch_cpu, meta_cpu

                lr_now = cosine_lr(step, total_steps, args.lr, warmup=min(100, total_steps // 10))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    h_frozen, p_base = forward_variant_with_hidden(model, batch)
                    ce_base, bce_base, _ = compute_instant_losses(p_base, batch.labels)

                delta_h, alpha, loss_idx, diag = teacher(h_frozen, meta, indexer)
                h_mod = h_frozen.index_add(0, meta.s1_qry_canon, delta_h.to(h_frozen.dtype))
                p_s1 = instant_head_logits(model, h_mod.view(batch.num_data, -1, model.d_model))
                ce_s1, bce_s1, n_imm = compute_instant_losses(p_s1, batch.labels)

                loss = ce_s1 + args.lambda_idx * loss_idx
                if n_imm == 0 or not loss.requires_grad:
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

                tot_raw += n_raw
                step += 1

                if step % 1000 == 0:
                    torch.save({"indexer": indexer.state_dict(), "teacher": teacher.state_dict(), "args": vars(args), "step": step}, out_dir / "stage1.pth")

                if step % args.log_every == 0 or step == total_steps:
                    dt = time.perf_counter() - t_start
                    rec = {
                        "step": step, "epoch": ep, "lr": lr_now,
                        "ce_base": ce_base.item(), "ce_s1": ce_s1.item(),
                        "bce_base": bce_base.item(), "bce_s1": bce_s1.item(),
                        "loss_idx": loss_idx.item(), "raw_rev_s": tot_raw / max(dt, 1e-6),
                        **diag,
                    }
                    log_hist.append(rec)
                    print(
                        f"  [S1 step {step}/{total_steps}] lr={lr_now:.2e} | "
                        f"CE={ce_s1.item():.5f} (base {ce_base.item():.5f}, d={ce_s1.item()-ce_base.item():+.5f}) | "
                        f"BCE={bce_s1.item():.5f} (d={bce_s1.item()-bce_base.item():+.5f}) | "
                        f"KL={loss_idx.item():.4f} R@3={diag.get('recall_at_3',0):.3f} "
                        f"null={diag.get('null_alpha',0):.3f} note={diag.get('same_note_alpha',0):.3f} "
                        f"deck={diag.get('same_deck_only_alpha',0):.3f} diff={diag.get('diff_deck_alpha',0):.3f} | "
                        f"{tot_raw/dt:,.0f} rev/s",
                        flush=True,
                    )

    train_secs = time.perf_counter() - t_start
    torch.save({"indexer": indexer.state_dict(), "teacher": teacher.state_dict(), "args": vars(args)}, out_dir / "stage1.pth")
    (out_dir / "train_log.json").write_text(json.dumps(log_hist, indent=1))

    # Evaluate Stage 1 Teacher on held-out eval pool
    eval_users = pools[args.eval_pool][: args.eval_limit] if args.eval_limit > 0 else pools[args.eval_pool]
    eval_rows, eval_summary = evaluate_users(
        "stage1", model, eval_users, args.eval_chunk, args.W, args.dtype, args.workers,
        out_dir / f"eval_{args.eval_pool}.jsonl", teacher=teacher, indexer=indexer,
        exclude_same_note=args.exclude_same_note, seed=args.seed,
    )
    res = {
        "mode": "stage1",
        "provenance": git_provenance(),
        "args": vars(args),
        "train_seconds": train_secs,
        "train_steps": step,
        "train_raw_reviews": tot_raw,
        "train_raw_reviews_per_sec": tot_raw / max(train_secs, 1e-6),
        "final_train_diag": log_hist[-1] if log_hist else {},
        "eval_summary": eval_summary,
    }
    if args.baseline_jsonl and Path(args.baseline_jsonl).exists():
        res["vs_baseline"] = paired_bootstrap_compare(eval_rows, load_jsonl(Path(args.baseline_jsonl)))
        vb = res["vs_baseline"]
        print(
            f"[Stage 1 vs Baseline ({vb['n_users']} users)] "
            f"rw_BCE: {vb['rw_instant_bce']['delta_pct']:+.4f}% CI={vb['rw_instant_bce']['ci95_pct']} | "
            f"rw_CE: {vb['rw_instant_4cls_ce']['delta_pct']:+.4f}% | "
            f"AUC: {vb['ua_instant_auc']['delta']:+.5f}",
            flush=True,
        )
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2))
    return res


def run_stage2(args, pools):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    master, model = load_sm130io(Path(args.ckpt), device="cuda", dtype=dtype)

    # Freeze / unfreeze schedule
    for p in model.parameters():
        p.requires_grad_(False)
    for p in master.parameters():
        p.requires_grad_(False)

    trunk_params = []
    if args.unfreeze == "card0":
        for name, p in master.named_parameters():
            if name.startswith("rwkv_modules.0."):
                p.requires_grad_(True)
                trunk_params.append(p)
        for name, p in model.named_parameters():
            if name.startswith("rwkv_modules.0."):
                p.requires_grad_(True)
    elif args.unfreeze == "all":
        for p in master.parameters():
            p.requires_grad_(True)
            trunk_params.append(p)
        for p in model.parameters():
            p.requires_grad_(True)

    indexer = WriteIndexer(d_model=64, hidden=args.idx_hidden, logit_cap=args.logit_cap).cuda()
    writer = WriteGenerator(d_model=64, n_heads=4, head_dim=16, hidden=args.write_hidden).cuda()
    if args.init_stage1:
        s1 = torch.load(args.init_stage1, map_location="cuda", weights_only=True)
        indexer.load_state_dict(s1["indexer"], strict=True)
        print(f"[Stage 2] Loaded Stage 1 warm-started Indexer from {args.init_stage1} (s_null={indexer.s_null.item():.4f})", flush=True)
    if args.init_stage2:
        s2 = torch.load(args.init_stage2, map_location="cuda", weights_only=True)
        indexer.load_state_dict(s2["indexer"], strict=True)
        writer.load_state_dict(s2["writer"], strict=True)
        print(f"[Stage 2] Loaded Stage 2 warm-start from {args.init_stage2}", flush=True)

    param_groups = []
    if not args.control_only:
        param_groups.append({"params": list(indexer.parameters()), "lr": args.lr_idx, "base_lr": args.lr_idx})
        param_groups.append({"params": list(writer.parameters()), "lr": args.lr_write, "base_lr": args.lr_write})
    if trunk_params:
        param_groups.append({"params": trunk_params, "lr": args.lr_trunk, "base_lr": args.lr_trunk})
    assert param_groups, "No trainable parameters configured!"
    opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    train_users = pools[args.train_pool][: args.train_limit] if args.train_limit > 0 else pools[args.train_pool]
    est_steps_per_ep = estimate_train_steps(train_users, args.chunk_reviews, args.batch_users, args.max_chunks_per_user, args.max_steps)
    total_steps = est_steps_per_ep * args.epochs
    print(
        f"[Stage 2] control_only={args.control_only} unfreeze={args.unfreeze} | "
        f"train_users={len(train_users)}, est_steps/epoch={est_steps_per_ep}, total_steps={total_steps}, "
        f"W={args.W}, K_top={args.k_top}, K_rand={args.k_rand}, gate_reg={args.gate_reg}, workers={args.workers}",
        flush=True,
    )

    t_start = time.perf_counter()
    step = 0
    tot_raw = 0
    log_hist = []
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 777)
    model.eval() if args.unfreeze == "none" else model.train()

    for ep in range(args.epochs):
        stream = iter_streaming_train_batches(
            train_users, args.chunk_reviews, args.batch_users, args.W, args.seed + ep * 1000,
            args.dtype, args.exclude_same_note, args.workers, args.max_chunks_per_user, args.max_steps,
        )
        for batch_cpu, meta_cpu, n_raw in stream:
                batch = batch_cpu.to("cuda")
                meta = meta_cpu.to("cuda", non_blocking=True)
                del batch_cpu, meta_cpu

                for pg in opt.param_groups:
                    pg["lr"] = cosine_lr(step, total_steps, pg["base_lr"], warmup=min(100, total_steps // 10))

                opt.zero_grad(set_to_none=True)
                model.zero_grad(set_to_none=True)

                if args.control_only:
                    _, p_out = forward_variant_with_hidden(model, batch)
                    ce_s2, bce_s2, n_imm = compute_instant_losses(p_out, batch.labels)
                    ce_base, bce_base = ce_s2.detach(), bce_s2.detach()
                    loss = ce_s2
                    info = {"num_edges": 0, "gate_mean": 0.0, "gate_gt_05": 0.0, "s_null": 0.0}
                else:
                    # Pass 1: detached backbone features for Indexer & Writer
                    was_train = model.training
                    model.eval()
                    with torch.no_grad():
                        h_pass1, p_base = forward_variant_with_hidden(model, batch)
                        ce_base, bce_base, _ = compute_instant_losses(p_base, batch.labels)
                    if was_train:
                        model.train()

                    p_s2, info = forward_variant_with_eager_writeback(
                        model, batch, meta, h_pass1, indexer, writer,
                        k_top=args.k_top, k_rand=args.k_rand, training=True, generator=gen,
                    )
                    ce_s2, bce_s2, n_imm = compute_instant_losses(p_s2, batch.labels)
                    loss = ce_s2
                    if args.gate_reg > 0.0 and info["num_edges"] > 0:
                        loss = loss + args.gate_reg * info["gates"].mean()

                if n_imm == 0 or not loss.requires_grad:
                    continue
                loss.backward()

                # Copy BF16 trunk gradients to FP32 master when trunk is unfrozen
                if trunk_params and model is not master:
                    m_dict = dict(model.named_parameters())
                    for name, mp_param in master.named_parameters():
                        if mp_param.requires_grad and m_dict[name].grad is not None:
                            mp_param.grad = m_dict[name].grad.float()

                all_opt_params = [p for pg in opt.param_groups for p in pg["params"]]
                torch.nn.utils.clip_grad_norm_(all_opt_params, 1.0)
                opt.step()

                if trunk_params and model is not master:
                    model.copy_downcast_(master, dtype=dtype)

                tot_raw += n_raw
                step += 1

                if step % 1000 == 0:
                    save_obj = {"indexer": indexer.state_dict(), "writer": writer.state_dict(), "args": vars(args), "step": step}
                    if trunk_params:
                        save_obj["master"] = master.state_dict()
                    torch.save(save_obj, out_dir / "stage2.pth")

                if step % args.log_every == 0 or step == total_steps:
                    dt = time.perf_counter() - t_start
                    rec = {
                        "step": step, "epoch": ep,
                        "ce_base": ce_base.item(), "ce_s2": ce_s2.item(),
                        "bce_base": bce_base.item(), "bce_s2": bce_s2.item(),
                        "num_edges": info["num_edges"], "gate_mean": info["gate_mean"],
                        "gate_gt_05": info["gate_gt_05"], "s_null": info["s_null"],
                        "raw_rev_s": tot_raw / max(dt, 1e-6),
                    }
                    log_hist.append(rec)
                    print(
                        f"  [S2 step {step}/{total_steps}] "
                        f"CE={ce_s2.item():.5f} (d={ce_s2.item()-ce_base.item():+.5f}) | "
                        f"BCE={bce_s2.item():.5f} (d={bce_s2.item()-bce_base.item():+.5f}) | "
                        f"edges={info['num_edges']} g_mean={info['gate_mean']:.3f} g>0.5={info['gate_gt_05']:.3f} "
                        f"s_null={info['s_null']:.3f} | {tot_raw/dt:,.0f} rev/s",
                        flush=True,
                    )

    train_secs = time.perf_counter() - t_start
    save_obj = {"indexer": indexer.state_dict(), "writer": writer.state_dict(), "args": vars(args)}
    if trunk_params:
        save_obj["master"] = master.state_dict()
    torch.save(save_obj, out_dir / "stage2.pth")
    (out_dir / "train_log.json").write_text(json.dumps(log_hist, indent=1))

    # Evaluate across requested inference thresholds (k_rand=0)
    eval_users = pools[args.eval_pool][: args.eval_limit] if args.eval_limit > 0 else pools[args.eval_pool]
    thresholds = [None] if args.control_only else [float(x) for x in args.eval_thresholds.split(",")]
    eval_results = {}
    base_rows = load_jsonl(Path(args.baseline_jsonl)) if (args.baseline_jsonl and Path(args.baseline_jsonl).exists()) else None

    for tau in thresholds:
        tag = "control" if args.control_only else f"tau_{tau:.2f}"
        mode_eval = "base" if args.control_only else "stage2"
        rows_t, sum_t = evaluate_users(
            mode_eval, model, eval_users, args.eval_chunk, args.W, args.dtype, args.workers,
            out_dir / f"eval_{args.eval_pool}_{tag}.jsonl",
            indexer=indexer, writer=writer, k_top=args.k_top, threshold=tau,
            exclude_same_note=args.exclude_same_note, seed=args.seed,
        )
        entry = {"summary": sum_t}
        if base_rows is not None:
            entry["vs_baseline"] = paired_bootstrap_compare(rows_t, base_rows)
            vb = entry["vs_baseline"]
            print(
                f"[Stage 2 {tag} vs Baseline ({vb['n_users']} users)] "
                f"rw_BCE: {vb['rw_instant_bce']['delta_pct']:+.4f}% CI={vb['rw_instant_bce']['ci95_pct']} | "
                f"rw_CE: {vb['rw_instant_4cls_ce']['delta_pct']:+.4f}% | "
                f"AUC: {vb['ua_instant_auc']['delta']:+.5f} | edges={sum_t['total_edges']:,}",
                flush=True,
            )
        eval_results[tag] = entry

    res = {
        "mode": "stage2",
        "provenance": git_provenance(),
        "args": vars(args),
        "train_seconds": train_secs,
        "train_steps": step,
        "train_raw_reviews": tot_raw,
        "train_raw_reviews_per_sec": tot_raw / max(train_secs, 1e-6),
        "final_train_diag": log_hist[-1] if log_hist else {},
        "eval_results": eval_results,
    }
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["eval-base", "stage1", "stage2"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--train-pool", default="screen_train")
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--eval-pool", default="eval_464")
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--baseline-jsonl", default="")
    ap.add_argument("--chunk-reviews", type=int, default=4096)
    ap.add_argument("--eval-chunk", type=int, default=16384)
    ap.add_argument("--batch-users", type=int, default=6)
    ap.add_argument("--max-chunks-per-user", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--W", type=int, default=64)
    ap.add_argument("--idx-hidden", type=int, default=64)
    ap.add_argument("--d-attn", type=int, default=64)
    ap.add_argument("--write-hidden", type=int, default=128)
    ap.add_argument("--logit-cap", type=float, default=4.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-idx", type=float, default=3e-4)
    ap.add_argument("--lr-write", type=float, default=5e-4)
    ap.add_argument("--lr-trunk", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lambda-idx", type=float, default=1.0)
    ap.add_argument("--k-top", type=int, default=3)
    ap.add_argument("--k-rand", type=int, default=2)
    ap.add_argument("--gate-reg", type=float, default=1e-3)
    ap.add_argument("--eval-thresholds", default="0.0,0.3,0.5,0.7")
    ap.add_argument("--init-stage1", default="")
    ap.add_argument("--init-stage2", default="")
    ap.add_argument("--unfreeze", choices=["none", "card0", "all"], default="none")
    ap.add_argument("--control-only", action="store_true")
    ap.add_argument("--exclude-same-note", action="store_true")
    ap.add_argument("--log-every", type=int, default=25)
    args = ap.parse_args()

    pools = load_pools()
    if args.mode == "eval-base":
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        _, model = load_sm130io(Path(args.ckpt), device="cuda", dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float32)
        eval_users = pools[args.eval_pool][: args.eval_limit] if args.eval_limit > 0 else pools[args.eval_pool]
        _, summary = evaluate_users(
            "base", model, eval_users, args.eval_chunk, args.W, args.dtype, args.workers,
            out_dir / f"eval_{args.eval_pool}.jsonl", seed=args.seed,
        )
        res = {"mode": "eval-base", "provenance": git_provenance(), "args": vars(args), "eval_summary": summary}
        (out_dir / "summary.json").write_text(json.dumps(res, indent=2))
        print("BASELINE SUMMARY:", json.dumps(summary, indent=2))
    elif args.mode == "stage1":
        run_stage1(args, pools)
    elif args.mode == "stage2":
        run_stage2(args, pools)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)
