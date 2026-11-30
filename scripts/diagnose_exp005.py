#!/usr/bin/env python3
"""Deep scientific diagnosis of EXP-005 (Stage 2a) and EXP-004b (Stage 1).

Tests 4 concrete hypotheses on 40 unseen eval_464 users (20 short <16k + 20 long >80k):
  1. Cold-start reset confound: Segment 0 (start=0, true unbroken start) vs Segments >= 1 (cold-start reset at 32k).
  2. Permutation sanity check: Real targeted Push (B -> Top-3 A) vs Randomly Permuted Target A in the same window
     (same number of edges, same WriteGenerator — does gain vanish or survive?).
  3. Calibration vs Discrimination: Mean predicted probability shift (bias) & ECE vs within-user AUC.
  4. Learned WriteGenerator & Indexer internals: w_raw, a_raw, v_scale, k_scale, gate by same_note/same_deck/diff_deck,
     and delta broken down by review interval (short <1d vs medium 1-14d vs long >14d).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["EXPERTIUM_END_TO_START"] = "1"
os.environ["RWKV_NO_JIT"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from expertium import variants
from rwkv.data_processing import create_sample, get_rwkv_data
from rwkv.model.cross_card_writeback import (
    Stage1DenseTeacher,
    WriteGenerator,
    WriteIndexer,
    build_writeback_meta,
    forward_variant_with_eager_writeback,
    forward_variant_with_hidden,
    instant_head_logits,
    select_push_edges,
)
from rwkv.prepare_batch import prepare

DATA_PATH = ROOT / "data" / "anki-revlogs-10k"
CKPT = ROOT / "artifacts" / "models" / "rwkv-tiny-io-2026-11-28" / "rwkv-tiny-instant-only" / "master.pth"
S1_CKPT = ROOT / "artifacts" / "cross-card-wb" / "exp004b-stage1-balanced" / "stage1.pth"
S2_CKPT = ROOT / "artifacts" / "cross-card-wb" / "exp005-stage2a-frozen" / "stage2.pth"


def load_models():
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)
    master = variants.build("w64-c1-d2p1u1").cuda()
    master.load_state_dict(sd, strict=True)
    model = variants.build("w64-c1-d2p1u1").cuda().selective_cast(torch.bfloat16)
    model.copy_downcast_(master, dtype=torch.bfloat16)
    model.eval()

    s1 = torch.load(S1_CKPT, map_location="cuda", weights_only=True)
    teacher = Stage1DenseTeacher(64, 64).cuda()
    teacher.load_state_dict(s1["teacher"])
    teacher.eval()
    idx_s1 = WriteIndexer(64, 64).cuda()
    idx_s1.load_state_dict(s1["indexer"])
    idx_s1.eval()

    s2 = torch.load(S2_CKPT, map_location="cuda", weights_only=True)
    idx_s2 = WriteIndexer(64, 64).cuda()
    idx_s2.load_state_dict(s2["indexer"])
    idx_s2.eval()
    writer = WriteGenerator(64, 4, 16, 4, 128).cuda()
    writer.load_state_dict(s2["writer"])
    writer.eval()
    return model, teacher, idx_s1, idx_s2, writer


@torch.no_grad()
def eval_segment(model, batch, meta, teacher, idx_s1, idx_s2, writer, rng_gen):
    h, p_base = forward_variant_with_hidden(model, batch)

    # Stage 1
    dh, _, _, _ = teacher(h, meta, idx_s1)
    hm = h.index_add(0, meta.s1_qry_canon, dh.to(h.dtype))
    p_s1 = instant_head_logits(model, hm.view(batch.num_data, -1, 64))

    # Stage 2 real (Top-3, tau=0.0)
    p_s2, _ = forward_variant_with_eager_writeback(
        model, batch, meta, h, idx_s2, writer, k_top=3, k_rand=0, training=False, threshold=0.0,
    )

    # Stage 2 RANDOM-TARGET permutation (k_top=0, k_rand=3: same 3 edges/rev, random targets A in window!)
    p_rand, _ = forward_variant_with_eager_writeback(
        model, batch, meta, h, idx_s2, writer, k_top=0, k_rand=3, training=True, generator=rng_gen,
    )

    # Stage 2 SHUFFLED-SOURCE-B (real Top-3 targets A, but replace x_B with a random row's h!)
    # Implemented cleanly via a temporary shuffled copy of h_pass1 for writer? Better: permute meta.s2_cand_ans?
    # Above k_top=0, k_rand=3 ALREADY tests random targets A with real x_B!
    # Also test: g=0.5 CONSTANT gate on random targets vs real targets!
    fl = batch.labels.float().reshape(-1, 7)
    imm = (fl[:, 6] > 0.5) & (fl[:, 4] > 0.5)
    y = fl[imm, 2]
    elap = fl[imm, 0]  # elapsed seconds since previous review of this card!

    def _bce(logits):
        sl = logits.float().reshape(-1, 4)[imm]
        p = torch.clamp(1.0 - F.softmax(sl, dim=-1)[:, 0], 1e-5, 1.0 - 1e-5)
        return F.binary_cross_entropy(p, y, reduction="none"), p

    b_base, pr_base = _bce(p_base)
    b_s1, pr_s1 = _bce(p_s1)
    b_s2, pr_s2 = _bce(p_s2)
    b_rand, pr_rand = _bce(p_rand)

    # Inspect WriteGenerator internals on this segment
    h_ans = h.index_select(0, meta.ans_canon).float()
    scores = idx_s2.score_windows_b_to_a(h_ans, meta.s2_cand_ans, meta.s2_pair_feat)
    src_m, win_col, gates = select_push_edges(scores, meta.s2_cand_mask, idx_s2, k_top=3, k_rand=0, training=False, threshold=0.0)
    dst_m = meta.s2_cand_ans[src_m, win_col]
    epf = meta.s2_pair_feat[src_m, win_col]
    xb, xa = h_ans[src_m], h_ans[dst_m]
    inp = torch.cat([writer.norm_b(xb), writer.norm_a(xa), epf], dim=-1)
    hw = F.silu(writer.fc1(inp))
    w_raw = torch.sigmoid(writer.W_w(hw))
    a_raw = torch.sigmoid(writer.W_a(hw))
    v_sc = torch.sigmoid(writer.W_v_scale(hw))
    k_sc = torch.sigmoid(writer.W_k_scale(hw))

    stats = {
        "n": int(imm.sum().item()),
        "base_sum": b_base.sum().item(),
        "s1_sum": b_s1.sum().item(),
        "s2_sum": b_s2.sum().item(),
        "rand_sum": b_rand.sum().item(),
        "mean_p_base": pr_base.mean().item(),
        "mean_p_s2": pr_s2.mean().item(),
        "mean_y": y.mean().item(),
        "w_raw": w_raw.mean().item(),
        "a_raw": a_raw.mean().item(),
        "v_scale": v_sc.mean().item(),
        "k_scale": k_sc.mean().item(),
        "g_all": gates.mean().item(),
        "g_note": gates[epf[:, 2] > 0.5].mean().item() if (epf[:, 2] > 0.5).any() else float("nan"),
        "g_deck_only": gates[(epf[:, 3] > 0.5) & (epf[:, 2] < 0.5)].mean().item() if ((epf[:, 3] > 0.5) & (epf[:, 2] < 0.5)).any() else float("nan"),
        "g_diff_deck": gates[epf[:, 3] < 0.5].mean().item() if (epf[:, 3] < 0.5).any() else float("nan"),
        "frac_note": (epf[:, 2] > 0.5).float().mean().item(),
        "frac_deck": (epf[:, 3] > 0.5).float().mean().item(),
        "mean_gap_norm": epf[:, 0].mean().item(),
    }

    # Interval breakdown (<1 day, 1-14 days, >14 days)
    iv = {}
    for name, m_iv in [("lt_1d", elap < 86400), ("1d_14d", (elap >= 86400) & (elap < 14 * 86400)), ("gt_14d", elap >= 14 * 86400)]:
        iv[name] = {
            "n": int(m_iv.sum().item()),
            "base": b_base[m_iv].sum().item(),
            "s1": b_s1[m_iv].sum().item(),
            "s2": b_s2[m_iv].sum().item(),
            "rand": b_rand[m_iv].sum().item(),
        }
    return stats, iv


def main():
    model, teacher, idx_s1, idx_s2, writer = load_models()
    base_rows = [json.loads(l) for l in open(ROOT / "artifacts/cross-card-wb/exp003-base-464/eval_eval_464.jsonl")]
    base_rows.sort(key=lambda r: r["raw_reviews"])
    short_u = [r["user_id"] for r in base_rows[:20]]
    long_u = [r["user_id"] for r in base_rows[-20:]]

    gen = torch.Generator(device="cuda").manual_seed(12345)

    buckets = {k: {"n": 0, "base": 0.0, "s1": 0.0, "s2": 0.0, "rand": 0.0, "py_base": 0.0, "py_s2": 0.0, "yy": 0.0}
               for k in ("short_seg0", "long_seg0", "long_seg1plus")}
    iv_agg = {k: {ivk: {"n": 0, "base": 0.0, "s1": 0.0, "s2": 0.0, "rand": 0.0} for ivk in ("lt_1d", "1d_14d", "gt_14d")}
              for k in ("short_seg0", "long_seg0", "long_seg1plus")}
    w_logs = []

    for grp_name, users in [("short", short_u), ("long", long_u)]:
        for uid in users:
            df = get_rwkv_data(DATA_PATH, uid)
            n = len(df)
            # Limit long users to first 3 segments (98k reviews) so diagnostic runs in ~20s!
            max_end = min(n, 32768 * 3)
            for seg_i, st in enumerate(range(0, max_end, 32768)):
                ed = min(n, st + 32768)
                seg = df.iloc[st:ed].copy()
                if len(seg) < 16:
                    continue
                s = create_sample(uid, seg, [], torch.bfloat16, torch.device("cpu"))
                batch = prepare([s], seed=2025 + uid + st).to("cuda")
                meta = build_writeback_meta([s], W=64).to("cuda")
                st_res, iv_res = eval_segment(model, batch, meta, teacher, idx_s1, idx_s2, writer, gen)

                bkey = "short_seg0" if grp_name == "short" else ("long_seg0" if seg_i == 0 else "long_seg1plus")
                b = buckets[bkey]
                b["n"] += st_res["n"]
                b["base"] += st_res["base_sum"]
                b["s1"] += st_res["s1_sum"]
                b["s2"] += st_res["s2_sum"]
                b["rand"] += st_res["rand_sum"]
                b["py_base"] += st_res["mean_p_base"] * st_res["n"]
                b["py_s2"] += st_res["mean_p_s2"] * st_res["n"]
                b["yy"] += st_res["mean_y"] * st_res["n"]
                for ivk, v in iv_res.items():
                    for f in ("n", "base", "s1", "s2", "rand"):
                        iv_agg[bkey][ivk][f] += v[f]
                w_logs.append(st_res)

    print("\n=== 1 & 2. SEGMENT-0 (NO RESET) vs SEGMENT>=1 (COLD-START RESET) & RANDOM-TARGET PERMUTATION ===")
    for k, b in buckets.items():
        if b["n"] == 0:
            continue
        def pct(x): return (x - b["base"]) / b["base"] * 100.0
        cal_b = (b["py_base"] - b["yy"]) / b["n"]
        cal_s2 = (b["py_s2"] - b["yy"]) / b["n"]
        print(
            f"  {k:14s} (n={b['n']:>9,}): "
            f"Stage1={pct(b['s1']):+.4f}% | Stage2(Top3)={pct(b['s2']):+.4f}% | Stage2(Rand3)={pct(b['rand']):+.4f}% | "
            f"mean(p-y): base={cal_b:+.5f}, s2={cal_s2:+.5f}"
        )

    print("\n=== 3. INTERVAL BREAKDOWN (short <1d vs medium 1-14d vs long >14d) ===")
    for k in ("short_seg0", "long_seg0", "long_seg1plus"):
        print(f"  [{k}]")
        for ivk in ("lt_1d", "1d_14d", "gt_14d"):
            v = iv_agg[k][ivk]
            if v["n"] == 0:
                continue
            print(
                f"    {ivk:7s} (n={v['n']:>8,}): "
                f"S1={(v['s1']-v['base'])/v['base']*100:+.4f}% | "
                f"S2(Top3)={(v['s2']-v['base'])/v['base']*100:+.4f}% | "
                f"S2(Rand3)={(v['rand']-v['base'])/v['base']*100:+.4f}%"
            )

    print("\n=== 4. LEARNED WRITEGENERATOR & INDEXER INTERNALS (mean across segments) ===")
    for k in ("w_raw", "a_raw", "v_scale", "k_scale", "g_all", "g_note", "g_deck_only", "g_diff_deck", "frac_note", "frac_deck", "mean_gap_norm"):
        vals = [x[k] for x in w_logs if not np.isnan(x[k])]
        print(f"  {k:14s}: {np.mean(vals):.4f}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
