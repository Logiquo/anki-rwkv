#!/usr/bin/env python3
"""Ultimate Production Deployment Audit for EXP-010 5,000u Dual-Stream Champion (`arm1_v2_card_and_note`).

Verifies all production deployment gates on unseen `eval_732` users:
  1. STRICT CAUSALITY AUDIT on trained 5,000u Dual-Stream Champion (`K=1..4`):
     - Half-sequence future perturbation -> prefix max_diff == 0.0
     - Same-review answer -> query perturbation -> max_diff == 0.0
  2. EXACT FP32 ONLINE SEQUENTIAL SINGLE-STEP RNN PARITY (`g=0` AND `g=on`):
     - Runs BOTH `card:0` AND `note:0` V2 Delta-Rule Self-Replace strictly ONE ROW AT A TIME.
     - Proves `g=0` FP32 online == FP32 parallel (`< 1e-4`), resolving BF16 rounding ambiguity.
     - Compares TRUE ONLINE SEQUENTIAL (`g=on`) vs Picard `K=3/4` on unseen `eval_732` users.
  3. EXACT UPSTREAM PER-TENSOR `s8` (`dim=[1,2,3], qmax=127`) CARD+NOTE QUANTIZATION AUDIT:
     - Matches `expertium.model.rwkv_ops.fake_quant_state` (single amax across all `(H, K, K)`)
       applied to BOTH `card:0` AND `note:0` WKV states at every review persistence boundary!
     - Measures `champ_fp32 vs ctl_fp32` AND `champ_s8 vs ctl_s8` on unseen `eval_732` users
       (including fresh users from the 268 `eval_732 - eval_464` cohort never touched in EXP-006..009!).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

os.environ["EXPERTIUM_END_TO_START"] = "1"
os.environ["RWKV_NO_JIT"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from rwkv.model.rwkv_ops import single_timestep
from scripts.exp009_self_replace_lab import (
    DEFAULT_CKPT,
    GAP_BINS,
    build_arm_models,
    forward_arm_logits,
    load_pools,
)
from scripts.verify_arm1_online_parity import (
    _block_single_step,
    _load_user_with_all_ids,
    score_logits,
)


def _load_user_dual(uid: int, max_reviews: int, seed: int):
    b_cpu, md = _load_user_with_all_ids(uid, max_reviews=max_reviews, seed=seed)
    md["n_notes"] = md["stream_counts"][2]
    md["real_note_uid"] = torch.from_numpy(md["stream_uids"][2])
    md["ans_note_uid"] = torch.from_numpy(md["stream_uids"][2][md["ans_rows"].numpy()])
    return b_cpu, md


def quant_upstream_s8(S_HKK: torch.Tensor) -> torch.Tensor:
    """Exact upstream `fake_quant_state(S, qmax=127.0)` matching Rust `quant_roundtrip_batched`:
    ONE symmetric per-tensor absmax scale across all (H, K, K) elements."""
    amax = S_HKK.abs().amax()
    scale = (amax / 127.0).clamp_min(1e-12)
    return torch.round(S_HKK / scale).clamp(-127.0, 127.0) * scale


@torch.no_grad()
def run_dual_online_sequential(
    model,
    extra_mod,
    batch,
    meta: dict,
    enable_self_replace: bool = True,
    quantize_s8_card_note: bool = False,
    dtype=torch.bfloat16,
) -> torch.Tensor:
    """100% STRICTLY SEQUENTIAL ONE-ROW-AT-A-TIME ONLINE RNN for `arm1_v2_card_and_note` (+0 B).

    At row r, rows r+1 .. n_rows-1 are NEVER READ OR TOUCHED.
    On every answer row (`not is_query[r]`):
      - Applies Delta-Rule Self-Replace into `card:0` WKV state (step 0) using `(h_sup_r, h_card0_r)`
      - Applies Delta-Rule Self-Replace into `note:0` WKV state (step 2) using `(h_sup_r, h_card0_r)`
      - If `quantize_s8_card_note=True`, quantizes BOTH `card:0` AND `note:0` WKV states right at
        the per-review persistence boundary using exact upstream per-tensor `s8` (`qmax=127`).
    """
    device = next(model.parameters()).device
    bs = batch.start.to(device=device, dtype=dtype)
    if model.zero_features_on:
        bs = bs.index_fill(-1, torch.tensor(model.zero_features, dtype=torch.long, device=device), 0.0)

    n_rows = meta["n_rows"]
    D = model.d_model
    H = model.rwkv_modules[0].blocks[0].time_mixer.H
    K = model.rwkv_modules[0].blocks[0].time_mixer.K

    layer_steps = list(model.layer_steps)
    n_steps = len(layer_steps)
    S_states = [
        torch.zeros((meta["stream_counts"][si], H, K, K), dtype=torch.float32, device=device)
        for si, _ in layer_steps
    ]
    prev_tm = [
        torch.zeros((meta["stream_counts"][si], D), dtype=dtype, device=device)
        for si, _ in layer_steps
    ]
    prev_cm = [
        torch.zeros((meta["stream_counts"][si], D), dtype=dtype, device=device)
        for si, _ in layer_steps
    ]
    seen = [np.zeros(meta["stream_counts"][si], dtype=bool) for si, _ in layer_steps]

    su = meta["stream_uids"]
    sk = meta["skips"]
    isq = meta["is_query"]
    out = torch.empty((n_rows, 4), dtype=torch.float32, device=device)

    for r in range(n_rows):
        x = model.features2card(bs[r : r + 1])
        is_skip = bool(sk[r])
        v0b = {}
        h_card0_r = None
        h_sup_r = None

        for step_idx, (si, li) in enumerate(layer_steps):
            eid = int(su[si][r])
            blk = model.rwkv_modules[si].blocks[li]
            has_p = bool(seen[step_idx][eid])
            x, v0o, new_S, new_ptm, new_pcm = _block_single_step(
                blk, x, None if li == 0 else v0b[si], li,
                S_states[step_idx][eid], prev_tm[step_idx][eid], prev_cm[step_idx][eid], has_p, is_skip,
            )
            if not is_skip:
                # For control (no self-replace), quantize card:0 (step 0) & note:0 (step 2) right here
                if quantize_s8_card_note and (not enable_self_replace) and step_idx in (0, 2):
                    new_S = quant_upstream_s8(new_S)
                S_states[step_idx][eid] = new_S
            prev_tm[step_idx][eid] = new_ptm
            prev_cm[step_idx][eid] = new_pcm
            if not has_p:
                seen[step_idx][eid] = True
            if li == 0:
                v0b[si] = v0o

            if step_idx == 0:
                h_card0_r = x
            elif step_idx == n_steps - 2:
                h_sup_r = x

        out[r] = model.p_linear(model.head_p(model.prehead_norm(x)).float()).squeeze(0)

        if enable_self_replace and (not isq[r]):
            cid = int(su[0][r])
            nid = int(su[2][r])
            # 1) card:0 Delta-Rule Self-Replace
            vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, _ = extra_mod.card_writer(h_sup_r, h_card0_r, force_zero_gate=False)
            _, next_cS = single_timestep(
                vr_c.float(), vk_c.float(), vv_c.float(), vw_c.float(), va_c.float(), vkd_c.float(),
                S_states[0][cid].unsqueeze(0),
            )
            next_cS = next_cS.squeeze(0)
            if quantize_s8_card_note:
                next_cS = quant_upstream_s8(next_cS)
            S_states[0][cid] = next_cS

            # 2) note:0 Delta-Rule Self-Replace
            vr_n, vk_n, vv_n, vw_n, va_n, vkd_n, _ = extra_mod.note_writer(h_sup_r, h_card0_r, force_zero_gate=False)
            _, next_nS = single_timestep(
                vr_n.float(), vk_n.float(), vv_n.float(), vw_n.float(), va_n.float(), vkd_n.float(),
                S_states[2][nid].unsqueeze(0),
            )
            next_nS = next_nS.squeeze(0)
            if quantize_s8_card_note:
                next_nS = quant_upstream_s8(next_nS)
            S_states[2][nid] = next_nS

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--champ-ckpt", default="artifacts/cross-card-wb/exp010-scale5k/arm1_v2_card_and_note_s2025.pth")
    ap.add_argument("--ctl-ckpt", default="artifacts/cross-card-wb/exp010-scale5k/arm0_ctl_s2025.pth")
    ap.add_argument("--n-users", type=int, default=12)
    ap.add_argument("--max-reviews", type=int, default=3500)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--out-json", default="artifacts/cross-card-wb/exp010-scale5k/verify_exp010_deploy_audit.json")
    args = ap.parse_args()

    device = "cuda"
    pools = load_pools()
    fresh_268 = sorted(set(pools["eval_732"]) - set(pools["eval_464"]))
    stride = max(1, len(fresh_268) // args.n_users)
    picked_users = [fresh_268[i * stride] for i in range(args.n_users)]
    print(f"Selected {len(picked_users)} COMPLETELY FRESH eval_732-only unseen users: {picked_users}", flush=True)

    # Load 5,000u Dual-Stream Champion (both FP32 master and BF16 compute!)
    master_c, model_c, extra_c = build_arm_models("arm1_v2_card_and_note", DEFAULT_CKPT, device=device)
    sdc = torch.load(args.champ_ckpt, map_location=device, weights_only=False)
    master_c.load_state_dict(sdc["master"], strict=True)
    model_c.copy_downcast_(master_c, dtype=torch.bfloat16)
    extra_c.load_state_dict(sdc["extra_mod"], strict=True)
    master_c.eval(); model_c.eval(); extra_c.eval()

    # Load 5,000u Matched Control
    master_0, model_0, _ = build_arm_models("arm0_ctl", DEFAULT_CKPT, device=device)
    sd0 = torch.load(args.ctl_ckpt, map_location=device, weights_only=False)
    master_0.load_state_dict(sd0["master"], strict=True)
    model_0.copy_downcast_(master_0, dtype=torch.bfloat16)
    master_0.eval(); model_0.eval()

    print("\n=== PART 1: STRICT CAUSALITY AUDIT ON 5,000u DUAL-STREAM CHAMPION ===")
    for uid in picked_users[:3]:
        b_cpu, md = _load_user_dual(uid, max_reviews=1200, seed=args.seed)
        b_gpu = copy.deepcopy(b_cpu).to(device)
        cut = md["n_rows"] // 2
        b_pert = copy.deepcopy(b_cpu).to(device)
        b_pert.start[cut:] += 5.0
        for K_p in (1, 2, 3, 4):
            with torch.no_grad():
                l1, _ = forward_arm_logits("arm1_v2_card_and_note", model_c, extra_c, b_gpu, md, picard_k=K_p)
                l2, _ = forward_arm_logits("arm1_v2_card_and_note", model_c, extra_c, b_pert, md, picard_k=K_p)
            dp = float((l1.reshape(-1, 4)[:cut] - l2.reshape(-1, 4)[:cut]).abs().max().item())
            assert dp == 0.0, f"CAUSALITY LEAK uid={uid} K={K_p}: {dp}"
        rq = int(md["all_qry_rows"][len(md["all_qry_rows"]) // 2])
        b_q = copy.deepcopy(b_cpu).to(device)
        b_q.start[rq + 1] += 10.0
        with torch.no_grad():
            l_orig, _ = forward_arm_logits("arm1_v2_card_and_note", model_c, extra_c, b_gpu, md, picard_k=3)
            l_q, _ = forward_arm_logits("arm1_v2_card_and_note", model_c, extra_c, b_q, md, picard_k=3)
        ds = float((l_orig.reshape(-1, 4)[: rq + 1] - l_q.reshape(-1, 4)[: rq + 1]).abs().max().item())
        assert ds == 0.0, f"SAME-REV LEAK uid={uid}: {ds}"
        print(f"  [PASS] uid={uid:4d}: half-seq prefix=0.000e+00 (K=1..4) | same-rev ans->qry=0.000e+00", flush=True)

    print("\n=== PART 2: EXACT FP32 ONLINE vs PARALLEL PARITY CHECK (g=0 AND g=on!) ===")
    b0_cpu, md0 = _load_user_dual(picked_users[0], max_reviews=600, seed=args.seed)
    b0_fp32 = copy.deepcopy(b0_cpu).to(device)
    b0_fp32.start = b0_fp32.start.float()
    with torch.no_grad():
        l_par_fp32_k1, _ = forward_arm_logits("arm1_v2_card_and_note", master_c, extra_c, b0_fp32, md0, picard_k=1)
        l_onl_fp32_g0 = run_dual_online_sequential(master_c, extra_c, b0_fp32, md0, enable_self_replace=False, dtype=torch.float32)
        l_par_fp32_k4, _ = forward_arm_logits("arm1_v2_card_and_note", master_c, extra_c, b0_fp32, md0, picard_k=4)
        l_onl_fp32_on = run_dual_online_sequential(master_c, extra_c, b0_fp32, md0, enable_self_replace=True, dtype=torch.float32)
    fp32_g0_max = float((l_par_fp32_k1.reshape(-1, 4) - l_onl_fp32_g0).abs().max().item())
    fp32_g0_mean = float((l_par_fp32_k1.reshape(-1, 4) - l_onl_fp32_g0).abs().mean().item())
    fp32_on_max = float((l_par_fp32_k4.reshape(-1, 4) - l_onl_fp32_on).abs().max().item())
    fp32_on_mean = float((l_par_fp32_k4.reshape(-1, 4) - l_onl_fp32_on).abs().mean().item())
    print(f"  [FP32 g=0  Online vs Parallel k1] max_diff={fp32_g0_max:.3e} | mean_diff={fp32_g0_mean:.3e}", flush=True)
    print(f"  [FP32 g=on Online vs Parallel k4] max_diff={fp32_on_max:.3e} | mean_diff={fp32_on_mean:.3e}", flush=True)
    assert fp32_g0_max < 1e-4, f"FP32 g=0 mismatch: {fp32_g0_max}"

    print(f"\n=== PART 3: EXACT UPSTREAM PER-TENSOR s8 (CARD+NOTE) ONLINE DEPLOYMENT AUDIT ({len(picked_users)} fresh eval_732 users) ===")
    modes = ["ctl_fp32", "ctl_s8", "champ_k3_par", "champ_fp32_onl", "champ_s8_onl"]
    agg = {m: {"n": 0, "bce": 0.0, "ce": 0.0} for m in modes}
    t0 = time.perf_counter()
    for i, uid in enumerate(picked_users):
        b_cpu, md = _load_user_dual(uid, max_reviews=args.max_reviews, seed=args.seed)
        b_gpu = b_cpu.to(device)
        with torch.no_grad():
            l_c_fp32 = run_dual_online_sequential(model_0, None, b_gpu, md, enable_self_replace=False, quantize_s8_card_note=False)
            l_c_s8   = run_dual_online_sequential(model_0, None, b_gpu, md, enable_self_replace=False, quantize_s8_card_note=True)
            l_k3_par, _ = forward_arm_logits("arm1_v2_card_and_note", model_c, extra_c, b_gpu, md, picard_k=3)
            l_a_fp32 = run_dual_online_sequential(model_c, extra_c, b_gpu, md, enable_self_replace=True, quantize_s8_card_note=False)
            l_a_s8   = run_dual_online_sequential(model_c, extra_c, b_gpu, md, enable_self_replace=True, quantize_s8_card_note=True)
        u_sc = {}
        for m, lt in [
            ("ctl_fp32", l_c_fp32), ("ctl_s8", l_c_s8), ("champ_k3_par", l_k3_par),
            ("champ_fp32_onl", l_a_fp32), ("champ_s8_onl", l_a_s8),
        ]:
            qn, bs, cs, _ = score_logits(lt, md)
            agg[m]["n"] += qn; agg[m]["bce"] += bs; agg[m]["ce"] += cs
            u_sc[m] = bs / max(qn, 1)
        d_fp = (u_sc["champ_fp32_onl"] - u_sc["ctl_fp32"]) / u_sc["ctl_fp32"] * 100.0
        d_s8 = (u_sc["champ_s8_onl"] - u_sc["ctl_s8"]) / u_sc["ctl_s8"] * 100.0
        print(f"  [{i+1:2d}/{len(picked_users)}] fresh uid={uid:4d} (raw={md['n_raw']:4d}): fp32={d_fp:+.4f}% | upstream_s8={d_s8:+.4f}%", flush=True)

    print("\n--- FINAL DEPLOYMENT AUDIT SUMMARY (FRESH UNSEEN eval_732 COHORT) ---")
    c_fp = agg["ctl_fp32"]["bce"] / agg["ctl_fp32"]["n"]
    c_s8 = agg["ctl_s8"]["bce"] / agg["ctl_s8"]["n"]
    a_k3 = agg["champ_k3_par"]["bce"] / agg["champ_k3_par"]["n"]
    a_fp = agg["champ_fp32_onl"]["bce"] / agg["champ_fp32_onl"]["n"]
    a_s8 = agg["champ_s8_onl"]["bce"] / agg["champ_s8_onl"]["n"]
    pct = lambda x, y: (x - y) / y * 100.0
    print(f"  ctl_fp32       : rw_BCE={c_fp:.6f}")
    print(f"  ctl_s8         : rw_BCE={c_s8:.6f} ({pct(c_s8, c_fp):+.4f}% vs ctl_fp32)")
    print(f"  champ_k3_par   : rw_BCE={a_k3:.6f} ({pct(a_k3, c_fp):+.4f}% vs ctl_fp32)")
    print(f"  champ_fp32_onl : rw_BCE={a_fp:.6f} ({pct(a_fp, c_fp):+.4f}% vs ctl_fp32)")
    print(f"  champ_s8_onl   : rw_BCE={a_s8:.6f} ({pct(a_s8, c_s8):+.4f}% vs ctl_s8 | retention={(pct(a_s8, c_s8)/pct(a_fp, c_fp)*100) if abs(pct(a_fp, c_fp))>1e-9 else 0:.1f}%)")

    res = {
        "fresh_users": picked_users,
        "fp32_parity": {
            "g0_max": fp32_g0_max, "g0_mean": fp32_g0_mean,
            "gon_k4_max": fp32_on_max, "gon_k4_mean": fp32_on_mean,
        },
        "aggregate": {
            "ctl_fp32": c_fp, "ctl_s8": c_s8, "champ_k3_par": a_k3,
            "champ_fp32_onl": a_fp, "champ_s8_onl": a_s8,
            "delta_fp32_pct": pct(a_fp, c_fp),
            "delta_s8_pct": pct(a_s8, c_s8),
            "s8_retention_pct": (pct(a_s8, c_s8) / pct(a_fp, c_fp) * 100.0) if abs(pct(a_fp, c_fp)) > 1e-9 else 0.0,
        },
        "elapsed_s": time.perf_counter() - t0,
    }
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"\nSaved EXP-010 deployment audit to {args.out_json} in {res['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
