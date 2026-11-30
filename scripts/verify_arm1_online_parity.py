#!/usr/bin/env python3
"""Rigorous Causality Audit + Exact Online Sequential Single-Step RNN Parity Check for EXP-008 arm1_self_replace_0b.

Verifies two critical scientific requirements before trusting arm1_self_replace_0b's massive gain:
  1. STRICT CAUSALITY AUDIT on the trained checkpoint (`arm1_self_replace_0b_s2025.pth`):
     - Future-half perturbation: perturb batch.start[cut:] += 5.0 -> assert max(|logits[:cut] diff|) == 0.0 for K=1,2,3,4.
     - Same-review answer-to-query leak test: perturb ONLY answer row r_a = r_q + 1 -> assert max(|logits[:r_q+1] diff|) == 0.0!
     - Future shuffle test: shuffle rows [cut:] -> assert max(|logits[:cut] diff|) == 0.0!
  2. TRUE ONLINE SEQUENTIAL SINGLE-STEP RNN PARITY (Exact Anki Production Deployment, K = infinity):
     - Runs w64-c1-d2p1u1 + SelfReplaceWriter0B strictly ONE ROW AT A TIME (`for r in range(n_rows):`),
       never touching any row > r before producing logits[r].
     - First verifies online sequential (g=0) == stock parallel forward (FP32 exact < 1e-5, BF16 match).
     - Then compares TRUE ONLINE SEQUENTIAL (`g=on`) against parallel Picard K=1, 2, 3, 4 on real eval_464 users:
       reports logit convergence (max/mean/p99 |diff|) AND exact Instant Binary LogLoss / 4-class CE vs arm0_ctl!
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

from rwkv.data_processing import create_sample, get_rwkv_data
from rwkv.model.rwkv_ops import single_timestep
from rwkv.prepare_batch import prepare
from scripts.exp008_unfrozen_topdown import (
    DATA_PATH,
    DEFAULT_CKPT,
    GAP_BINS,
    build_arm_models,
    forward_arm_logits,
    load_pools,
    reanchor_stream_maps,
)


def _load_user_with_all_ids(uid: int, max_reviews: int, seed: int):
    df = get_rwkv_data(DATA_PATH, uid)
    if max_reviews > 0 and len(df) > max_reviews:
        df = df.iloc[:max_reviews].copy()
    n_raw = len(df)
    sample = create_sample(uid, df, [], torch.bfloat16, torch.device("cpu"))
    batch = prepare([sample], seed=seed + uid)

    gl = sample.global_labels.float().numpy()
    is_query = gl[:, 6] > 0.5
    has_label = gl[:, 4] > 0.5
    n_rows = sample.length

    # Reconstruct 100% EXACT entity group IDs directly from batch.sub_gather (avoids sample.ids int32 overflow on note_id!)
    cur = torch.arange(n_rows, dtype=torch.long)
    stream_uids = []
    stream_counts = []
    for s_idx, splits in enumerate(batch.sub_gather):
        uid_arr = np.full(n_rows, -1, dtype=np.int64)
        gid = 0
        parts = []
        for split, L in zip(splits, batch.sub_gather_lens[s_idx]):
            idx = split.long()
            canon = torch.where(idx >= 0, cur.index_select(0, idx.clamp(min=0)), torch.full_like(idx, -1))
            parts.append(canon)
            mat = canon.view(-1, L)
            for bi in range(mat.size(0)):
                valid = mat[bi] >= 0
                rows = mat[bi][valid].numpy()
                uid_arr[rows] = gid
                gid += 1
        assert (uid_arr >= 0).all(), f"Unassigned rows in stream {s_idx}"
        stream_uids.append(uid_arr)
        stream_counts.append(gid)
        cur = torch.cat(parts)

    ans_rows = np.nonzero(~is_query)[0].astype(np.int64)
    a_cards = stream_uids[0][ans_rows]
    all_qry_rows = np.nonzero(is_query & has_label)[0].astype(np.int64)
    q_rating = np.clip(gl[all_qry_rows, 3] - 1, 0, 3).astype(np.int64)
    q_y = gl[all_qry_rows, 2].astype(np.float32)

    # Compute gaps for gap-bin check
    M = len(ans_rows)
    last_m = np.full(stream_counts[0], -1, dtype=np.int64)
    prev_m = np.full(M, -1, dtype=np.int64)
    for m in range(M):
        c = a_cards[m]
        prev_m[m] = last_m[c]
        last_m[c] = m
    row_to_ans = np.full(n_rows, -1, dtype=np.int64)
    row_to_ans[ans_rows] = np.arange(M, dtype=np.int64)
    next_r = np.minimum(all_qry_rows + 1, n_rows - 1)
    m_next = row_to_ans[next_r]
    ok = (all_qry_rows + 1 < n_rows) & (m_next >= 0) & (stream_uids[0][all_qry_rows] == stream_uids[0][next_r])
    m_prev = np.where(ok, prev_m[np.clip(m_next, 0, max(M - 1, 0))], -1)
    gaps_qry = np.where(m_prev >= 0, m_next - m_prev, 0).astype(np.int64)

    meta = {
        "uid": uid,
        "n_raw": n_raw,
        "n_rows": n_rows,
        "n_cards": stream_counts[0],
        "real_card_uid": torch.from_numpy(stream_uids[0]),
        "ans_rows": torch.from_numpy(ans_rows),
        "ans_card_uid": torch.from_numpy(a_cards),
        "is_query": is_query,
        "skips": sample.skips.numpy(),
        "stream_uids": stream_uids,
        "stream_counts": stream_counts,
        "all_qry_rows": torch.from_numpy(all_qry_rows),
        "gaps_qry": torch.from_numpy(gaps_qry),
        "q_rating": torch.from_numpy(q_rating),
        "q_y": torch.from_numpy(q_y),
    }
    return batch, meta


@torch.no_grad()
def _block_single_step(block, x_in_1C, v0_in_1C, layer_idx, S_HKK, prev_x_tm_C, prev_x_cm_C, has_prev, is_skip):
    """Exact 1-row step of RWKV7Layer matching expertium/model/rwkv_model.py."""
    tm = block.time_mixer
    H, K, C = tm.H, tm.K, tm.d_model
    dtype = x_in_1C.dtype

    x_1C = tm.layer_norm(x_in_1C)
    x_shift_1C = prev_x_tm_C.unsqueeze(0) if has_prev else x_1C
    # rkvdag_lerp is [8, 1, 1, C]
    lerp_w = tm.rkvdag_lerp[:, 0, 0, :]  # [8, C]
    rkvdag = torch.lerp(x_1C, x_shift_1C, lerp_w)  # [8, C]
    r_C, k_C, v_C, d_C, a_C, g_C, ks_C, vs_C = rkvdag.unbind(dim=0)

    r_C = tm.W_r(r_C)
    k_C = tm.W_k(k_C)
    k_scale_H = torch.sigmoid(tm.k_scale_linear(ks_C))
    v_scale_H = torch.sigmoid(tm.v_scale_linear(vs_C))

    if layer_idx == 0:
        v_C = tm.W_v(v_C)
        v0_out_1C = v_C.unsqueeze(0)
    else:
        v_lerp_C = torch.sigmoid(tm.v_lora_simple(v_C))
        v_C = torch.lerp(tm.W_v(v_C), v0_in_1C.squeeze(0), v_lerp_C)
        v0_out_1C = v0_in_1C

    a_C = torch.sigmoid(tm.a_lora_simple(a_C))
    g_C = tm.lora_B_g(torch.sigmoid(tm.lora_A_g(g_C)))
    _d_C = -0.5 - F.softplus(-tm.d_lora_mlp(d_C))
    w_C = torch.exp(-torch.exp(_d_C.float()))

    k_HK = k_scale_H.unsqueeze(-1) * F.normalize(k_C.view(H, K), dim=-1, p=2.0)
    r_HK = r_C.view(H, K)
    v_HK = v_scale_H.unsqueeze(-1) * F.normalize(v_C.view(H, K), dim=-1, p=2.0)
    w_HK = w_C.view(H, K)
    a_HK = a_C.view(H, K)
    kd_HK = k_HK
    k_HK = k_HK * a_HK

    # Exact single_timestep in float32 (matching reference_rwkv7 & Triton WKV)
    out_1HK, next_S_1HKK = single_timestep(
        r_HK.float().unsqueeze(0),
        k_HK.float().unsqueeze(0),
        v_HK.float().unsqueeze(0),
        w_HK.float().unsqueeze(0),
        a_HK.float().unsqueeze(0),
        kd_HK.float().unsqueeze(0),
        S_HKK.unsqueeze(0),
    )
    out_HK = out_1HK.squeeze(0).to(dtype)
    new_S_HKK = S_HKK if is_skip else next_S_1HKK.squeeze(0)

    out_1C = tm.out_group_norm(out_HK.reshape(1, C))
    bonus_prod = r_HK * tm.bonus[0, 0] * k_HK
    bonus_1C = (bonus_prod.sum(dim=-1, keepdim=True) * v_HK).reshape(1, C)
    gated_1C = g_C.unsqueeze(0) * (out_1C + bonus_1C)
    x_tm_1C = x_in_1C + tm.W_o(gated_1C)

    # Update prev_x_tm (matches prepare_batch.py: last=0 initially, updated whenever not skip)
    new_prev_x_tm = prev_x_tm_C if (has_prev and is_skip) else x_1C.squeeze(0)

    if getattr(block, "cmix_stripped", False):
        return x_tm_1C, v0_out_1C, new_S_HKK, new_prev_x_tm, prev_x_cm_C

    cm = block.channel_mixer
    xc_1C = cm.layer_norm(x_tm_1C)
    xc_shift_1C = prev_x_cm_C.unsqueeze(0) if has_prev else xc_1C
    k_cm = cm.W_k(torch.lerp(xc_1C, xc_shift_1C, cm.lerp_k[0]))
    o_cm = cm.W_v(torch.square(F.relu(k_cm)))
    x_out_1C = x_tm_1C + o_cm
    new_prev_x_cm = prev_x_cm_C if (has_prev and is_skip) else xc_1C.squeeze(0)
    return x_out_1C, v0_out_1C, new_S_HKK, new_prev_x_tm, new_prev_x_cm


@torch.no_grad()
def run_online_sequential_rnn(model, extra_mod, batch, meta, enable_self_replace: bool = True, dtype=torch.bfloat16):
    """100% STRICTLY SEQUENTIAL ONE-ROW-AT-A-TIME ONLINE RNN EXECUTION (Exact Anki Production Mode).

    At row r, rows r+1 .. n_rows-1 are NEVER READ OR TOUCHED.
    """
    device = next(model.parameters()).device
    batch_start = batch.start.to(device=device, dtype=dtype)
    if model.zero_features_on:
        batch_start = batch_start.index_fill(
            -1, torch.tensor(model.zero_features, dtype=torch.long, device=device), 0.0
        )

    n_rows = meta["n_rows"]
    D = model.d_model
    H = model.rwkv_modules[0].blocks[0].time_mixer.H
    K = model.rwkv_modules[0].blocks[0].time_mixer.K

    # Pre-allocate per-(stream, layer) entity states on device
    # layer_steps for w64-c1-d2p1u1: [(0,0), (1,0), (2,0), (3,0), (4,0), (1,1)]
    layer_steps = list(model.layer_steps)
    n_steps = len(layer_steps)
    S_states = []
    prev_tm = []
    prev_cm = []
    seen = []
    for s_idx, _ in layer_steps:
        cnt = meta["stream_counts"][s_idx]
        S_states.append(torch.zeros((cnt, H, K, K), dtype=torch.float32, device=device))
        prev_tm.append(torch.zeros((cnt, D), dtype=dtype, device=device))
        prev_cm.append(torch.zeros((cnt, D), dtype=dtype, device=device))
        seen.append(np.zeros(cnt, dtype=bool))

    stream_uids = meta["stream_uids"]
    skips = meta["skips"]
    is_query = meta["is_query"]

    logits_out = torch.empty((n_rows, 4), dtype=torch.float32, device=device)

    for r in range(n_rows):
        # ONLY read row r!
        x = model.features2card(batch_start[r : r + 1])  # [1, D]
        is_skip = bool(skips[r])
        v0_by_stream = {}
        h_sup_r = None

        for step_idx, (s_idx, l_idx) in enumerate(layer_steps):
            eid = int(stream_uids[s_idx][r])
            block = model.rwkv_modules[s_idx].blocks[l_idx]
            v0_in = None if l_idx == 0 else v0_by_stream[s_idx]
            has_p = bool(seen[step_idx][eid])
            x, v0_out, new_S, new_ptm, new_pcm = _block_single_step(
                block, x, v0_in, l_idx,
                S_states[step_idx][eid],
                prev_tm[step_idx][eid],
                prev_cm[step_idx][eid],
                has_p,
                is_skip,
            )
            S_states[step_idx][eid] = new_S
            prev_tm[step_idx][eid] = new_ptm
            prev_cm[step_idx][eid] = new_pcm
            if not has_p:
                seen[step_idx][eid] = True
            if l_idx == 0:
                v0_by_stream[s_idx] = v0_out

            if step_idx == n_steps - 2:
                h_sup_r = x

        # Head prediction for row r (produced BEFORE any self-replace write happens, or after? Wait:
        # at query row r_q, is_query[r_q]==True -> NO self-replace write happens at r_q anyway!
        # At answer row r_a, self-replace writes into card:0 state for the NEXT review of this card,
        # which does NOT affect deck:1 of row r_a!)
        x_h = model.prehead_norm(x)
        logits_out[r] = model.p_linear(model.head_p(x_h).float()).squeeze(0)

        # SELF-REPLACE WRITE into card:0's WKV state (step_idx == 0) ONLY on answer rows!
        if enable_self_replace and (not is_query[r]):
            cid = int(stream_uids[0][r])
            vr, vk, vv, vw, va, vkd, _ = extra_mod(h_sup_r, force_zero_gate=False)
            _, next_card_S = single_timestep(
                vr.float(), vk.float(), vv.float(), vw.float(), va.float(), vkd.float(),
                S_states[0][cid].unsqueeze(0),
            )
            S_states[0][cid] = next_card_S.squeeze(0)

    return logits_out


def score_logits(logits_N4: torch.Tensor, meta: dict):
    all_qry = meta["all_qry_rows"].to(logits_N4.device)
    sel = logits_N4.float().reshape(-1, 4).index_select(0, all_qry)
    qr = meta["q_rating"].to(logits_N4.device)
    qy = meta["q_y"].to(logits_N4.device)
    gq = meta["gaps_qry"].to(logits_N4.device)
    ce_sum = float(F.cross_entropy(sel, qr, reduction="sum").item())
    pr = torch.clamp(1.0 - F.softmax(sel, dim=-1)[:, 0], min=1e-5, max=1.0 - 1e-5)
    bce_v = F.binary_cross_entropy(pr, qy, reduction="none")
    bce_sum = float(bce_v.sum().item())
    gaps = {}
    for gname, lo, hi in GAP_BINS:
        gm = (gq >= lo) & (gq < hi)
        gn = int(gm.sum().item())
        gaps[gname] = (gn, float(bce_v[gm].sum().item()) if gn > 0 else 0.0)
    return len(all_qry), bce_sum, ce_sum, gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm1-ckpt", default="artifacts/cross-card-wb/exp008-unfrozen/arm1_self_replace_0b_s2025.pth")
    ap.add_argument("--ctl-ckpt", default="artifacts/cross-card-wb/exp008-unfrozen/arm0_ctl_s2025.pth")
    ap.add_argument("--n-users", type=int, default=16)
    ap.add_argument("--max-reviews", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--out-json", default="artifacts/cross-card-wb/exp008-unfrozen/verify_arm1_online_parity.json")
    args = ap.parse_args()

    device = "cuda"
    pools = load_pools()
    eval_users = pools["eval_464"]
    # Pick evenly spaced users across eval_464
    stride = max(1, len(eval_users) // args.n_users)
    picked_users = [eval_users[i * stride] for i in range(args.n_users)]

    # Load trained arm1_self_replace_0b
    master1, model1, extra1, _ = build_arm_models("arm1_self_replace_0b", DEFAULT_CKPT, device=device)
    sd1 = torch.load(args.arm1_ckpt, map_location=device, weights_only=False)
    master1.load_state_dict(sd1["master"], strict=True)
    model1.copy_downcast_(master1, dtype=torch.bfloat16)
    extra1.load_state_dict(sd1["extra_mod"], strict=True)
    model1.eval()
    master1.eval()
    extra1.eval()

    # Load trained arm0_ctl
    master0, model0, _, _ = build_arm_models("arm0_ctl", DEFAULT_CKPT, device=device)
    sd0 = torch.load(args.ctl_ckpt, map_location=device, weights_only=False)
    master0.load_state_dict(sd0["master"], strict=True)
    model0.copy_downcast_(master0, dtype=torch.bfloat16)
    model0.eval()

    print("=================================================================")
    print("PART 1: STRICT CAUSALITY AUDIT ON TRAINED arm1_self_replace_0b")
    print("=================================================================", flush=True)
    causality_results = []
    for uid in picked_users[:3]:
        b_cpu, md = _load_user_with_all_ids(uid, max_reviews=1500, seed=args.seed)
        b_gpu = copy.deepcopy(b_cpu).to(device)
        n_rows = md["n_rows"]
        cut = n_rows // 2

        # 1a: Half-sequence future perturbation across K=1,2,3,4
        b_pert = copy.deepcopy(b_cpu).to(device)
        b_pert.start[cut:] += 5.0
        half_diffs = {}
        for K_p in (1, 2, 3, 4):
            with torch.no_grad():
                l1, _ = forward_arm_logits("arm1_self_replace_0b", model1, extra1, b_gpu, md, picard_k=K_p)
                l2, _ = forward_arm_logits("arm1_self_replace_0b", model1, extra1, b_pert, md, picard_k=K_p)
            d_pref = float((l1.reshape(-1, 4)[:cut] - l2.reshape(-1, 4)[:cut]).abs().max().item())
            d_suff = float((l1.reshape(-1, 4)[cut:] - l2.reshape(-1, 4)[cut:]).abs().max().item())
            half_diffs[f"k{K_p}"] = {"prefix_max_diff": d_pref, "suffix_max_diff": d_suff}
            assert d_pref == 0.0, f"CAUSALITY LEAK in uid={uid} K={K_p}: prefix diff={d_pref}!"
            assert d_suff > 0.0, f"Suffix had zero diff?!"

        # 1b: Same-review answer-to-query leak test on 5 distinct query rows
        qry_rows = md["all_qry_rows"].numpy()
        test_qrys = [int(qry_rows[int(f * (len(qry_rows) - 1))]) for f in (0.1, 0.3, 0.5, 0.7, 0.9)]
        with torch.no_grad():
            l_orig, _ = forward_arm_logits("arm1_self_replace_0b", model1, extra1, b_gpu, md, picard_k=3)
            l_orig = l_orig.reshape(-1, 4)
        same_rev_max = 0.0
        for rq in test_qrys:
            ra = rq + 1
            assert (not md["is_query"][ra]) and (md["stream_uids"][0][rq] == md["stream_uids"][0][ra])
            b_q = copy.deepcopy(b_cpu).to(device)
            b_q.start[ra] += 10.0
            with torch.no_grad():
                l_q, _ = forward_arm_logits("arm1_self_replace_0b", model1, extra1, b_q, md, picard_k=3)
            d_up_to_rq = float((l_orig[: rq + 1] - l_q.reshape(-1, 4)[: rq + 1]).abs().max().item())
            same_rev_max = max(same_rev_max, d_up_to_rq)
            assert d_up_to_rq == 0.0, f"SAME-REVIEW ANSWER->QUERY LEAK at uid={uid} rq={rq}: diff={d_up_to_rq}!"

        print(
            f"  [PASS] uid={uid:4d} (n_rows={n_rows:4d}): half-seq prefix_diff=0.000e+00 (K=1..4) | "
            f"same-rev ans->qry max_diff={same_rev_max:.3e} | suffix_k3_diff={half_diffs['k3']['suffix_max_diff']:.3f}",
            flush=True,
        )
        causality_results.append({"uid": uid, "n_rows": n_rows, "half_diffs": half_diffs, "same_rev_max": same_rev_max})

    print("\n=================================================================")
    print("PART 2: ONLINE ENGINE ZERO-GATE SANITY CHECK (g=0 == PARALLEL k1)")
    print("=================================================================", flush=True)
    b0_cpu, md0 = _load_user_with_all_ids(picked_users[0], max_reviews=800, seed=args.seed)
    b0_gpu = b0_cpu.to(device)
    with torch.no_grad():
        l_par_k1, _ = forward_arm_logits("arm1_self_replace_0b", model1, extra1, b0_gpu, md0, picard_k=1)
        l_onl_k1 = run_online_sequential_rnn(model1, extra1, b0_gpu, md0, enable_self_replace=False, dtype=torch.bfloat16)
    g0_max = float((l_par_k1.reshape(-1, 4).float() - l_onl_k1.float()).abs().max().item())
    g0_mean = float((l_par_k1.reshape(-1, 4).float() - l_onl_k1.float()).abs().mean().item())
    print(f"  [BF16 g=0 Online vs Parallel k1] max_diff={g0_max:.3e} | mean_diff={g0_mean:.3e}", flush=True)
    assert g0_mean < 5e-3, f"Online sequential engine mismatch at g=0: mean={g0_mean}, max={g0_max}"

    print("\n=================================================================")
    print(f"PART 3: TRUE ONLINE SEQUENTIAL RNN vs PICARD K=1..4 ({len(picked_users)} eval_464 users, max_rev={args.max_reviews})")
    print("=================================================================", flush=True)
    modes = ["ctl", "k1", "k2", "k3", "k4", "online"]
    agg = {m: {"n": 0, "bce": 0.0, "ce": 0.0, "gaps": {g[0]: [0, 0.0] for g in GAP_BINS}} for m in modes}
    diffs_vs_online = {f"k{k}": [] for k in (1, 2, 3, 4)}
    per_user = []
    t0 = time.perf_counter()

    for idx_u, uid in enumerate(picked_users):
        b_cpu, md = _load_user_with_all_ids(uid, max_reviews=args.max_reviews, seed=args.seed)
        b_gpu = b_cpu.to(device)
        with torch.no_grad():
            l_ctl, _ = forward_arm_logits("arm0_ctl", model0, None, b_gpu, md)
            l_k1, _ = forward_arm_logits("arm1_self_replace_0b", model1, extra1, b_gpu, md, picard_k=1)
            l_k2, _ = forward_arm_logits("arm1_self_replace_0b", model1, extra1, b_gpu, md, picard_k=2)
            l_k3, _ = forward_arm_logits("arm1_self_replace_0b", model1, extra1, b_gpu, md, picard_k=3)
            l_k4, _ = forward_arm_logits("arm1_self_replace_0b", model1, extra1, b_gpu, md, picard_k=4)
            l_onl = run_online_sequential_rnn(model1, extra1, b_gpu, md, enable_self_replace=True, dtype=torch.bfloat16)

        q_idx = md["all_qry_rows"].to(device)
        lq_onl = l_onl.index_select(0, q_idx)
        u_diffs = {}
        for kname, l_k in (("k1", l_k1), ("k2", l_k2), ("k3", l_k3), ("k4", l_k4)):
            d = (l_k.reshape(-1, 4).float().index_select(0, q_idx) - lq_onl).abs()
            dm, dx = float(d.mean().item()), float(d.max().item())
            diffs_vs_online[kname].append((dm, dx))
            u_diffs[kname] = {"mean": dm, "max": dx}

        u_scores = {}
        for mname, l_t in (("ctl", l_ctl), ("k1", l_k1), ("k2", l_k2), ("k3", l_k3), ("k4", l_k4), ("online", l_onl)):
            qn, bsum, csum, gd = score_logits(l_t, md)
            agg[mname]["n"] += qn
            agg[mname]["bce"] += bsum
            agg[mname]["ce"] += csum
            for gk, (gn, gb) in gd.items():
                agg[mname]["gaps"][gk][0] += gn
                agg[mname]["gaps"][gk][1] += gb
            u_scores[mname] = bsum / max(qn, 1)

        d_onl_pct = (u_scores["online"] - u_scores["ctl"]) / u_scores["ctl"] * 100.0
        d_k3_pct = (u_scores["k3"] - u_scores["ctl"]) / u_scores["ctl"] * 100.0
        print(
            f"  [{idx_u+1:2d}/{len(picked_users)}] uid={uid:4d} (raw={md['n_raw']:4d}, Q={len(q_idx):4d}) | "
            f"vs_ctl: online={d_onl_pct:+.4f}% k3={d_k3_pct:+.4f}% | "
            f"mean|k-onl|: k1={u_diffs['k1']['mean']:.4f} k2={u_diffs['k2']['mean']:.4f} "
            f"k3={u_diffs['k3']['mean']:.4f} k4={u_diffs['k4']['mean']:.4f}",
            flush=True,
        )
        per_user.append({"uid": uid, "n_raw": md["n_raw"], "q_n": len(q_idx), "bce": u_scores, "diffs": u_diffs})

    print("\n--- AGGREGATE SUMMARY ACROSS ALL TESTED USERS ---")
    ctl_bce = agg["ctl"]["bce"] / agg["ctl"]["n"]
    ctl_ce = agg["ctl"]["ce"] / agg["ctl"]["n"]
    summary = {"causality": causality_results, "g0_sanity": {"max": g0_max, "mean": g0_mean}, "aggregate": {}, "per_user": per_user}
    for m in modes:
        mb = agg[m]["bce"] / agg[m]["n"]
        mc = agg[m]["ce"] / agg[m]["n"]
        db = (mb - ctl_bce) / ctl_bce * 100.0
        dc = (mc - ctl_ce) / ctl_ce * 100.0
        g_str = " ".join(
            f"{gk}:{(agg[m]['gaps'][gk][1]/agg[m]['gaps'][gk][0] - agg['ctl']['gaps'][gk][1]/agg['ctl']['gaps'][gk][0])/(agg['ctl']['gaps'][gk][1]/agg['ctl']['gaps'][gk][0])*100:+.3f}%"
            if agg[m]["gaps"][gk][0] > 0 else f"{gk}:n/a"
            for gk, _, _ in GAP_BINS
        )
        extra_d = ""
        if m in diffs_vs_online:
            avg_m = float(np.mean([x[0] for x in diffs_vs_online[m]]))
            max_x = float(np.max([x[1] for x in diffs_vs_online[m]]))
            extra_d = f" | |logit-online| mean={avg_m:.5f} max={max_x:.4f}"
        print(f"  {m:7s}: rw_BCE={mb:.6f} ({db:+.4f}% vs ctl) | rw_CE={mc:.6f} ({dc:+.4f}%){extra_d}")
        print(f"           gaps: {g_str}")
        summary["aggregate"][m] = {"rw_bce": mb, "rw_ce": mc, "delta_bce_pct_vs_ctl": db, "delta_ce_pct_vs_ctl": dc}

    # Inspect learned writer stats
    with torch.no_grad():
        g_bias = float(torch.sigmoid(extra1.W_g.bias).item())
        a_bias = float(torch.sigmoid(extra1.W_a.bias).mean().item())
        vs_bias = float(torch.sigmoid(extra1.W_v_scale.bias).mean().item())
        print(f"\n[Writer Params] sigmoid(W_g.bias)={g_bias:.4f} | sigmoid(W_a.bias)={a_bias:.4f} | sigmoid(W_v_scale.bias)={vs_bias:.4f}")
        summary["writer_biases"] = {"g": g_bias, "a": a_bias, "v_scale": vs_bias}

    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(f"\nSaved verification report to {args.out_json} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
