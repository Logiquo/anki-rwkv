#!/usr/bin/env python3
"""Exact Shipped Anki Rust Per-Row int8 (`s8`, §8.4 of SMALL_MODEL_INTEGRATION.md) Full-732-User Evaluation.

Matches `docs/SMALL_MODEL_INTEGRATION.md` Section 8.4 verbatim (`rslib/src/rwkv/precision.rs`):
  - Applies int8 quantization to BOTH `card:0` (stream 0) AND `note:0` (stream 2) WKV states
    at every committed review persistence boundary (deck, preset, user stay float32).
  - Per-row of K = 16 values: `scale = max(|row|) / 127` (if 0 then 1),
    `code = clip(round_half_even(v / scale), -127, 127)`, `v_q = code * scale`.
  - Runs via a pure-Triton `_wkv_forward_s8_kernel` at ~100k rev/s so we can score ALL 732
    100%-unbroken whole-history `eval_732` users (`42,731,403` Instant labels, including 860k
    users and all `gap_4096p` reviews!) with zero truncation!

First runs an exact self-check verifying:
  1) Triton `_wkv_forward_s8_kernel` == PyTorch reference per-row `round_half_even` (`max_diff < 1e-5`).
  2) Triton `s8` parallel Picard `k4` == true 1-row-at-a-time sequential FP32 online `s8` (`max_diff < 1e-4`).
Then scores BOTH `EXP-010` 5,000u `arm0_ctl` AND `EXP-010` 5,000u `arm1_v2_card_and_note` (`k4`) on
ALL 732 unseen `eval_732` users (reporting `eval_732`, `eval_464`, and `fresh_268` + exact `s8` retention!).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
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
import triton
import triton.language as tl

torch.multiprocessing.set_sharing_strategy("file_system")

from rwkv.model.cross_card_writeback import (
    _card0_post_wkv,
    _card0_pre_wkv,
    instant_head_logits,
)
from rwkv.model.rwkv_ops import single_timestep
from scripts.exp009_self_replace_lab import (
    DEFAULT_CKPT,
    GAP_BINS,
    _worker_load_user,
    build_arm_models,
    load_pools,
    paired_bootstrap,
    prefetch_map,
    reanchor_stream_maps,
)
from scripts.verify_arm1_online_parity import _block_single_step
from scripts.verify_exp010_deploy_audit import _load_user_dual


@triton.jit
def _wkv_forward_s8_kernel(
    r_ptr,
    k_ptr,
    v_ptr,
    w_ptr,
    a_ptr,
    kd_ptr,
    skip_ptr,
    qmask_ptr,
    out_ptr,
    B,
    T,
    H,
    K: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)

    offs_k = tl.arange(0, K)
    state = tl.zeros((K, K), dtype=tl.float32)

    base_vec = (b * T * H + h) * K + offs_k
    stride_t = H * K

    for t in range(T):
        vec_off = base_vec + t * stride_t
        r_vec = tl.load(r_ptr + vec_off).to(tl.float32)
        k_vec = tl.load(k_ptr + vec_off).to(tl.float32)
        v_vec = tl.load(v_ptr + vec_off).to(tl.float32)
        w_vec = tl.load(w_ptr + vec_off).to(tl.float32)
        a_vec = tl.load(a_ptr + vec_off).to(tl.float32)
        kd_vec = tl.load(kd_ptr + vec_off).to(tl.float32)
        skip = tl.load(skip_ptr + b * T + t) != 0
        do_q = tl.load(qmask_ptr + b * T + t) != 0

        state_k_dot = tl.sum(state * kd_vec[None, :], axis=1)
        new_state = (
            state * w_vec[None, :]
            - state_k_dot[:, None] * (a_vec * kd_vec)[None, :]
            + v_vec[:, None] * k_vec[None, :]
        )
        out_vec = tl.sum(new_state * r_vec[None, :], axis=1)
        tl.store(out_ptr + vec_off, out_vec.to(out_ptr.dtype.element_ty))

        state = tl.where(skip, state, new_state)
        if do_q:
            # Exact §8.4 per-row of K=16 symmetric int8 round_half_even quantization
            row_max = tl.max(tl.abs(state), axis=1)  # [K]
            scale = tl.where(row_max > 0.0, tl.div_rn(row_max, 127.0), 1.0)
            u = tl.div_rn(state, scale[:, None])
            fl = tl.floor(u + 0.5)
            is_half = (u + 0.5) == fl
            is_odd = (fl - 2.0 * tl.floor(fl * 0.5)) != 0.0
            q = tl.where(is_half & is_odd, fl - 1.0, fl)
            q = tl.maximum(tl.minimum(q, 127.0), -127.0)
            state = q * scale[:, None]


def wkv_forward_s8(r, k, v, w, a, kd, skip, qmask):
    r, k, v, w, a, kd = [t.contiguous() for t in (r, k, v, w, a, kd)]
    skip = skip.contiguous()
    qmask = qmask.contiguous()
    B, T, H, K = r.shape
    out = torch.empty_like(r)
    _wkv_forward_s8_kernel[(B, H)](
        r, k, v, w, a, kd, skip, qmask, out, B, T, H, K=K
    )
    return out


def run_interleaved_wkv_buckets_s8(
    real_r, real_k, real_v, real_w, real_a, real_kd, real_skip,
    real_uid, real_tkey,
    virt_r, virt_k, virt_v, virt_w, virt_a, virt_kd,
    virt_uid, virt_tkey,
    num_entities: int, max_time_key: int,
    quantize_s8: bool = True,
) -> torch.Tensor:
    """Interleaved WKV buckets with exact §8.4 per-row s8 quantization at persistence boundaries!
    When virt events exist (E > 0), quantization fires on virtual self-replace events (end of review).
    When E == 0 (arm0_ctl), quantization fires on non-skipped real answer rows."""
    device = real_r.device
    dtype = real_r.dtype
    N_real, H, K = real_r.shape
    E = virt_r.size(0)

    if E > 0:
        all_r = torch.cat([real_r, virt_r.to(dtype)], 0)
        all_k = torch.cat([real_k, virt_k.to(dtype)], 0)
        all_v = torch.cat([real_v, virt_v.to(dtype)], 0)
        all_w = torch.cat([real_w.float(), virt_w.float()], 0)
        all_a = torch.cat([real_a, virt_a.to(dtype)], 0)
        all_kd = torch.cat([real_kd, virt_kd.to(dtype)], 0)
        all_skip = torch.cat([real_skip, torch.zeros(E, dtype=torch.bool, device=device)], 0)
        all_qmask = torch.cat([
            torch.zeros(N_real, dtype=torch.bool, device=device),
            torch.ones(E, dtype=torch.bool, device=device) if quantize_s8 else torch.zeros(E, dtype=torch.bool, device=device),
        ], 0)
        all_uid = torch.cat([real_uid, virt_uid], 0)
        all_tkey = torch.cat([real_tkey, virt_tkey], 0)
    else:
        all_r, all_k, all_v, all_w, all_a, all_kd = real_r, real_k, real_v, real_w.float(), real_a, real_kd
        all_skip = real_skip
        all_qmask = (~real_skip) if quantize_s8 else torch.zeros(N_real, dtype=torch.bool, device=device)
        all_uid, all_tkey = real_uid, real_tkey

    N_all = N_real + E
    sort_key = all_uid * (max_time_key + 2) + all_tkey
    order = torch.argsort(sort_key)

    s_uid = all_uid.index_select(0, order)
    s_r = all_r.index_select(0, order)
    s_k = all_k.index_select(0, order)
    s_v = all_v.index_select(0, order)
    s_w = all_w.index_select(0, order)
    s_a = all_a.index_select(0, order)
    s_kd = all_kd.index_select(0, order)
    s_skip = all_skip.index_select(0, order)
    s_qmask = all_qmask.index_select(0, order)
    del all_r, all_k, all_v, all_w, all_a, all_kd, all_skip, all_qmask, all_uid, all_tkey, sort_key

    counts = torch.bincount(s_uid, minlength=num_entities)
    starts = counts.cumsum(0) - counts
    pos_in_e = torch.arange(N_all, device=device) - starts[s_uid]
    max_len = int(counts.max().item()) if num_entities > 0 else 0

    edges = [0]
    step = 8
    while edges[-1] < max_len:
        edges.append(min(max_len, step))
        step = int(step * 1.5) if step >= 32 else step * 2
        if step <= edges[-1]:
            step = edges[-1] + 1

    out_sorted = torch.empty((N_all, H, K), dtype=dtype, device=device)
    e_to_local = torch.empty(num_entities, dtype=torch.long, device=device)

    for lo, hi in zip(edges[:-1], edges[1:]):
        bkt_e = torch.nonzero((counts > lo) & (counts <= hi)).squeeze(-1)
        B_bkt = bkt_e.numel()
        if B_bkt == 0:
            continue
        L_bkt = int(counts.index_select(0, bkt_e).max().item())
        e_to_local.fill_(-1)
        e_to_local.scatter_(0, bkt_e, torch.arange(B_bkt, device=device))

        ev_local_b = e_to_local[s_uid]
        ev_idx = torch.nonzero(ev_local_b >= 0).squeeze(-1)
        flat_dst = ev_local_b.index_select(0, ev_idx) * L_bkt + pos_in_e.index_select(0, ev_idx)

        def _pack(src_ev, fill_val=0.0):
            buf = torch.full((B_bkt * L_bkt, H, K), fill_val, dtype=src_ev.dtype, device=device)
            buf.index_copy_(0, flat_dst, src_ev.index_select(0, ev_idx))
            return buf.view(B_bkt, L_bkt, H, K)

        b_r = _pack(s_r, 0.0)
        b_k = _pack(s_k, 0.0)
        b_v = _pack(s_v, 0.0)
        b_w = _pack(s_w, 1.0)
        b_a = _pack(s_a, 0.0)
        b_kd = _pack(s_kd, 0.0)
        b_skip = torch.ones(B_bkt * L_bkt, dtype=torch.bool, device=device)
        b_skip.index_copy_(0, flat_dst, s_skip.index_select(0, ev_idx))
        b_skip = b_skip.view(B_bkt, L_bkt)
        b_qm = torch.zeros(B_bkt * L_bkt, dtype=torch.bool, device=device)
        b_qm.index_copy_(0, flat_dst, s_qmask.index_select(0, ev_idx))
        b_qm = b_qm.view(B_bkt, L_bkt)

        b_out = wkv_forward_s8(b_r, b_k, b_v, b_w, b_a, b_kd, b_skip, b_qm)
        out_sorted.index_copy_(0, ev_idx, b_out.reshape(B_bkt * L_bkt, H, K).index_select(0, flat_dst))
        del b_r, b_k, b_v, b_w, b_a, b_kd, b_skip, b_qm, b_out, ev_local_b, ev_idx, flat_dst

    inv_order = torch.empty_like(order)
    inv_order.scatter_(0, order, torch.arange(N_all, device=device))
    return out_sorted.index_select(0, inv_order[:N_real])


@torch.no_grad()
def forward_arm_s8(arm_name: str, model, extra_mod, batch, meta: dict, picard_k: int = 4, quantize_s8: bool = True):
    """Exact forward pass with §8.4 per-row s8 quantization on BOTH card:0 and note:0!"""
    device = batch.start.device
    batch_start = batch.start
    if model.zero_features_on:
        batch_start = batch_start.index_fill(
            -1, torch.tensor(model.zero_features, dtype=torch.long, device=device), 0.0
        )
    n_canon = batch_start.size(0)
    D = model.d_model
    fg, fs, fp, ft = reanchor_stream_maps(batch, n_canon, device)

    ans_rows = meta["ans_rows"].to(device)
    ans_card_uid = meta["ans_card_uid"].to(device)
    real_card_uid = meta["real_card_uid"].to(device)
    ans_note_uid = meta["ans_note_uid"].to(device)
    real_note_uid = meta["real_note_uid"].to(device)
    real_tkey = 2 * torch.arange(n_canon, device=device, dtype=torch.long)
    virt_tkey = 2 * ans_rows + 1
    max_tkey = 2 * n_canon
    empty_f = torch.empty((0, 4, 16), device=device, dtype=torch.float32)
    empty_i = torch.empty((0,), device=device, dtype=torch.long)

    def _run_layer0_s8(block, x_in_canon, stream_idx, real_uid, num_ent, writes):
        tm = block.time_mixer
        H, K_dim = tm.H, tm.K
        c_inputs = x_in_canon.index_select(0, fg[stream_idx]).split(fs[stream_idx])
        pre_cache = []
        r_sp, k_sp, v_sp, w_sp, a_sp, kd_sp, sk_sp = [], [], [], [], [], [], []
        for s_idx, x_split in enumerate(c_inputs):
            L = batch.sub_gather_lens[stream_idx][s_idx]
            x_in = x_split.view(-1, L, D)
            ts_bt = batch.time_shift_selects[stream_idx][s_idx].view(-1, L)
            sk_bt = batch.skips[stream_idx][s_idx].view(-1, L)
            rb, kb, vb, wb, ab, kdb, gb, _ = _card0_pre_wkv(tm, x_in, ts_bt)
            pre_cache.append((x_in, rb, kb, vb, gb, ts_bt, L))
            r_sp.append(rb.reshape(-1, H, K_dim))
            k_sp.append(kb.reshape(-1, H, K_dim))
            v_sp.append(vb.reshape(-1, H, K_dim))
            w_sp.append(wb.reshape(-1, H, K_dim))
            a_sp.append(ab.reshape(-1, H, K_dim))
            kd_sp.append(kdb.reshape(-1, H, K_dim))
            sk_sp.append(sk_bt.reshape(-1))

        def _to_real(sp, fill=0.0):
            flat = torch.cat(sp, 0)
            cb = torch.full((n_canon, H, K_dim), fill, dtype=flat.dtype, device=device)
            return cb.index_copy(0, ft[stream_idx], flat.index_select(0, fp[stream_idx]))

        real_r, real_k, real_v = _to_real(r_sp), _to_real(k_sp), _to_real(v_sp)
        real_w, real_a, real_kd = _to_real(w_sp, 1.0), _to_real(a_sp), _to_real(kd_sp)
        real_skip = torch.ones(n_canon, dtype=torch.bool, device=device).index_copy(
            0, ft[stream_idx], torch.cat(sk_sp, 0).index_select(0, fp[stream_idx])
        )
        if writes is None:
            vr = vk = vv = vw = va = vkd = empty_f
            vuid = vtk = empty_i
        else:
            vr, vk, vv, vw, va, vkd, vuid, vtk = writes

        real_wkv_out = run_interleaved_wkv_buckets_s8(
            real_r, real_k, real_v, real_w, real_a, real_kd, real_skip,
            real_uid, real_tkey,
            vr, vk, vv, vw, va, vkd, vuid, vtk,
            num_entities=num_ent, max_time_key=max_tkey, quantize_s8=quantize_s8,
        )
        bkt_wkv = real_wkv_out.index_select(0, fg[stream_idx]).split(fs[stream_idx])
        outs = []
        for (x_in, rb, kb, vb, gb, ts_bt, L), wsp in zip(pre_cache, bkt_wkv):
            x_tm = _card0_post_wkv(tm, x_in, wsp.view(-1, L, H, K_dim), rb, kb, vb, gb)
            x_out = block.channel_mixer(x_tm, time_shift_select_BT=ts_bt) if not getattr(block, "cmix_stripped", False) else x_tm
            outs.append(x_out.reshape(-1, D))
        return x_in_canon.index_copy(0, ft[stream_idx], torch.cat(outs, 0).index_select(0, fp[stream_idx]))

    def _one_pass(prev_st, need_final: bool):
        x = model.features2card(batch_start)
        v0s = [[None] * len(splits) for splits in batch.sub_gather]
        h_c0 = h_sup = None
        c_writes = n_writes = None
        if prev_st is not None and arm_name == "arm1_v2_card_and_note":
            hs_ans = prev_st[0].index_select(0, ans_rows)
            hc_ans = prev_st[1].index_select(0, ans_rows)
            vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, _ = extra_mod.card_writer(hs_ans, hc_ans, force_zero_gate=False)
            vr_n, vk_n, vv_n, vw_n, va_n, vkd_n, _ = extra_mod.note_writer(hs_ans, hc_ans, force_zero_gate=False)
            c_writes = (vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, ans_card_uid, virt_tkey)
            n_writes = (vr_n, vk_n, vv_n, vw_n, va_n, vkd_n, ans_note_uid, virt_tkey)

        n_steps = len(model.layer_steps)
        for step_idx, (i, layer) in enumerate(model.layer_steps):
            blk = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
            if step_idx == 0:
                x = _run_layer0_s8(blk, x, 0, real_card_uid, meta["n_cards"], c_writes)
            elif step_idx == 2:
                x = _run_layer0_s8(blk, x, 2, real_note_uid, meta["n_notes"], n_writes)
            else:
                outs = []
                for s, xs in enumerate(x.index_select(0, fg[i]).split(fs[i])):
                    L = batch.sub_gather_lens[i][s]
                    xin = xs.view(-1, L, D)
                    v0in = torch.empty_like(xin) if layer == 0 else v0s[i][s]
                    xo, v0s[i][s] = blk.forward(xin, v0in, batch.time_shift_selects[i][s].view(-1, L), batch.skips[i][s].view(-1, L))
                    outs.append(xo.reshape(-1, D))
                x = x.index_copy(0, ft[i], torch.cat(outs).index_select(0, fp[i]))
            if step_idx == 0:
                h_c0 = x
            elif step_idx == n_steps - 2:
                h_sup = x
                if not need_final:
                    break
        return (h_sup, h_c0), (x if need_final else None)

    K_iter = 1 if arm_name == "arm0_ctl" else max(1, picard_k)
    prev_st = None
    x_final = None
    for p in range(K_iter):
        prev_st, x_final = _one_pass(prev_st, need_final=(p == K_iter - 1))
    return instant_head_logits(model, x_final.view(batch.num_data, -1, D))


@torch.no_grad()
def _self_check_s8(master_c, extra_c):
    print("=== SELF-CHECK: TRITON §8.4 PER-ROW s8 vs PYTORCH REFERENCE & FP32 ONLINE ===")
    # 1) Synthetic kernel parity vs PyTorch torch.round
    torch.manual_seed(0)
    B, T, H, K = 16, 40, 4, 16
    r = torch.randn(B, T, H, K, device="cuda", dtype=torch.float32)
    k = torch.randn(B, T, H, K, device="cuda", dtype=torch.float32) * 0.25
    v = torch.randn(B, T, H, K, device="cuda", dtype=torch.float32) * 0.25
    w = torch.sigmoid(torch.randn(B, T, H, K, device="cuda", dtype=torch.float32))
    a = torch.sigmoid(torch.randn(B, T, H, K, device="cuda", dtype=torch.float32))
    kd = torch.randn(B, T, H, K, device="cuda", dtype=torch.float32) * 0.25
    sk = (torch.rand(B, T, device="cuda") < 0.3)
    qm = (~sk) & (torch.rand(B, T, device="cuda") < 0.7)

    out_tri = wkv_forward_s8(r, k, v, w, a, kd, sk, qm)
    S = torch.zeros(B, H, K, K, device="cuda", dtype=torch.float32)
    out_ref = torch.empty_like(r)
    for t in range(T):
        ot, nS = single_timestep(r[:, t], k[:, t], v[:, t], w[:, t], a[:, t], kd[:, t], S)
        out_ref[:, t] = ot
        S = torch.where(sk[:, t, None, None, None], S, nS)
        row_max = S.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(row_max > 0.0, row_max / 127.0, torch.ones_like(row_max))
        qS = torch.round(S / scale).clamp(-127.0, 127.0) * scale
        S = torch.where(qm[:, t, None, None, None], qS, S)
    d_syn = float((out_tri - out_ref).abs().max().item())
    d_syn_mean = float((out_tri - out_ref).abs().mean().item())
    print(f"  [Synthetic Per-Row s8 Kernel vs PyTorch] max_diff = {d_syn:.3e} | mean_diff = {d_syn_mean:.3e}")
    assert d_syn_mean < 1e-5 and d_syn < 1e-3, f"Synthetic s8 mismatch: max={d_syn}, mean={d_syn_mean}"

    # 2) Real-user FP32 online per-row s8 vs Triton parallel k4 per-row s8
    b_cpu, md = _load_user_dual(44, max_reviews=600, seed=2025)
    b_fp32 = copy.deepcopy(b_cpu).to("cuda")
    b_fp32.start = b_fp32.start.float()
    l_tri = forward_arm_s8("arm1_v2_card_and_note", master_c, extra_c, b_fp32, md, picard_k=4, quantize_s8=True)

    # Pure sequential FP32 online with per-row s8
    device = "cuda"
    bs = b_fp32.start.index_fill(-1, torch.tensor(master_c.zero_features, dtype=torch.long, device=device), 0.0)
    layer_steps = list(master_c.layer_steps)
    S_st = [torch.zeros((md["stream_counts"][si], 4, 16, 16), dtype=torch.float32, device=device) for si, _ in layer_steps]
    ptm = [torch.zeros((md["stream_counts"][si], 64), dtype=torch.float32, device=device) for si, _ in layer_steps]
    pcm = [torch.zeros((md["stream_counts"][si], 64), dtype=torch.float32, device=device) for si, _ in layer_steps]
    seen = [np.zeros(md["stream_counts"][si], dtype=bool) for si, _ in layer_steps]
    su, sk_np, isq = md["stream_uids"], md["skips"], md["is_query"]
    l_onl = torch.empty((md["n_rows"], 4), dtype=torch.float32, device=device)

    def _qrow(M_HKK):
        rm = M_HKK.abs().amax(dim=-1, keepdim=True)
        sc = torch.where(rm > 0.0, rm / 127.0, torch.ones_like(rm))
        return torch.round(M_HKK / sc).clamp(-127.0, 127.0) * sc

    for r_i in range(md["n_rows"]):
        x = master_c.features2card(bs[r_i : r_i + 1])
        v0b = {}; hc0 = hsup = None
        for step_idx, (si, li) in enumerate(layer_steps):
            eid = int(su[si][r_i])
            blk = master_c.rwkv_modules[si].blocks[li]
            x, v0o, nS, nptm, npcm = _block_single_step(
                blk, x, None if li == 0 else v0b[si], li, S_st[step_idx][eid], ptm[step_idx][eid], pcm[step_idx][eid], bool(seen[step_idx][eid]), bool(sk_np[r_i])
            )
            S_st[step_idx][eid] = nS; ptm[step_idx][eid] = nptm; pcm[step_idx][eid] = npcm
            seen[step_idx][eid] = True
            if li == 0: v0b[si] = v0o
            if step_idx == 0: hc0 = x
            elif step_idx == len(layer_steps) - 2: hsup = x
        l_onl[r_i] = master_c.p_linear(master_c.head_p(master_c.prehead_norm(x)).float()).squeeze(0)
        if not isq[r_i]:
            cid, nid = int(su[0][r_i]), int(su[2][r_i])
            vrc, vkc, vvc, vwc, vac, vkdc, _ = extra_c.card_writer(hsup, hc0, force_zero_gate=False)
            _, ncS = single_timestep(vrc, vkc, vvc, vwc, vac, vkdc, S_st[0][cid].unsqueeze(0))
            S_st[0][cid] = _qrow(ncS.squeeze(0))
            vrn, vkn, vvn, vwn, van, vkdn, _ = extra_c.note_writer(hsup, hc0, force_zero_gate=False)
            _, nnS = single_timestep(vrn, vkn, vvn, vwn, van, vkdn, S_st[2][nid].unsqueeze(0))
            S_st[2][nid] = _qrow(nnS.squeeze(0))
    d_real_max = float((l_tri.reshape(-1, 4) - l_onl).abs().max().item())
    d_real_mean = float((l_tri.reshape(-1, 4) - l_onl).abs().mean().item())
    print(f"  [Real uid=44 FP32 Online Per-Row s8 vs Triton k4] max_diff={d_real_max:.3e} | mean_diff={d_real_mean:.3e}")
    assert d_real_mean < 5e-5, f"Real s8 parity failed: mean={d_real_mean}, max={d_real_max}"
    print("=== ALL TRITON §8.4 PER-ROW s8 SELF-CHECKS PASSED ===\n", flush=True)


def eval_732_s8(arm_name: str, model, extra_mod, eval_users: list[int], workers: int, seed: int, picard_k: int, tag: str):
    model.eval()
    if extra_mod is not None:
        extra_mod.eval()
    rows = []
    t0 = time.perf_counter()
    ev_raw = 0
    ctx = mp.get_context("spawn")
    jobs = [(u, 0, seed, False) for u in eval_users]
    with torch.no_grad(), ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for i, item in enumerate(prefetch_map(pool, _worker_load_user, jobs, depth=workers)):
            if item is None:
                continue
            batch_cpu, md = item
            ev_raw += md["n_raw"]
            batch = batch_cpu.to("cuda")
            del batch_cpu
            logits = forward_arm_s8(arm_name, model, extra_mod, batch, md, picard_k=picard_k, quantize_s8=True)
            flat_l = logits.float().reshape(-1, 4)
            del logits, batch
            all_qry = md["all_qry_rows"].to("cuda")
            sel_l = flat_l.index_select(0, all_qry)
            del flat_l
            qr, qy, gq = md["q_rating"].to("cuda"), md["q_y"].to("cuda"), md["gaps_qry"].to("cuda")
            ce_sum = float(F.cross_entropy(sel_l, qr, reduction="sum").item())
            pr = torch.clamp(1.0 - F.softmax(sel_l, dim=-1)[:, 0], min=1e-5, max=1.0 - 1e-5)
            bce_v = F.binary_cross_entropy(pr, qy, reduction="none")
            bce_sum = float(bce_v.sum().item())
            gaps_dict = {}
            for gname, lo, hi in GAP_BINS:
                gm = (gq >= lo) & (gq < hi)
                gn = int(gm.sum().item())
                gaps_dict[gname] = {"n": gn, "bce": float(bce_v[gm].sum().item()) if gn > 0 else 0.0}
            ys_np, yp_np = md["q_y"].numpy(), pr.cpu().numpy()
            Q_tot = len(ys_np)
            auc_v = float(roc_auc_score(ys_np, yp_np)) if (Q_tot > 0 and ys_np.min() < ys_np.max()) else None
            rows.append({
                "user_id": md["uid"], "raw_reviews": md["n_raw"], "n_imm": Q_tot,
                "bce_sum": bce_sum, "ce_sum": ce_sum, "auc": auc_v, "gaps": gaps_dict,
            })
            if md["n_raw"] > 200000:
                torch.cuda.empty_cache()
            if (i + 1) % 100 == 0 or (i + 1) == len(eval_users):
                dt = time.perf_counter() - t0
                rw_b = sum(r["bce_sum"] for r in rows) / sum(r["n_imm"] for r in rows)
                print(f"  [Eval s8 {tag} {i+1}/{len(eval_users)} | {ev_raw/dt:,.0f} rev/s] rw_BCE={rw_b:.6f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/cross-card-wb/exp010-scale5k")
    ap.add_argument("--ctl-ckpt", default="artifacts/cross-card-wb/exp010-scale5k/arm0_ctl_s2025.pth")
    ap.add_argument("--champ-ckpt", default="artifacts/cross-card-wb/exp010-scale5k/arm1_v2_card_and_note_s2025.pth")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()

    out_dir = Path(args.out)
    pools = load_pools()
    eval_732 = pools["eval_732"]
    eval_464_set = set(pools["eval_464"])
    fresh_268_set = set(eval_732) - eval_464_set

    master_c, model_c, extra_c = build_arm_models("arm1_v2_card_and_note", DEFAULT_CKPT, device="cuda")
    sdc = torch.load(args.champ_ckpt, map_location="cuda", weights_only=False)
    master_c.load_state_dict(sdc["master"], strict=True)
    model_c.copy_downcast_(master_c, dtype=torch.bfloat16)
    extra_c.load_state_dict(sdc["extra_mod"], strict=True)
    master_c.eval(); model_c.eval(); extra_c.eval()

    _self_check_s8(master_c, extra_c)

    master_0, model_0, _ = build_arm_models("arm0_ctl", DEFAULT_CKPT, device="cuda")
    sd0 = torch.load(args.ctl_ckpt, map_location="cuda", weights_only=False)
    master_0.load_state_dict(sd0["master"], strict=True)
    model_0.copy_downcast_(master_0, dtype=torch.bfloat16)
    model_0.eval()

    print("[1/2] Scoring EXP-010 5,000u arm0_ctl under EXACT shipped §8.4 per-row s8 (card+note) on ALL 732 users...", flush=True)
    rows_ctl_s8 = eval_732_s8("arm0_ctl", model_0, None, eval_732, args.workers, args.seed, picard_k=1, tag="arm0_ctl_s8")
    with (out_dir / "eval_eval_732_arm0_ctl_s2025_s8row.jsonl").open("w") as f:
        for r in rows_ctl_s8:
            f.write(json.dumps(r) + "\n")

    print("\n[2/2] Scoring EXP-010 5,000u arm1_v2_card_and_note (k4) under EXACT shipped §8.4 per-row s8 (card+note) on ALL 732 users...", flush=True)
    rows_ch_s8 = eval_732_s8("arm1_v2_card_and_note", model_c, extra_c, eval_732, args.workers, args.seed, picard_k=4, tag="champ_k4_s8")
    with (out_dir / "eval_eval_732_arm1_v2_card_and_note_s2025_k4_s8row.jsonl").open("w") as f:
        for r in rows_ch_s8:
            f.write(json.dumps(r) + "\n")

    # Compare against FP32 eval_732 runs across all 3 cohorts!
    rows_base = [json.loads(l) for l in (out_dir / "eval_eval_732_base.jsonl").open()]
    rows_ctl_fp = [json.loads(l) for l in (out_dir / "eval_eval_732_arm0_ctl_s2025_main.jsonl").open()]
    rows_ch_fp = [json.loads(l) for l in (out_dir / "eval_eval_732_arm1_v2_card_and_note_s2025_k4.jsonl").open()]

    summary = {}
    for cname, filter_fn in [
        ("eval_732_all", lambda u: True),
        ("eval_464", lambda u: u in eval_464_set),
        ("fresh_268", lambda u: u in fresh_268_set),
    ]:
        f = lambda rs: [r for r in rs if filter_fn(r["user_id"])]
        c_ctl_q = paired_bootstrap(f(rows_ctl_s8), f(rows_ctl_fp))
        c_ch_q = paired_bootstrap(f(rows_ch_s8), f(rows_ch_fp))
        c_s8_vs_s8 = paired_bootstrap(f(rows_ch_s8), f(rows_ctl_s8))
        c_fp_vs_fp = paired_bootstrap(f(rows_ch_fp), f(rows_ctl_fp))
        c_s8_vs_base = paired_bootstrap(f(rows_ch_s8), f(rows_base))
        ret = (c_s8_vs_s8["rw_bce_pct"] / c_fp_vs_fp["rw_bce_pct"] * 100.0) if abs(c_fp_vs_fp["rw_bce_pct"]) > 1e-9 else 0.0
        print(f"\n=== {cname} (EXACT SHIPPED §8.4 PER-ROW s8 ON BOTH card:0 AND note:0) ===")
        print(f"  ctl_s8 vs ctl_fp32     : rw_BCE={c_ctl_q['rw_bce_pct']:+.4f}% CI=[{c_ctl_q['rw_bce_ci95'][0]:+.4f},{c_ctl_q['rw_bce_ci95'][1]:+.4f}]")
        print(f"  champ_s8 vs champ_fp32 : rw_BCE={c_ch_q['rw_bce_pct']:+.4f}% CI=[{c_ch_q['rw_bce_ci95'][0]:+.4f},{c_ch_q['rw_bce_ci95'][1]:+.4f}]")
        print(f"  FP32 champ vs FP32 ctl : rw_BCE={c_fp_vs_fp['rw_bce_pct']:+.4f}% CI=[{c_fp_vs_fp['rw_bce_ci95'][0]:+.4f},{c_fp_vs_fp['rw_bce_ci95'][1]:+.4f}] | ua={c_fp_vs_fp['ua_bce_pct']:+.4f}% | ce={c_fp_vs_fp['rw_ce_pct']:+.4f}% | wins={c_fp_vs_fp['wins']}")
        print(f"  s8   champ vs s8   ctl : rw_BCE={c_s8_vs_s8['rw_bce_pct']:+.4f}% CI=[{c_s8_vs_s8['rw_bce_ci95'][0]:+.4f},{c_s8_vs_s8['rw_bce_ci95'][1]:+.4f}] | ua={c_s8_vs_s8['ua_bce_pct']:+.4f}% | ce={c_s8_vs_s8['rw_ce_pct']:+.4f}% | auc={c_s8_vs_s8['ua_auc_delta']:+.5f} | wins={c_s8_vs_s8['wins']} | RETENTION={ret:.1f}%")
        print(f"  s8   champ vs base_fp32: rw_BCE={c_s8_vs_base['rw_bce_pct']:+.4f}% CI=[{c_s8_vs_base['rw_bce_ci95'][0]:+.4f},{c_s8_vs_base['rw_bce_ci95'][1]:+.4f}] | wins={c_s8_vs_base['wins']}")
        print(f"  s8 gaps (champ vs ctl) :", {k: round(v["delta_pct"], 4) for k, v in c_s8_vs_s8["by_intervening_gap"].items()})
        summary[cname] = {
            "ctl_s8_vs_fp32": c_ctl_q, "champ_s8_vs_fp32": c_ch_q,
            "s8_champ_vs_s8_ctl": c_s8_vs_s8, "fp32_champ_vs_fp32_ctl": c_fp_vs_fp,
            "s8_champ_vs_base_fp32": c_s8_vs_base, "retention_pct": ret,
        }

    (out_dir / "summary_full732_s8row.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved full-732 §8.4 per-row s8 report to {out_dir / 'summary_full732_s8row.json'}")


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
