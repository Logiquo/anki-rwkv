#!/usr/bin/env python3
"""Exact Shipped Anki Rust Deployment Verification (§4.1/§4.2 + §7 + §8.4) on ALL 732 Unseen Users.

Closes EVERY deployment & precision gap raised by the independent Claude Code + DeepSeek audits:
  1. TRUE IEEE float32 end-to-end (92 input features, trunk, heads, writers, deck/preset/user states) —
     ZERO BF16 anywhere, matching `docs/SMALL_MODEL_INTEGRATION.md` §7:404 ("All math is float32").
  2. EXACT §8.4:545 float16 storage round-trip of `shift` AND `channel_shift` vectors on `card:0`
     (stream 0) and `note:0` (stream 2), matching `scripts/compress_quant.py:171-178` & §7.2:435.
  3. EXACT §8.4:543 per-row (`K=16`, `20 B/row`) symmetric int8 (`s8`) WKV state quantization on
     `card:0` and `note:0`, applied once per committed review (after virtual write for champion).
  4. BOTH exact shipped weight formats evaluated head-to-head on ALL 732 100%-unbroken whole-history
     users (`42,731,403` Instant labels; plus `eval_464` and untouched `fresh_268`):
       - `f32_fp32` : pure FP32 weights + pure FP32 state (true FP32 reference, zero BF16)
       - `f32_s8`   : §4.1 `weights.f32.bin` + §7 FP32 math + §8.4 `fp16` shifts + per-row `s8` state
       - `w8_s8`    : §4.2 `weights.int8.bin` (`w8-pc` per-output-row int8 on EVERY 2D `.weight` in
                      trunk AND ALL 12 Linear layers of BOTH `SelfReplaceWriterV2` writers!) +
                      §7 FP32 math + §8.4 `fp16` shifts + per-row `s8` state
  5. Multi-user (3 unseen fresh users, 1,000 rows each) true 1-row-at-a-time online sequential FP32
     Rust parity check for `f32_fp32`, `f32_s8`, AND `w8_s8` (including `fp16` shift round-trip).
  6. Single-threaded CPU batch=1 per-review latency microbenchmark (`ctl` vs `champ`, query-only vs
     update vs query+update rows, pure FP32).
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

torch.multiprocessing.set_sharing_strategy("file_system")

from rwkv.data_processing import create_sample, get_rwkv_data
from rwkv.prepare_batch import prepare
from rwkv.model.cross_card_writeback import _card0_post_wkv, instant_head_logits
from rwkv.model.rwkv_ops import single_timestep
from scripts.eval_exp010_full732_s8 import wkv_forward_s8


def _run_interleaved_wkv_lean_s8(
    real_dict: dict, real_uid, real_tkey,
    virt_dict: dict | None, virt_uid, virt_tkey,
    num_entities: int, max_time_key: int, quantize_s8: bool = True,
) -> torch.Tensor:
    """Memory-lean interleaved WKV bucket scan: pops inputs as soon as sorted so peak VRAM fits
    even 920k-review (1.84M-row) users in pure FP32 with >10 GiB headroom!"""
    real_skip = real_dict.pop("skip")
    device = real_skip.device
    N_real = real_skip.size(0)
    H, K = 4, 16
    E = 0 if virt_dict is None else virt_uid.size(0)

    if E > 0:
        all_uid = torch.cat([real_uid, virt_uid], 0)
        all_tkey = torch.cat([real_tkey, virt_tkey], 0)
    else:
        all_uid, all_tkey = real_uid, real_tkey

    N_all = N_real + E
    sort_key = all_uid * (max_time_key + 2) + all_tkey
    order = torch.argsort(sort_key)
    s_uid = all_uid.index_select(0, order)
    del all_uid, all_tkey, sort_key

    def _pop_cat_sort(key, as_f32=False):
        rt = real_dict.pop(key)
        if E > 0:
            vt = virt_dict.pop(key)
            tmp = torch.cat([rt.float(), vt.float()], 0) if as_f32 else torch.cat([rt, vt.to(rt.dtype)], 0)
            del rt, vt
            out = tmp.index_select(0, order)
            del tmp
            return out
        out = (rt.float() if as_f32 else rt).index_select(0, order)
        del rt
        return out

    s_r = _pop_cat_sort("r")
    s_k = _pop_cat_sort("k")
    s_v = _pop_cat_sort("v")
    s_w = _pop_cat_sort("w", as_f32=True)
    s_a = _pop_cat_sort("a")
    s_kd = _pop_cat_sort("kd")
    if E > 0:
        tmp_sk = torch.cat([real_skip, torch.zeros(E, dtype=torch.bool, device=device)], 0)
        s_skip = tmp_sk.index_select(0, order)
        del tmp_sk, real_skip
        tmp_qm = torch.cat([
            torch.zeros(N_real, dtype=torch.bool, device=device),
            torch.ones(E, dtype=torch.bool, device=device) if quantize_s8 else torch.zeros(E, dtype=torch.bool, device=device),
        ], 0)
        s_qmask = tmp_qm.index_select(0, order)
        del tmp_qm
    else:
        s_skip = real_skip.index_select(0, order)
        s_qmask = ((~real_skip) if quantize_s8 else torch.zeros(N_real, dtype=torch.bool, device=device)).index_select(0, order)
        del real_skip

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

    out_sorted = torch.empty((N_all, H, K), dtype=s_r.dtype, device=device)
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

    del s_r, s_k, s_v, s_w, s_a, s_kd, s_skip, s_qmask, s_uid, counts, starts, pos_in_e, e_to_local
    inv_order = torch.empty_like(order)
    inv_order.scatter_(0, order, torch.arange(N_all, device=device))
    del order
    res = out_sorted.index_select(0, inv_order[:N_real])
    del out_sorted, inv_order
    return res


def _quant_per_row_s8_torch(M_HKK: torch.Tensor) -> torch.Tensor:
    """Exact §8.4:543 per-row (K=16) symmetric int8 round-trip (`round_half_even`)."""
    amax = M_HKK.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, amax / 127.0, torch.ones_like(amax))
    return torch.clamp(torch.round(M_HKK / scale), -127.0, 127.0) * scale
from scripts.exp009_self_replace_lab import (
    DATA_PATH,
    DEFAULT_CKPT,
    GAP_BINS,
    _reconstruct_stream_uids,
    build_arm_models,
    load_pools,
    paired_bootstrap,
    prefetch_map,
    reanchor_stream_maps,
)

OUT_DIR_DEFAULT = "artifacts/cross-card-wb/exp010-scale5k"


def apply_w8_pc_inplace(module: torch.nn.Module) -> tuple[int, int]:
    """Exact §4.2 `weights.int8.bin` (ARWKVWEIGHTS8PC1 / w8-pc):
    Per-output-row symmetric int8 (`scale = max(|row|)/127`, `round_half_even`, `-127..127`)
    on EVERY 2-D `.weight` tensor (matches `scripts/compress_quant.py:44-65`).
    """
    n_tensors = 0
    n_params = 0
    with torch.no_grad():
        for name, p in module.named_parameters():
            if name.endswith(".weight") and p.dim() == 2:
                w = p.data.float()
                scale = w.abs().amax(dim=-1, keepdim=True) / 127.0
                scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
                q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
                p.data.copy_((q * scale).to(p.dtype))
                n_tensors += 1
                n_params += p.numel()
    return n_tensors, n_params


def _card0_pre_wkv_rust(tm, in_BTC: torch.Tensor, time_shift_select_BT: torch.Tensor, fp16_shift: bool):
    """Exact §7.2 + §8.4 pre-WKV for layer 0 with optional fp16 persisted shift round-trip."""
    B, T, C = in_BTC.shape
    H, K = tm.H, tm.K
    x_BTC = tm.layer_norm(in_BTC)
    x_shift_BTC = torch.gather(
        x_BTC,
        dim=1,
        index=time_shift_select_BT.unsqueeze(-1).expand(-1, -1, tm.d_model),
    )
    if fp16_shift:
        t_idx = torch.arange(T, device=in_BTC.device).unsqueeze(0)
        has_prev_BT1 = (time_shift_select_BT != t_idx).unsqueeze(-1)
        x_shift_BTC = torch.where(has_prev_BT1, x_shift_BTC.half().float(), x_shift_BTC)

    rkvdag_8BTC = torch.lerp(x_BTC.unsqueeze(0), x_shift_BTC.unsqueeze(0), tm.rkvdag_lerp)
    r_BTC, k_BTC, v_BTC, d_BTC, a_BTC, g_BTC, k_scale_BTC, v_scale_BTC = rkvdag_8BTC.unbind(dim=0)

    r_BTC = tm.W_r(r_BTC)
    k_BTC = tm.W_k(k_BTC)
    if tm.lane_masked:
        k_BTC = k_BTC * ((torch.arange(C, device=k_BTC.device) % K) < tm.lane_key_keep).to(k_BTC.dtype)
    k_scale_BTH = torch.sigmoid(tm.k_scale_linear(k_scale_BTC))
    v_scale_BTH = torch.sigmoid(tm.v_scale_linear(v_scale_BTC))

    v_BTC = tm.W_v(v_BTC)
    if tm.lane_masked:
        v_BTC = v_BTC * ((torch.arange(C, device=v_BTC.device) % K) < tm.lane_value_keep).to(v_BTC.dtype)

    a_BTC = torch.sigmoid(tm.a_lora_simple(a_BTC))
    g_BTC = tm.lora_B_g(torch.sigmoid(tm.lora_A_g(g_BTC)))
    _d_BTC = -0.5 - F.softplus(-tm.d_lora_mlp(d_BTC))
    w_BTC = torch.exp(-torch.exp(_d_BTC.float()))

    k_BTHK = k_scale_BTH.unsqueeze(-1) * F.normalize(k_BTC.view(B, T, H, K), dim=-1, p=2.0)
    r_BTHK = r_BTC.view(B, T, H, K)
    v_BTHK = v_scale_BTH.unsqueeze(-1) * F.normalize(v_BTC.view(B, T, H, K), dim=-1, p=2.0)
    w_BTHK = w_BTC.view(B, T, H, K)
    a_BTHK = a_BTC.view(B, T, H, K)
    kd_BTHK = k_BTHK
    k_BTHK = k_BTHK * a_BTHK
    return r_BTHK, k_BTHK, v_BTHK, w_BTHK, a_BTHK, kd_BTHK, g_BTC, v_BTC


def _channel_mixer_rust(cm, in_BTC: torch.Tensor, time_shift_select_BT: torch.Tensor, fp16_shift: bool):
    """Exact §7.3 + §8.4 channel mixer with optional fp16 persisted channel_shift round-trip."""
    T = in_BTC.size(1)
    x_BTC = cm.layer_norm(in_BTC)
    x_shift_BTC = torch.gather(
        x_BTC,
        dim=1,
        index=time_shift_select_BT.unsqueeze(-1).expand(-1, -1, cm.d_model),
    )
    if fp16_shift:
        t_idx = torch.arange(T, device=in_BTC.device).unsqueeze(0)
        has_prev_BT1 = (time_shift_select_BT != t_idx).unsqueeze(-1)
        x_shift_BTC = torch.where(has_prev_BT1, x_shift_BTC.half().float(), x_shift_BTC)
    k_BTK = cm.W_k(torch.lerp(x_BTC, x_shift_BTC, cm.lerp_k))
    o_BTC = cm.W_v(torch.square(F.relu(k_BTK)))
    return in_BTC + o_BTC


def _worker_load_user_fp32(job):
    """Load full unbroken user revlog in PURE IEEE float32 (zero BF16 anywhere!)."""
    os.environ["EXPERTIUM_END_TO_START"] = "1"
    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.set_num_threads(1)

    uid, max_reviews, seed = job
    df = get_rwkv_data(DATA_PATH, uid)
    if max_reviews > 0 and len(df) > max_reviews:
        df = df.iloc[:max_reviews].copy()
    n_raw = len(df)
    if n_raw < 8:
        return None

    sample = create_sample(uid, df, [], torch.float32, torch.device("cpu"))
    batch = prepare([sample], seed=seed + uid)

    gl = sample.global_labels.float().numpy()
    is_query = gl[:, 6] > 0.5
    has_label = gl[:, 4] > 0.5
    n_rows = sample.length

    stream_uids, stream_counts = _reconstruct_stream_uids(batch, n_rows)
    inv_c, inv_n = stream_uids[0], stream_uids[2]
    n_c, n_n = stream_counts[0], stream_counts[2]
    ans_rows = np.nonzero(~is_query)[0].astype(np.int64)
    M = len(ans_rows)
    a_cards = inv_c[ans_rows]
    a_notes = inv_n[ans_rows]

    # Exact intervening gaps & label columns matching exp009_self_replace_lab.py verbatim
    last_m = np.full(n_c, -1, dtype=np.int64)
    prev_m = np.full(M, -1, dtype=np.int64)
    for m in range(M):
        c = a_cards[m]
        prev_m[m] = last_m[c]
        last_m[c] = m
    row_to_ans = np.full(n_rows, -1, dtype=np.int64)
    row_to_ans[ans_rows] = np.arange(M, dtype=np.int64)
    all_qry_rows = np.nonzero(is_query & has_label)[0].astype(np.int64)
    next_r = np.minimum(all_qry_rows + 1, n_rows - 1)
    m_next_all = row_to_ans[next_r]
    ok_pair = (all_qry_rows + 1 < n_rows) & (m_next_all >= 0) & (inv_c[all_qry_rows] == inv_c[next_r])
    mn_clip = np.clip(m_next_all, 0, max(M - 1, 0))
    m_prev_all = np.where(ok_pair, prev_m[mn_clip], -1)
    gaps_qry = np.where(m_prev_all >= 0, m_next_all - m_prev_all, 0).astype(np.int64)

    meta = {
        "uid": uid,
        "n_raw": n_raw,
        "n_rows": n_rows,
        "n_cards": n_c,
        "n_notes": n_n,
        "ans_rows": torch.from_numpy(ans_rows),
        "ans_card_uid": torch.from_numpy(a_cards.astype(np.int64)),
        "real_card_uid": torch.from_numpy(inv_c.astype(np.int64)),
        "ans_note_uid": torch.from_numpy(a_notes.astype(np.int64)),
        "real_note_uid": torch.from_numpy(inv_n.astype(np.int64)),
        "stream_uids": [torch.from_numpy(u.astype(np.int64)) for u in stream_uids],
        "stream_counts": stream_counts,
        "is_query_np": is_query,
        "all_qry_rows": torch.from_numpy(all_qry_rows),
        "gaps_qry": torch.from_numpy(gaps_qry),
        "q_rating": torch.from_numpy(np.clip(gl[all_qry_rows, 3] - 1, 0, 3).astype(np.int64)),
        "q_y": torch.from_numpy(gl[all_qry_rows, 2].astype(np.float32)),
    }
    return uid, batch, meta


@torch.no_grad()
def forward_arm_exact_rust(
    arm_name: str,
    model,
    extra_mod,
    batch,
    meta_gpu: dict,
    stream_maps: tuple,
    picard_k: int = 4,
    quantize_s8: bool = True,
    fp16_shift: bool = True,
):
    """Exact shipped Rust forward pass in PURE IEEE float32:
      - `quantize_s8=True`  : §8.4 per-row K=16 int8 WKV state on card:0 and note:0
      - `fp16_shift=True`   : §8.4 float16 shift & channel_shift storage on card:0 and note:0
      - `deck:0`, `preset:0`, `user:0`, `deck:1` stay PURE float32!
    """
    device = batch.start.device
    fg, fs, fp, ft = stream_maps
    batch_start = batch.start
    if model.zero_features_on:
        batch_start = batch_start.index_fill(
            -1, torch.tensor(model.zero_features, dtype=torch.long, device=device), 0.0
        )
    n_canon = batch_start.size(0)
    D = model.d_model

    ans_rows = meta_gpu["ans_rows"]
    ans_card_uid = meta_gpu["ans_card_uid"]
    real_card_uid = meta_gpu["real_card_uid"]
    ans_note_uid = meta_gpu["ans_note_uid"]
    real_note_uid = meta_gpu["real_note_uid"]
    real_tkey = meta_gpu["real_tkey"]
    virt_tkey = meta_gpu["virt_tkey"]
    max_tkey = meta_gpu["max_tkey"]
    empty_f = meta_gpu["empty_f"]
    empty_i = meta_gpu["empty_i"]

    def _run_layer0_rust(block, x_in_canon, stream_idx, real_uid, num_ent, writes):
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
            rb, kb, vb, wb, ab, kdb, gb, _ = _card0_pre_wkv_rust(tm, x_in, ts_bt, fp16_shift=fp16_shift)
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
            cb.index_copy_(0, ft[stream_idx], flat.index_select(0, fp[stream_idx]))
            return cb

        real_dict = {
            "r": _to_real(r_sp),
            "k": _to_real(k_sp),
            "v": _to_real(v_sp),
            "w": _to_real(w_sp, 1.0),
            "a": _to_real(a_sp),
            "kd": _to_real(kd_sp),
        }
        real_skip = torch.ones(n_canon, dtype=torch.bool, device=device)
        real_skip.index_copy_(0, ft[stream_idx], torch.cat(sk_sp, 0).index_select(0, fp[stream_idx]))
        real_dict["skip"] = real_skip
        del r_sp, k_sp, v_sp, w_sp, a_sp, kd_sp, sk_sp, real_skip

        if writes is None:
            virt_dict = None
            vuid = vtk = empty_i
        else:
            vr, vk, vv, vw, va, vkd, vuid, vtk = writes
            virt_dict = {"r": vr, "k": vk, "v": vv, "w": vw, "a": va, "kd": vkd}
            del vr, vk, vv, vw, va, vkd, writes

        real_wkv_out = _run_interleaved_wkv_lean_s8(
            real_dict, real_uid, real_tkey,
            virt_dict, vuid, vtk,
            num_entities=num_ent, max_time_key=max_tkey, quantize_s8=quantize_s8,
        )
        del real_dict, virt_dict
        bkt_wkv = real_wkv_out.index_select(0, fg[stream_idx]).split(fs[stream_idx])
        del real_wkv_out
        outs = []
        cm_stripped = getattr(block, "cmix_stripped", False)
        for (x_in, rb, kb, vb, gb, ts_bt, L), wsp in zip(pre_cache, bkt_wkv):
            x_tm = _card0_post_wkv(tm, x_in, wsp.view(-1, L, H, K_dim), rb, kb, vb, gb)
            if cm_stripped:
                x_out = x_tm
            else:
                x_out = _channel_mixer_rust(block.channel_mixer, x_tm, ts_bt, fp16_shift=fp16_shift)
            outs.append(x_out.reshape(-1, D))
        out_canon = x_in_canon.clone()
        out_canon.index_copy_(0, ft[stream_idx], torch.cat(outs, 0).index_select(0, fp[stream_idx]))
        return out_canon

    def _one_pass(prev_st, need_final: bool):
        x = model.features2card(batch_start)
        v0s = [[None] * len(splits) for splits in batch.sub_gather]
        h_c0 = h_sup = None
        has_writes = (prev_st is not None and arm_name == "arm1_v2_card_and_note")
        hs_ans = prev_st[0].index_select(0, ans_rows) if has_writes else None
        hc_ans = prev_st[1].index_select(0, ans_rows) if has_writes else None

        n_steps = len(model.layer_steps)
        for step_idx, (i, layer) in enumerate(model.layer_steps):
            blk = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
            if step_idx == 0:
                c_writes = None
                if has_writes:
                    vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, _ = extra_mod.card_writer(hs_ans, hc_ans, force_zero_gate=False)
                    c_writes = (vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, ans_card_uid, virt_tkey)
                    del vr_c, vk_c, vv_c, vw_c, va_c, vkd_c
                x = _run_layer0_rust(blk, x, 0, real_card_uid, meta_gpu["n_cards"], c_writes)
                del c_writes
            elif step_idx == 2:
                n_writes = None
                if has_writes:
                    vr_n, vk_n, vv_n, vw_n, va_n, vkd_n, _ = extra_mod.note_writer(hs_ans, hc_ans, force_zero_gate=False)
                    n_writes = (vr_n, vk_n, vv_n, vw_n, va_n, vkd_n, ans_note_uid, virt_tkey)
                    del vr_n, vk_n, vv_n, vw_n, va_n, vkd_n, hs_ans, hc_ans
                x = _run_layer0_rust(blk, x, 2, real_note_uid, meta_gpu["n_notes"], n_writes)
                del n_writes
            else:
                outs = []
                for s, xs in enumerate(x.index_select(0, fg[i]).split(fs[i])):
                    L = batch.sub_gather_lens[i][s]
                    xin = xs.view(-1, L, D)
                    v0in = torch.empty_like(xin) if layer == 0 else v0s[i][s]
                    xo, v0s[i][s] = blk.forward(
                        xin, v0in,
                        batch.time_shift_selects[i][s].view(-1, L),
                        batch.skips[i][s].view(-1, L),
                    )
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
def _block_single_step_rust(
    block, x_in_1C, v0_in_1C, layer_idx, S_HKK, prev_x_tm_C, prev_x_cm_C, has_prev, is_skip, fp16_shift: bool
):
    """Exact 1-row FP32 step matching §7.2/§7.3 + §8.4 fp16 shift persistence."""
    tm = block.time_mixer
    H, K, C = tm.H, tm.K, tm.d_model

    x_1C = tm.layer_norm(x_in_1C)
    x_shift_1C = prev_x_tm_C.unsqueeze(0) if has_prev else x_1C
    lerp_w = tm.rkvdag_lerp[:, 0, 0, :]
    rkvdag = torch.lerp(x_1C, x_shift_1C, lerp_w)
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

    out_1HK, next_S_1HKK = single_timestep(
        r_HK.unsqueeze(0), k_HK.unsqueeze(0), v_HK.unsqueeze(0),
        w_HK.unsqueeze(0), a_HK.unsqueeze(0), kd_HK.unsqueeze(0),
        S_HKK.unsqueeze(0),
    )
    out_HK = out_1HK.squeeze(0)
    new_S_HKK = S_HKK if is_skip else next_S_1HKK.squeeze(0)

    out_1C = tm.out_group_norm(out_HK.reshape(1, C))
    bonus_prod = r_HK * tm.bonus[0, 0] * k_HK
    bonus_1C = (bonus_prod.sum(dim=-1, keepdim=True) * v_HK).reshape(1, C)
    x_tm_1C = x_in_1C + tm.W_o((out_1C + bonus_1C) * g_C.unsqueeze(0))

    if is_skip:
        new_prev_tm = prev_x_tm_C
    else:
        tm_store = x_1C.squeeze(0)
        new_prev_tm = tm_store.half().float() if fp16_shift else tm_store

    if getattr(block, "cmix_stripped", False):
        return x_tm_1C, v0_out_1C, new_S_HKK, new_prev_tm, prev_x_cm_C

    cm = block.channel_mixer
    xc_1C = cm.layer_norm(x_tm_1C)
    xc_shift_1C = prev_x_cm_C.unsqueeze(0) if has_prev else xc_1C
    kc = cm.W_k(torch.lerp(xc_1C, xc_shift_1C, cm.lerp_k[0, 0]))
    oc = cm.W_v(torch.square(F.relu(kc)))
    x_out_1C = x_tm_1C + oc
    if is_skip:
        new_prev_cm = prev_x_cm_C
    else:
        cm_store = xc_1C.squeeze(0)
        new_prev_cm = cm_store.half().float() if fp16_shift else cm_store
    return x_out_1C, v0_out_1C, new_S_HKK, new_prev_tm, new_prev_cm


@torch.no_grad()
def run_online_rust_sequential(
    model, extra_mod, batch, meta: dict, quantize_s8: bool = True, fp16_shift: bool = True, device=None
):
    """True 1-row-at-a-time online sequential FP32 Rust reference (zero Picard!)."""
    if device is None:
        device = next(model.parameters()).device
    D = model.d_model
    bs = batch.start.to(device=device, dtype=torch.float32)
    if model.zero_features_on:
        bs = bs.index_fill(-1, torch.tensor(model.zero_features, dtype=torch.long, device=device), 0.0)
    x_emb = model.features2card(bs)
    n_rows = bs.size(0)
    is_query_np = meta["is_query_np"]
    stream_uids = [u.numpy() for u in meta["stream_uids"]]
    stream_counts = meta["stream_counts"]

    blocks = [
        (i, l, getattr(getattr(model.rwkv_modules, str(i)).blocks, str(l)))
        for (i, l) in model.layer_steps
    ]
    n_steps = len(blocks)
    S_dict = {}
    tm_prev = {}
    cm_prev = {}
    seen = {}
    for (i, l, _) in blocks:
        ne = stream_counts[i]
        S_dict[(i, l)] = torch.zeros((ne, 4, 16, 16), device=device, dtype=torch.float32)
        tm_prev[(i, l)] = torch.zeros((ne, D), device=device, dtype=torch.float32)
        cm_prev[(i, l)] = torch.zeros((ne, D), device=device, dtype=torch.float32)
        seen[(i, l)] = np.zeros(ne, dtype=bool)

    x_finals = torch.empty((n_rows, D), device=device, dtype=torch.float32)
    t_q = 0.0
    t_u = 0.0
    n_q = 0
    n_u = 0

    for t in range(n_rows):
        is_skip = bool(is_query_np[t])
        t0 = time.perf_counter()
        x = x_emb[t : t + 1]
        v0s = {}
        h_c0 = h_sup = None
        for step_idx, (i, l, blk) in enumerate(blocks):
            e = int(stream_uids[i][t])
            is_cn = (i in (0, 2))
            x, v0s[i], new_S, new_tm, new_cm = _block_single_step_rust(
                blk, x, v0s.get(i), l,
                S_dict[(i, l)][e], tm_prev[(i, l)][e], cm_prev[(i, l)][e],
                bool(seen[(i, l)][e]), is_skip,
                fp16_shift=(fp16_shift and is_cn),
            )
            if not is_skip:
                if extra_mod is None and quantize_s8 and is_cn:
                    new_S = _quant_per_row_s8_torch(new_S)
                S_dict[(i, l)][e] = new_S
                tm_prev[(i, l)][e] = new_tm
                cm_prev[(i, l)][e] = new_cm
                seen[(i, l)][e] = True
            if step_idx == 0:
                h_c0 = x
            elif step_idx == n_steps - 2:
                h_sup = x
        x_finals[t : t + 1] = x

        if (not is_skip) and extra_mod is not None:
            for stream_i, writer in ((0, extra_mod.card_writer), (2, extra_mod.note_writer)):
                e = int(stream_uids[stream_i][t])
                vr, vk, vv, vw, va, vkd, _ = writer(h_sup, h_c0, force_zero_gate=False)
                _, S_after = single_timestep(vr, vk, vv, vw, va, vkd, S_dict[(stream_i, 0)][e].unsqueeze(0))
                S_after = S_after.squeeze(0)
                if quantize_s8:
                    S_after = _quant_per_row_s8_torch(S_after)
                S_dict[(stream_i, 0)][e] = S_after

        dt = time.perf_counter() - t0
        if is_skip:
            t_q += dt
            n_q += 1
        else:
            t_u += dt
            n_u += 1

    logits = instant_head_logits(model, x_finals.view(1, n_rows, D))
    timing = {
        "n_query": n_q,
        "n_update": n_u,
        "query_us": 1e6 * t_q / max(1, n_q),
        "update_us": 1e6 * t_u / max(1, n_u),
        "pair_us": 1e6 * (t_q / max(1, n_q) + t_u / max(1, n_u)),
    }
    return logits, timing


def _score_user_logits(logits_gpu: torch.Tensor, meta: dict) -> dict:
    """Exact scoring matching exp009_self_replace_lab.py:972-997 verbatim."""
    device = logits_gpu.device
    flat_l = logits_gpu.float().reshape(-1, 4)
    all_qry = meta["all_qry_rows"].to(device)
    sel_l = flat_l.index_select(0, all_qry)
    qr = meta["q_rating"].to(device)
    qy = meta["q_y"].to(device)
    gq = meta["gaps_qry"].to(device)

    ce_sum = float(F.cross_entropy(sel_l, qr, reduction="sum").item())
    pr = torch.clamp(1.0 - F.softmax(sel_l, dim=-1)[:, 0], min=1e-5, max=1.0 - 1e-5)
    bce_v = F.binary_cross_entropy(pr, qy, reduction="none")
    bce_sum = float(bce_v.sum().item())

    gaps = {}
    for gname, lo, hi in GAP_BINS:
        gm = (gq >= lo) & (gq < hi)
        gn = int(gm.sum().item())
        gaps[gname] = {"n": gn, "bce": float(bce_v[gm].sum().item()) if gn > 0 else 0.0}

    ys_np = meta["q_y"].numpy()
    yp_np = pr.cpu().numpy()
    q_tot = int(len(ys_np))
    auc = float(roc_auc_score(ys_np, yp_np)) if (q_tot > 0 and ys_np.min() < ys_np.max()) else None
    return {
        "user_id": int(meta["uid"]),
        "raw_reviews": int(meta["n_raw"]),
        "n_imm": q_tot,
        "bce_sum": bce_sum,
        "ce_sum": ce_sum,
        "auc": auc,
        "gaps": gaps,
    }


def _prep_meta_gpu(meta: dict, device) -> dict:
    n_canon = meta["n_rows"]
    ans_rows = meta["ans_rows"].to(device)
    return {
        "n_cards": meta["n_cards"],
        "n_notes": meta["n_notes"],
        "ans_rows": ans_rows,
        "ans_card_uid": meta["ans_card_uid"].to(device),
        "real_card_uid": meta["real_card_uid"].to(device),
        "ans_note_uid": meta["ans_note_uid"].to(device),
        "real_note_uid": meta["real_note_uid"].to(device),
        "real_tkey": 2 * torch.arange(n_canon, device=device, dtype=torch.long),
        "virt_tkey": 2 * ans_rows + 1,
        "max_tkey": 2 * n_canon,
        "empty_f": torch.empty((0, 4, 16), device=device, dtype=torch.float32),
        "empty_i": torch.empty((0,), device=device, dtype=torch.long),
    }


@torch.no_grad()
def run_self_checks_and_cpu_bench(models: dict, fresh_uids: list[int], device):
    """Part 1: Multi-user true online sequential FP32 parity (3 unseen fresh users, 1,000 rows each)
    for f32_fp32, f32_s8, and w8_s8 (including §8.4 fp16 shift/channel-shift!).
    Part 2: Real single-threaded CPU batch=1 latency benchmark (`ctl` vs `champ`, FP32).
    """
    print("=== SELF-CHECK 1: MULTI-USER EXACT FP32 ONLINE SEQUENTIAL RUST PARITY ===")
    parity_res = {}
    for uid in fresh_uids:
        _, b_cpu, meta = _worker_load_user_fp32((uid, 500, 2025))  # 500 reviews = 1,000 rows
        b_gpu = b_cpu.to(device)
        m_gpu = _prep_meta_gpu(meta, device)
        smaps = reanchor_stream_maps(b_gpu, meta["n_rows"], device)
        row = {"uid": uid, "n_rows": meta["n_rows"]}
        for cfg_name, q_s8, f16_sh in [
            ("champ_f32_fp32", False, False),
            ("champ_f32_s8", True, True),
            ("champ_w8_s8", True, True),
            ("ctl_w8_s8", True, True),
        ]:
            arm_name, mdl, ext = models[cfg_name]
            lg_par = forward_arm_exact_rust(
                arm_name, mdl, ext, b_gpu, m_gpu, smaps, picard_k=4, quantize_s8=q_s8, fp16_shift=f16_sh
            )
            lg_onl, _ = run_online_rust_sequential(
                mdl, ext, b_cpu, meta, quantize_s8=q_s8, fp16_shift=f16_sh, device=device
            )
            diff = (lg_par.float() - lg_onl.float()).abs()
            sc_par = _score_user_logits(lg_par, meta)
            sc_onl = _score_user_logits(lg_onl, meta)
            bce_par = sc_par["bce_sum"] / max(1, sc_par["n_imm"])
            bce_onl = sc_onl["bce_sum"] / max(1, sc_onl["n_imm"])
            row[cfg_name] = {
                "max_diff": float(diff.max().item()),
                "mean_diff": float(diff.mean().item()),
                "bce_par": bce_par,
                "bce_onl": bce_onl,
                "bce_abs_diff": abs(bce_par - bce_onl),
            }
        print(
            f"  uid={uid} ({meta['n_rows']} rows) | "
            f"f32_fp32 mean={row['champ_f32_fp32']['mean_diff']:.2e} dBCE={row['champ_f32_fp32']['bce_abs_diff']:.2e} | "
            f"f32_s8 mean={row['champ_f32_s8']['mean_diff']:.2e} dBCE={row['champ_f32_s8']['bce_abs_diff']:.2e} | "
            f"w8_s8 mean={row['champ_w8_s8']['mean_diff']:.2e} dBCE={row['champ_w8_s8']['bce_abs_diff']:.2e} | "
            f"ctl_w8_s8 mean={row['ctl_w8_s8']['mean_diff']:.2e} dBCE={row['ctl_w8_s8']['bce_abs_diff']:.2e}",
            flush=True,
        )
        assert row["champ_f32_fp32"]["mean_diff"] < 1e-5, row
        assert row["champ_f32_fp32"]["bce_abs_diff"] < 1e-5, row
        assert row["champ_f32_s8"]["bce_abs_diff"] < 3e-4, row
        assert row["champ_w8_s8"]["bce_abs_diff"] < 3e-4, row
        assert row["ctl_w8_s8"]["bce_abs_diff"] < 3e-4, row
        parity_res[str(uid)] = row

    print("\n=== SELF-CHECK 2: SINGLE-THREADED CPU BATCH=1 LATENCY BENCHMARK (EXACT FP32 + s8) ===", flush=True)
    torch.set_num_threads(1)
    _, b_cpu, meta = _worker_load_user_fp32((fresh_uids[0], 500, 2025))
    ctl_cpu = copy.deepcopy(models["ctl_f32_s8"][1]).cpu().float().eval()
    ch_cpu = copy.deepcopy(models["champ_f32_s8"][1]).cpu().float().eval()
    ex_cpu = copy.deepcopy(models["champ_f32_s8"][2]).cpu().float().eval()
    # Warm-up 50 reviews
    _, b_warm, m_warm = _worker_load_user_fp32((fresh_uids[0], 50, 2025))
    run_online_rust_sequential(ctl_cpu, None, b_warm, m_warm, quantize_s8=True, fp16_shift=True, device=torch.device("cpu"))
    run_online_rust_sequential(ch_cpu, ex_cpu, b_warm, m_warm, quantize_s8=True, fp16_shift=True, device=torch.device("cpu"))
    # Timed 500 reviews (1,000 rows: 500 query + 500 update)
    _, t_ctl = run_online_rust_sequential(ctl_cpu, None, b_cpu, meta, quantize_s8=True, fp16_shift=True, device=torch.device("cpu"))
    _, t_ch = run_online_rust_sequential(ch_cpu, ex_cpu, b_cpu, meta, quantize_s8=True, fp16_shift=True, device=torch.device("cpu"))
    cpu_bench = {
        "uid": fresh_uids[0],
        "threads": 1,
        "ctl": t_ctl,
        "champ": t_ch,
        "overhead_pct": {
            "query_row": 100.0 * (t_ch["query_us"] - t_ctl["query_us"]) / t_ctl["query_us"],
            "update_row": 100.0 * (t_ch["update_us"] - t_ctl["update_us"]) / t_ctl["update_us"],
            "query_plus_update": 100.0 * (t_ch["pair_us"] - t_ctl["pair_us"]) / t_ctl["pair_us"],
        },
    }
    print(
        f"  CPU 1-thread FP32 (500 rev = 1,000 rows, PyTorch eager):\n"
        f"    Query row  (skip=1): ctl={t_ctl['query_us']:.1f} us | champ={t_ch['query_us']:.1f} us ({cpu_bench['overhead_pct']['query_row']:+.1f}%)\n"
        f"    Update row (skip=0): ctl={t_ctl['update_us']:.1f} us | champ={t_ch['update_us']:.1f} us ({cpu_bench['overhead_pct']['update_row']:+.1f}%)\n"
        f"    1 Qry + 1 Upd pair : ctl={t_ctl['pair_us']:.1f} us | champ={t_ch['pair_us']:.1f} us ({cpu_bench['overhead_pct']['query_plus_update']:+.1f}%)",
        flush=True,
    )
    print("\n=== SELF-CHECK 3: SINGLE LARGEST USER IN eval_732 (uid=4625, 920k REVIEWS) PURE FP32 VRAM + BCE SANITY ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    _, b_big, m_big = _worker_load_user_fp32((4625, 0, 2025))
    b_bg = b_big.to(device)
    m_bg = _prep_meta_gpu(m_big, device)
    sm_bg = reanchor_stream_maps(b_bg, m_big["n_rows"], device)
    lg_c0 = forward_arm_exact_rust("arm0_ctl", models["ctl_w8_s8"][1], None, b_bg, m_bg, sm_bg, picard_k=1, quantize_s8=True, fp16_shift=True)
    r_c0 = _score_user_logits(lg_c0, m_big)
    del lg_c0
    lg_ch = forward_arm_exact_rust("arm1_v2_card_and_note", models["champ_w8_s8"][1], models["champ_w8_s8"][2], b_bg, m_bg, sm_bg, picard_k=4, quantize_s8=True, fp16_shift=True)
    r_ch = _score_user_logits(lg_ch, m_big)
    del lg_ch, b_bg, m_bg, sm_bg
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    torch.cuda.empty_cache()
    b0 = r_c0["bce_sum"] / r_c0["n_imm"]
    b1 = r_ch["bce_sum"] / r_ch["n_imm"]
    print(f"  uid=4625 ({m_big['n_raw']:,} rev, {r_c0['n_imm']:,} imm) | peak_VRAM={peak_gb:.2f} GiB | w8+s8 ctl={b0:.6f} champ={b1:.6f} ({100*(b1-b0)/b0:+.4f}%) | auc={r_ch['auc']:.5f}", flush=True)
    assert 0.20 < b0 < 0.30 and 0.20 < b1 < 0.30, (b0, b1)
    assert r_ch["auc"] is not None and r_ch["auc"] > 0.70, r_ch["auc"]
    return parity_res, cpu_bench


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR_DEFAULT)
    ap.add_argument("--ctl-ckpt", default=f"{OUT_DIR_DEFAULT}/arm0_ctl_s2025.pth")
    ap.add_argument("--champ-ckpt", default=f"{OUT_DIR_DEFAULT}/arm1_v2_card_and_note_s2025.pth")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--self-check-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    pools = load_pools()
    eval_732 = pools["eval_732"]
    eval_464_set = set(pools["eval_464"])
    fresh_268 = [u for u in eval_732 if u not in eval_464_set]
    fresh_3 = fresh_268[:3]

    # Build TRUE FP32 models (master weights ONLY — zero BF16 downcast!)
    ctl_f32, _, _ = build_arm_models("arm0_ctl", DEFAULT_CKPT, device)
    sd0 = torch.load(args.ctl_ckpt, map_location="cpu", weights_only=False)
    ctl_f32.load_state_dict(sd0["master"])
    ctl_f32 = ctl_f32.float().eval()

    ch_f32, _, ex_f32 = build_arm_models("arm1_v2_card_and_note", DEFAULT_CKPT, device)
    sdc = torch.load(args.champ_ckpt, map_location="cpu", weights_only=False)
    ch_f32.load_state_dict(sdc["master"])
    ex_f32.load_state_dict(sdc["extra_mod"])
    ch_f32 = ch_f32.float().eval()
    ex_f32 = ex_f32.float().eval()

    # Build EXACT §4.2 w8-pc quantized copies (EVERY 2D .weight in trunk AND BOTH writers!)
    ctl_w8 = copy.deepcopy(ctl_f32)
    n_t0, n_p0 = apply_w8_pc_inplace(ctl_w8)

    ch_w8 = copy.deepcopy(ch_f32)
    ex_w8 = copy.deepcopy(ex_f32)
    n_tc, n_pc = apply_w8_pc_inplace(ch_w8)
    n_te, n_pe = apply_w8_pc_inplace(ex_w8)
    print(
        f"Loaded EXACT §4.2 w8-pc weights: ctl trunk={n_t0} tensors ({n_p0:,} params) | "
        f"champ trunk={n_tc} tensors ({n_pc:,} params) + writers={n_te} tensors ({n_pe:,} params)",
        flush=True,
    )
    assert n_te == 12 and n_pe == 83968, f"Expected 12 writer 2D weights (83,968 params), got {n_te} ({n_pe})"

    models = {
        "ctl_f32_fp32": ("arm0_ctl", ctl_f32, None),
        "champ_f32_fp32": ("arm1_v2_card_and_note", ch_f32, ex_f32),
        "ctl_f32_s8": ("arm0_ctl", ctl_f32, None),
        "champ_f32_s8": ("arm1_v2_card_and_note", ch_f32, ex_f32),
        "ctl_w8_s8": ("arm0_ctl", ctl_w8, None),
        "champ_w8_s8": ("arm1_v2_card_and_note", ch_w8, ex_w8),
    }
    cfg_flags = {
        "ctl_f32_fp32": (False, False),
        "champ_f32_fp32": (False, False),
        "ctl_f32_s8": (True, True),
        "champ_f32_s8": (True, True),
        "ctl_w8_s8": (True, True),
        "champ_w8_s8": (True, True),
    }

    parity_res, cpu_bench = run_self_checks_and_cpu_bench(models, fresh_3, device)
    if args.self_check_only:
        print("=== SELF-CHECK ONLY MODE COMPLETE ===", flush=True)
        return

    print(f"\n=== SCORING ALL 6 EXACT RUST FP32/w8/s8 CONFIGS ON ALL {len(eval_732)} UNSEEN USERS ===", flush=True)
    jsonl_paths = {
        k: out_dir / f"eval_eval_732_exact_rust_{k}.jsonl" for k in models
    }
    records = {k: {} for k in models}
    # Resume support if interrupted
    done_uids = set(eval_732)
    for k, jp in jsonl_paths.items():
        if jp.exists():
            for line in jp.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    records[k][int(r["user_id"])] = r
        done_uids &= set(records[k].keys())
    todo_uids = [u for u in eval_732 if u not in done_uids]
    print(f"Resumed {len(done_uids)} users, {len(todo_uids)} remaining.", flush=True)

    fhs = {k: open(jp, "a", encoding="utf-8") for k, jp in jsonl_paths.items()}
    t0 = time.perf_counter()
    tot_raw = 0
    try:
        if todo_uids:
            jobs = [(u, 0, 2025) for u in todo_uids]
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
                for idx, item in enumerate(prefetch_map(ex, _worker_load_user_fp32, jobs, depth=max(4, args.workers)), 1):
                    if item is None:
                        continue
                    uid, b_cpu, meta = item
                    if meta["n_rows"] > 150_000:
                        torch.cuda.empty_cache()
                    b_gpu = b_cpu.to(device)
                    m_gpu = _prep_meta_gpu(meta, device)
                    smaps = reanchor_stream_maps(b_gpu, meta["n_rows"], device)

                    for k, (arm_name, mdl, ext) in models.items():
                        if uid in records[k]:
                            continue
                        q_s8, f16_sh = cfg_flags[k]
                        lg = forward_arm_exact_rust(
                            arm_name, mdl, ext, b_gpu, m_gpu, smaps,
                            picard_k=4, quantize_s8=q_s8, fp16_shift=f16_sh,
                        )
                        rec = _score_user_logits(lg, meta)
                        del lg
                        records[k][uid] = rec
                        fhs[k].write(json.dumps(rec) + "\n")
                        fhs[k].flush()

                    tot_raw += meta["n_raw"]
                    del b_gpu, m_gpu, smaps
                    if meta["n_rows"] > 150_000:
                        torch.cuda.empty_cache()
                    if idx % 50 == 0 or idx == len(todo_uids):
                        dt = time.perf_counter() - t0
                        c0 = sum(r["bce_sum"] for r in records["ctl_w8_s8"].values()) / max(1, sum(r["n_imm"] for r in records["ctl_w8_s8"].values()))
                        c1 = sum(r["bce_sum"] for r in records["champ_w8_s8"].values()) / max(1, sum(r["n_imm"] for r in records["champ_w8_s8"].values()))
                        d_pct = 100.0 * (c1 - c0) / c0
                        print(
                            f"  [ExactRust {len(done_uids)+idx}/{len(eval_732)} | {tot_raw/max(dt,1e-6):,.0f} user-rev/s | {dt:.0f}s] "
                            f"w8+s8 ctl={c0:.6f} champ={c1:.6f} delta={d_pct:+.4f}%",
                            flush=True,
                        )
    finally:
        for fh in fhs.values():
            fh.close()

    elapsed_s = time.perf_counter() - t0
    sub_sets = {
        "eval_732_all": set(eval_732),
        "eval_464": eval_464_set,
        "fresh_268": set(fresh_268),
    }
    report = {
        "protocol": "Exact Shipped Anki Rust (§4.1 f32 / §4.2 w8-pc + §7 pure FP32 math + §8.4 fp16 shift/cmix-shift + per-row K=16 s8 card+note state)",
        "w8_quantized": {
            "ctl_trunk_tensors": n_t0, "ctl_trunk_params": n_p0,
            "champ_trunk_tensors": n_tc, "champ_trunk_params": n_pc,
            "champ_writer_tensors": n_te, "champ_writer_params": n_pe,
        },
        "online_parity_3users": parity_res,
        "cpu_batch1_bench": cpu_bench,
        "eval_elapsed_s": elapsed_s,
        "cohorts": {},
    }

    for sname, sset in sub_sets.items():
        sub = {k: [records[k][u] for u in sorted(sset)] for k in models}
        f32_fp32 = paired_bootstrap(sub["champ_f32_fp32"], sub["ctl_f32_fp32"])
        f32_s8 = paired_bootstrap(sub["champ_f32_s8"], sub["ctl_f32_s8"])
        w8_s8 = paired_bootstrap(sub["champ_w8_s8"], sub["ctl_w8_s8"])
        ctl_s8_cost = paired_bootstrap(sub["ctl_f32_s8"], sub["ctl_f32_fp32"])
        ch_s8_cost = paired_bootstrap(sub["champ_f32_s8"], sub["champ_f32_fp32"])
        ctl_w8s8_cost = paired_bootstrap(sub["ctl_w8_s8"], sub["ctl_f32_fp32"])
        ch_w8s8_cost = paired_bootstrap(sub["champ_w8_s8"], sub["champ_f32_fp32"])
        ret_f32_s8 = 100.0 * (f32_s8["rw_bce_pct"] / f32_fp32["rw_bce_pct"])
        ret_w8_s8 = 100.0 * (w8_s8["rw_bce_pct"] / f32_fp32["rw_bce_pct"])
        report["cohorts"][sname] = {
            "fp32_pure_champ_vs_ctl": f32_fp32,
            "f32_s8_fp16sh_champ_vs_ctl": f32_s8,
            "w8_s8_fp16sh_champ_vs_ctl": w8_s8,
            "ctl_f32_s8_vs_fp32": ctl_s8_cost,
            "champ_f32_s8_vs_fp32": ch_s8_cost,
            "ctl_w8_s8_vs_fp32": ctl_w8s8_cost,
            "champ_w8_s8_vs_fp32": ch_w8s8_cost,
            "retention_f32_s8_pct": ret_f32_s8,
            "retention_w8_s8_pct": ret_w8_s8,
        }
        print(f"\n=== {sname} (EXACT SHIPPED RUST: PURE FP32 + fp16-shift + per-row s8 + w8-pc) ===")
        print(f"  Pure FP32  (champ vs ctl): rw={f32_fp32['rw_bce_pct']:+.4f}% CI=[{f32_fp32['rw_bce_ci95'][0]:+.4f},{f32_fp32['rw_bce_ci95'][1]:+.4f}] | ua={f32_fp32['ua_bce_pct']:+.4f}% | ce={f32_fp32['rw_ce_pct']:+.4f}% | wins={f32_fp32['wins']}")
        print(f"  f32+s8+f16 (champ vs ctl): rw={f32_s8['rw_bce_pct']:+.4f}% CI=[{f32_s8['rw_bce_ci95'][0]:+.4f},{f32_s8['rw_bce_ci95'][1]:+.4f}] | ua={f32_s8['ua_bce_pct']:+.4f}% | ce={f32_s8['rw_ce_pct']:+.4f}% | wins={f32_s8['wins']} | RET={ret_f32_s8:.1f}%")
        print(f"  w8 +s8+f16 (champ vs ctl): rw={w8_s8['rw_bce_pct']:+.4f}% CI=[{w8_s8['rw_bce_ci95'][0]:+.4f},{w8_s8['rw_bce_ci95'][1]:+.4f}] | ua={w8_s8['ua_bce_pct']:+.4f}% | ce={w8_s8['rw_ce_pct']:+.4f}% | wins={w8_s8['wins']} | RET={ret_w8_s8:.1f}%")
        print(f"  s8+f16 cost vs FP32      : ctl={ctl_s8_cost['rw_bce_pct']:+.4f}% | champ={ch_s8_cost['rw_bce_pct']:+.4f}%")
        print(f"  w8+s8+f16 cost vs FP32   : ctl={ctl_w8s8_cost['rw_bce_pct']:+.4f}% | champ={ch_w8s8_cost['rw_bce_pct']:+.4f}%")
        print(f"  w8+s8 gaps (champ vs ctl): { {g: round(v['delta_pct'], 4) for g, v in w8_s8['by_intervening_gap'].items()} }")

    out_json = out_dir / "summary_full732_exact_rust_deploy.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved EXACT Rust deployment report to {out_json}", flush=True)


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
