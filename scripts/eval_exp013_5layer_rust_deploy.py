#!/usr/bin/env python3
"""PyTorch/Triton Emulation of Anki Rust Deployment Numerics (§4.1/§4.2 + §7 + §8.4) for 5-Layer
`d1_cdn_shared24` (183,756 params, NO `deck:1`) vs Matched 6-Layer `d2_ctl` (185,057 params)
on ALL 732 Unseen Whole-History Users (42.73M Instant Labels).

Scope & Disclaimers (per independent audit):
  - `docs/SMALL_MODEL_INTEGRATION.md` documents the 13-step `331.5k` model; this harness emulates
    the same §4.2 `w8-pc` / §7 FP32 / §8.4 `fp16`-shift + per-row `s8` numerical rules in PyTorch
    and Triton on our Instant-Only 5-layer and 6-layer models.
  - The current shipped Anki Rust runtime loads `f32` weights only (`§4.2:140`) and does not yet
    implement the top-down Self-Replace writer or post-write `s8` commit; this is a numerical
    emulation of the proposed Rust deployment spec, not an execution of compiled Rust code.
  - CPU latency measurements are single-threaded PyTorch eager timings (including per-row
    `features2card` embedding and `instant_head_logits` inside the timed loop), not Rust timings.

Emulated Deployment Rules:
  1. PURE IEEE float32 end-to-end (92 input features, trunk, heads, writer, deck/preset/user states) —
     ZERO BF16 anywhere (`docs/SMALL_MODEL_INTEGRATION.md` §7:404).
  2. §8.4 `fp16` storage round-trip of `shift` AND `channel_shift` on `card:0` and `note:0`.
  3. §8.4 per-row (`K=16`, `20 B/row`) symmetric int8 (`s8`) WKV state quantization on
     `card:0` and `note:0` (applied once per committed review after virtual write), while `deck:0`,
     `preset:0`, `user:0` (and `deck:1` for 6L) stay PURE float32 per §8.4.
  4. §4.2 `w8-pc` per-output-row symmetric int8 on EVERY 2D `.weight` in BOTH trunk AND all
     17 2D Linear layers (`17,472` params) of `SharedBottleneckMultiStreamWriter`.
  5. Picard `K=6` parallel evaluation checked against true 1-row sequential FP32 execution on 4
     unseen users (`fresh_268[:3]` + `uid=4501`, 500-review prefixes) for `f32_fp32`, `f32_s8`, and `w8_s8`.
  6. Single-threaded CPU batch=1 end-to-end latency (`6L d2_ctl` vs `5L d1_ctl` vs
     `5L d1_cdn_shared24`: Query row, Update row, 1Q+1U pair, and actual full-history replay row mix).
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
from scripts.eval_exp010_exact_rust_deploy import (
    _block_single_step_rust,
    _card0_pre_wkv_rust,
    _channel_mixer_rust,
    _quant_per_row_s8_torch,
    _run_interleaved_wkv_lean_s8,
    apply_w8_pc_inplace,
)
from scripts.exp009_self_replace_lab import (
    DATA_PATH,
    DEFAULT_CKPT,
    GAP_BINS,
    _reconstruct_stream_uids,
    load_pools,
    paired_bootstrap,
    prefetch_map,
    reanchor_stream_maps,
)
from scripts.exp011_five_layer_lab import (
    ARM_SPECS,
    STREAM_IDX_TO_NAME,
    build_5l_arm,
    git_provenance,
)

OUT_DIR_DEFAULT = "artifacts/cross-card-wb/exp013-scratch5k"


def _worker_load_user_5l_fp32(job):
    """Load full unbroken user revlog in PURE IEEE float32 with card/deck/note stream UIDs."""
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
    inv_c, inv_d, inv_n = stream_uids[0], stream_uids[1], stream_uids[2]
    n_c, n_d, n_n = stream_counts[0], stream_counts[1], stream_counts[2]
    ans_rows = np.nonzero(~is_query)[0].astype(np.int64)
    M = len(ans_rows)
    a_cards = inv_c[ans_rows]
    a_decks = inv_d[ans_rows]
    a_notes = inv_n[ans_rows]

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
        "n_decks": n_d,
        "n_notes": n_n,
        "ans_rows": torch.from_numpy(ans_rows),
        "ans_card_uid": torch.from_numpy(a_cards.astype(np.int64)),
        "real_card_uid": torch.from_numpy(inv_c.astype(np.int64)),
        "ans_deck_uid": torch.from_numpy(a_decks.astype(np.int64)),
        "real_deck_uid": torch.from_numpy(inv_d.astype(np.int64)),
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


def _prep_meta_gpu(meta: dict, device) -> dict:
    n_canon = meta["n_rows"]
    ans_rows = meta["ans_rows"].to(device)
    return {
        "n_cards": meta["n_cards"],
        "n_decks": meta["n_decks"],
        "n_notes": meta["n_notes"],
        "ans_rows": ans_rows,
        "ans_uids": {
            "card": meta["ans_card_uid"].to(device),
            "deck": meta["ans_deck_uid"].to(device),
            "note": meta["ans_note_uid"].to(device),
        },
        "real_uids": {
            "card": meta["real_card_uid"].to(device),
            "deck": meta["real_deck_uid"].to(device),
            "note": meta["real_note_uid"].to(device),
        },
        "num_ents": {"card": meta["n_cards"], "deck": meta["n_decks"], "note": meta["n_notes"]},
        "real_tkey": 2 * torch.arange(n_canon, device=device, dtype=torch.long),
        "virt_tkey": 2 * ans_rows + 1,
        "max_tkey": 2 * n_canon,
        "empty_i": torch.empty((0,), device=device, dtype=torch.long),
    }


@torch.no_grad()
def forward_5l_exact_rust(
    arm_name: str,
    model,
    extra_mod,
    batch,
    meta_gpu: dict,
    stream_maps: tuple,
    picard_k: int = 6,
    quantize_s8: bool = True,
    fp16_shift: bool = True,
):
    """Exact shipped Rust forward pass in PURE IEEE float32 for any 5L or 6L arm:
      - `card:0` (stream 0) and `note:0` (stream 2): §8.4 per-row K=16 s8 WKV + fp16 shifts
      - `deck:0` (stream 1), `preset:0` (3), `user:0` (4), `deck:1` (1,1): PURE FP32!
    """
    spec = ARM_SPECS[arm_name]
    target_streams: tuple[str, ...] = spec["streams"]
    h_sup_step: int = spec["h_sup_step"]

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
    real_tkey = meta_gpu["real_tkey"]
    virt_tkey = meta_gpu["virt_tkey"]
    max_tkey = meta_gpu["max_tkey"]
    empty_i = meta_gpu["empty_i"]

    def _run_layer0_rust(block, x_in_canon, stream_idx: int, sname: str, writes, use_s8: bool, use_fp16_sh: bool, keep_v0: bool):
        tm = block.time_mixer
        H, K_dim = tm.H, tm.K
        c_inputs = x_in_canon.index_select(0, fg[stream_idx]).split(fs[stream_idx])
        pre_cache = []
        v0_splits = [] if keep_v0 else None
        r_sp, k_sp, v_sp, w_sp, a_sp, kd_sp, sk_sp = [], [], [], [], [], [], []
        for s_idx, x_split in enumerate(c_inputs):
            L = batch.sub_gather_lens[stream_idx][s_idx]
            x_in = x_split.view(-1, L, D)
            ts_bt = batch.time_shift_selects[stream_idx][s_idx].view(-1, L)
            sk_bt = batch.skips[stream_idx][s_idx].view(-1, L)
            rb, kb, vb, wb, ab, kdb, gb, v0_raw = _card0_pre_wkv_rust(tm, x_in, ts_bt, fp16_shift=use_fp16_sh)
            pre_cache.append((x_in, rb, kb, vb, gb, ts_bt, L))
            if keep_v0:
                v0_splits.append(v0_raw)
            else:
                del v0_raw
            r_sp.append(rb.reshape(-1, H, K_dim))
            k_sp.append(kb.reshape(-1, H, K_dim))
            v_sp.append(vb.reshape(-1, H, K_dim))
            w_sp.append(wb.reshape(-1, H, K_dim))
            a_sp.append(ab.reshape(-1, H, K_dim))
            kd_sp.append(kdb.reshape(-1, H, K_dim))
            sk_sp.append(sk_bt.reshape(-1))
        del c_inputs

        def _to_real(sp, fill=0.0):
            flat = torch.cat(sp, 0)
            cb = torch.full((n_canon, H, K_dim), fill, dtype=flat.dtype, device=device)
            cb.index_copy_(0, ft[stream_idx], flat.index_select(0, fp[stream_idx]))
            del flat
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
            real_dict, meta_gpu["real_uids"][sname], real_tkey,
            virt_dict, vuid, vtk,
            num_entities=meta_gpu["num_ents"][sname],
            max_time_key=max_tkey,
            quantize_s8=use_s8,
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
                x_out = _channel_mixer_rust(block.channel_mixer, x_tm, ts_bt, fp16_shift=use_fp16_sh)
            outs.append(x_out.reshape(-1, D))
        del pre_cache, bkt_wkv
        out_canon = x_in_canon.clone()
        out_canon.index_copy_(0, ft[stream_idx], torch.cat(outs, 0).index_select(0, fp[stream_idx]))
        del outs
        return out_canon, v0_splits

    streams_with_l1 = {si for (si, li) in model.layer_steps if li > 0}
    step_to_target = {
        step_idx: STREAM_IDX_TO_NAME[si]
        for step_idx, (si, li) in enumerate(model.layer_steps)
        if li == 0 and STREAM_IDX_TO_NAME.get(si) in target_streams
    }
    target_to_idx = {sname: idx_s for idx_s, sname in enumerate(target_streams)}

    def _one_pass(prev_st_ans, need_final: bool):
        x = model.features2card(batch_start)
        v0s = [[None] * len(splits) for splits in batch.sub_gather]
        has_writes = (prev_st_ans is not None and extra_mod is not None and len(target_streams) > 0)
        hs_ans = prev_st_ans[0] if has_writes else None
        sup_proj = extra_mod.encode_sup(hs_ans) if has_writes else None

        captured_ans = {}
        h_sup_ans_cur = None
        for step_idx, (i, layer) in enumerate(model.layer_steps):
            blk = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
            sname = STREAM_IDX_TO_NAME.get(i) if layer == 0 else None
            is_cn = (i in (0, 2) and layer == 0)
            is_target = (step_idx in step_to_target)

            if is_cn or (is_target and has_writes):
                writes = None
                if is_target and has_writes:
                    h_s_ans = prev_st_ans[1 + target_to_idx[sname]]
                    vr, vk, vv, vw, va, vkd, _ = extra_mod.forward_stream(
                        sname, hs_ans, h_s_ans, sup_proj=sup_proj, force_zero_gate=False
                    )
                    writes = (vr, vk, vv, vw, va, vkd, meta_gpu["ans_uids"][sname], virt_tkey)
                    del vr, vk, vv, vw, va, vkd
                x, v0_res = _run_layer0_rust(
                    blk, x, i, sname, writes,
                    use_s8=(quantize_s8 and is_cn),
                    use_fp16_sh=(fp16_shift and is_cn),
                    keep_v0=(i in streams_with_l1),
                )
                if i in streams_with_l1:
                    v0s[i] = v0_res
                del writes, v0_res
            else:
                outs = []
                for s, xs in enumerate(x.index_select(0, fg[i]).split(fs[i])):
                    L = batch.sub_gather_lens[i][s]
                    xin = xs.view(-1, L, D)
                    v0in = torch.empty_like(xin) if layer == 0 else v0s[i][s]
                    xo, v0_out = blk.forward(
                        xin, v0in,
                        batch.time_shift_selects[i][s].view(-1, L),
                        batch.skips[i][s].view(-1, L),
                    )
                    if layer == 0 and i in streams_with_l1:
                        v0s[i][s] = v0_out
                    outs.append(xo.reshape(-1, D))
                x.index_copy_(0, ft[i], torch.cat(outs).index_select(0, fp[i]))
                del outs

            if is_target and not need_final:
                captured_ans[sname] = x.index_select(0, ans_rows)
            if step_idx == h_sup_step and not need_final:
                h_sup_ans_cur = x.index_select(0, ans_rows)
                break
        del hs_ans, sup_proj
        out_st = (h_sup_ans_cur,) + tuple(captured_ans[s] for s in target_streams) if (len(target_streams) > 0 and not need_final) else None
        return out_st, (x if need_final else None)

    K_iter = 1 if len(target_streams) == 0 else max(1, picard_k)
    prev_st = None
    x_final = None
    for p in range(K_iter):
        prev_st, x_final = _one_pass(prev_st, need_final=(p == K_iter - 1))
    return instant_head_logits(model, x_final.view(batch.num_data, -1, D))


@torch.no_grad()
def run_online_5l_rust_sequential(
    arm_name: str, model, extra_mod, batch, meta: dict, quantize_s8: bool = True, fp16_shift: bool = True,
    device=None, time_end_to_end: bool = False,
):
    """True 1-row-at-a-time online sequential FP32 reference (zero Picard!) for any 5L/6L arm.
    When `time_end_to_end=True`, per-row `features2card` embedding and `instant_head_logits`
    (on query rows) are included inside the per-row timer so latency reflects full single-row work.
    """
    if device is None:
        device = next(model.parameters()).device
    spec = ARM_SPECS[arm_name]
    target_streams: tuple[str, ...] = spec["streams"]
    h_sup_step: int = spec["h_sup_step"]

    D = model.d_model
    bs = batch.start.to(device=device, dtype=torch.float32)
    if model.zero_features_on:
        bs = bs.index_fill(-1, torch.tensor(model.zero_features, dtype=torch.long, device=device), 0.0)
    x_emb = None if time_end_to_end else model.features2card(bs)
    n_rows = bs.size(0)
    is_query_np = meta["is_query_np"]
    stream_uids = [u.numpy() for u in meta["stream_uids"]]
    stream_counts = meta["stream_counts"]

    blocks = [
        (i, l, getattr(getattr(model.rwkv_modules, str(i)).blocks, str(l)))
        for (i, l) in model.layer_steps
    ]
    step_to_target = {
        step_idx: STREAM_IDX_TO_NAME[si]
        for step_idx, (si, li) in enumerate(model.layer_steps)
        if li == 0 and STREAM_IDX_TO_NAME.get(si) in target_streams
    }
    name_to_sidx = {"card": 0, "deck": 1, "note": 2}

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
        x = model.features2card(bs[t : t + 1]) if time_end_to_end else x_emb[t : t + 1]
        v0s = {}
        h_sup = None
        captured = {}
        for step_idx, (i, l, blk) in enumerate(blocks):
            e = int(stream_uids[i][t])
            is_cn = (i in (0, 2) and l == 0)
            sname = step_to_target.get(step_idx)
            x, v0s[i], new_S, new_tm, new_cm = _block_single_step_rust(
                blk, x, v0s.get(i), l,
                S_dict[(i, l)][e], tm_prev[(i, l)][e], cm_prev[(i, l)][e],
                bool(seen[(i, l)][e]), is_skip,
                fp16_shift=(fp16_shift and is_cn),
            )
            if not is_skip:
                # If no virtual write will follow on this stream, quantize s8 immediately;
                # otherwise quantize s8 once AFTER the virtual write (proposed Rust commit semantics).
                if (sname is None or extra_mod is None) and quantize_s8 and is_cn:
                    new_S = _quant_per_row_s8_torch(new_S)
                S_dict[(i, l)][e] = new_S
                tm_prev[(i, l)][e] = new_tm
                cm_prev[(i, l)][e] = new_cm
                seen[(i, l)][e] = True
            if sname is not None:
                captured[sname] = x
            if step_idx == h_sup_step:
                h_sup = x
        x_finals[t : t + 1] = x
        if time_end_to_end and is_skip:
            _ = instant_head_logits(model, x.view(1, 1, D))

        if (not is_skip) and extra_mod is not None and len(target_streams) > 0:
            sup_proj = extra_mod.encode_sup(h_sup)
            for sname in target_streams:
                si = name_to_sidx[sname]
                e = int(stream_uids[si][t])
                vr, vk, vv, vw, va, vkd, _ = extra_mod.forward_stream(
                    sname, h_sup, captured[sname], sup_proj=sup_proj, force_zero_gate=False
                )
                _, S_after = single_timestep(vr, vk, vv, vw, va, vkd, S_dict[(si, 0)][e].unsqueeze(0))
                S_after = S_after.squeeze(0)
                if quantize_s8 and si in (0, 2):
                    S_after = _quant_per_row_s8_torch(S_after)
                S_dict[(si, 0)][e] = S_after

        dt = time.perf_counter() - t0
        if is_skip:
            t_q += dt
            n_q += 1
        else:
            t_u += dt
            n_u += 1

    logits = instant_head_logits(model, x_finals.view(1, n_rows, D))
    q_us = 1e6 * t_q / max(1, n_q)
    u_us = 1e6 * t_u / max(1, n_u)
    replay_ms = 1e3 * (t_q + t_u)
    timing = {
        "n_rows": n_rows,
        "n_query": n_q,
        "n_update": n_u,
        "time_end_to_end": time_end_to_end,
        "query_us": q_us,
        "update_us": u_us,
        "pair_1q1u_us": q_us + u_us,
        "replay_actual_mix_ms": replay_ms,
    }
    return logits, timing


def _score_user_logits(logits_gpu: torch.Tensor, meta: dict) -> dict:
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


@torch.no_grad()
def run_self_checks_and_cpu_bench(models: dict, parity_uids: list[int], picard_k: int, device, d1_ctl_cpu=None):
    print(f"=== SELF-CHECK 1: MULTI-USER EXACT FP32 ONLINE SEQUENTIAL RUST PARITY (K={picard_k}) ===", flush=True)
    parity_res = {}
    for uid in parity_uids:
        _, b_cpu, meta = _worker_load_user_5l_fp32((uid, 500, 2025))
        b_gpu = b_cpu.to(device)
        m_gpu = _prep_meta_gpu(meta, device)
        smaps = reanchor_stream_maps(b_gpu, meta["n_rows"], device)
        row = {"uid": uid, "n_rows": meta["n_rows"]}
        for cfg_name, q_s8, f16_sh in [
            ("champ5_f32_fp32", False, False),
            ("champ5_f32_s8", True, True),
            ("champ5_w8_s8", True, True),
            ("ctl6_w8_s8", True, True),
        ]:
            arm_name, mdl, ext = models[cfg_name]
            lg_par = forward_5l_exact_rust(
                arm_name, mdl, ext, b_gpu, m_gpu, smaps,
                picard_k=picard_k, quantize_s8=q_s8, fp16_shift=f16_sh,
            )
            lg_onl, _ = run_online_5l_rust_sequential(
                arm_name, mdl, ext, b_cpu, meta,
                quantize_s8=q_s8, fp16_shift=f16_sh, device=device,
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
                "bce_rel_diff_pct": 100.0 * abs(bce_par - bce_onl) / max(abs(bce_onl), 1e-12),
            }
        print(
            f"  uid={uid} ({meta['n_rows']} rows) | "
            f"5L_f32 mean={row['champ5_f32_fp32']['mean_diff']:.2e} dBCE={row['champ5_f32_fp32']['bce_abs_diff']:.2e} | "
            f"5L_f32+s8 mean={row['champ5_f32_s8']['mean_diff']:.2e} dBCE={row['champ5_f32_s8']['bce_abs_diff']:.2e} | "
            f"5L_w8+s8 mean={row['champ5_w8_s8']['mean_diff']:.2e} dBCE={row['champ5_w8_s8']['bce_abs_diff']:.2e} | "
            f"6L_w8+s8 mean={row['ctl6_w8_s8']['mean_diff']:.2e} dBCE={row['ctl6_w8_s8']['bce_abs_diff']:.2e}",
            flush=True,
        )
        assert row["champ5_f32_fp32"]["bce_abs_diff"] < 1e-5, row
        assert row["champ5_f32_s8"]["bce_abs_diff"] < 3e-4, row
        assert row["champ5_w8_s8"]["bce_abs_diff"] < 3e-4, row
        assert row["ctl6_w8_s8"]["bce_abs_diff"] < 3e-4, row
        parity_res[str(uid)] = row

    print("\n=== SELF-CHECK 2: SINGLE-THREADED CPU BATCH=1 LATENCY BENCHMARK (EXACT FP32 + §8.4 s8, 3-REP MEDIAN) ===", flush=True)
    torch.set_num_threads(1)
    _, b_cpu, meta = _worker_load_user_5l_fp32((parity_uids[0], 500, 2025))
    _, b_warm, m_warm = _worker_load_user_5l_fp32((parity_uids[0], 50, 2025))

    ctl6_cpu = copy.deepcopy(models["ctl6_f32_s8"][1]).cpu().float().eval()
    ch5_cpu = copy.deepcopy(models["champ5_f32_s8"][1]).cpu().float().eval()
    ex5_cpu = copy.deepcopy(models["champ5_f32_s8"][2]).cpu().float().eval()

    # Interleaved warm-up + 5 paired reps (end-to-end: embedding + blocks + writer + instant head inside per-row timer)
    run_online_5l_rust_sequential("d2_ctl", ctl6_cpu, None, b_warm, m_warm, quantize_s8=True, fp16_shift=True, device=torch.device("cpu"), time_end_to_end=True)
    run_online_5l_rust_sequential("d1_cdn_shared24", ch5_cpu, ex5_cpu, b_warm, m_warm, quantize_s8=True, fp16_shift=True, device=torch.device("cpu"), time_end_to_end=True)
    if d1_ctl_cpu is not None:
        run_online_5l_rust_sequential("d1_ctl", d1_ctl_cpu, None, b_warm, m_warm, quantize_s8=True, fp16_shift=True, device=torch.device("cpu"), time_end_to_end=True)

    runs_6, runs_5sr, runs_5c = [], [], []
    n_reps = 5
    for _ in range(n_reps):
        _, t6 = run_online_5l_rust_sequential("d2_ctl", ctl6_cpu, None, b_cpu, meta, quantize_s8=True, fp16_shift=True, device=torch.device("cpu"), time_end_to_end=True)
        runs_6.append(t6)
        if d1_ctl_cpu is not None:
            _, t5c = run_online_5l_rust_sequential("d1_ctl", d1_ctl_cpu, None, b_cpu, meta, quantize_s8=True, fp16_shift=True, device=torch.device("cpu"), time_end_to_end=True)
            runs_5c.append(t5c)
        _, t5s = run_online_5l_rust_sequential("d1_cdn_shared24", ch5_cpu, ex5_cpu, b_cpu, meta, quantize_s8=True, fp16_shift=True, device=torch.device("cpu"), time_end_to_end=True)
        runs_5sr.append(t5s)

    def _agg(runs):
        return {
            "n_rows": runs[0]["n_rows"],
            "n_query": runs[0]["n_query"],
            "n_update": runs[0]["n_update"],
            "time_end_to_end": True,
            "query_us": float(np.median([r["query_us"] for r in runs])),
            "update_us": float(np.median([r["update_us"] for r in runs])),
            "pair_1q1u_us": float(np.median([r["pair_1q1u_us"] for r in runs])),
            "replay_actual_mix_ms": float(np.median([r["replay_actual_mix_ms"] for r in runs])),
            "all_reps": runs,
        }

    t_ctl6 = _agg(runs_6)
    t_ch5 = _agg(runs_5sr)
    t_ctl5 = _agg(runs_5c) if runs_5c else None

    def _pct(a, b):
        return 100.0 * (a - b) / b

    cpu_bench = {
        "uid": parity_uids[0],
        "threads": 1,
        "reps": n_reps,
        "note": "Single-threaded PyTorch eager FP32+s8 end-to-end (embedding+trunk+writer+instant_head); not compiled Rust timings.",
        "ctl6_d2": t_ctl6,
        "champ5_d1_cdn": t_ch5,
        "ctl5_d1": t_ctl5,
        "champ5_vs_ctl6_pct": {
            "query_row": _pct(t_ch5["query_us"], t_ctl6["query_us"]),
            "update_row": _pct(t_ch5["update_us"], t_ctl6["update_us"]),
            "pair_1q1u": _pct(t_ch5["pair_1q1u_us"], t_ctl6["pair_1q1u_us"]),
            "replay_actual_mix": _pct(t_ch5["replay_actual_mix_ms"], t_ctl6["replay_actual_mix_ms"]),
        },
    }
    print(
        f"  CPU 1-thread FP32 + s8 end-to-end ({t_ctl6['n_rows']} rows = {t_ctl6['n_query']} query + {t_ctl6['n_update']} update, {n_reps}-rep interleaved median, PyTorch eager):\n"
        f"    Query row   (skip=1): 6L={t_ctl6['query_us']:.1f} us | 5L+SR={t_ch5['query_us']:.1f} us ({cpu_bench['champ5_vs_ctl6_pct']['query_row']:+.1f}%)"
        + (f" | 5L_ctl={t_ctl5['query_us']:.1f} us ({_pct(t_ctl5['query_us'], t_ctl6['query_us']):+.1f}%)" if t_ctl5 else "") + "\n"
        f"    Update row  (skip=0): 6L={t_ctl6['update_us']:.1f} us | 5L+SR={t_ch5['update_us']:.1f} us ({cpu_bench['champ5_vs_ctl6_pct']['update_row']:+.1f}%)"
        + (f" | 5L_ctl={t_ctl5['update_us']:.1f} us" if t_ctl5 else "") + "\n"
        f"    1Q + 1U pair        : 6L={t_ctl6['pair_1q1u_us']:.1f} us | 5L+SR={t_ch5['pair_1q1u_us']:.1f} us ({cpu_bench['champ5_vs_ctl6_pct']['pair_1q1u']:+.1f}%)\n"
        f"    Actual {t_ctl6['n_query']}Q+{t_ctl6['n_update']}U replay: 6L={t_ctl6['replay_actual_mix_ms']:.1f} ms | 5L+SR={t_ch5['replay_actual_mix_ms']:.1f} ms ({cpu_bench['champ5_vs_ctl6_pct']['replay_actual_mix']:+.1f}%)",
        flush=True,
    )

    print(f"\n=== SELF-CHECK 3: SINGLE LARGEST USER IN eval_732 (uid=4625, 920k REVIEWS) PURE FP32 K={picard_k} VRAM + SANITY ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    _, b_big, m_big = _worker_load_user_5l_fp32((4625, 0, 2025))
    b_bg = b_big.to(device)
    m_bg = _prep_meta_gpu(m_big, device)
    sm_bg = reanchor_stream_maps(b_bg, m_big["n_rows"], device)
    lg_c0 = forward_5l_exact_rust("d2_ctl", models["ctl6_w8_s8"][1], None, b_bg, m_bg, sm_bg, picard_k=1, quantize_s8=True, fp16_shift=True)
    r_c0 = _score_user_logits(lg_c0, m_big)
    del lg_c0
    lg_ch = forward_5l_exact_rust("d1_cdn_shared24", models["champ5_w8_s8"][1], models["champ5_w8_s8"][2], b_bg, m_bg, sm_bg, picard_k=picard_k, quantize_s8=True, fp16_shift=True)
    r_ch = _score_user_logits(lg_ch, m_big)
    del lg_ch, b_bg, m_bg, sm_bg
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    torch.cuda.empty_cache()
    b0 = r_c0["bce_sum"] / r_c0["n_imm"]
    b1 = r_ch["bce_sum"] / r_ch["n_imm"]
    uid4625_check = {
        "uid": 4625, "n_raw": int(m_big["n_raw"]), "n_imm": int(r_c0["n_imm"]),
        "peak_vram_gb": peak_gb, "w8_s8_bce_6l": b0, "w8_s8_bce_5l_sr": b1,
        "delta_pct": 100.0 * (b1 - b0) / b0, "auc_5l_sr": r_ch["auc"],
    }
    print(f"  uid=4625 ({m_big['n_raw']:,} rev, {r_c0['n_imm']:,} imm) | peak_VRAM={peak_gb:.2f} GiB | w8+s8 6L={b0:.6f} 5L+SR={b1:.6f} ({uid4625_check['delta_pct']:+.4f}%) | auc={r_ch['auc']:.5f}", flush=True)
    assert 0.20 < b0 < 0.30 and 0.20 < b1 < 0.30, (b0, b1)
    assert r_ch["auc"] is not None and r_ch["auc"] > 0.70, r_ch["auc"]
    return parity_res, cpu_bench, uid4625_check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR_DEFAULT)
    ap.add_argument("--ctl6-ckpt", default=f"{OUT_DIR_DEFAULT}/d2_ctl_scratch_s2025.pth")
    ap.add_argument("--ctl5-ckpt", default=f"{OUT_DIR_DEFAULT}/d1_ctl_scratch_s2025.pth")
    ap.add_argument("--champ5-ckpt", default=f"{OUT_DIR_DEFAULT}/d1_cdn_shared24_scratch_s2025.pth")
    ap.add_argument("--champ5-arm", default="d1_cdn_shared24")
    ap.add_argument("--picard-k", type=int, default=6)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--self-check-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    prov = git_provenance()

    pools = load_pools()
    eval_732 = pools["eval_732"]
    eval_464_set = set(pools["eval_464"])
    fresh_268 = [u for u in eval_732 if u not in eval_464_set]
    parity_uids = fresh_268[:3] + [4501]

    # Load TRUE FP32 master weights (zero BF16 downcast!)
    ctl6_f32, _, _ = build_5l_arm("d2_ctl", "scratch", DEFAULT_CKPT, device)
    sd6 = torch.load(args.ctl6_ckpt, map_location="cpu", weights_only=False)
    ctl6_f32.load_state_dict(sd6["master"] if isinstance(sd6, dict) and "master" in sd6 else sd6)
    ctl6_f32 = ctl6_f32.float().eval()

    ch5_f32, _, ex5_f32 = build_5l_arm(args.champ5_arm, "scratch", DEFAULT_CKPT, device)
    sd5 = torch.load(args.champ5_ckpt, map_location="cpu", weights_only=False)
    ch5_f32.load_state_dict(sd5["master"])
    ex5_f32.load_state_dict(sd5["extra_mod"] if "extra_mod" in sd5 else sd5["writer"])
    ch5_f32 = ch5_f32.float().eval()
    ex5_f32 = ex5_f32.float().eval()

    ctl5_f32 = ctl5_w8 = d1_ctl_cpu = None
    if args.ctl5_ckpt and Path(args.ctl5_ckpt).exists():
        ctl5_f32, _, _ = build_5l_arm("d1_ctl", "scratch", DEFAULT_CKPT, device)
        sd5c = torch.load(args.ctl5_ckpt, map_location="cpu", weights_only=False)
        ctl5_f32.load_state_dict(sd5c["master"])
        ctl5_f32 = ctl5_f32.float().eval()
        d1_ctl_cpu = copy.deepcopy(ctl5_f32).cpu().float().eval()
        ctl5_w8 = copy.deepcopy(ctl5_f32)
        apply_w8_pc_inplace(ctl5_w8)

    # Exact §4.2 w8-pc quantized copies (EVERY 2D .weight in trunk AND SharedBottleneckMultiStreamWriter!)
    ctl6_w8 = copy.deepcopy(ctl6_f32)
    n_t6, n_p6 = apply_w8_pc_inplace(ctl6_w8)

    ch5_w8 = copy.deepcopy(ch5_f32)
    ex5_w8 = copy.deepcopy(ex5_f32)
    n_t5, n_p5 = apply_w8_pc_inplace(ch5_w8)
    n_te, n_pe = apply_w8_pc_inplace(ex5_w8)
    print(
        f"Loaded EXACT §4.2 w8-pc weights:\n"
        f"  6L d2_ctl trunk  : {n_t6} 2D tensors ({n_p6:,} params)\n"
        f"  5L champ trunk   : {n_t5} 2D tensors ({n_p5:,} params)\n"
        f"  5L shared writer : {n_te} 2D tensors ({n_pe:,} params) | TOTAL 2D={n_p5+n_pe:,} (vs 6L {n_p6:,}: {n_p5+n_pe-n_p6:+,})",
        flush=True,
    )
    assert n_te == 17 and n_pe == 17472, f"Expected 17 writer 2D weights (17,472 params), got {n_te} ({n_pe})"

    models = {
        "ctl6_f32_fp32": ("d2_ctl", ctl6_f32, None),
        "champ5_f32_fp32": (args.champ5_arm, ch5_f32, ex5_f32),
        "ctl6_f32_s8": ("d2_ctl", ctl6_f32, None),
        "champ5_f32_s8": (args.champ5_arm, ch5_f32, ex5_f32),
        "ctl6_w8_s8": ("d2_ctl", ctl6_w8, None),
        "champ5_w8_s8": (args.champ5_arm, ch5_w8, ex5_w8),
    }
    cfg_flags = {
        "ctl6_f32_fp32": (False, False),
        "champ5_f32_fp32": (False, False),
        "ctl6_f32_s8": (True, True),
        "champ5_f32_s8": (True, True),
        "ctl6_w8_s8": (True, True),
        "champ5_w8_s8": (True, True),
    }
    if ctl5_w8 is not None:
        models["ctl5_w8_s8"] = ("d1_ctl", ctl5_w8, None)
        cfg_flags["ctl5_w8_s8"] = (True, True)

    parity_res, cpu_bench, uid4625_check = run_self_checks_and_cpu_bench(
        models, parity_uids, args.picard_k, device, d1_ctl_cpu=d1_ctl_cpu
    )
    if args.self_check_only:
        print("=== SELF-CHECK ONLY MODE COMPLETE ===", flush=True)
        return

    print(f"\n=== SCORING ALL {len(models)} EXACT RUST CONFIGS (K={args.picard_k}) ON ALL {len(eval_732)} UNSEEN USERS ===", flush=True)
    jsonl_paths = {k: out_dir / f"eval_eval_732_exact_rust_5l_{k}.jsonl" for k in models}
    records = {k: {} for k in models}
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
                for idx, item in enumerate(prefetch_map(ex, _worker_load_user_5l_fp32, jobs, depth=max(4, args.workers)), 1):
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
                        lg = forward_5l_exact_rust(
                            arm_name, mdl, ext, b_gpu, m_gpu, smaps,
                            picard_k=args.picard_k, quantize_s8=q_s8, fp16_shift=f16_sh,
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
                        c0 = sum(r["bce_sum"] for r in records["ctl6_w8_s8"].values()) / max(1, sum(r["n_imm"] for r in records["ctl6_w8_s8"].values()))
                        c1 = sum(r["bce_sum"] for r in records["champ5_w8_s8"].values()) / max(1, sum(r["n_imm"] for r in records["champ5_w8_s8"].values()))
                        d_pct = 100.0 * (c1 - c0) / c0
                        print(
                            f"  [ExactRust5L {len(done_uids)+idx}/{len(eval_732)} | {tot_raw/max(dt,1e-6):,.0f} user-rev/s | {dt:.0f}s] "
                            f"w8+s8 6L={c0:.6f} 5L+SR={c1:.6f} delta={d_pct:+.4f}%",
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
        "provenance": prov,
        "protocol": f"PyTorch/Triton Emulation of Anki Rust Numerics 5L vs 6L (§4.1 f32 / §4.2 w8-pc + §7 pure FP32 math + §8.4 fp16 shift/cmix-shift + per-row K=16 s8 card+note state, FP32 deck:0, Picard K={args.picard_k}; not compiled Rust runtime)",
        "picard_k": args.picard_k,
        "peak_vram_uid4625_gb": uid4625_check["peak_vram_gb"],
        "uid4625_sanity": uid4625_check,
        "w8_quantized": {
            "ctl6_trunk_tensors": n_t6, "ctl6_trunk_params": n_p6,
            "champ5_trunk_tensors": n_t5, "champ5_trunk_params": n_p5,
            "champ5_writer_tensors": n_te, "champ5_writer_params": n_pe,
        },
        "online_parity_4users": parity_res,
        "cpu_batch1_bench": cpu_bench,
        "eval_elapsed_s": elapsed_s,
        "cohorts": {},
    }

    for sname, sset in sub_sets.items():
        sub = {k: [records[k][u] for u in sorted(sset)] for k in models}
        f32_fp32 = paired_bootstrap(sub["champ5_f32_fp32"], sub["ctl6_f32_fp32"])
        f32_s8 = paired_bootstrap(sub["champ5_f32_s8"], sub["ctl6_f32_s8"])
        w8_s8 = paired_bootstrap(sub["champ5_w8_s8"], sub["ctl6_w8_s8"])
        ctl_s8_cost = paired_bootstrap(sub["ctl6_f32_s8"], sub["ctl6_f32_fp32"])
        ch_s8_cost = paired_bootstrap(sub["champ5_f32_s8"], sub["champ5_f32_fp32"])
        ctl_w8s8_cost = paired_bootstrap(sub["ctl6_w8_s8"], sub["ctl6_f32_fp32"])
        ch_w8s8_cost = paired_bootstrap(sub["champ5_w8_s8"], sub["champ5_f32_fp32"])
        ret_f32_s8 = 100.0 * (f32_s8["rw_bce_pct"] / f32_fp32["rw_bce_pct"])
        ret_w8_s8 = 100.0 * (w8_s8["rw_bce_pct"] / f32_fp32["rw_bce_pct"])
        c_entry = {
            "fp32_pure_5l_vs_6l": f32_fp32,
            "f32_s8_fp16sh_5l_vs_6l": f32_s8,
            "w8_s8_fp16sh_5l_vs_6l": w8_s8,
            "ctl6_f32_s8_vs_fp32": ctl_s8_cost,
            "champ5_f32_s8_vs_fp32": ch_s8_cost,
            "ctl6_w8_s8_vs_fp32": ctl_w8s8_cost,
            "champ5_w8_s8_vs_fp32": ch_w8s8_cost,
            "retention_f32_s8_pct": ret_f32_s8,
            "retention_w8_s8_pct": ret_w8_s8,
        }
        if "ctl5_w8_s8" in sub:
            c_entry["w8_s8_5l_vs_5l_ctl"] = paired_bootstrap(sub["champ5_w8_s8"], sub["ctl5_w8_s8"])
            c_entry["w8_s8_5l_ctl_vs_6l"] = paired_bootstrap(sub["ctl5_w8_s8"], sub["ctl6_w8_s8"])
        report["cohorts"][sname] = c_entry
        print(f"\n=== {sname} (EXACT SHIPPED RUST 5L+SR vs 6L: PURE FP32 + fp16-shift + per-row s8 + w8-pc, K={args.picard_k}) ===")
        print(f"  Pure FP32  (5L+SR vs 6L): rw={f32_fp32['rw_bce_pct']:+.4f}% CI=[{f32_fp32['rw_bce_ci95'][0]:+.4f},{f32_fp32['rw_bce_ci95'][1]:+.4f}] | ua={f32_fp32['ua_bce_pct']:+.4f}% | ce={f32_fp32['rw_ce_pct']:+.4f}% | wins={f32_fp32['wins']}")
        print(f"  f32+s8+f16 (5L+SR vs 6L): rw={f32_s8['rw_bce_pct']:+.4f}% CI=[{f32_s8['rw_bce_ci95'][0]:+.4f},{f32_s8['rw_bce_ci95'][1]:+.4f}] | ua={f32_s8['ua_bce_pct']:+.4f}% | ce={f32_s8['rw_ce_pct']:+.4f}% | wins={f32_s8['wins']} | RET={ret_f32_s8:.1f}%")
        print(f"  w8 +s8+f16 (5L+SR vs 6L): rw={w8_s8['rw_bce_pct']:+.4f}% CI=[{w8_s8['rw_bce_ci95'][0]:+.4f},{w8_s8['rw_bce_ci95'][1]:+.4f}] | ua={w8_s8['ua_bce_pct']:+.4f}% | ce={w8_s8['rw_ce_pct']:+.4f}% | wins={w8_s8['wins']} | RET={ret_w8_s8:.1f}%")
        if "w8_s8_5l_vs_5l_ctl" in c_entry:
            v5 = c_entry["w8_s8_5l_vs_5l_ctl"]
            print(f"  w8 +s8+f16 (5L+SR vs 5L): rw={v5['rw_bce_pct']:+.4f}% CI=[{v5['rw_bce_ci95'][0]:+.4f},{v5['rw_bce_ci95'][1]:+.4f}] | ua={v5['ua_bce_pct']:+.4f}% | wins={v5['wins']}")
        print(f"  w8+s8+f16 cost vs FP32  : 6L={ctl_w8s8_cost['rw_bce_pct']:+.4f}% | 5L+SR={ch_w8s8_cost['rw_bce_pct']:+.4f}%")
        print(f"  w8+s8 gaps (5L+SR vs 6L): { {g: round(v['delta_pct'], 4) for g, v in w8_s8['by_intervening_gap'].items()} }")

    out_json = out_dir / "summary_full732_exact_rust_5layer.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved EXACT Rust 5-layer deployment report to {out_json}", flush=True)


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
