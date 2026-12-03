"""Vectorized carried-state chunking & `split_interleave + wkv_state` engine for Anki-RWKV.

Supports:
1. Exact full-user featurization (`add_segment_features` + `add_queries` + consistent
   whole-user random `id_encodings` & `day_offset` baselines) with `int64`-safe entity
   remapping (avoids `int32` overflow on `ID_PLACEHOLDER + card_id` for missing notes).
2. Review-aligned chunk slicing (never splits a `[query, answer]` pair, guaranteeing every
   entity in every chunk has `>= 1` non-skipped answer row) AND multi-user short packing
   into uniform `~chunk_reviews` training batches.
3. Exact carried-state (`tm_shift`, WKV `S`, `cm_shift`) forward/backward for:
   - Stock `VariantSrsRWKV` (`sm99` 16L, `sm72e25` 13L, `6L d2_ctl`, `5L d1_ctl`)
   - Multi-stream Self-Replace (`5L d1_cdn_shared24`) via `split_interleave + wkv_state`,
     carrying exact post-virtual-write `S_T` across chunks with `unroll=1` (DEQ) or `unroll=2`.
4. `WB08` exact speedup: crops `is_query=1` rows (`~47%` of tokens) during non-final Picard
   passes (`p = 0 .. K-2`, `0.0e+00` mathematical diff since `skip=True` rows never mutate state)
   and caches `features2card(bs)` outside the Picard loop.
5. `WB12-v0` cross-stream Value Residual (`card:0` canonical `v0` fed into upper streams'
   already-instantiated `v_lora_simple`, `+0` extra params, `+0 B` state, 100% `WB08`-compatible).
6. `WB11` causal prediction-error / surprise residual (`y_true_4 - p_query` + `has_query` flag
   using answer rows' own causal `rating_1..4`, NEVER future `label_rating`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rwkv.architecture import DEFAULT_ANKI_RWKV_CONFIG
from rwkv.config import (
    DAY_OFFSET_ENCODE_PERIODS,
    ID_ENCODE_DIMS,
    ID_SPLIT,
    RWKV_SUBMODULES,
)
from rwkv.data_processing import (
    CARD_FEATURE_COLUMNS,
    add_queries,
    add_segment_features,
    get_rwkv_data,
)
from rwkv.model.cross_card_writeback import instant_head_logits
from rwkv.model.wkv_state import wkv_state

# Canonical module/stream order in `model.rwkv_modules` (0..4):
# 0: card_id, 1: deck_id, 2: note_id, 3: preset_id, 4: user_id
BATCH_STREAMS: tuple[str, ...] = tuple(name for name, _ in DEFAULT_ANKI_RWKV_CONFIG.modules)
STREAM_NAME_TO_IDX: dict[str, int] = {
    "card": 0,
    "deck": 1,
    "note": 2,
    "preset": 3,
    "user": 4,
    "card_id": 0,
    "deck_id": 1,
    "note_id": 2,
    "preset_id": 3,
    "user_id": 4,
}


@dataclass
class FullUserData:
    uid: int
    n_raw: int
    n_rows: int
    start_full: torch.Tensor        # [N_rows, C_in] bfloat16/float32
    stream_codes: list[np.ndarray]  # 5 x [N_rows] int32 (0..E_s-1), in BATCH_STREAMS order
    stream_n_entities: list[int]    # 5 ints
    skips: np.ndarray               # [N_rows] bool
    is_query: np.ndarray            # [N_rows] bool
    has_label: np.ndarray           # [N_rows] bool
    label_rating: np.ndarray        # [N_rows] int8 (0..3) — query rows' target rating
    label_y: np.ndarray             # [N_rows] float32
    own_rating_onehot: np.ndarray   # [N_rows, 4] float32 — causal rating_1..4 on answer rows (0 on query)
    ans_positions: np.ndarray       # [n_raw] int64 canonical indices of answer rows
    qry_prefix: np.ndarray          # [N_rows + 1] int64 cumsum of (is_query & has_label)
    kd_probs: Optional[np.ndarray] = None  # [n_qry_user, 4] float16 or None
    gaps_qry: Optional[np.ndarray] = None  # [n_qry_user] int64 or None


@dataclass
class ChunkBatch:
    n_rows: int
    n_raw: int
    start: torch.Tensor                  # [N_tot, C_in]
    fg: list[torch.Tensor]               # 5 x [sum(B_s * L_s)] long
    fs: list[list[int]]                  # 5 x list[int]
    fp: list[torch.Tensor]               # 5 x [N_tot] long
    ft: list[torch.Tensor]               # 5 x [N_tot] long
    sub_lens: list[list[int]]            # 5 x list[int]
    time_shift_selects: list[list[torch.Tensor]]  # 5 x list[[B_s, L_s] long]
    skips: list[list[torch.Tensor]]      # 5 x list[[B_s, L_s] bool]
    split_entity_codes: list[list[torch.Tensor]]  # 5 x list[[B_s] long]
    fg_ans: list[torch.Tensor]           # 5 x [sum(B_s * L_s)] long (maps slot -> 0..M-1)
    ans_rows: torch.Tensor               # [M] long
    qry_rows: torch.Tensor               # [Q] long
    q_rating: torch.Tensor               # [Q] long
    q_y: torch.Tensor                    # [Q] float32
    q_kd: Optional[torch.Tensor] = None  # [Q, 4] float16 or None
    # WB08 compact answer-only split tables (M rows, skip=False on all valid positions)
    ans_fg: Optional[list[torch.Tensor]] = None
    ans_fs: Optional[list[list[int]]] = None
    ans_fp: Optional[list[torch.Tensor]] = None
    ans_ft: Optional[list[torch.Tensor]] = None
    ans_sub_lens: Optional[list[list[int]]] = None
    ans_time_shift_selects: Optional[list[list[torch.Tensor]]] = None
    ans_skips: Optional[list[list[torch.Tensor]]] = None
    ans_split_entity_codes: Optional[list[list[torch.Tensor]]] = None
    # WB11 causal surprise metadata (strictly own answer rating + paired preceding query row)
    ans_own_rating_onehot: Optional[torch.Tensor] = None  # [M, 4] float32
    ans_prev_qry_row: Optional[torch.Tensor] = None       # [M] long (canonical row of paired query, or 0)
    ans_has_prev_qry: Optional[torch.Tensor] = None       # [M] bool

    def to(self, device: torch.device, non_blocking: bool = False) -> "ChunkBatch":
        return ChunkBatch(
            n_rows=self.n_rows,
            n_raw=self.n_raw,
            start=self.start.to(device, non_blocking=non_blocking),
            fg=[t.to(device, non_blocking=non_blocking) for t in self.fg],
            fs=self.fs,
            fp=[t.to(device, non_blocking=non_blocking) for t in self.fp],
            ft=[t.to(device, non_blocking=non_blocking) for t in self.ft],
            sub_lens=self.sub_lens,
            time_shift_selects=[[t.to(device, non_blocking=non_blocking) for t in s] for s in self.time_shift_selects],
            skips=[[t.to(device, non_blocking=non_blocking) for t in s] for s in self.skips],
            split_entity_codes=[[t.to(device, non_blocking=non_blocking) for t in s] for s in self.split_entity_codes],
            fg_ans=[t.to(device, non_blocking=non_blocking) for t in self.fg_ans],
            ans_rows=self.ans_rows.to(device, non_blocking=non_blocking),
            qry_rows=self.qry_rows.to(device, non_blocking=non_blocking),
            q_rating=self.q_rating.to(device, non_blocking=non_blocking),
            q_y=self.q_y.to(device, non_blocking=non_blocking),
            q_kd=None if self.q_kd is None else self.q_kd.to(device, non_blocking=non_blocking),
            ans_fg=None if self.ans_fg is None else [t.to(device, non_blocking=non_blocking) for t in self.ans_fg],
            ans_fs=self.ans_fs,
            ans_fp=None if self.ans_fp is None else [t.to(device, non_blocking=non_blocking) for t in self.ans_fp],
            ans_ft=None if self.ans_ft is None else [t.to(device, non_blocking=non_blocking) for t in self.ans_ft],
            ans_sub_lens=self.ans_sub_lens,
            ans_time_shift_selects=(
                None
                if self.ans_time_shift_selects is None
                else [[t.to(device, non_blocking=non_blocking) for t in s] for s in self.ans_time_shift_selects]
            ),
            ans_skips=(
                None
                if self.ans_skips is None
                else [[t.to(device, non_blocking=non_blocking) for t in s] for s in self.ans_skips]
            ),
            ans_split_entity_codes=(
                None
                if self.ans_split_entity_codes is None
                else [[t.to(device, non_blocking=non_blocking) for t in s] for s in self.ans_split_entity_codes]
            ),
            ans_own_rating_onehot=(
                None
                if self.ans_own_rating_onehot is None
                else self.ans_own_rating_onehot.to(device, non_blocking=non_blocking)
            ),
            ans_prev_qry_row=(
                None
                if self.ans_prev_qry_row is None
                else self.ans_prev_qry_row.to(device, non_blocking=non_blocking)
            ),
            ans_has_prev_qry=(
                None
                if self.ans_has_prev_qry is None
                else self.ans_has_prev_qry.to(device, non_blocking=non_blocking)
            ),
        )


def _add_encodings_fast(
    card_features: torch.Tensor,
    day_offsets: np.ndarray,
    day_offsets_first: np.ndarray,
    stream_codes: list[np.ndarray],
    stream_n_entities: list[int],
    seed: int,
) -> torch.Tensor:
    """Vectorized equivalent of `prepare_batch.add_encodings` in exact `RWKV_SUBMODULES` column order."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    dtype = card_features.dtype
    parts = [card_features]
    for sub in RWKV_SUBMODULES:
        if sub == "user_id":
            continue
        si = STREAM_NAME_TO_IDX[sub]
        E = stream_n_entities[si]
        enc_dim = ID_ENCODE_DIMS[sub]
        table = (
            torch.randint(0, ID_SPLIT, (E, enc_dim), generator=gen).to(dtype)
            - ((ID_SPLIT - 1) / 2.0)
        )
        idx = torch.from_numpy(stream_codes[si]).long()
        parts.append(table.index_select(0, idx))

    d_off = torch.from_numpy(day_offsets.astype(np.float32))
    d_off_first = torch.from_numpy(day_offsets_first.astype(np.float32))
    for period in DAY_OFFSET_ENCODE_PERIODS:
        baseline = float(torch.randint(0, period, (1,), generator=gen).item())
        f = 2.0 * np.pi / period
        ang = f * torch.remainder(baseline + d_off, period)
        parts.append(torch.stack((torch.sin(ang).to(dtype), torch.cos(ang).to(dtype)), dim=-1))
        ang_f = f * torch.remainder(baseline + d_off_first, period)
        parts.append(torch.stack((torch.sin(ang_f).to(dtype), torch.cos(ang_f).to(dtype)), dim=-1))

    return torch.cat(parts, dim=-1)


def featurize_user_full(
    data_path: Path,
    uid: int,
    seed: int,
    kd_probs: Optional[np.ndarray] = None,
    need_gaps: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> Optional[FullUserData]:
    """Load and featurize one complete unbroken user once (int64-safe entity codes)."""
    df = get_rwkv_data(data_path, uid)
    n_raw = len(df)
    if n_raw < 2:
        return None
    section_df = add_segment_features(df.copy()).reset_index(drop=True)
    section_df = add_queries(section_df.copy(), [])
    n_rows = len(section_df)

    card_feat = torch.from_numpy(section_df[CARD_FEATURE_COLUMNS].to_numpy(dtype=np.float32)).to(dtype)
    day_offsets = section_df["day_offset"].to_numpy(dtype=np.int64)
    day_offsets_first = section_df["day_offset_first"].to_numpy(dtype=np.int64)

    stream_codes: list[np.ndarray] = []
    stream_n_entities: list[int] = []
    for sub in BATCH_STREAMS:
        raw_ids = section_df[sub].to_numpy(dtype=np.int64)
        uniq, inv = np.unique(raw_ids, return_inverse=True)
        stream_codes.append(inv.astype(np.int32))
        stream_n_entities.append(int(len(uniq)))

    start_full = _add_encodings_fast(
        card_feat, day_offsets, day_offsets_first, stream_codes, stream_n_entities, seed=seed
    )

    skips = section_df["skip"].to_numpy(dtype=bool)
    is_query = section_df["is_query"].to_numpy(dtype=np.int8) > 0
    has_label = section_df["has_label"].to_numpy(dtype=bool)
    label_rating = np.clip(section_df["label_rating"].to_numpy(dtype=np.int64) - 1, 0, 3).astype(np.int8)
    label_y = section_df["label_y"].to_numpy(dtype=np.float32)
    # Strictly causal current-review answer 1-hot rating (0 on query rows; NEVER uses future label_rating!)
    own_rating_onehot = section_df[["rating_1", "rating_2", "rating_3", "rating_4"]].to_numpy(dtype=np.float32)

    ans_positions = np.nonzero(~skips)[0].astype(np.int64)
    assert len(ans_positions) == n_raw, f"Expected {n_raw} answer rows, got {len(ans_positions)} for uid={uid}"

    q_mask = is_query & has_label
    qry_prefix = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(q_mask.astype(np.int64), out=qry_prefix[1:])
    n_qry = int(qry_prefix[-1])

    if kd_probs is not None:
        assert kd_probs.shape == (n_qry, 4), (
            f"KD shape mismatch for uid={uid}: expected ({n_qry}, 4), got {kd_probs.shape}"
        )

    gaps_qry = None
    if need_gaps:
        inv_c = stream_codes[0]
        n_c = stream_n_entities[0]
        M = len(ans_positions)
        a_cards = inv_c[ans_positions]
        last_m = np.full(n_c, -1, dtype=np.int64)
        prev_m = np.full(M, -1, dtype=np.int64)
        for m in range(M):
            c = a_cards[m]
            prev_m[m] = last_m[c]
            last_m[c] = m
        row_to_ans = np.full(n_rows, -1, dtype=np.int64)
        row_to_ans[ans_positions] = np.arange(M, dtype=np.int64)
        all_qry_rows = np.nonzero(q_mask)[0].astype(np.int64)
        next_r = np.minimum(all_qry_rows + 1, n_rows - 1)
        m_next_all = row_to_ans[next_r]
        ok_pair = (all_qry_rows + 1 < n_rows) & (m_next_all >= 0) & (inv_c[all_qry_rows] == inv_c[next_r])
        mn_clip = np.clip(m_next_all, 0, max(M - 1, 0))
        m_prev_all = np.where(ok_pair, prev_m[mn_clip], -1)
        gaps_qry = np.where(m_prev_all >= 0, m_next_all - m_prev_all, 0).astype(np.int64)

    return FullUserData(
        uid=int(uid),
        n_raw=int(n_raw),
        n_rows=int(n_rows),
        start_full=start_full,
        stream_codes=stream_codes,
        stream_n_entities=stream_n_entities,
        skips=skips,
        is_query=is_query,
        has_label=has_label,
        label_rating=label_rating,
        label_y=label_y,
        own_rating_onehot=own_rating_onehot,
        ans_positions=ans_positions,
        qry_prefix=qry_prefix,
        kd_probs=kd_probs,
        gaps_qry=gaps_qry,
    )


def review_aligned_chunk_ranges(user: FullUserData, chunk_reviews: int) -> list[tuple[int, int]]:
    """Cut `[0, n_rows)` into contiguous slices right after every `chunk_reviews`-th answer row.

    Guarantees:
    - Never splits a `[query, answer]` pair across chunks.
    - Every entity appearing in any chunk has `>= 1` non-skipped answer row in that chunk.
    """
    n_raw = user.n_raw
    if n_raw <= chunk_reviews:
        return [(0, user.n_rows)]
    ranges: list[tuple[int, int]] = []
    start_row = 0
    rev_idx = chunk_reviews
    while rev_idx < n_raw:
        end_row = int(user.ans_positions[rev_idx - 1]) + 1
        ranges.append((start_row, end_row))
        start_row = end_row
        rev_idx += chunk_reviews
    if start_row < user.n_rows:
        ranges.append((start_row, user.n_rows))
    return ranges


def _greedy_bucket_bounds(lengths: np.ndarray, padding_factor: float = 0.9, allowed_excess: int = 20000) -> list[int]:
    """Match `rwkv.prepare_batch.greedy_splits` bucket boundaries from entity sequence lengths."""
    if len(lengths) == 0:
        return []
    uniq_l, cnts = np.unique(lengths, return_counts=True)
    total_tokens = int(np.sum(uniq_l * cnts))
    allowed_pad = max(0.0, padding_factor * total_tokens)
    bounds: list[int] = []
    n_u = len(uniq_l)
    i = 0
    while i < n_u:
        j = i
        cum_cnt = int(cnts[i])
        cum_tok = int(uniq_l[i] * cnts[i])
        best_j = i
        while j + 1 < n_u:
            nxt_l = int(uniq_l[j + 1])
            nxt_cnt = cum_cnt + int(cnts[j + 1])
            nxt_tok = cum_tok + int(nxt_l * cnts[j + 1])
            pad = nxt_cnt * nxt_l - nxt_tok
            if pad <= max(allowed_excess, int(0.5 * nxt_tok)) and pad <= allowed_pad + allowed_excess:
                j += 1
                cum_cnt = nxt_cnt
                cum_tok = nxt_tok
                best_j = j
            else:
                break
        final_l = int(uniq_l[best_j])
        allowed_pad = max(0.0, allowed_pad - (cum_cnt * final_l - cum_tok))
        bounds.append(final_l)
        i = best_j + 1
    return bounds


def _build_stream_splits(
    codes: np.ndarray,
    skips: np.ndarray,
    canon_to_ans: Optional[np.ndarray],
    padding_factor: float = 0.9,
):
    """Build canonical gather/scatter indices & padded `(B_s, L_s)` split tensors in pure NumPy."""
    n_rows = len(codes)
    order = np.argsort(codes, kind="mergesort")
    sorted_codes = codes[order]

    change = np.empty(n_rows + 1, dtype=bool)
    change[0] = True
    change[n_rows] = True
    if n_rows > 1:
        change[1:n_rows] = sorted_codes[1:] != sorted_codes[:-1]
    run_starts = np.nonzero(change[:-1])[0]
    run_ends = np.nonzero(change[1:])[0] + 1
    run_lens = run_ends - run_starts
    run_entities = sorted_codes[run_starts]

    bounds = _greedy_bucket_bounds(run_lens, padding_factor=padding_factor)

    canon_parts: list[np.ndarray] = []
    sub_lens: list[int] = []
    fs: list[int] = []
    ts_list: list[torch.Tensor] = []
    sk_list: list[torch.Tensor] = []
    ent_list: list[torch.Tensor] = []

    lo = 0
    for hi in bounds:
        mask = (run_lens > lo) & (run_lens <= hi)
        lo = hi
        sel_idx = np.nonzero(mask)[0]
        if len(sel_idx) == 0:
            continue
        B_s = int(len(sel_idx))
        L_s = int(hi)
        s_starts = run_starts[sel_idx]
        s_lens = run_lens[sel_idx]
        s_ents = run_entities[sel_idx]

        tot_valid = int(s_lens.sum())
        row_ids = np.repeat(np.arange(B_s, dtype=np.int64), s_lens)
        grp_offsets = np.empty(B_s, dtype=np.int64)
        grp_offsets[0] = 0
        if B_s > 1:
            np.cumsum(s_lens[:-1], out=grp_offsets[1:])
        col_ids = np.arange(tot_valid, dtype=np.int64) - np.repeat(grp_offsets, s_lens)
        src_pos = np.repeat(s_starts, s_lens) + col_ids
        src_canon = order[src_pos]

        take_2d = np.full((B_s, L_s), -1, dtype=np.int64)
        take_2d[row_ids, col_ids] = src_canon

        skip_2d = np.ones((B_s, L_s), dtype=bool)
        skip_2d[row_ids, col_ids] = skips[src_canon]

        t_grid = np.broadcast_to(np.arange(L_s, dtype=np.int64), (B_s, L_s))
        non_skip_pos = np.where(~skip_2d, t_grid, 0)
        running_last = np.maximum.accumulate(non_skip_pos, axis=1)
        ts_2d = np.zeros((B_s, L_s), dtype=np.int64)
        if L_s > 1:
            ts_2d[:, 1:] = running_last[:, :-1]
        ts_2d = np.where(take_2d >= 0, ts_2d, 0)

        canon_parts.append(take_2d.reshape(-1))
        sub_lens.append(L_s)
        fs.append(B_s * L_s)
        ts_list.append(torch.from_numpy(ts_2d))
        sk_list.append(torch.from_numpy(skip_2d))
        ent_list.append(torch.from_numpy(s_ents.astype(np.int64)))

    cat_canon = np.concatenate(canon_parts, axis=0)
    valid_pos = np.nonzero(cat_canon >= 0)[0].astype(np.int64)
    valid_tgt = cat_canon[valid_pos].astype(np.int64)
    clamped_gather = np.maximum(cat_canon, 0).astype(np.int64)
    fg_ans = None if canon_to_ans is None else torch.from_numpy(canon_to_ans[clamped_gather])

    return (
        torch.from_numpy(clamped_gather),
        fs,
        torch.from_numpy(valid_pos),
        torch.from_numpy(valid_tgt),
        sub_lens,
        ts_list,
        sk_list,
        ent_list,
        fg_ans,
    )


def build_chunk_batch(
    slices: list[tuple[FullUserData, int, int]],
    padding_factor: float = 0.9,
    build_ans_splits: bool = True,
) -> ChunkBatch:
    """Build a `ChunkBatch` from either 1 chunk `(user, r0, r1)` or packed short users."""
    if len(slices) == 1:
        u, r0, r1 = slices[0]
        start = u.start_full[r0:r1].contiguous()
        skips = u.skips[r0:r1]
        is_q = u.is_query[r0:r1]
        has_l = u.has_label[r0:r1]
        l_rat = u.label_rating[r0:r1]
        l_y = u.label_y[r0:r1]
        own_rat_oh = u.own_rating_onehot[r0:r1]
        codes_list = [u.stream_codes[i][r0:r1] for i in range(5)]
        if u.kd_probs is not None:
            q0, q1 = int(u.qry_prefix[r0]), int(u.qry_prefix[r1])
            q_kd_np = u.kd_probs[q0:q1]
        else:
            q_kd_np = None
    else:
        start = torch.cat([u.start_full[r0:r1] for (u, r0, r1) in slices], dim=0).contiguous()
        skips = np.concatenate([u.skips[r0:r1] for (u, r0, r1) in slices], axis=0)
        is_q = np.concatenate([u.is_query[r0:r1] for (u, r0, r1) in slices], axis=0)
        has_l = np.concatenate([u.has_label[r0:r1] for (u, r0, r1) in slices], axis=0)
        l_rat = np.concatenate([u.label_rating[r0:r1] for (u, r0, r1) in slices], axis=0)
        l_y = np.concatenate([u.label_y[r0:r1] for (u, r0, r1) in slices], axis=0)
        own_rat_oh = np.concatenate([u.own_rating_onehot[r0:r1] for (u, r0, r1) in slices], axis=0)
        codes_list = []
        for i in range(5):
            parts = []
            offset = 0
            for (u, r0, r1) in slices:
                parts.append(u.stream_codes[i][r0:r1].astype(np.int64) + offset)
                offset += u.stream_n_entities[i]
            codes_list.append(np.concatenate(parts, axis=0))
        if all(u.kd_probs is not None for (u, _, _) in slices):
            q_kd_np = np.concatenate(
                [u.kd_probs[int(u.qry_prefix[r0]) : int(u.qry_prefix[r1])] for (u, r0, r1) in slices],
                axis=0,
            )
        else:
            q_kd_np = None

    n_rows = int(start.size(0))
    ans_rows_np = np.nonzero(~skips)[0].astype(np.int64)
    n_raw = int(len(ans_rows_np))
    qry_rows_np = np.nonzero(is_q & has_l)[0].astype(np.int64)
    if q_kd_np is not None:
        assert len(q_kd_np) == len(qry_rows_np), (
            f"Chunk KD alignment mismatch: kd={len(q_kd_np)} vs qry={len(qry_rows_np)}"
        )

    canon_to_ans = np.zeros(n_rows, dtype=np.int64)
    canon_to_ans[ans_rows_np] = np.arange(n_raw, dtype=np.int64)

    # WB11 causal preceding-query mapping for each answer row m in 0..M-1:
    # A paired query row always sits immediately at (ans_row - 1) with identical card code.
    prev_r = np.maximum(ans_rows_np - 1, 0)
    card_codes = codes_list[0]
    has_prev_q_np = (ans_rows_np > 0) & is_q[prev_r] & (card_codes[prev_r] == card_codes[ans_rows_np])
    prev_q_row_np = np.where(has_prev_q_np, prev_r, 0).astype(np.int64)
    ans_own_oh_np = own_rat_oh[ans_rows_np].copy()

    fg, fs, fp, ft, sub_lens, tss, sks, ents, fg_ans = [], [], [], [], [], [], [], [], []
    for i in range(5):
        r_fg, r_fs, r_fp, r_ft, r_sl, r_ts, r_sk, r_ent, r_fga = _build_stream_splits(
            codes_list[i], skips, canon_to_ans, padding_factor=padding_factor
        )
        fg.append(r_fg)
        fs.append(r_fs)
        fp.append(r_fp)
        ft.append(r_ft)
        sub_lens.append(r_sl)
        tss.append(r_ts)
        sks.append(r_sk)
        ents.append(r_ent)
        fg_ans.append(r_fga)

    ans_fg = ans_fs = ans_fp = ans_ft = ans_sub_lens = ans_tss = ans_sks = ans_ents = None
    if build_ans_splits and n_raw > 0:
        ans_skips_false = np.zeros(n_raw, dtype=bool)
        ans_fg, ans_fs, ans_fp, ans_ft, ans_sub_lens, ans_tss, ans_sks, ans_ents = (
            [], [], [], [], [], [], [], []
        )
        for i in range(5):
            a_fg, a_fs, a_fp, a_ft, a_sl, a_ts, a_sk, a_ent, _ = _build_stream_splits(
                codes_list[i][ans_rows_np], ans_skips_false, None, padding_factor=padding_factor
            )
            ans_fg.append(a_fg)
            ans_fs.append(a_fs)
            ans_fp.append(a_fp)
            ans_ft.append(a_ft)
            ans_sub_lens.append(a_sl)
            ans_tss.append(a_ts)
            ans_sks.append(a_sk)
            ans_ents.append(a_ent)

    return ChunkBatch(
        n_rows=n_rows,
        n_raw=n_raw,
        start=start,
        fg=fg,
        fs=fs,
        fp=fp,
        ft=ft,
        sub_lens=sub_lens,
        time_shift_selects=tss,
        skips=sks,
        split_entity_codes=ents,
        fg_ans=fg_ans,
        ans_rows=torch.from_numpy(ans_rows_np),
        qry_rows=torch.from_numpy(qry_rows_np),
        q_rating=torch.from_numpy(l_rat[qry_rows_np].astype(np.int64)),
        q_y=torch.from_numpy(l_y[qry_rows_np].astype(np.float32)),
        q_kd=None if q_kd_np is None else torch.from_numpy(q_kd_np.copy()),
        ans_fg=ans_fg,
        ans_fs=ans_fs,
        ans_fp=ans_fp,
        ans_ft=ans_ft,
        ans_sub_lens=ans_sub_lens,
        ans_time_shift_selects=ans_tss,
        ans_skips=ans_sks,
        ans_split_entity_codes=ans_ents,
        ans_own_rating_onehot=torch.from_numpy(ans_own_oh_np),
        ans_prev_qry_row=torch.from_numpy(prev_q_row_np),
        ans_has_prev_qry=torch.from_numpy(has_prev_q_np),
    )


class SimpleCarryTable:
    """Per-user carried state table `(has, tm_shift, S_fp32, cm_shift)` indexed directly by `0..E_s-1`."""

    def __init__(
        self,
        stream_n_entities: list[int],
        layer_steps: list[tuple[int, int]],
        d_model: int,
        n_heads: int,
        head_dim: int,
        device: torch.device,
        gpu_budget_mib: float = 2048.0,
        shift_dtype: torch.dtype = torch.float32,
    ):
        self.sizes = list(stream_n_entities)
        self.device = device
        self.shift_dtype = shift_dtype

        est_bytes = 0
        for (si, _) in layer_steps:
            E = self.sizes[si]
            est_bytes += E * (1 + n_heads * head_dim * head_dim * 4 + 2 * d_model * torch.finfo(shift_dtype).bits // 8)
        self.host = est_bytes > int(gpu_budget_mib * (1024 ** 2))
        self.store_device = torch.device("cpu") if self.host else device
        self.slots: dict[tuple[int, int], dict[str, Optional[torch.Tensor]]] = {}

    def lookup(self, stream: int, layer: int, codes: torch.Tensor, dtype: torch.dtype):
        slot = self.slots.get((stream, layer))
        if slot is None:
            return None
        idx = codes.cpu() if self.host else codes
        has = slot["has"].index_select(0, idx).to(self.device)
        tm = slot["tm"].index_select(0, idx).to(self.device, dtype=dtype)
        S = slot["S"].index_select(0, idx).to(self.device, dtype=torch.float32).contiguous()
        cm = None if slot["cm"] is None else slot["cm"].index_select(0, idx).to(self.device, dtype=dtype)
        return has, tm, S, cm

    @torch.no_grad()
    def commit(
        self,
        stream: int,
        layer: int,
        codes_list: list[torch.Tensor],
        tm_list: list[torch.Tensor],
        S_list: list[torch.Tensor],
        cm_list: list[Optional[torch.Tensor]],
        has_ns_list: list[torch.Tensor],
    ):
        codes = torch.cat(codes_list, dim=0)
        tm = torch.cat(tm_list, dim=0)
        S = torch.cat(S_list, dim=0)
        has_ns = torch.cat(has_ns_list, dim=0)
        has_cm = cm_list[0] is not None
        cm = torch.cat([c for c in cm_list if c is not None], dim=0) if has_cm else None

        slot = self.slots.get((stream, layer))
        if slot is None:
            E = self.sizes[stream]
            where = self.store_device
            slot = self.slots[(stream, layer)] = {
                "has": torch.zeros(E, dtype=torch.bool, device=where),
                "tm": torch.zeros((E, tm.size(1)), dtype=self.shift_dtype, device=where),
                "S": torch.zeros((E, *S.shape[1:]), dtype=torch.float32, device=where),
                "cm": None if not has_cm else torch.zeros((E, cm.size(1)), dtype=self.shift_dtype, device=where),
            }

        hit = torch.nonzero(has_ns).squeeze(-1)
        if hit.numel() == 0:
            return
        tgt = codes.index_select(0, hit).to(self.store_device)
        slot["has"].index_fill_(0, tgt, True)
        slot["tm"].index_copy_(0, tgt, tm.index_select(0, hit).to(self.store_device, dtype=self.shift_dtype))
        slot["S"].index_copy_(0, tgt, S.index_select(0, hit).to(self.store_device, dtype=torch.float32))
        if has_cm and cm is not None:
            slot["cm"].index_copy_(0, tgt, cm.index_select(0, hit).to(self.store_device, dtype=self.shift_dtype))


class CardFastToSlowConsolidation(nn.Module):
    """WB21-B2: One-way Fast (H2,H3) -> Slow (H0,H1) cross-head consolidation inside `card:0`.

    Aligned with RWKV-7's native decay_speed init where H2,H3 have faster decay (short-horizon
    episodic) and H0,H1 have slower decay (long-horizon semantic). Uses ONLY existing `wkv_state`
    (H=2, K=16 sequentially), adds +0 B persistent state (same 4x16x16 split 2+2), K=1 zero
    extra Picard coupling, and exact 0.000e+00 zero-init identity at step 0.
    """

    def __init__(self, d_model: int = 64, head_dim: int = 16, bottleneck: int = 16, gate_init_bias: float = -3.0):
        super().__init__()
        self.half_c = 2 * head_dim
        self.head_dim = head_dim
        self.norm_fast = nn.LayerNorm(self.half_c)
        self.fc = nn.Linear(self.half_c + d_model, bottleneck)
        self.W_gate = nn.Linear(bottleneck, 2)
        nn.init.zeros_(self.W_gate.weight)
        nn.init.constant_(self.W_gate.bias, float(gate_init_bias))
        self.W_v = nn.Linear(bottleneck, self.half_c, bias=False)
        self.W_a = nn.Linear(bottleneck, self.half_c, bias=False)
        nn.init.zeros_(self.W_v.weight)
        nn.init.zeros_(self.W_a.weight)

    def forward(self, out_fast_BT2K: torch.Tensor, x_BTC: torch.Tensor):
        B, T, _, K = out_fast_BT2K.shape
        nf = self.norm_fast(out_fast_BT2K.reshape(B, T, self.half_c))
        h = F.silu(self.fc(torch.cat([nf, x_BTC], dim=-1)))
        c_gate = torch.sigmoid(self.W_gate(h)).view(B, T, 2, 1)
        dv_slow = c_gate * self.W_v(h).view(B, T, 2, K)
        da_slow = c_gate * self.W_a(h).view(B, T, 2, K)
        return dv_slow, da_slow


class EntityCrossAttentionReadout(nn.Module):
    """WB20a: Query-Only Looped (L=2) 6-Token Cross-Entity Attention over RWKV streams.

    Operates strictly per Query row on [x0, Δ_card, Δ_deck, Δ_note, Δ_preset, Δ_user] in R^{6x64},
    runs L weight-tied rounds of 6x6 Multi-Head Self-Attention + SwiGLU FFN in d_attn=32 (H=4, K=8),
    and adds zero-init W_merge(E_0 + attn_pool(E)) residually to h_user before prehead_norm/head_p.
    Exact active params (+14,752 at ffn_dim=56 -> 184,733 total active < 185,057); zero shared
    weights with writer; bit-identical Answer path; +0 B persistent state.
    """

    def __init__(self, d_model: int = 64, d_attn: int = 32, n_heads: int = 4, ffn_dim: int = 56, n_loops: int = 2):
        super().__init__()
        assert d_attn % n_heads == 0
        self.d_model = d_model
        self.d_attn = d_attn
        self.n_heads = n_heads
        self.head_dim = d_attn // n_heads
        self.n_loops = int(n_loops)

        self.in_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(6)])
        self.proj_in = nn.Linear(d_model, d_attn, bias=False)
        self.tok_emb = nn.Parameter(torch.zeros(1, 6, d_attn))
        nn.init.normal_(self.tok_emb, std=0.02)

        self.norm1 = nn.LayerNorm(d_attn)
        self.W_qkv = nn.Linear(d_attn, 3 * d_attn, bias=False)
        self.W_o = nn.Linear(d_attn, d_attn, bias=False)
        self.norm2 = nn.LayerNorm(d_attn)
        self.W_gv = nn.Linear(d_attn, 2 * ffn_dim, bias=False)
        self.W_ffn = nn.Linear(ffn_dim, d_attn, bias=False)

        self.out_norm = nn.LayerNorm(d_attn)
        self.pool_score = nn.Parameter(torch.zeros(d_attn))
        self.W_merge = nn.Linear(d_attn, d_model, bias=False)
        nn.init.zeros_(self.W_merge.weight)

    def forward(self, tokens_list: list[torch.Tensor]) -> torch.Tensor:
        normed = torch.stack([ln(t.float()) for ln, t in zip(self.in_norms, tokens_list)], dim=1)
        E = self.proj_in(normed) + self.tok_emb
        Q = E.size(0)
        H, K = self.n_heads, self.head_dim
        for _ in range(self.n_loops):
            h = self.norm1(E)
            q, k, v = self.W_qkv(h).view(Q, 6, 3, H, K).unbind(dim=2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            att = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (K ** -0.5), dim=-1)
            a = torch.matmul(att, v).transpose(1, 2).reshape(Q, 6, self.d_attn)
            E = E + self.W_o(a)
            u, g = self.W_gv(self.norm2(E)).chunk(2, dim=-1)
            E = E + self.W_ffn(F.silu(u) * g)
        E_out = self.out_norm(E)
        w_pool = F.softmax((E_out * self.pool_score).sum(dim=-1, keepdim=True), dim=1)
        e_pool = (w_pool * E_out).sum(dim=1)
        return self.W_merge(E_out[:, 0, :] + e_pool)


class BilinearTokenShift(nn.Module):
    """WB17: Bilinear token shift `U(LN(P(x_t) * Q(x_{t-1})))` mixed into the 8 RWKV-7 branches.

    Zero-initialized `U` guarantees exact bit-for-bit identity with stock token shift at step 0,
    adds `+0 B` persistent state (reuses existing fp16 `x_shift`), and `bshift_lam` (no 'weight'
    in name) routes cleanly to AdamW wd=0 while 2D `P/Q/U.weight` route to Muon.
    """

    def __init__(self, d_model: int = 64, rank: int = 16, init_lam: float = 0.1):
        super().__init__()
        self.P = nn.Linear(d_model, rank, bias=False)
        self.Q = nn.Linear(d_model, rank, bias=False)
        self.norm = nn.LayerNorm(rank)
        self.U = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.U.weight)
        self.bshift_lam = nn.Parameter(torch.full((8, 1, 1, d_model), float(init_lam)))

    def forward(self, x_BTC: torch.Tensor, x_shift: torch.Tensor) -> torch.Tensor:
        z = self.norm(self.P(x_BTC) * self.Q(x_shift))
        bz = self.U(z)
        return self.bshift_lam * bz.unsqueeze(0)


def _gather_shift(x: torch.Tensor, select: torch.Tensor) -> torch.Tensor:
    return torch.gather(x, dim=1, index=select.unsqueeze(-1).expand(-1, -1, x.size(-1)))


def carry_layer(
    block,
    in_BTC: torch.Tensor,
    v0_BTC: torch.Tensor,
    select: torch.Tensor,
    skip: torch.Tensor,
    init: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    virt_tuple: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    use_v0_residual: bool = False,
    return_tdr_ctx: bool = False,
):
    """Run one `VariantRWKV7Layer` from optional carried `init`, with optional `split_interleave` virtual writes,
    optional `WB12-v0` cross-stream `v0` Value Residual, optional `WB17` bilinear token shift (`tm.bshift`),
    and optional `WB14` TDR read-only scan context (`return_tdr_ctx=True`)."""
    tm = block.time_mixer
    B, T, C = in_BTC.shape
    H, K = tm.H, tm.K
    device = in_BTC.device
    nonskip = ~skip
    has_nonskip = nonskip.any(dim=1)
    t_index = torch.arange(T, device=device).expand(B, T)
    first = torch.where(nonskip, t_index, torch.full_like(t_index, T)).amin(dim=1)
    last = torch.where(nonskip, t_index, torch.full_like(t_index, -1)).amax(dim=1).clamp(min=0)
    rows = torch.arange(B, device=device)
    head = None if init is None else (t_index <= first.unsqueeze(1)) & init[0].unsqueeze(1)

    x_BTC = tm.layer_norm(in_BTC)
    x_shift = _gather_shift(x_BTC, select)
    if head is not None:
        x_shift = torch.where(head.unsqueeze(-1), init[1].unsqueeze(1).to(x_shift.dtype), x_shift)

    rkvdag = torch.lerp(x_BTC.unsqueeze(0), x_shift.unsqueeze(0), tm.rkvdag_lerp)
    bshift = getattr(tm, "bshift", None)
    if bshift is not None:
        rkvdag = rkvdag + bshift(x_BTC, x_shift)
    r_BTC, k_BTC, v_BTC, d_BTC, a_BTC, g_BTC, k_scale_BTC, v_scale_BTC = rkvdag.unbind(dim=0)

    r_BTC = tm.W_r(r_BTC)
    k_BTC = tm.W_k(k_BTC)
    k_scale = torch.sigmoid(tm.k_scale_linear(k_scale_BTC))
    v_scale = torch.sigmoid(tm.v_scale_linear(v_scale_BTC))
    if tm.layer_id == 0 and not use_v0_residual:
        v_BTC = tm.W_v(v_BTC)
        v0_BTC = v_BTC
    else:
        v_lerp = torch.sigmoid(tm.v_lora_simple(v_BTC))
        v_BTC = torch.lerp(tm.W_v(v_BTC), v0_BTC, v_lerp)
    a_logit_BTC = tm.a_lora_simple(a_BTC)
    a_BTC = torch.sigmoid(a_logit_BTC)
    g_BTC = tm.lora_B_g(torch.sigmoid(tm.lora_A_g(g_BTC)))
    _d = -0.5 - F.softplus(-tm.d_lora_mlp(d_BTC))
    w_BTC = torch.exp(-torch.exp(_d.float()))

    r_BTHK = r_BTC.view(B, T, H, K)
    v_raw_BTHK = v_BTC.view(B, T, H, K)
    v_BTHK = v_scale.unsqueeze(-1) * F.normalize(v_raw_BTHK, dim=-1, p=2.0)
    w_BTHK = w_BTC.view(B, T, H, K)
    a_BTHK = a_BTC.view(B, T, H, K)
    k_BTHK = k_scale.unsqueeze(-1) * F.normalize(k_BTC.view(B, T, H, K), dim=-1, p=2.0)
    kd_BTHK = k_BTHK
    k_BTHK = k_BTHK * a_BTHK

    if init is not None:
        state0 = init[2]
    else:
        state0 = torch.zeros(B, H, K, K, dtype=torch.float32, device=device)

    tdr_ctx = None
    f2s_bridge = getattr(tm, "f2s_bridge", None)
    if f2s_bridge is not None:
        # WB21-B2: One-way Fast (H2,H3) -> Slow (H0,H1) consolidation using stock wkv_state (H=2, K=16)
        assert H == 4, f"WB21-B2 requires H=4, got H={H}"
        if virt_tuple is None:
            out_f, st_f = wkv_state(
                r_BTHK[:, :, 2:, :].contiguous(),
                k_BTHK[:, :, 2:, :].contiguous(),
                v_BTHK[:, :, 2:, :].contiguous(),
                w_BTHK[:, :, 2:, :].contiguous(),
                a_BTHK[:, :, 2:, :].contiguous(),
                kd_BTHK[:, :, 2:, :].contiguous(),
                skip,
                state0[:, 2:, :, :].contiguous(),
            )
            dv_s, da_s = f2s_bridge(out_f, x_BTC)
            v_s = v_scale[:, :, :2].unsqueeze(-1) * F.normalize(v_raw_BTHK[:, :, :2, :] + dv_s, dim=-1, p=2.0)
            a_s = torch.sigmoid(a_logit_BTC.view(B, T, H, K)[:, :, :2, :] + da_s)
            kd_s = kd_BTHK[:, :, :2, :].contiguous()
            k_s = (kd_s * a_s).contiguous()
            out_s, st_s = wkv_state(
                r_BTHK[:, :, :2, :].contiguous(),
                k_s,
                v_s.contiguous(),
                w_BTHK[:, :, :2, :].contiguous(),
                a_s.contiguous(),
                kd_s,
                skip,
                state0[:, :2, :, :].contiguous(),
            )
        else:
            kv, vv, av, kdv = virt_tuple
            dt = r_BTHK.dtype
            def _pack2(real_t, virt_t):
                return torch.stack([real_t, virt_t], dim=2).reshape(B, 2 * T, 2, K)
            sk2 = torch.stack([skip, skip], dim=2).reshape(B, 2 * T)
            out2_f, st_f = wkv_state(
                _pack2(r_BTHK[:, :, 2:, :], torch.zeros_like(r_BTHK[:, :, 2:, :])),
                _pack2(k_BTHK[:, :, 2:, :], kv[:, :, 2:, :].to(dt)),
                _pack2(v_BTHK[:, :, 2:, :], vv[:, :, 2:, :].to(dt)),
                _pack2(w_BTHK[:, :, 2:, :], torch.ones_like(w_BTHK[:, :, 2:, :])),
                _pack2(a_BTHK[:, :, 2:, :], av[:, :, 2:, :].to(dt)),
                _pack2(kd_BTHK[:, :, 2:, :], kdv[:, :, 2:, :].to(dt)),
                sk2,
                state0[:, 2:, :, :].contiguous(),
            )
            out_f = out2_f[:, 0::2, :, :].contiguous()
            dv_s, da_s = f2s_bridge(out_f, x_BTC)
            v_s = v_scale[:, :, :2].unsqueeze(-1) * F.normalize(v_raw_BTHK[:, :, :2, :] + dv_s, dim=-1, p=2.0)
            a_s = torch.sigmoid(a_logit_BTC.view(B, T, H, K)[:, :, :2, :] + da_s)
            kd_s = kd_BTHK[:, :, :2, :]
            k_s = kd_s * a_s
            out2_s, st_s = wkv_state(
                _pack2(r_BTHK[:, :, :2, :], torch.zeros_like(r_BTHK[:, :, :2, :])),
                _pack2(k_s, kv[:, :, :2, :].to(dt)),
                _pack2(v_s, vv[:, :, :2, :].to(dt)),
                _pack2(w_BTHK[:, :, :2, :], torch.ones_like(w_BTHK[:, :, :2, :])),
                _pack2(a_s, av[:, :, :2, :].to(dt)),
                _pack2(kd_s, kdv[:, :, :2, :].to(dt)),
                sk2,
                state0[:, :2, :, :].contiguous(),
            )
            out_s = out2_s[:, 0::2, :, :].contiguous()
        out_BTHK = torch.cat([out_s, out_f], dim=2).contiguous()
        state_T = torch.cat([st_s, st_f], dim=1).contiguous()
        k_BTHK = torch.cat([k_s, k_BTHK[:, :, 2:, :]], dim=2)
        v_BTHK = torch.cat([v_s, v_BTHK[:, :, 2:, :]], dim=2)
    elif virt_tuple is None:
        out_BTHK, state_T = wkv_state(r_BTHK, k_BTHK, v_BTHK, w_BTHK, a_BTHK, kd_BTHK, skip, state0)
        if return_tdr_ctx:
            tdr_ctx = (k_BTHK, v_BTHK, w_BTHK, a_BTHK, kd_BTHK, skip, state0, False)
    else:
        kv, vv, av, kdv = virt_tuple
        dt = r_BTHK.dtype
        r2 = torch.stack([r_BTHK, torch.zeros_like(r_BTHK)], dim=2).reshape(B, 2 * T, H, K)
        k2 = torch.stack([k_BTHK, kv.to(dt)], dim=2).reshape(B, 2 * T, H, K)
        v2 = torch.stack([v_BTHK, vv.to(dt)], dim=2).reshape(B, 2 * T, H, K)
        w2 = torch.stack([w_BTHK, torch.ones_like(w_BTHK)], dim=2).reshape(B, 2 * T, H, K)
        a2 = torch.stack([a_BTHK, av.to(dt)], dim=2).reshape(B, 2 * T, H, K)
        kd2 = torch.stack([kd_BTHK, kdv.to(dt)], dim=2).reshape(B, 2 * T, H, K)
        sk2 = torch.stack([skip, skip], dim=2).reshape(B, 2 * T)
        out2, state_T = wkv_state(r2, k2, v2, w2, a2, kd2, sk2, state0)
        out_BTHK = out2[:, 0::2, :, :].contiguous()
        if return_tdr_ctx:
            tdr_ctx = (k2, v2, w2, a2, kd2, sk2, state0, True)

    out_BTC = tm.out_group_norm(out_BTHK.reshape(B * T, C)).view(B, T, C)
    bonus_BTC = ((r_BTHK * tm.bonus * k_BTHK).sum(dim=-1, keepdim=True) * v_BTHK).view(B, T, C)
    x_out = in_BTC + tm.dropout(tm.W_o(g_BTC * (out_BTC + bonus_BTC)))

    with torch.no_grad():
        final_tm = x_BTC[rows, last].detach()

    if block.cmix_stripped:
        if return_tdr_ctx:
            return x_out, v0_BTC, (final_tm, state_T.detach(), None, has_nonskip), tdr_ctx
        return x_out, v0_BTC, (final_tm, state_T.detach(), None, has_nonskip)

    cm = block.channel_mixer
    xc = cm.layer_norm(x_out)
    xc_shift = _gather_shift(xc, select)
    if head is not None and init[3] is not None:
        xc_shift = torch.where(head.unsqueeze(-1), init[3].unsqueeze(1).to(xc_shift.dtype), xc_shift)
    kc = cm.W_k(torch.lerp(xc, xc_shift, cm.lerp_k))
    y = x_out + cm.dropout(cm.W_v(torch.square(F.relu(kc))))

    with torch.no_grad():
        final_cm = xc[rows, last].detach()
    if return_tdr_ctx:
        return block.dropout(y), v0_BTC, (final_tm, state_T.detach(), final_cm, has_nonskip), tdr_ctx
    return block.dropout(y), v0_BTC, (final_tm, state_T.detach(), final_cm, has_nonskip)


def _apply_start_zero_features(model, start: torch.Tensor) -> torch.Tensor:
    if model.zero_features_on:
        z_idx = torch.tensor(model.zero_features, dtype=torch.long, device=start.device)
        return start.index_fill(-1, z_idx, 0.0)
    return start


def forward_chunk_stock(
    model,
    chunk: ChunkBatch,
    carry_table: Optional[SimpleCarryTable] = None,
    commit_carry: bool = True,
    cross_stream_v0: bool = False,
) -> torch.Tensor:
    """Exact carried-state forward for any stock `VariantSrsRWKV` (`sm99`, `sm72e25`, `6L`, `5L`).

    Returns Instant logits `[chunk.n_rows, 4]`.
    """
    D = model.d_model
    bs = _apply_start_zero_features(model, chunk.start)
    x = model.features2card(bs)

    max_l_for_stream: dict[int, int] = {}
    for (si, li) in model.layer_steps:
        max_l_for_stream[si] = max(max_l_for_stream.get(si, -1), li)
    streams_with_l1 = {si for (si, li) in model.layer_steps if li > 0}
    v0s: list[Optional[list[Optional[torch.Tensor]]]] = [
        [None] * len(chunk.sub_lens[i]) if i in streams_with_l1 else None for i in range(5)
    ]
    v0_canon: Optional[torch.Tensor] = None

    in_grad = torch.is_grad_enabled()
    for step_idx, (i, l) in enumerate(model.layer_steps):
        blk = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(l))
        use_v0 = cross_stream_v0 and (step_idx > 0) and (l == 0)
        v0_splits = v0_canon.index_select(0, chunk.fg[i]).split(chunk.fs[i]) if use_v0 else None
        outs = []
        v0_outs = [] if (cross_stream_v0 and step_idx == 0) else None
        c_codes, c_tm, c_S, c_cm, c_hns = [], [], [], [], []
        for s, xs in enumerate(x.index_select(0, chunk.fg[i]).split(chunk.fs[i])):
            L = chunk.sub_lens[i][s]
            xin = xs.view(-1, L, D)
            if use_v0:
                v0in = v0_splits[s].view(-1, L, D)
            else:
                v0in = torch.empty_like(xin) if l == 0 else v0s[i][s]
            init = (
                None
                if carry_table is None
                else carry_table.lookup(i, l, chunk.split_entity_codes[i][s], xin.dtype)
            )
            xo, v0_out, final = carry_layer(
                blk, xin, v0in, chunk.time_shift_selects[i][s], chunk.skips[i][s], init,
                virt_tuple=None, use_v0_residual=use_v0,
            )
            if l == 0 and v0s[i] is not None:
                v0s[i][s] = v0_out
            if v0_outs is not None:
                v0_outs.append(v0_out.reshape(-1, D))
            outs.append(xo.reshape(-1, D))
            if carry_table is not None and commit_carry:
                c_codes.append(chunk.split_entity_codes[i][s])
                c_tm.append(final[0])
                c_S.append(final[1])
                c_cm.append(final[2])
                c_hns.append(final[3])

        gathered = torch.cat(outs, dim=0).index_select(0, chunk.fp[i])
        if in_grad:
            x = x.index_copy(0, chunk.ft[i], gathered)
        else:
            x.index_copy_(0, chunk.ft[i], gathered)
        del outs, gathered

        if v0_outs is not None:
            v0_g = torch.cat(v0_outs, dim=0).index_select(0, chunk.fp[i])
            v0_canon = torch.empty_like(x)
            if in_grad:
                v0_canon = v0_canon.index_copy(0, chunk.ft[i], v0_g)
            else:
                v0_canon.index_copy_(0, chunk.ft[i], v0_g)
            del v0_outs, v0_g

        if l == max_l_for_stream.get(i, -1) and v0s[i] is not None:
            v0s[i] = None

        if carry_table is not None and commit_carry:
            carry_table.commit(i, l, c_codes, c_tm, c_S, c_cm, c_hns)

    logits = instant_head_logits(model, x.unsqueeze(0)).squeeze(0)
    return logits


def forward_chunk_self_replace(
    model,
    writer,
    chunk: ChunkBatch,
    wb_streams: tuple[int, ...] = (0, 1, 2),
    picard_k: int = 3,
    unroll_steps: int = 2,
    carry_table: Optional[SimpleCarryTable] = None,
    commit_carry: bool = True,
    force_zero_gate: bool = False,
    use_answer_only_nonfinal: bool = True,
    cross_stream_v0: bool = False,
    use_surprise: bool = False,
    use_tdr: bool = False,
    tdr_context_free: bool = False,
    attn_readout: Optional[nn.Module] = None,
    freeze_trunk_for_attn: bool = False,
):
    """Carried-state Picard Self-Replace forward via `split_interleave + wkv_state`.

    - `WB08`: when `use_answer_only_nonfinal=True` and `not use_surprise` and `chunk.ans_fg is not None`,
      runs passes `p = 0 .. picard_k - 2` strictly on answer rows (`~53%` of tokens, `0.0e+00` diff!)
      and caches `features2card(bs)` outside the Picard loop.
    - `WB12-v0`: when `cross_stream_v0=True`, routes canonical `card:0` `v0` into upper streams'
      `v_lora_simple` (`+0` extra params, `+0 B` state).
    - `WB11`: when `use_surprise=True`, passes strictly causal `[y_true_4 - p_query, has_query]`
      (`5` floats per answer row) from pass `p - 1` into `writer`.
    - `WB14`: when `use_tdr=True`, on the final Picard pass (`is_last`) performs a Query-Only (`skip=True`)
      Writer-Tied Top-Down Re-Read `y_s = S_s^{t-1} @ q_s` over `wb_streams` after `user:0` (`+0 B` state,
      zero Answer-row or Picard perturbation).
    """
    D = model.d_model
    idx_to_sname = {0: "card", 1: "deck", 2: "note", 3: "preset", 4: "user"}
    wb_set = set(wb_streams)
    outer_grad = torch.is_grad_enabled()

    max_l_for_stream: dict[int, int] = {}
    for (si, li) in model.layer_steps:
        max_l_for_stream[si] = max(max_l_for_stream.get(si, -1), li)
    streams_with_l1 = {si for (si, li) in model.layer_steps if li > 0}

    bs = _apply_start_zero_features(model, chunk.start)
    ans_rows = chunk.ans_rows
    can_ans_only = bool(use_answer_only_nonfinal and (not use_surprise) and (chunk.ans_fg is not None))

    # WB08: Cache `features2card(bs)` outside the Picard loop (recompute with grad only once when grad starts)
    x0_nograd: Optional[torch.Tensor] = None
    x0_grad: Optional[torch.Tensor] = None
    first_grad_pass = picard_k if freeze_trunk_for_attn else ((picard_k - unroll_steps) if outer_grad else picard_k)
    if first_grad_pass > 0:
        with torch.no_grad():
            x0_nograd = model.features2card(bs)

    h_sup_ans: Optional[torch.Tensor] = None
    h_stream_ans: dict[int, torch.Tensor] = {}
    surp_ans: Optional[torch.Tensor] = None
    gate_means: dict[str, float] = {}

    for p in range(picard_k):
        is_last = (p == picard_k - 1)
        pass_grad = outer_grad and (p >= first_grad_pass)
        ans_only = (not is_last) and can_ans_only

        with torch.set_grad_enabled(pass_grad):
            virt_by_stream: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            if p > 0:
                sup_proj = writer.encode_sup(h_sup_ans)
                for si in wb_streams:
                    sname = idx_to_sname[si]
                    if use_surprise:
                        _, k_v, v_v, _, a_v, kd_v, g_mean = writer.forward_stream(
                            sname,
                            h_sup_ans,
                            h_stream_ans[si],
                            sup_proj=sup_proj,
                            force_zero_gate=force_zero_gate,
                            surprise=surp_ans,
                        )
                    else:
                        _, k_v, v_v, _, a_v, kd_v, g_mean = writer.forward_stream(
                            sname,
                            h_sup_ans,
                            h_stream_ans[si],
                            sup_proj=sup_proj,
                            force_zero_gate=force_zero_gate,
                        )
                    virt_by_stream[si] = (k_v, v_v, a_v, kd_v)
                    if is_last:
                        gate_means[sname] = float(g_mean.item())

            if pass_grad:
                if x0_grad is None:
                    x0_grad = model.features2card(bs)
                x = x0_grad.index_select(0, ans_rows) if ans_only else x0_grad
            else:
                x = x0_nograd.index_select(0, ans_rows) if ans_only else x0_nograd.clone()

            x0_last: Optional[torch.Tensor] = None
            if is_last and use_tdr and tdr_context_free:
                x0_last = x if pass_grad else x.clone()
            attn_steps: Optional[list[torch.Tensor]] = None
            if is_last and attn_readout is not None:
                attn_steps = [x if pass_grad else x.clone()]

            if ans_only:
                cur_fg, cur_fs, cur_fp, cur_ft = chunk.ans_fg, chunk.ans_fs, chunk.ans_fp, chunk.ans_ft
                cur_lens, cur_tss, cur_sks, cur_ents = (
                    chunk.ans_sub_lens, chunk.ans_time_shift_selects, chunk.ans_skips, chunk.ans_split_entity_codes
                )
                cur_fg_ans = chunk.ans_fg  # canonical index 0..M-1 IS the answer index!
            else:
                cur_fg, cur_fs, cur_fp, cur_ft = chunk.fg, chunk.fs, chunk.fp, chunk.ft
                cur_lens, cur_tss, cur_sks, cur_ents = (
                    chunk.sub_lens, chunk.time_shift_selects, chunk.skips, chunk.split_entity_codes
                )
                cur_fg_ans = chunk.fg_ans

            v0s: list[Optional[list[Optional[torch.Tensor]]]] = [
                [None] * len(cur_lens[i]) if i in streams_with_l1 else None for i in range(5)
            ]
            v0_canon: Optional[torch.Tensor] = None
            next_h_stream_ans: dict[int, torch.Tensor] = {}
            h_stream_last: dict[int, torch.Tensor] = {}
            tdr_ctx_by_stream: dict[int, list] = {}

            for step_idx, (i, l) in enumerate(model.layer_steps):
                blk = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(l))
                H_i, K_i = blk.time_mixer.H, blk.time_mixer.K
                has_virt = (p > 0) and (l == 0) and (i in wb_set)
                want_tdr = is_last and use_tdr and (l == 0) and (i in wb_set)
                use_v0 = cross_stream_v0 and (step_idx > 0) and (l == 0)
                v0_splits = v0_canon.index_select(0, cur_fg[i]).split(cur_fs[i]) if use_v0 else None

                if has_virt:
                    k_v, v_v, a_v, kd_v = virt_by_stream[i]
                    kv_splits = k_v.index_select(0, cur_fg_ans[i]).split(cur_fs[i])
                    vv_splits = v_v.index_select(0, cur_fg_ans[i]).split(cur_fs[i])
                    av_splits = a_v.index_select(0, cur_fg_ans[i]).split(cur_fs[i])
                    kdv_splits = kd_v.index_select(0, cur_fg_ans[i]).split(cur_fs[i])
                else:
                    kv_splits = vv_splits = av_splits = kdv_splits = None

                outs = []
                v0_outs = [] if (cross_stream_v0 and step_idx == 0) else None
                tdr_ctxs = [] if want_tdr else None
                c_codes, c_tm, c_S, c_cm, c_hns = [], [], [], [], []
                for s, xs in enumerate(x.index_select(0, cur_fg[i]).split(cur_fs[i])):
                    L = cur_lens[i][s]
                    xin = xs.view(-1, L, D)
                    B_s = xin.size(0)
                    if use_v0:
                        v0in = v0_splits[s].view(-1, L, D)
                    else:
                        v0in = torch.empty_like(xin) if l == 0 else v0s[i][s]
                    init = (
                        None
                        if carry_table is None
                        else carry_table.lookup(i, l, cur_ents[i][s], xin.dtype)
                    )
                    vt = (
                        None
                        if not has_virt
                        else (
                            kv_splits[s].view(B_s, L, H_i, K_i),
                            vv_splits[s].view(B_s, L, H_i, K_i),
                            av_splits[s].view(B_s, L, H_i, K_i),
                            kdv_splits[s].view(B_s, L, H_i, K_i),
                        )
                    )
                    if want_tdr:
                        xo, v0_out, final, tdr_ctx = carry_layer(
                            blk, xin, v0in, cur_tss[i][s], cur_sks[i][s], init,
                            virt_tuple=vt, use_v0_residual=use_v0, return_tdr_ctx=True,
                        )
                        tdr_ctxs.append(tdr_ctx)
                    else:
                        xo, v0_out, final = carry_layer(
                            blk, xin, v0in, cur_tss[i][s], cur_sks[i][s], init,
                            virt_tuple=vt, use_v0_residual=use_v0,
                        )
                    if l == 0 and v0s[i] is not None:
                        v0s[i][s] = v0_out
                    if v0_outs is not None:
                        v0_outs.append(v0_out.reshape(-1, D))
                    outs.append(xo.reshape(-1, D))
                    if is_last and carry_table is not None and commit_carry:
                        c_codes.append(cur_ents[i][s])
                        c_tm.append(final[0])
                        c_S.append(final[1])
                        c_cm.append(final[2])
                        c_hns.append(final[3])

                gathered = torch.cat(outs, dim=0).index_select(0, cur_fp[i])
                if pass_grad:
                    x = x.index_copy(0, cur_ft[i], gathered)
                else:
                    x.index_copy_(0, cur_ft[i], gathered)
                del outs, gathered
                if has_virt:
                    del kv_splits, vv_splits, av_splits, kdv_splits
                    del virt_by_stream[i]

                if v0_outs is not None:
                    v0_g = torch.cat(v0_outs, dim=0).index_select(0, cur_fp[i])
                    v0_canon = torch.empty_like(x)
                    if pass_grad:
                        v0_canon = v0_canon.index_copy(0, cur_ft[i], v0_g)
                    else:
                        v0_canon.index_copy_(0, cur_ft[i], v0_g)
                    del v0_outs, v0_g

                if l == max_l_for_stream.get(i, -1) and v0s[i] is not None:
                    v0s[i] = None

                if (not is_last) and (l == 0) and (i in wb_set):
                    next_h_stream_ans[i] = x.clone() if (ans_only and not pass_grad) else (
                        x if ans_only else x.index_select(0, ans_rows)
                    )
                if want_tdr:
                    h_stream_last[i] = x if pass_grad else x.clone()
                    tdr_ctx_by_stream[i] = tdr_ctxs
                if attn_steps is not None:
                    attn_steps.append(x if pass_grad else x.clone())

                if is_last and carry_table is not None and commit_carry:
                    carry_table.commit(i, l, c_codes, c_tm, c_S, c_cm, c_hns)

            if not is_last:
                h_sup_ans = x if ans_only else x.index_select(0, ans_rows)
                h_stream_ans = next_h_stream_ans
                if use_surprise:
                    # Strictly causal surprise [y_true_4 - p_query, has_query] from paired preceding query row
                    prev_lg = instant_head_logits(model, x.unsqueeze(0)).squeeze(0)
                    p_q = F.softmax(prev_lg.index_select(0, chunk.ans_prev_qry_row).float(), dim=-1)
                    has_q = chunk.ans_has_prev_qry.unsqueeze(-1)
                    diff4 = torch.where(has_q, chunk.ans_own_rating_onehot - p_q, torch.zeros_like(p_q))
                    surp_ans = torch.cat([diff4, has_q.float()], dim=-1)
                    del prev_lg, p_q, diff4
            else:
                if use_tdr:
                    # WB14: Query-Only Writer-Tied Top-Down Re-Read (encoding-specificity read of S_s^{t-1})
                    h_sup_q = x0_last if tdr_context_free else x
                    sup_proj_q = writer.encode_sup(h_sup_q)
                    o_parts = []
                    for si in wb_streams:
                        sname = idx_to_sname[si]
                        tm_i = model.rwkv_modules[si].blocks[0].time_mixer
                        H_i, K_i = tm_i.H, tm_i.K
                        q_canon = writer.compute_tdr_query(
                            sname, h_sup_q, h_stream_last[si], sup_proj_q=sup_proj_q
                        )
                        ctx_list = tdr_ctx_by_stream[si]
                        dt_i = ctx_list[0][0].dtype
                        q_splits = q_canon.to(dt_i).index_select(0, cur_fg[si]).split(cur_fs[si])
                        y_outs = []
                        for s, (k_c, v_c, w_c, a_c, kd_c, sk_c, st0_c, is_doubled) in enumerate(ctx_list):
                            L = cur_lens[si][s]
                            q_s = q_splits[s].view(-1, L, H_i, K_i)
                            B_s = q_s.size(0)
                            sk_orig = cur_sks[si][s]
                            q_only = torch.where(sk_orig.unsqueeze(-1).unsqueeze(-1), q_s, torch.zeros_like(q_s))
                            sk_m = sk_c.unsqueeze(-1).unsqueeze(-1)
                            k_tdr = torch.where(sk_m, torch.zeros_like(k_c), k_c)
                            v_tdr = torch.where(sk_m, torch.zeros_like(v_c), v_c)
                            a_tdr = torch.where(sk_m, torch.zeros_like(a_c), a_c)
                            kd_tdr = torch.where(sk_m, torch.zeros_like(kd_c), kd_c)
                            w_tdr = torch.where(sk_m, torch.ones_like(w_c), w_c)
                            if is_doubled:
                                r_tdr = torch.stack([q_only, torch.zeros_like(q_only)], dim=2).reshape(
                                    B_s, 2 * L, H_i, K_i
                                )
                                out_tdr, _ = wkv_state(r_tdr, k_tdr, v_tdr, w_tdr, a_tdr, kd_tdr, sk_c, st0_c)
                                y_s = out_tdr[:, 0::2, :, :].reshape(-1, D)
                            else:
                                out_tdr, _ = wkv_state(q_only, k_tdr, v_tdr, w_tdr, a_tdr, kd_tdr, sk_c, st0_c)
                                y_s = out_tdr.reshape(-1, D)
                            y_outs.append(y_s)
                        y_g = torch.cat(y_outs, dim=0).index_select(0, cur_fp[si])
                        y_canon = torch.zeros_like(x)
                        if pass_grad:
                            y_canon = y_canon.index_copy(0, cur_ft[si], y_g)
                        else:
                            y_canon.index_copy_(0, cur_ft[si], y_g)
                        o_parts.append(writer.project_tdr_out(sname, y_canon))
                        del q_canon, q_splits, y_outs, y_g, y_canon, tdr_ctx_by_stream[si]
                    o_cat = torch.cat(o_parts, dim=-1)
                    x_norm = model.prehead_dropout(model.prehead_norm(x))
                    pre_relu = model.head_p[0](x_norm).float() + writer.tdr_head(o_cat)
                    logits = model.p_linear(F.relu(pre_relu))
                    del o_parts, o_cat, h_stream_last
                elif attn_readout is not None:
                    # WB20a: Query-Only Looped 6-Token Cross-Entity Attention Readout
                    head_grad = outer_grad and (pass_grad or freeze_trunk_for_attn)
                    with torch.set_grad_enabled(head_grad):
                        q_idx = chunk.qry_rows
                        if q_idx.numel() > 0:
                            q_toks = [attn_steps[0].index_select(0, q_idx)]
                            for s_i in range(len(attn_steps) - 1):
                                q_toks.append(
                                    attn_steps[s_i + 1].index_select(0, q_idx) - attn_steps[s_i].index_select(0, q_idx)
                                )
                            delta_q = attn_readout(q_toks).to(x.dtype)
                            x_q = x.index_select(0, q_idx) + delta_q
                            lg_q = instant_head_logits(model, x_q.unsqueeze(0)).squeeze(0)
                            logits = x.new_zeros((x.size(0), 4), dtype=lg_q.dtype)
                            if head_grad:
                                logits = logits.index_copy(0, q_idx, lg_q)
                            else:
                                logits.index_copy_(0, q_idx, lg_q)
                            del q_toks, delta_q, x_q, lg_q
                        else:
                            logits = x.new_zeros((x.size(0), 4), dtype=torch.float32)
                    del attn_steps
                else:
                    logits = instant_head_logits(model, x.unsqueeze(0)).squeeze(0)

    return logits, gate_means
