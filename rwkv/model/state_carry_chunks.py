"""Vectorized carried-state chunking & `split_interleave + wkv_state` engine for Anki-RWKV.

Supports:
1. Exact full-user featurization (`add_segment_features` + `add_queries` + consistent
   whole-user random `id_encodings` & `day_offset` baselines) with `int64`-safe entity
   remapping (avoids `int32` overflow on `ID_PLACEHOLDER + card_id` for missing notes).
2. Review-aligned chunk slicing (never splits a `[query, answer]` pair, guaranteeing every
   entity in every chunk has `>= 1` non-skipped answer row) AND multi-user short packing
   into uniform `~chunk_reviews` training batches.
3. Exact carried-state (`tm_shift`, WKV `S`, `cm_shift`) forward/backward for:
   - Stock `VariantSrsRWKV` (`sm72e25` 13L, `6L d2_ctl`, `5L d1_ctl`)
   - Multi-stream Self-Replace (`5L d1_cdn_shared24`) via `split_interleave + wkv_state`,
     eliminating bucket-rebuild overhead and carrying exact post-virtual-write `S_T`
     across chunks with `unroll=1` (DEQ) or `unroll=2` Picard backprop.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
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
    start_full: torch.Tensor        # [N_rows, C_in] bfloat16
    stream_codes: list[np.ndarray]  # 5 x [N_rows] int32 (0..E_s-1), in BATCH_STREAMS order
    stream_n_entities: list[int]    # 5 ints
    skips: np.ndarray               # [N_rows] bool
    is_query: np.ndarray            # [N_rows] bool
    has_label: np.ndarray           # [N_rows] bool
    label_rating: np.ndarray        # [N_rows] int8 (0..3)
    label_y: np.ndarray             # [N_rows] float32
    ans_positions: np.ndarray       # [n_raw] int64 canonical indices of answer rows
    qry_prefix: np.ndarray          # [N_rows + 1] int64 cumsum of (is_query & has_label)
    kd_probs: Optional[np.ndarray] = None  # [n_qry_user, 4] float16 or None
    gaps_qry: Optional[np.ndarray] = None  # [n_qry_user] int64 or None


@dataclass
class ChunkBatch:
    n_rows: int
    n_raw: int
    start: torch.Tensor                  # [N_tot, C_in] bf16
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
        # Greedily extend bucket [i..j] while wasted padding <= budget
        j = i
        cum_cnt = int(cnts[i])
        cum_tok = int(uniq_l[i] * cnts[i])
        best_j = i
        while j + 1 < n_u:
            nxt_l = int(uniq_l[j + 1])
            nxt_cnt = cum_cnt + int(cnts[j + 1])
            nxt_tok = cum_tok + int(nxt_l * cnts[j + 1])
            pad = nxt_cnt * nxt_l - nxt_tok
            # Keep padding ratio modest per bucket & within overall allowed excess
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
    canon_to_ans: np.ndarray,
    padding_factor: float = 0.9,
):
    """Build canonical gather/scatter indices & padded `(B_s, L_s)` split tensors in pure NumPy."""
    n_rows = len(codes)
    order = np.argsort(codes, kind="mergesort")
    sorted_codes = codes[order]

    # Run boundaries for each unique entity present in this chunk/batch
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

        # Vectorized scatter into [B_s, L_s]
        tot_valid = int(s_lens.sum())
        row_ids = np.repeat(np.arange(B_s, dtype=np.int64), s_lens)
        # Position within each sequence: arange(tot_valid) - repeat(cumsum_starts, s_lens)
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

        # Vectorized time_shift_select matching `rwkv/prepare_batch.py:186-209` bit-for-bit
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
    fg_ans = canon_to_ans[clamped_gather]

    return (
        torch.from_numpy(clamped_gather),
        fs,
        torch.from_numpy(valid_pos),
        torch.from_numpy(valid_tgt),
        sub_lens,
        ts_list,
        sk_list,
        ent_list,
        torch.from_numpy(fg_ans),
    )


def build_chunk_batch(
    slices: list[tuple[FullUserData, int, int]],
    padding_factor: float = 0.9,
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

        # Estimate table footprint across all (stream, layer) slots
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

        # Only commit entities that had >=1 non-skipped answer row in this chunk
        hit = torch.nonzero(has_ns).squeeze(-1)
        if hit.numel() == 0:
            return
        tgt = codes.index_select(0, hit).to(self.store_device)
        slot["has"].index_fill_(0, tgt, True)
        slot["tm"].index_copy_(0, tgt, tm.index_select(0, hit).to(self.store_device, dtype=self.shift_dtype))
        slot["S"].index_copy_(0, tgt, S.index_select(0, hit).to(self.store_device, dtype=torch.float32))
        if has_cm and cm is not None:
            slot["cm"].index_copy_(0, tgt, cm.index_select(0, hit).to(self.store_device, dtype=self.shift_dtype))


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
):
    """Run one `VariantRWKV7Layer` from optional carried `init`, with optional `split_interleave` virtual writes.

    When `virt_tuple = (k_v, v_v, a_v, kd_v)` (`[B, T, H, K]` in `in_BTC.dtype`) is given,
    interleaves each real step with its own post-answer virtual delta-rule update (`w_v = 1`, `r_v = 0`,
    `sk2 = stack([skip, skip])`) and runs `wkv_state` at `2T`, returning exact real outputs `out[:, 0::2]`
    and exact post-virtual-write `final_S`!
    """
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
    r_BTC, k_BTC, v_BTC, d_BTC, a_BTC, g_BTC, k_scale_BTC, v_scale_BTC = rkvdag.unbind(dim=0)

    r_BTC = tm.W_r(r_BTC)
    k_BTC = tm.W_k(k_BTC)
    k_scale = torch.sigmoid(tm.k_scale_linear(k_scale_BTC))
    v_scale = torch.sigmoid(tm.v_scale_linear(v_scale_BTC))
    if tm.layer_id == 0:
        v_BTC = tm.W_v(v_BTC)
        v0_BTC = v_BTC
    else:
        v_lerp = torch.sigmoid(tm.v_lora_simple(v_BTC))
        v_BTC = torch.lerp(tm.W_v(v_BTC), v0_BTC, v_lerp)
    a_BTC = torch.sigmoid(tm.a_lora_simple(a_BTC))
    g_BTC = tm.lora_B_g(torch.sigmoid(tm.lora_A_g(g_BTC)))
    _d = -0.5 - F.softplus(-tm.d_lora_mlp(d_BTC))
    w_BTC = torch.exp(-torch.exp(_d.float()))

    r_BTHK = r_BTC.view(B, T, H, K)
    v_BTHK = v_scale.unsqueeze(-1) * F.normalize(v_BTC.view(B, T, H, K), dim=-1, p=2.0)
    w_BTHK = w_BTC.view(B, T, H, K)
    a_BTHK = a_BTC.view(B, T, H, K)
    k_BTHK = k_scale.unsqueeze(-1) * F.normalize(k_BTC.view(B, T, H, K), dim=-1, p=2.0)
    kd_BTHK = k_BTHK
    k_BTHK = k_BTHK * a_BTHK

    if init is not None:
        state0 = init[2]
    else:
        state0 = torch.zeros(B, H, K, K, dtype=torch.float32, device=device)

    if virt_tuple is None:
        out_BTHK, state_T = wkv_state(r_BTHK, k_BTHK, v_BTHK, w_BTHK, a_BTHK, kd_BTHK, skip, state0)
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

    out_BTC = tm.out_group_norm(out_BTHK.reshape(B * T, C)).view(B, T, C)
    bonus_BTC = ((r_BTHK * tm.bonus * k_BTHK).sum(dim=-1, keepdim=True) * v_BTHK).view(B, T, C)
    x_out = in_BTC + tm.dropout(tm.W_o(g_BTC * (out_BTC + bonus_BTC)))

    with torch.no_grad():
        final_tm = x_BTC[rows, last].detach()

    if block.cmix_stripped:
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
) -> torch.Tensor:
    """Exact carried-state forward for any stock `VariantSrsRWKV` (`sm72e25`, `6L d2_ctl`, `5L d1_ctl`).

    Returns Instant logits `[chunk.n_rows, 4]`.
    """
    D = model.d_model
    bs = _apply_start_zero_features(model, chunk.start)
    x = model.features2card(bs)

    # Track last layer per stream so we can free `v0s[i]` immediately after stream `i` finishes
    max_l_for_stream: dict[int, int] = {}
    for (si, li) in model.layer_steps:
        max_l_for_stream[si] = max(max_l_for_stream.get(si, -1), li)
    streams_with_l1 = {si for (si, li) in model.layer_steps if li > 0}
    v0s: list[Optional[list[Optional[torch.Tensor]]]] = [
        [None] * len(chunk.sub_lens[i]) if i in streams_with_l1 else None for i in range(5)
    ]

    in_grad = torch.is_grad_enabled()
    for (i, l) in model.layer_steps:
        blk = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(l))
        outs = []
        c_codes, c_tm, c_S, c_cm, c_hns = [], [], [], [], []
        for s, xs in enumerate(x.index_select(0, chunk.fg[i]).split(chunk.fs[i])):
            L = chunk.sub_lens[i][s]
            xin = xs.view(-1, L, D)
            v0in = torch.empty_like(xin) if l == 0 else v0s[i][s]
            init = (
                None
                if carry_table is None
                else carry_table.lookup(i, l, chunk.split_entity_codes[i][s], xin.dtype)
            )
            xo, v0_out, final = carry_layer(
                blk, xin, v0in, chunk.time_shift_selects[i][s], chunk.skips[i][s], init, virt_tuple=None
            )
            if l == 0 and v0s[i] is not None:
                v0s[i][s] = v0_out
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
):
    """Carried-state Picard Self-Replace forward via `split_interleave + wkv_state`.

    - Passes `0 .. picard_k - 1` all read the SAME frozen `carry_table` state from chunk `c - 1`.
    - Only the final pass `p == picard_k - 1` commits the post-virtual-write state for chunk `c + 1`.
    - When `unroll_steps == 1` (DEQ), passes `0 .. picard_k - 2` run under `torch.no_grad()`,
      then `writer` + pass `picard_k - 1` run with full autograd (2.0x throughput!).
    - When `unroll_steps == 2`, passes `picard_k - 2` and `picard_k - 1` run with full autograd.

    Returns `(logits [N_rows, 4], gate_means dict[str, float])`.
    """
    D = model.d_model
    H = model.rwkv_modules[0].blocks[0].time_mixer.H
    K = model.rwkv_modules[0].blocks[0].time_mixer.K
    idx_to_sname = {0: "card", 1: "deck", 2: "note", 3: "preset", 4: "user"}
    wb_set = set(wb_streams)
    outer_grad = torch.is_grad_enabled()

    max_l_for_stream: dict[int, int] = {}
    for (si, li) in model.layer_steps:
        max_l_for_stream[si] = max(max_l_for_stream.get(si, -1), li)
    streams_with_l1 = {si for (si, li) in model.layer_steps if li > 0}

    bs = _apply_start_zero_features(model, chunk.start)
    ans_rows = chunk.ans_rows

    h_sup_ans: Optional[torch.Tensor] = None
    h_stream_ans: dict[int, torch.Tensor] = {}
    gate_means: dict[str, float] = {}

    for p in range(picard_k):
        is_last = (p == picard_k - 1)
        pass_grad = outer_grad and (p >= picard_k - unroll_steps)

        with torch.set_grad_enabled(pass_grad):
            # Compute virtual write tuples from previous pass outputs (if p > 0)
            virt_by_stream: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            if p > 0:
                sup_proj = writer.encode_sup(h_sup_ans)
                for si in wb_streams:
                    sname = idx_to_sname[si]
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

            x = model.features2card(bs)
            v0s: list[Optional[list[Optional[torch.Tensor]]]] = [
                [None] * len(chunk.sub_lens[i]) if i in streams_with_l1 else None for i in range(5)
            ]
            next_h_stream_ans: dict[int, torch.Tensor] = {}

            for (i, l) in model.layer_steps:
                blk = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(l))
                has_virt = (p > 0) and (l == 0) and (i in wb_set)
                if has_virt:
                    k_v, v_v, a_v, kd_v = virt_by_stream[i]
                    kv_splits = k_v.index_select(0, chunk.fg_ans[i]).split(chunk.fs[i])
                    vv_splits = v_v.index_select(0, chunk.fg_ans[i]).split(chunk.fs[i])
                    av_splits = a_v.index_select(0, chunk.fg_ans[i]).split(chunk.fs[i])
                    kdv_splits = kd_v.index_select(0, chunk.fg_ans[i]).split(chunk.fs[i])
                else:
                    kv_splits = vv_splits = av_splits = kdv_splits = None

                outs = []
                c_codes, c_tm, c_S, c_cm, c_hns = [], [], [], [], []
                for s, xs in enumerate(x.index_select(0, chunk.fg[i]).split(chunk.fs[i])):
                    L = chunk.sub_lens[i][s]
                    xin = xs.view(-1, L, D)
                    B_s = xin.size(0)
                    v0in = torch.empty_like(xin) if l == 0 else v0s[i][s]
                    init = (
                        None
                        if carry_table is None
                        else carry_table.lookup(i, l, chunk.split_entity_codes[i][s], xin.dtype)
                    )
                    vt = (
                        None
                        if not has_virt
                        else (
                            kv_splits[s].view(B_s, L, H, K),
                            vv_splits[s].view(B_s, L, H, K),
                            av_splits[s].view(B_s, L, H, K),
                            kdv_splits[s].view(B_s, L, H, K),
                        )
                    )
                    xo, v0_out, final = carry_layer(
                        blk, xin, v0in, chunk.time_shift_selects[i][s], chunk.skips[i][s], init, virt_tuple=vt
                    )
                    if l == 0 and v0s[i] is not None:
                        v0s[i][s] = v0_out
                    outs.append(xo.reshape(-1, D))
                    if is_last and carry_table is not None and commit_carry:
                        c_codes.append(chunk.split_entity_codes[i][s])
                        c_tm.append(final[0])
                        c_S.append(final[1])
                        c_cm.append(final[2])
                        c_hns.append(final[3])

                gathered = torch.cat(outs, dim=0).index_select(0, chunk.fp[i])
                if pass_grad:
                    x = x.index_copy(0, chunk.ft[i], gathered)
                else:
                    x.index_copy_(0, chunk.ft[i], gathered)
                del outs, gathered
                if has_virt:
                    del kv_splits, vv_splits, av_splits, kdv_splits
                    del virt_by_stream[i]

                if l == max_l_for_stream.get(i, -1) and v0s[i] is not None:
                    v0s[i] = None

                if (not is_last) and (l == 0) and (i in wb_set):
                    next_h_stream_ans[i] = x.index_select(0, ans_rows)

                if is_last and carry_table is not None and commit_carry:
                    carry_table.commit(i, l, c_codes, c_tm, c_S, c_cm, c_hns)

            if not is_last:
                h_sup_ans = x.index_select(0, ans_rows)
                h_stream_ans = next_h_stream_ans
            else:
                logits = instant_head_logits(model, x.unsqueeze(0)).squeeze(0)

    return logits, gate_means
