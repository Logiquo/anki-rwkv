"""Cross-card sparse Eager Write-Back (Stage 1 Teacher + Stage 2 Push) for Anki-RWKV.

Designed for 6-layer Tiny Instant-Only (`w64-c1-d2p1u1`, d_model=64, H=4, K=16) on
pure Triton ROCm/CUDA kernels without modifying any WKV kernel:

- Stage 1 (Dense Window Teacher -> Indexer Warm-Start):
  Frozen backbone extracts canonical representations `h`. For each show-time query
  row `t'_A` (with previous answer `t_A`), dense dot-product Attention over the
  strictly causal real-review window `[t_A + 1, min(t_A + W, t'_A - 1)]` plus a
  learnable `null` slot produces residual `delta_h` fed into the Instant head,
  and supervises `WriteIndexer` via window Logit-KL (including `s_null`).

- Stage 2 (Push-Perspective Eager Write-Back + Exploration):
  Pass 1 (`no_grad` backbone) extracts real-review representations `x_A, x_B`.
  For each real review `m_B`, `WriteIndexer` scores deduplicated valid past cards
  `m_A` in `[m_B - W, m_B - 1]` (exact symmetry with Stage 1's causal pairs),
  selects Top-K_top (+ training-only K_rand uniform exploration without replacement),
  and produces gated virtual WKV events whose update is EXACTLY linear in `g`:
      w_eff = 1 - g * (1 - w_raw)
      a_eff = g * a_raw
      kd_eff = k_raw
      k_eff = k_raw * a_eff
      v_eff = v_raw
  so `g = 0` is an EXACT mathematical identity (`S_t = S_{t-1}`) with non-vanishing
  derivative `dS_t / dg` at `g -> 0`, and real rows preserve exact real-to-real
  `time_shift_select`. Pass 2 interleaves virtual events chronologically into the
  single `card_id` layer (`[0, 0]`) via stock `RWKV7_WKV`, extracts real rows, and
  runs the remaining 5 layers + Instant head at 1xT length.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from expertium.model.rwkv_model import RWKV7TimeMixer
from rwkv.data_processing import RWKVSample
from rwkv.model.rwkv_ops import RWKV7_WKV, reference_rwkv7, single_timestep


@dataclass
class WriteBackBatchMeta:
    """Vectorized causal window tables & real-row card coordinates for a PreparedBatch."""

    num_samples: int
    global_T: int
    num_cards: int
    W: int

    # Real answer rows (`is_query == 0`), length M_total
    ans_canon: torch.Tensor        # [M] long, canonical row index u * global_T + t
    ans_row_in_sample: torch.Tensor  # [M] long, row index t within sample u
    ans_sample: torch.Tensor       # [M] long
    ans_card_uid: torch.Tensor     # [M] long, unique card id across batch (0..num_cards-1)
    ans_note_uid: torch.Tensor     # [M] long
    ans_deck_uid: torch.Tensor     # [M] long

    # Stage 1 read windows (for each valid show-time query row with a prior review in segment)
    s1_qry_canon: torch.Tensor     # [Q] long
    s1_prev_ans: torch.Tensor      # [Q] long (index in 0..M-1)
    s1_next_ans: torch.Tensor      # [Q] long (index in 0..M-1, i.e., m'_A)
    s1_win_ans: torch.Tensor       # [Q, W] long (index in 0..M-1)
    s1_win_mask: torch.Tensor      # [Q, W] bool
    s1_pair_feat: torch.Tensor     # [Q, W, 4] float32

    # Stage 2 push windows (for each real answer row m_B in 0..M-1)
    s2_cand_ans: torch.Tensor      # [M, W] long (index in 0..M-1)
    s2_cand_mask: torch.Tensor     # [M, W] bool
    s2_pair_feat: torch.Tensor     # [M, W, 4] float32

    # All non-padding real rows (both is_query=0 and is_query=1) for Pass 2 card:0 interleaving
    real_canon: torch.Tensor       # [N_real] long
    real_card_uid: torch.Tensor    # [N_real] long
    real_time_key: torch.Tensor    # [N_real] long (even: 2 * row_t)

    def to(self, device, non_blocking: bool = False) -> "WriteBackBatchMeta":
        return WriteBackBatchMeta(
            num_samples=self.num_samples,
            global_T=self.global_T,
            num_cards=self.num_cards,
            W=self.W,
            ans_canon=self.ans_canon.to(device, non_blocking=non_blocking),
            ans_row_in_sample=self.ans_row_in_sample.to(device, non_blocking=non_blocking),
            ans_sample=self.ans_sample.to(device, non_blocking=non_blocking),
            ans_card_uid=self.ans_card_uid.to(device, non_blocking=non_blocking),
            ans_note_uid=self.ans_note_uid.to(device, non_blocking=non_blocking),
            ans_deck_uid=self.ans_deck_uid.to(device, non_blocking=non_blocking),
            s1_qry_canon=self.s1_qry_canon.to(device, non_blocking=non_blocking),
            s1_prev_ans=self.s1_prev_ans.to(device, non_blocking=non_blocking),
            s1_next_ans=self.s1_next_ans.to(device, non_blocking=non_blocking),
            s1_win_ans=self.s1_win_ans.to(device, non_blocking=non_blocking),
            s1_win_mask=self.s1_win_mask.to(device, non_blocking=non_blocking),
            s1_pair_feat=self.s1_pair_feat.to(device, non_blocking=non_blocking),
            s2_cand_ans=self.s2_cand_ans.to(device, non_blocking=non_blocking),
            s2_cand_mask=self.s2_cand_mask.to(device, non_blocking=non_blocking),
            s2_pair_feat=self.s2_pair_feat.to(device, non_blocking=non_blocking),
            real_canon=self.real_canon.to(device, non_blocking=non_blocking),
            real_card_uid=self.real_card_uid.to(device, non_blocking=non_blocking),
            real_time_key=self.real_time_key.to(device, non_blocking=non_blocking),
        )


def build_writeback_meta(
    samples: list[RWKVSample],
    W: int = 64,
    exclude_same_note: bool = False,
) -> WriteBackBatchMeta:
    """Build exact causal Stage 1 read windows & Stage 2 push windows on CPU via NumPy."""
    num_samples = len(samples)
    global_T = max(s.card_features.size(0) for s in samples)
    log_W = math.log(1.0 + W)

    ans_canon_list = []
    ans_row_list = []
    ans_sample_list = []
    ans_card_list = []
    ans_note_list = []
    ans_deck_list = []
    ans_day_list = []

    real_canon_list = []
    real_card_list = []
    real_tkey_list = []

    s1_qry_canon_list = []
    s1_prev_ans_list = []
    s1_next_ans_list = []
    s1_win_ans_list = []
    s1_win_mask_list = []
    s1_pair_feat_list = []

    s2_cand_ans_list = []
    s2_cand_mask_list = []
    s2_pair_feat_list = []

    card_uid_offset = 0
    note_uid_offset = 0
    deck_uid_offset = 0
    ans_offset = 0

    for u, s in enumerate(samples):
        n_rows = s.card_features.size(0)
        gl = s.global_labels.float().numpy()
        is_query = (gl[:, 6] > 0.5)
        has_label = (gl[:, 4] > 0.5)
        day_offsets = s.day_offsets.float().numpy()

        raw_cards = s.ids["card_id"].numpy()
        raw_notes = s.ids["note_id"].numpy()
        raw_decks = s.ids["deck_id"].numpy()

        # Remap IDs to compact batch-unique integers
        _, inv_cards = np.unique(raw_cards, return_inverse=True)
        _, inv_notes = np.unique(raw_notes, return_inverse=True)
        _, inv_decks = np.unique(raw_decks, return_inverse=True)
        n_c = int(inv_cards.max()) + 1 if n_rows > 0 else 0
        n_n = int(inv_notes.max()) + 1 if n_rows > 0 else 0
        n_d = int(inv_decks.max()) + 1 if n_rows > 0 else 0

        card_uids = inv_cards.astype(np.int64) + card_uid_offset
        note_uids = inv_notes.astype(np.int64) + note_uid_offset
        deck_uids = inv_decks.astype(np.int64) + deck_uid_offset

        rows_arange = np.arange(n_rows, dtype=np.int64)
        real_canon_list.append(u * global_T + rows_arange)
        real_card_list.append(card_uids)
        real_tkey_list.append(2 * rows_arange)

        # Answer rows (`is_query == 0`)
        ans_rows = np.nonzero(~is_query)[0].astype(np.int64)
        M = len(ans_rows)
        if M == 0:
            card_uid_offset += n_c
            note_uid_offset += n_n
            deck_uid_offset += n_d
            continue

        a_cards = card_uids[ans_rows]
        a_notes = note_uids[ans_rows]
        a_decks = deck_uids[ans_rows]
        a_days = day_offsets[ans_rows]

        ans_canon_list.append(u * global_T + ans_rows)
        ans_row_list.append(ans_rows)
        ans_sample_list.append(np.full(M, u, dtype=np.int64))
        ans_card_list.append(a_cards)
        ans_note_list.append(a_notes)
        ans_deck_list.append(a_decks)
        ans_day_list.append(a_days)

        # Compute prev_ans_for_ans[m] and next_ans_for_ans[m] per card in O(M)
        local_cards = inv_cards[ans_rows]
        last_seen = np.full(n_c, -1, dtype=np.int64)
        prev_ans = np.full(M, -1, dtype=np.int64)
        next_ans = np.full(M, M, dtype=np.int64)  # M means no future review in segment
        for m in range(M):
            c = local_cards[m]
            p = last_seen[c]
            prev_ans[m] = p
            if p >= 0:
                next_ans[p] = m
            last_seen[c] = m

        # ---- Stage 1 read windows: query rows with has_label == 1 and a prior review ----
        # In create_sample(), every query row `r` is immediately followed by its answer row `r + 1`
        # with the same card_id and review_th. Map row index -> answer index.
        row_to_ans = np.full(n_rows, -1, dtype=np.int64)
        row_to_ans[ans_rows] = np.arange(M, dtype=np.int64)

        qry_rows = np.nonzero(is_query & has_label)[0].astype(np.int64)
        if len(qry_rows) > 0:
            # Find matching answer row (r + 1)
            next_row = np.minimum(qry_rows + 1, n_rows - 1)
            m_next = row_to_ans[next_row]
            valid_q = (qry_rows + 1 < n_rows) & (m_next >= 0) & (card_uids[qry_rows] == card_uids[next_row])
            qry_rows = qry_rows[valid_q]
            m_next = m_next[valid_q]
            m_prev = prev_ans[m_next]
            has_prev = m_prev >= 0
            qry_rows = qry_rows[has_prev]
            m_next = m_next[has_prev]
            m_prev = m_prev[has_prev]

            Q = len(qry_rows)
            if Q > 0:
                offsets = np.arange(1, W + 1, dtype=np.int64)[None, :]  # [1, W]
                cand_m = m_prev[:, None] + offsets                      # [Q, W]
                in_bounds = cand_m < m_next[:, None]                    # strict causality: m_B < m'_A <= M
                cand_clamped = np.clip(cand_m, 0, M - 1)

                c_note_same = (a_notes[cand_clamped] == a_notes[m_prev][:, None])
                c_deck_same = (a_decks[cand_clamped] == a_decks[m_prev][:, None])
                if exclude_same_note:
                    in_bounds = in_bounds & (~c_note_same)

                gap_feat = np.log1p(offsets.astype(np.float32)) / log_W
                gap_feat = np.broadcast_to(gap_feat, (Q, W))
                day_diff = np.maximum(0.0, a_days[cand_clamped] - a_days[m_prev][:, None])
                day_feat = np.log1p(day_diff) / 5.0
                pair_f = np.stack(
                    [gap_feat, day_feat, c_note_same.astype(np.float32), c_deck_same.astype(np.float32)],
                    axis=-1,
                )
                pair_f[~in_bounds] = 0.0

                s1_qry_canon_list.append(u * global_T + qry_rows)
                s1_prev_ans_list.append(ans_offset + m_prev)
                s1_next_ans_list.append(ans_offset + m_next)
                s1_win_ans_list.append(ans_offset + cand_clamped)
                s1_win_mask_list.append(in_bounds)
                s1_pair_feat_list.append(pair_f)

        # ---- Stage 2 push windows: for each real answer m_B, look back W steps [m_B-1 .. m_B-W] ----
        # Valid iff m_A >= 0, card[m_A] != card[m_B], AND next_ans[m_A] > m_B
        # (equivalently: m_A is the MOST RECENT occurrence of card A strictly before m_B!).
        m_arange = np.arange(M, dtype=np.int64)[:, None]                # [M, 1]
        back_offsets = np.arange(1, W + 1, dtype=np.int64)[None, :]     # [1, W]
        cand_a = m_arange - back_offsets                                # [M, W]
        valid_a = cand_a >= 0
        cand_a_clamped = np.clip(cand_a, 0, M - 1)

        # Deduplication & self-exclusion via exact next_ans[m_A] > m_B check:
        # If card[m_A] == card[m_B], then next_ans[m_A] <= m_B, so BOTH self-exclusion
        # AND keeping only the latest review of card A are enforced simultaneously!
        valid_a = valid_a & (next_ans[cand_a_clamped] > m_arange)
        c_note_same2 = (a_notes[cand_a_clamped] == a_notes[:, None])
        c_deck_same2 = (a_decks[cand_a_clamped] == a_decks[:, None])
        if exclude_same_note:
            valid_a = valid_a & (~c_note_same2)

        gap_feat2 = np.broadcast_to(np.log1p(back_offsets.astype(np.float32)) / log_W, (M, W))
        day_diff2 = np.maximum(0.0, a_days[:, None] - a_days[cand_a_clamped])
        day_feat2 = np.log1p(day_diff2) / 5.0
        pair_f2 = np.stack(
            [gap_feat2, day_feat2, c_note_same2.astype(np.float32), c_deck_same2.astype(np.float32)],
            axis=-1,
        )
        pair_f2[~valid_a] = 0.0

        s2_cand_ans_list.append(ans_offset + cand_a_clamped)
        s2_cand_mask_list.append(valid_a)
        s2_pair_feat_list.append(pair_f2)

        card_uid_offset += n_c
        note_uid_offset += n_n
        deck_uid_offset += n_d
        ans_offset += M

    def _cat(lst, dtype, empty_shape):
        if not lst:
            return torch.empty(empty_shape, dtype=dtype)
        return torch.from_numpy(np.concatenate(lst, axis=0)).to(dtype)

    return WriteBackBatchMeta(
        num_samples=num_samples,
        global_T=global_T,
        num_cards=card_uid_offset,
        W=W,
        ans_canon=_cat(ans_canon_list, torch.long, (0,)),
        ans_row_in_sample=_cat(ans_row_list, torch.long, (0,)),
        ans_sample=_cat(ans_sample_list, torch.long, (0,)),
        ans_card_uid=_cat(ans_card_list, torch.long, (0,)),
        ans_note_uid=_cat(ans_note_list, torch.long, (0,)),
        ans_deck_uid=_cat(ans_deck_list, torch.long, (0,)),
        s1_qry_canon=_cat(s1_qry_canon_list, torch.long, (0,)),
        s1_prev_ans=_cat(s1_prev_ans_list, torch.long, (0,)),
        s1_next_ans=_cat(s1_next_ans_list, torch.long, (0,)),
        s1_win_ans=_cat(s1_win_ans_list, torch.long, (0, W)),
        s1_win_mask=_cat(s1_win_mask_list, torch.bool, (0, W)),
        s1_pair_feat=_cat(s1_pair_feat_list, torch.float32, (0, W, 4)),
        s2_cand_ans=_cat(s2_cand_ans_list, torch.long, (0, W)),
        s2_cand_mask=_cat(s2_cand_mask_list, torch.bool, (0, W)),
        s2_pair_feat=_cat(s2_pair_feat_list, torch.float32, (0, W, 4)),
        real_canon=_cat(real_canon_list, torch.long, (0,)),
        real_card_uid=_cat(real_card_list, torch.long, (0,)),
        real_time_key=_cat(real_tkey_list, torch.long, (0,)),
    )


class WriteIndexer(nn.Module):
    """Factored pairwise scorer `s_{A,B} = cap * tanh(MLP(x_A, x_B, x_A*x_B, phi) / cap)` + `s_null`."""

    def __init__(self, d_model: int = 64, hidden: int = 64, pair_dim: int = 4, logit_cap: float = 4.0):
        super().__init__()
        self.d_model = d_model
        self.hidden = hidden
        self.logit_cap = float(logit_cap)

        self.norm_a = nn.LayerNorm(d_model)
        self.norm_b = nn.LayerNorm(d_model)
        self.proj_a = nn.Linear(d_model, hidden, bias=True)
        self.proj_b = nn.Linear(d_model, hidden, bias=False)
        self.proj_mul = nn.Linear(d_model, hidden, bias=False)
        self.proj_meta = nn.Linear(pair_dim, hidden, bias=False)
        self.out_proj = nn.Linear(hidden, 1, bias=True)
        self.s_null = nn.Parameter(torch.zeros(1))

    def score_windows_a_to_b(
        self,
        h_ans: torch.Tensor,          # [M, D]
        idx_a: torch.Tensor,          # [Q]
        idx_b_win: torch.Tensor,      # [Q, W]
        pair_feat: torch.Tensor,      # [Q, W, pair_dim]
    ) -> torch.Tensor:
        """Score fixed target A against candidate window B (Stage 1 layout), returns logits [Q, W]."""
        xa = self.norm_a(h_ans.float())
        xb = self.norm_b(h_ans.float())
        pa_all = self.proj_a(xa)      # [M, H]
        pb_all = self.proj_b(xb)      # [M, H]

        xa_q = xa.index_select(0, idx_a)                    # [Q, D]
        pa_q = pa_all.index_select(0, idx_a).unsqueeze(1)   # [Q, 1, H]
        xb_w = xb[idx_b_win]                                # [Q, W, D]
        pb_w = pb_all[idx_b_win]                            # [Q, W, H]

        h_pair = F.silu(pa_q + pb_w + self.proj_mul(xa_q.unsqueeze(1) * xb_w) + self.proj_meta(pair_feat.float()))
        raw = self.out_proj(h_pair).squeeze(-1)             # [Q, W]
        return self.logit_cap * torch.tanh(raw / self.logit_cap)

    def score_windows_b_to_a(
        self,
        h_ans: torch.Tensor,          # [M, D]
        idx_a_win: torch.Tensor,      # [M, W]
        pair_feat: torch.Tensor,      # [M, W, pair_dim]
    ) -> torch.Tensor:
        """Score each source review m_B against candidate past targets A (Stage 2 Push layout), returns logits [M, W]."""
        xa = self.norm_a(h_ans.float())
        xb = self.norm_b(h_ans.float())
        pa_all = self.proj_a(xa)      # [M, H]
        pb_all = self.proj_b(xb)      # [M, H]

        xa_w = xa[idx_a_win]                                # [M, W, D]
        pa_w = pa_all[idx_a_win]                            # [M, W, H]
        h_pair = F.silu(pa_w + pb_all.unsqueeze(1) + self.proj_mul(xa_w * xb.unsqueeze(1)) + self.proj_meta(pair_feat.float()))
        raw = self.out_proj(h_pair).squeeze(-1)             # [M, W]
        return self.logit_cap * torch.tanh(raw / self.logit_cap)

    def score_pairs(
        self,
        x_a: torch.Tensor,            # [..., D]
        x_b: torch.Tensor,            # [..., D]
        pair_feat: torch.Tensor,      # [..., pair_dim]
    ) -> torch.Tensor:
        """Direct pair scoring for online RNN inference & unit tests; exact match to windowed methods."""
        xa = self.norm_a(x_a.float())
        xb = self.norm_b(x_b.float())
        h_pair = F.silu(self.proj_a(xa) + self.proj_b(xb) + self.proj_mul(xa * xb) + self.proj_meta(pair_feat.float()))
        raw = self.out_proj(h_pair).squeeze(-1)
        return self.logit_cap * torch.tanh(raw / self.logit_cap)

    def gate_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(logits - self.s_null)


class Stage1DenseTeacher(nn.Module):
    """Stage 1: Dense causal window Attention at t'_A (+ learnable null slot) -> supervises WriteIndexer."""

    def __init__(self, d_model: int = 64, d_attn: int = 64, pair_dim: int = 4):
        super().__init__()
        self.d_model = d_model
        self.d_attn = d_attn
        self.scale = 1.0 / math.sqrt(d_attn)

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.W_q = nn.Linear(d_model, d_attn, bias=False)
        self.W_k = nn.Linear(d_model, d_attn, bias=False)
        self.W_v = nn.Linear(d_model, d_attn, bias=False)
        self.W_k_meta = nn.Linear(pair_dim, d_attn, bias=False)
        self.W_v_meta = nn.Linear(pair_dim, d_attn, bias=False)
        self.k_null = nn.Parameter(torch.zeros(d_attn))
        self.v_null = nn.Parameter(torch.zeros(d_attn))
        self.W_out = nn.Linear(d_attn, d_model, bias=True)
        # Zero-init output projection so Stage 1 starts at exact baseline Loss
        nn.init.zeros_(self.W_out.weight)
        nn.init.zeros_(self.W_out.bias)

    def forward(
        self,
        h_canon: torch.Tensor,        # [N_canon, D] frozen backbone representations before prehead_norm
        meta: WriteBackBatchMeta,
        indexer: WriteIndexer,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Return (delta_h_qry [Q, D], alpha [Q, W+1], loss_idx scalar, diagnostics dict)."""
        Q = meta.s1_qry_canon.numel()
        if Q == 0:
            zero = h_canon.new_zeros((0, self.d_model), dtype=torch.float32)
            return zero, h_canon.new_zeros((0, meta.W + 1), dtype=torch.float32), h_canon.new_tensor(0.0, dtype=torch.float32), {}

        h_ans = h_canon.index_select(0, meta.ans_canon).float()     # [M, D]
        h_qry = h_canon.index_select(0, meta.s1_qry_canon).float()  # [Q, D]

        q = self.W_q(self.norm_q(h_qry))                            # [Q, d_attn]
        kv_norm = self.norm_kv(h_ans)                               # [M, D]
        k_all = self.W_k(kv_norm)                                   # [M, d_attn]
        v_all = self.W_v(kv_norm)                                   # [M, d_attn]

        k_win = k_all[meta.s1_win_ans] + self.W_k_meta(meta.s1_pair_feat)  # [Q, W, d_attn]
        v_win = v_all[meta.s1_win_ans] + self.W_v_meta(meta.s1_pair_feat)  # [Q, W, d_attn]

        scores_win = (q.unsqueeze(1) * k_win).sum(dim=-1) * self.scale     # [Q, W]
        scores_win = scores_win.masked_fill(~meta.s1_win_mask, -1e9)
        score_null = (q * self.k_null.unsqueeze(0)).sum(dim=-1, keepdim=True) * self.scale  # [Q, 1]

        logits = torch.cat([scores_win, score_null], dim=-1)               # [Q, W+1]
        alpha = F.softmax(logits, dim=-1)                                  # [Q, W+1]

        ctx = torch.bmm(alpha[:, : meta.W].unsqueeze(1), v_win).squeeze(1) + alpha[:, meta.W :] * self.v_null.unsqueeze(0)
        delta_h = self.W_out(ctx)                                          # [Q, D]

        # Supervise WriteIndexer via window Logit-KL (only on queries that have >= 1 valid window card)
        has_valid = meta.s1_win_mask.any(dim=-1)                           # [Q]
        idx_scores = indexer.score_windows_a_to_b(h_ans, meta.s1_prev_ans, meta.s1_win_ans, meta.s1_pair_feat)
        idx_logits = torch.cat(
            [idx_scores.masked_fill(~meta.s1_win_mask, -1e9), indexer.s_null.expand(Q, 1)],
            dim=-1,
        )
        if has_valid.any():
            log_p = F.log_softmax(idx_logits[has_valid], dim=-1)
            target_alpha = alpha[has_valid].detach()
            loss_idx = F.kl_div(log_p, target_alpha, reduction="batchmean")
        else:
            loss_idx = h_canon.new_tensor(0.0, dtype=torch.float32)

        with torch.no_grad():
            if has_valid.any():
                a_v = alpha[has_valid]
                s_v = idx_scores[has_valid].masked_fill(~meta.s1_win_mask[has_valid], -1e9)
                t_scores = scores_win[has_valid]
                k_eval = min(3, meta.W)
                top_t = t_scores.topk(k_eval, dim=-1).indices
                top_s = s_v.topk(k_eval, dim=-1).indices
                # Recall@3 overlap between Teacher top-3 and Indexer top-3
                matches = (top_s.unsqueeze(-1) == top_t.unsqueeze(-2)).any(dim=-1).float().mean().item()
                null_mean = a_v[:, meta.W].mean().item()
                # Breakdown of non-null attention weight by same_note / same_deck / diff_deck
                a_cards = a_v[:, : meta.W]
                pf = meta.s1_pair_feat[has_valid]
                same_note_mass = (a_cards * pf[:, :, 2]).sum(dim=-1).mean().item()
                same_deck_only_mass = (a_cards * pf[:, :, 3] * (1.0 - pf[:, :, 2])).sum(dim=-1).mean().item()
                diff_deck_mass = (a_cards * (1.0 - pf[:, :, 3])).sum(dim=-1).mean().item()
            else:
                matches = 0.0
                null_mean = 1.0
                same_note_mass = same_deck_only_mass = diff_deck_mass = 0.0
            diag = {
                "null_alpha": null_mean,
                "recall_at_3": matches,
                "same_note_alpha": same_note_mass,
                "same_deck_only_alpha": same_deck_only_mass,
                "diff_deck_alpha": diff_deck_mass,
                "s_null": indexer.s_null.item(),
                "n_valid_q": int(has_valid.sum().item()),
            }
        return delta_h, alpha, loss_idx, diag


class WriteGenerator(nn.Module):
    """Generates exact linear-in-g RWKV-7 WKV parameters for virtual write-back events (B -> A).

    For gate g in [0, 1]:
        w_eff = 1 - g * (1 - w_raw)
        a_eff = g * a_raw
        kd_eff = k_raw
        k_eff = k_raw * a_eff
        v_eff = v_raw
    Guarantees:
      1) S_t(g=0) == S_{t-1} EXACTLY (zero decay, zero write, machine precision).
      2) S_t(g) = S_{t-1} + g * Delta_S_raw is strictly linear in g -> non-vanishing dS/dg at g -> 0.
      3) Runs directly on unmodified Triton RWKV7_WKV / single_timestep.
    """

    def __init__(self, d_model: int = 64, n_heads: int = 4, head_dim: int = 16, pair_dim: int = 4, hidden: int = 128):
        super().__init__()
        self.d_model = d_model
        self.H = n_heads
        self.K = head_dim
        C = n_heads * head_dim

        self.norm_b = nn.LayerNorm(d_model)
        self.norm_a = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model * 2 + pair_dim, hidden)
        self.W_k = nn.Linear(hidden, C)
        self.W_k_scale = nn.Linear(hidden, n_heads)
        self.W_v = nn.Linear(hidden, C)
        self.W_v_scale = nn.Linear(hidden, n_heads)
        self.W_w = nn.Linear(hidden, C)
        self.W_a = nn.Linear(hidden, C)

        # Careful small non-zero init: tiny initial perturbation at step 0,
        # while ensuring Delta_S_raw != 0 so dL/dg is non-zero from the very first step!
        nn.init.normal_(self.W_v.weight, std=0.05)
        nn.init.zeros_(self.W_v.bias)
        nn.init.zeros_(self.W_v_scale.weight)
        nn.init.constant_(self.W_v_scale.bias, -2.5)   # sigmoid(-2.5) ~ 0.076
        nn.init.zeros_(self.W_k_scale.weight)
        nn.init.constant_(self.W_k_scale.bias, 0.0)    # sigmoid(0) = 0.5
        nn.init.zeros_(self.W_w.weight)
        nn.init.constant_(self.W_w.bias, 3.0)          # sigmoid(3.0) ~ 0.953 (gentle decay)
        nn.init.zeros_(self.W_a.weight)
        nn.init.constant_(self.W_a.bias, -2.5)         # sigmoid(-2.5) ~ 0.076

    def forward(
        self,
        x_b: torch.Tensor,          # [E, D]
        x_a: torch.Tensor,          # [E, D]
        pair_feat: torch.Tensor,    # [E, pair_dim]
        gate: torch.Tensor,         # [E] in [0, 1]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (r_eff, k_eff, v_eff, w_eff, a_eff, kd_eff) each of shape [E, H, K] in float32."""
        E = x_b.size(0)
        H, K = self.H, self.K
        if E == 0:
            z = x_b.new_empty((0, H, K), dtype=torch.float32)
            return z, z, z, z, z, z

        inp = torch.cat([self.norm_b(x_b.float()), self.norm_a(x_a.float()), pair_feat.float()], dim=-1)
        h = F.silu(self.fc1(inp))

        k_scale = torch.sigmoid(self.W_k_scale(h)).view(E, H, 1)
        v_scale = torch.sigmoid(self.W_v_scale(h)).view(E, H, 1)
        k_raw = k_scale * F.normalize(self.W_k(h).view(E, H, K), dim=-1, p=2.0)
        v_raw = v_scale * F.normalize(self.W_v(h).view(E, H, K), dim=-1, p=2.0)
        w_raw = torch.sigmoid(self.W_w(h)).view(E, H, K)
        a_raw = torch.sigmoid(self.W_a(h)).view(E, H, K)

        g = gate.float().view(E, 1, 1)
        w_eff = 1.0 - g * (1.0 - w_raw)
        a_eff = g * a_raw
        kd_eff = k_raw
        k_eff = k_raw * a_eff
        v_eff = v_raw
        r_eff = torch.zeros_like(k_raw)
        return r_eff, k_eff, v_eff, w_eff, a_eff, kd_eff


def select_push_edges(
    scores: torch.Tensor,          # [M, W] raw logits
    valid_mask: torch.Tensor,      # [M, W] bool
    indexer: WriteIndexer,
    k_top: int = 3,
    k_rand: int = 2,
    training: bool = True,
    threshold: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select (src_m, win_col, gate) for Push write-back edges (B -> A).

    Training: Top-k_top + uniform without-replacement k_rand from remaining valid slots.
    Inference: Top-k_top only, optionally filtered by gate > threshold.
    """
    M, W = scores.shape
    device = scores.device
    if M == 0 or (k_top <= 0 and (not training or k_rand <= 0)):
        empty_i = torch.empty(0, dtype=torch.long, device=device)
        empty_f = torch.empty(0, dtype=torch.float32, device=device)
        return empty_i, empty_i, empty_f

    gates = indexer.gate_from_logits(scores)  # [M, W], keeps grad to indexer + s_null
    masked_scores = scores.masked_fill(~valid_mask, -1e9)

    sel_src = []
    sel_col = []
    sel_gate = []

    in_topk = torch.zeros_like(valid_mask)
    if k_top > 0:
        kt = min(k_top, W)
        _, top_cols = masked_scores.topk(kt, dim=-1)            # [M, kt]
        top_valid = valid_mask.gather(1, top_cols)              # [M, kt]
        top_gates = gates.gather(1, top_cols)                   # [M, kt]
        in_topk.scatter_(1, top_cols, top_valid)
        if (not training) and (threshold is not None):
            top_valid = top_valid & (top_gates > threshold)
        src_idx = torch.arange(M, device=device).unsqueeze(1).expand(M, kt)
        sel_src.append(src_idx[top_valid])
        sel_col.append(top_cols[top_valid])
        sel_gate.append(top_gates[top_valid])

    if training and k_rand > 0:
        rem_mask = valid_mask & (~in_topk)
        kr = min(k_rand, W)
        # Uniform sampling without replacement via random priorities on remaining valid slots
        rand_prio = torch.rand((M, W), device=device, generator=generator)
        rand_prio = rand_prio.masked_fill(~rem_mask, -1.0)
        _, rand_cols = rand_prio.topk(kr, dim=-1)               # [M, kr]
        rand_valid = rem_mask.gather(1, rand_cols)              # [M, kr]
        rand_gates = gates.gather(1, rand_cols)                 # [M, kr]
        src_idx = torch.arange(M, device=device).unsqueeze(1).expand(M, kr)
        sel_src.append(src_idx[rand_valid])
        sel_col.append(rand_cols[rand_valid])
        sel_gate.append(rand_gates[rand_valid])

    if not sel_src:
        empty_i = torch.empty(0, dtype=torch.long, device=device)
        empty_f = torch.empty(0, dtype=torch.float32, device=device)
        return empty_i, empty_i, empty_f
    return torch.cat(sel_src), torch.cat(sel_col), torch.cat(sel_gate)


def _card0_pre_wkv(
    tm: RWKV7TimeMixer,
    in_BTC: torch.Tensor,
    time_shift_select_BT: torch.Tensor,
):
    """Exact pre-WKV portion of RWKV7TimeMixer.forward for layer 0 (real rows only)."""
    B, T, C = in_BTC.shape
    H, K = tm.H, tm.K
    x_BTC = tm.layer_norm(in_BTC)
    x_shift_BTC = torch.gather(
        x_BTC,
        dim=1,
        index=time_shift_select_BT.unsqueeze(-1).expand(-1, -1, tm.d_model),
    )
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


def _card0_post_wkv(
    tm: RWKV7TimeMixer,
    in_BTC: torch.Tensor,
    out_BTHK: torch.Tensor,
    r_BTHK: torch.Tensor,
    k_BTHK: torch.Tensor,
    v_BTHK: torch.Tensor,
    g_BTC: torch.Tensor,
) -> torch.Tensor:
    """Exact post-WKV portion of RWKV7TimeMixer.forward for layer 0."""
    B, T, C = in_BTC.shape
    out_BTC = tm.out_group_norm(out_BTHK.reshape(B * T, C)).view(B, T, C)
    bonus_products = r_BTHK * tm.bonus * k_BTHK
    bonus_BTC = (bonus_products.sum(dim=-1, keepdim=True) * v_BTHK).view(B, T, C)
    gated = g_BTC * (out_BTC + bonus_BTC)
    out_BTC = tm.W_o(gated)
    return in_BTC + tm.dropout(out_BTC)


def run_interleaved_wkv_buckets(
    real_r: torch.Tensor,       # [N_real, H, K]
    real_k: torch.Tensor,
    real_v: torch.Tensor,
    real_w: torch.Tensor,
    real_a: torch.Tensor,
    real_kd: torch.Tensor,
    real_skip: torch.Tensor,    # [N_real] bool
    real_card_uid: torch.Tensor,  # [N_real] long
    real_time_key: torch.Tensor,  # [N_real] long (even)
    virt_r: torch.Tensor,       # [E, H, K]
    virt_k: torch.Tensor,
    virt_v: torch.Tensor,
    virt_w: torch.Tensor,
    virt_a: torch.Tensor,
    virt_kd: torch.Tensor,
    virt_card_uid: torch.Tensor,  # [E] long
    virt_time_key: torch.Tensor,  # [E] long (odd)
    num_cards: int,
    max_time_key: int,
) -> torch.Tensor:
    """Chronologically interleave real & virtual events per card, bucket by length,
    run unmodified RWKV7_WKV (Triton on GPU / reference on CPU), and return real outputs [N_real, H, K]."""
    device = real_r.device
    dtype = real_r.dtype
    N_real, H, K = real_r.shape
    E = virt_r.size(0)

    # Single vectorized sort by (card_uid, time_key)
    all_cards = torch.cat([real_card_uid, virt_card_uid], dim=0)
    all_tkey = torch.cat([real_time_key, virt_time_key], dim=0)
    N_all = N_real + E
    sort_key = all_cards * (max_time_key + 2) + all_tkey
    order = torch.argsort(sort_key)
    s_cards = all_cards.index_select(0, order)
    del all_cards, all_tkey, sort_key

    def _cat_sort(real_t, virt_t, as_f32: bool = False):
        tmp = torch.cat([real_t.float(), virt_t.float()], dim=0) if as_f32 else torch.cat([real_t, virt_t.to(dtype)], dim=0)
        out = tmp.index_select(0, order)
        del tmp
        return out

    s_r = _cat_sort(real_r, virt_r)
    s_k = _cat_sort(real_k, virt_k)
    s_v = _cat_sort(real_v, virt_v)
    s_w = _cat_sort(real_w, virt_w, as_f32=True)
    s_a = _cat_sort(real_a, virt_a)
    s_kd = _cat_sort(real_kd, virt_kd)
    tmp_skip = torch.cat([real_skip, torch.zeros(E, dtype=torch.bool, device=device)], dim=0)
    s_skip = tmp_skip.index_select(0, order)
    del tmp_skip

    counts = torch.bincount(s_cards, minlength=num_cards)                  # [C]
    starts = counts.cumsum(0) - counts                                     # [C]
    pos_in_card = torch.arange(N_all, device=device) - starts[s_cards]     # [N_all]

    max_len = int(counts.max().item()) if num_cards > 0 else 0
    # Power-of-2 / tight bucket edges (few kernel launches, low padding waste)
    edges = [0]
    step = 8
    while edges[-1] < max_len:
        edges.append(min(max_len, step))
        step = int(step * 1.5) if step >= 32 else step * 2
        if step <= edges[-1]:
            step = edges[-1] + 1

    out_sorted = torch.empty((N_all, H, K), dtype=dtype, device=device)
    card_to_local = torch.empty(num_cards, dtype=torch.long, device=device)
    no_grad = not torch.is_grad_enabled()

    for lo, hi in zip(edges[:-1], edges[1:]):
        bkt_cards = torch.nonzero((counts > lo) & (counts <= hi)).squeeze(-1)
        B_bkt = bkt_cards.numel()
        if B_bkt == 0:
            continue
        L_bkt = int(counts.index_select(0, bkt_cards).max().item())
        card_to_local.fill_(-1)
        card_to_local.scatter_(0, bkt_cards, torch.arange(B_bkt, device=device))

        ev_local_b = card_to_local[s_cards]
        ev_idx = torch.nonzero(ev_local_b >= 0).squeeze(-1)
        flat_dst = ev_local_b.index_select(0, ev_idx) * L_bkt + pos_in_card.index_select(0, ev_idx)

        def _pack(src_ev, fill_val=0.0):
            buf = torch.full((B_bkt * L_bkt, H, K), fill_val, dtype=src_ev.dtype, device=device)
            if no_grad:
                buf.index_copy_(0, flat_dst, src_ev.index_select(0, ev_idx))
            else:
                buf = buf.index_copy(0, flat_dst, src_ev.index_select(0, ev_idx))
            return buf.view(B_bkt, L_bkt, H, K)

        b_r = _pack(s_r, 0.0)
        b_k = _pack(s_k, 0.0)
        b_v = _pack(s_v, 0.0)
        b_w = _pack(s_w, 1.0)
        b_a = _pack(s_a, 0.0)
        b_kd = _pack(s_kd, 0.0)
        b_skip = torch.ones(B_bkt * L_bkt, dtype=torch.bool, device=device)
        if no_grad:
            b_skip.index_copy_(0, flat_dst, s_skip.index_select(0, ev_idx))
            b_skip = b_skip.view(B_bkt, L_bkt)
        else:
            b_skip = b_skip.index_copy(0, flat_dst, s_skip.index_select(0, ev_idx)).view(B_bkt, L_bkt)

        if b_r.is_cuda:
            b_out = RWKV7_WKV.apply(b_r, b_k, b_v, b_w, b_a, b_kd, b_skip)
        else:
            b_out = reference_rwkv7(b_r, b_k, b_v, b_w, b_a, b_kd, b_skip)

        if no_grad:
            out_sorted.index_copy_(0, ev_idx, b_out.reshape(B_bkt * L_bkt, H, K).index_select(0, flat_dst))
            del b_r, b_k, b_v, b_w, b_a, b_kd, b_skip, b_out, ev_local_b, ev_idx, flat_dst
        else:
            out_sorted = out_sorted.index_copy(0, ev_idx, b_out.reshape(B_bkt * L_bkt, H, K).index_select(0, flat_dst))

    del s_r, s_k, s_v, s_w, s_a, s_kd, s_skip, s_cards, counts, starts, pos_in_card, card_to_local
    # Invert sort to recover original order, then slice [:N_real]
    inv_order = torch.empty_like(order)
    inv_order.scatter_(0, order, torch.arange(N_all, device=device))
    del order
    res = out_sorted.index_select(0, inv_order[:N_real])
    del out_sorted, inv_order
    return res


def forward_variant_with_hidden(model, batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Run stock VariantSrsRWKV up to pre-head hidden states `h` [N_canon, D] and return (h, p_logits [B, T, 4])."""
    batch_start = batch.start
    if model.zero_features_on:
        batch_start = batch_start.index_fill(
            -1, torch.tensor(model.zero_features, dtype=torch.long, device=batch_start.device), 0.0
        )
    x = model.features2card(batch_start)
    x = model._interleaved_streams(x, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects, batch.skips)
    x_btc = x.view(batch.num_data, -1, model.d_model)
    p_logits = instant_head_logits(model, x_btc)
    return x, p_logits


def instant_head_logits(model, x_btc: torch.Tensor) -> torch.Tensor:
    """Compute exact Instant head 4-class logits from canonical hidden states [B, T, D] or [N, D]."""
    x = model.prehead_dropout(model.prehead_norm(x_btc))
    x_p = model.head_p(x).float()
    return model.p_linear(x_p)


def forward_variant_with_eager_writeback(
    model,
    batch,
    meta: WriteBackBatchMeta,
    h_pass1: torch.Tensor,          # [N_canon, D] detached Pass-1 representations
    indexer: WriteIndexer,
    writer: WriteGenerator,
    k_top: int = 3,
    k_rand: int = 2,
    training: bool = True,
    threshold: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
    override_gates: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict]:
    """Pass 2 of Stage 2: Push Eager Write-Back into card:0 ([0,0]), then run remaining 5 streams & Instant head.

    Returns (p_logits [B, T, 4], info_dict including selected gates for regularization & diagnostics).
    """
    device = batch.start.device
    batch_start = batch.start
    if model.zero_features_on:
        batch_start = batch_start.index_fill(
            -1, torch.tensor(model.zero_features, dtype=torch.long, device=device), 0.0
        )
    x0 = model.features2card(batch_start)                           # [N_canon, D]
    N_canon, D = x0.shape

    # ---- 1. Select Push edges (m_B -> m_A) and compute gated virtual WKV parameters ----
    h_ans = h_pass1.index_select(0, meta.ans_canon)                 # [M, D]
    scores = indexer.score_windows_b_to_a(h_ans, meta.s2_cand_ans, meta.s2_pair_feat)  # [M, W]
    src_m, win_col, gates = select_push_edges(
        scores, meta.s2_cand_mask, indexer,
        k_top=k_top, k_rand=k_rand, training=training, threshold=threshold, generator=generator,
    )
    if override_gates is not None:
        gates = override_gates

    E = src_m.numel()
    if E > 0:
        dst_m = meta.s2_cand_ans[src_m, win_col]                    # [E] answer idx m_A
        edge_pf = meta.s2_pair_feat[src_m, win_col]                 # [E, 4]
        x_b = h_ans.index_select(0, src_m)                          # [E, D]
        x_a = h_ans.index_select(0, dst_m)                          # [E, D]
        virt_r, virt_k, virt_v, virt_w, virt_a, virt_kd = writer(x_b, x_a, edge_pf, gates)
        virt_card_uid = meta.ans_card_uid.index_select(0, dst_m)    # [E]
        # Chronological key: odd key strictly after ans_row(m_B) and before next review of card A
        virt_time_key = 2 * meta.ans_row_in_sample.index_select(0, src_m) + 1
    else:
        H, K = writer.H, writer.K
        z = x0.new_empty((0, H, K), dtype=torch.float32)
        virt_r = virt_k = virt_v = virt_w = virt_a = virt_kd = z
        virt_card_uid = torch.empty(0, dtype=torch.long, device=device)
        virt_time_key = torch.empty(0, dtype=torch.long, device=device)

    # ---- 2. Re-anchor stream gathers exactly as VariantSrsRWKV._interleaved_streams ----
    cur = torch.arange(N_canon, dtype=torch.long, device=device)
    gathers, positions, targets = [], [], []
    for splits in batch.sub_gather:
        sg, sp, st, parts = [], [], [], []
        for split in splits:
            idx = split.long()
            canon = torch.where(idx >= 0, cur.index_select(0, idx.clamp(min=0)), torch.full_like(idx, -1))
            keep = torch.nonzero(canon >= 0).squeeze(-1)
            sg.append(canon)
            sp.append(keep)
            st.append(canon.index_select(0, keep))
            parts.append(canon)
        gathers.append(sg)
        positions.append(sp)
        targets.append(st)
        cur = torch.cat(parts)

    fused_gather, fused_sizes, fused_positions, fused_targets = [], [], [], []
    for i in range(len(gathers)):
        sizes = [c.numel() for c in gathers[i]]
        offsets = [0]
        for sz in sizes[:-1]:
            offsets.append(offsets[-1] + sz)
        fused_gather.append(torch.cat(gathers[i]).clamp(min=0))
        fused_sizes.append(sizes)
        fused_positions.append(torch.cat([k + o for k, o in zip(positions[i], offsets)]))
        fused_targets.append(torch.cat(targets[i]))

    # ---- 3. Step 0 = card:0 ([0, 0]) with Eager Write-Back virtual events ----
    assert model.layer_steps[0] == (0, 0), f"Expected card:0 first, got {model.layer_steps[0]}"
    card0_block = getattr(getattr(model.rwkv_modules, "0").blocks, "0")
    tm0 = card0_block.time_mixer
    H, K = tm0.H, tm0.K

    # Pre-WKV on real card buckets (preserves exact stock real-to-real time_shift_select!)
    c_inputs = x0.index_select(0, fused_gather[0]).split(fused_sizes[0])
    pre_cache = []
    r_splits, k_splits, v_splits, w_splits, a_splits, kd_splits, sk_splits = [], [], [], [], [], [], []
    for s_idx, x_split in enumerate(c_inputs):
        length = batch.sub_gather_lens[0][s_idx]
        x_in = x_split.view(-1, length, D)
        ts_bt = batch.time_shift_selects[0][s_idx].view(-1, length)
        sk_bt = batch.skips[0][s_idx].view(-1, length)
        r_b, k_b, v_b, w_b, a_b, kd_b, g_b, v0_b = _card0_pre_wkv(tm0, x_in, ts_bt)
        pre_cache.append((x_in, r_b, k_b, v_b, g_b, ts_bt, length))
        r_splits.append(r_b.reshape(-1, H, K))
        k_splits.append(k_b.reshape(-1, H, K))
        v_splits.append(v_b.reshape(-1, H, K))
        w_splits.append(w_b.reshape(-1, H, K))
        a_splits.append(a_b.reshape(-1, H, K))
        kd_splits.append(kd_b.reshape(-1, H, K))
        sk_splits.append(sk_bt.reshape(-1))

    # Map real pre-WKV tensors to canonical rows -> slice meta.real_canon
    pos0 = fused_positions[0]
    tgt0 = fused_targets[0]
    def _to_real(split_list, fill=0.0):
        flat = torch.cat(split_list, dim=0)
        canon_buf = torch.full((N_canon, H, K), fill, dtype=flat.dtype, device=device)
        canon_buf = canon_buf.index_copy(0, tgt0, flat.index_select(0, pos0))
        return canon_buf.index_select(0, meta.real_canon)

    real_r = _to_real(r_splits, 0.0)
    real_k = _to_real(k_splits, 0.0)
    real_v = _to_real(v_splits, 0.0)
    real_w = _to_real(w_splits, 1.0)
    real_a = _to_real(a_splits, 0.0)
    real_kd = _to_real(kd_splits, 0.0)
    flat_sk = torch.cat(sk_splits, dim=0)
    canon_sk = torch.ones(N_canon, dtype=torch.bool, device=device).index_copy(0, tgt0, flat_sk.index_select(0, pos0))
    real_skip = canon_sk.index_select(0, meta.real_canon)

    # Run interleaved Triton WKV on (real + virtual) events for card:0
    real_wkv_out = run_interleaved_wkv_buckets(
        real_r, real_k, real_v, real_w, real_a, real_kd, real_skip,
        meta.real_card_uid, meta.real_time_key,
        virt_r, virt_k, virt_v, virt_w, virt_a, virt_kd,
        virt_card_uid, virt_time_key,
        num_cards=meta.num_cards,
        max_time_key=2 * meta.global_T,
    )

    # Scatter real WKV outputs back into canonical rows -> original card:0 buckets -> post-WKV & ChannelMixer
    canon_wkv = torch.zeros((N_canon, H, K), dtype=real_wkv_out.dtype, device=device)
    canon_wkv = canon_wkv.index_copy(0, meta.real_canon, real_wkv_out)
    bkt_wkv_list = canon_wkv.index_select(0, fused_gather[0]).split(fused_sizes[0])

    c_outputs = []
    for (x_in, r_b, k_b, v_b, g_b, ts_bt, length), wkv_split in zip(pre_cache, bkt_wkv_list):
        out_bthk = wkv_split.view(-1, length, H, K)
        x_tm = _card0_post_wkv(tm0, x_in, out_bthk, r_b, k_b, v_b, g_b)
        if not getattr(card0_block, "cmix_stripped", False):
            x_out = card0_block.dropout(card0_block.channel_mixer(x_tm, time_shift_select_BT=ts_bt))
        else:
            x_out = x_tm
        c_outputs.append(x_out.reshape(-1, D))

    flat_c = torch.cat(c_outputs, dim=0)
    x = x0.index_copy(0, tgt0, flat_c.index_select(0, pos0))

    # ---- 4. Run remaining 5 interleaved layers (deck:0, note:0, preset:0, user:0, deck:1) at 1xT ----
    v0s = [[None] * len(splits) for splits in batch.sub_gather]
    for i, layer in model.layer_steps[1:]:
        block = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
        inputs = x.index_select(0, fused_gather[i]).split(fused_sizes[i])
        outputs = []
        for s_idx, x_split in enumerate(inputs):
            length = batch.sub_gather_lens[i][s_idx]
            x_in = x_split.view(-1, length, D)
            v0_in = torch.empty_like(x_in) if layer == 0 else v0s[i][s_idx]
            x_out, v0s[i][s_idx] = block.forward(
                x_in, v0_in,
                batch.time_shift_selects[i][s_idx].view(-1, length),
                batch.skips[i][s_idx].view(-1, length),
            )
            outputs.append(x_out.reshape(-1, D))
        flat = torch.cat(outputs, dim=0)
        x = x.index_copy(0, fused_targets[i], flat.index_select(0, fused_positions[i]))

    p_logits = instant_head_logits(model, x.view(batch.num_data, -1, D))
    info = {
        "gates": gates,
        "num_edges": E,
        "gate_mean": float(gates.detach().mean().item()) if E > 0 else 0.0,
        "gate_gt_05": float((gates.detach() > 0.5).float().mean().item()) if E > 0 else 0.0,
        "s_null": float(indexer.s_null.detach().item()),
    }
    return p_logits, info


def compute_instant_losses(
    p_logits: torch.Tensor,         # [B, T, 4] or [Q, 4]
    labels: torch.Tensor,           # [B, T, 7] or [Q, 7]
    mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Exact Instant-Only 4-class CE (training objective) and binary LogLoss (benchmark metric)."""
    flat_logits = p_logits.float().reshape(-1, 4)
    flat_labels = labels.float().reshape(-1, 7)
    label_y = flat_labels[:, 2]
    label_rating = torch.clamp(flat_labels[:, 3] - 1, min=0).long()
    has_label = flat_labels[:, 4] > 0.5
    is_query = flat_labels[:, 6] > 0.5
    imm_mask = is_query & has_label
    if mask is not None:
        imm_mask = imm_mask & mask.reshape(-1)

    n = int(imm_mask.sum().item())
    if n == 0:
        z = flat_logits.new_tensor(0.0)
        return z, z, 0

    sel_logits = flat_logits[imm_mask]
    sel_rating = label_rating[imm_mask]
    sel_y = label_y[imm_mask]

    ce_loss = F.cross_entropy(sel_logits, sel_rating, reduction="mean")
    probs = F.softmax(sel_logits, dim=-1)
    p_bin = torch.clamp(1.0 - probs[:, 0], min=1e-5, max=1.0 - 1e-5)
    bce_loss = F.binary_cross_entropy(p_bin, sel_y, reduction="mean")
    return ce_loss, bce_loss, n


def online_eager_writeback_card_step(
    card_state_HKK: torch.Tensor,   # [H, K, K] float32 single card's card:0 WKV state
    x_b: torch.Tensor,              # [D]
    x_a: torch.Tensor,              # [D]
    pair_feat: torch.Tensor,        # [4]
    indexer: WriteIndexer,
    writer: WriteGenerator,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, bool, float]:
    """Exact online Anki single-card Eager Write-Back step (0 extra persisted bytes!).

    Updates ONLY `card_state_HKK` (never touches `last_x`), matching Pass 2 bit-for-bit.
    """
    score = indexer.score_pairs(x_a.unsqueeze(0), x_b.unsqueeze(0), pair_feat.unsqueeze(0))  # [1]
    gate = indexer.gate_from_logits(score)  # [1]
    g_val = float(gate.item())
    if g_val <= threshold:
        return card_state_HKK, False, g_val
    r_e, k_e, v_e, w_e, a_e, kd_e = writer(x_b.unsqueeze(0), x_a.unsqueeze(0), pair_feat.unsqueeze(0), gate)
    _, next_state = single_timestep(r_e, k_e, v_e, w_e, a_e, kd_e, card_state_HKK.unsqueeze(0))
    return next_state.squeeze(0), True, g_val
