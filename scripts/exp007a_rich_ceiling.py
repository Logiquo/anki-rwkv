#!/usr/bin/env python3
"""EXP-007a: Unconstrained Rich Ceiling + O(1) Feature Decomposition on 100% Unbroken Whole Histories.

Directly tests all bottlenecks exposed by EXP-006 and independent Claude Code + DeepSeek reviews:
  1. Replaces unsupervised final-layer `h_canon[ans_row]` (deck:1 readout has ZERO gradient at answer
     rows in instant-only sm130io!) with 100% SUPERVISED `h_sup_ans` (output after step 4 = user:0,
     directly supervised by deck:1 writes) + exact raw answer features `x_raw_ans` (24 numeric dims:
     rating 4-way, duration, elapsed, state, review_th).
  2. Unlocks 4-head nonlinear attention (d_attn=128) + 128-d residual MLP + unfrozen per-arm head copy
     (prehead_norm + head_p + p_linear) with exact zero-init baseline identity at step 0.
  3. Cleanly separates EVERY factor with 8 strictly matched arms on the exact same unbroken histories:
       1. arm1_qry_only_mlp       : h_qry only + unfrozen head (pure adaptation control)
       2. arm2_gap_only_mlp       : + 6 intervening gap counts (user/deck/note gap — Claude's hypothesis)
       3. arm3_e3_post_a_mlp      : + 12 O(1) post-t_A window & all-intervening sibling stats (no attn)
       4. arm4_e3_full_o1_mlp     : + 14 O(1) current-session fatigue + un-decayed user/deck lifetime stats
       5. arm5_own_prev_a_mlp     : + explicit skip of own previous answer (h_sup_ans[m_A], x_raw_ans[m_A])
       6. arm6_consol_rich_4h     : arm3 + 4-head attn over [m_A+1..min(m_A+64,m'_A-1)] (clean h_sup+x_raw)
       7. arm7_note_consol_xnote_4h: arm3 + 4-head attn anchored at m_{N(A)}, strictly note_B != note_A
       8. arm8_retrieval_rich_4h  : arm3 + 4-head attn over [max(m_A+1,m'_A-64)..m'_A-1]
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import copy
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

os.environ["EXPERTIUM_END_TO_START"] = "1"
os.environ["RWKV_NO_JIT"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.multiprocessing.set_sharing_strategy("file_system")

from expertium import variants
from rwkv.data_processing import create_sample, get_rwkv_data
from rwkv.prepare_batch import prepare

DATA_PATH = ROOT / "data" / "anki-revlogs-10k"
TIERS_PATH = ROOT / "artifacts" / "accuracy" / "tiers.json"
DEFAULT_CKPT = ROOT / "artifacts" / "models" / "rwkv-tiny-io-2026-11-28" / "rwkv-tiny-instant-only" / "master.pth"

GAP_BINS = [
    ("gap_1_15", 1, 16),
    ("gap_16_63", 16, 64),
    ("gap_64_511", 64, 512),
    ("gap_512_4095", 512, 4096),
    ("gap_4096p", 4096, 10**9),
]

ARM_NAMES = [
    "arm1_qry_only_mlp",
    "arm2_gap_only_mlp",
    "arm3_e3_post_a_mlp",
    "arm4_e3_full_o1_mlp",
    "arm5_own_prev_a_mlp",
    "arm6_consol_rich_4h",
    "arm7_note_consol_xnote_4h",
    "arm8_retrieval_rich_4h",
]


def git_provenance() -> dict:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    return {"git_commit": head, "git_dirty": dirty}


def load_pools() -> dict:
    tiers = json.loads(TIERS_PATH.read_text())
    return {
        "screen_train": tiers["tiers"]["screen"]["train_users"],
        "eval_464": sorted(u for u in tiers["tiers"]["screen"]["eval_users"] if u < 5000),
        "eval_732": sorted(u for u in tiers["tiers"]["gate"]["eval_users"] if u < 5000),
    }


def load_sm130io(ckpt_path: Path, device="cuda"):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    master = variants.build("w64-c1-d2p1u1").to(device)
    master.load_state_dict(sd, strict=True)
    model = variants.build("w64-c1-d2p1u1").to(device).selective_cast(torch.bfloat16)
    model.copy_downcast_(master, dtype=torch.bfloat16)
    model.curve_loss_weight = 0.0
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def forward_variant_sup_and_canon(model, batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single unbroken forward pass returning:
      - h_sup   [N_canon, D]: output after step 4 (user:0), 100% supervised at answer rows by deck:1!
      - h_canon [N_canon, D]: output after step 5 (deck:1), standard pre-head representation at query rows.
      - x_raw24 [N_canon, 24]: exact zero-featured numeric card_features from batch.start[:, :24].
    """
    batch_start = batch.start
    if model.zero_features_on:
        batch_start = batch_start.index_fill(
            -1, torch.tensor(model.zero_features, dtype=torch.long, device=batch_start.device), 0.0
        )
    x_raw24 = batch_start[:, :24].float()
    x = model.features2card(batch_start)

    # Exact reproduction of VariantSrsRWKV._interleaved_streams, capturing h_sup right before final deck:1 step
    cur = torch.arange(x.size(0), dtype=torch.long, device=x.device)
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

    v0s = [[None] * len(splits) for splits in batch.sub_gather]
    h_sup = None
    n_steps = len(model.layer_steps)
    for step_idx, (i, layer) in enumerate(model.layer_steps):
        block = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
        inputs = x.index_select(0, fused_gather[i]).split(fused_sizes[i])
        outputs = []
        for s, x_split in enumerate(inputs):
            length = batch.sub_gather_lens[i][s]
            x_in = x_split.view(-1, length, model.d_model)
            v0_in = torch.empty_like(x_in) if layer == 0 else v0s[i][s]
            x_out, v0s[i][s] = block.forward(
                x_in, v0_in,
                batch.time_shift_selects[i][s].view(-1, length),
                batch.skips[i][s].view(-1, length),
            )
            outputs.append(x_out.reshape(-1, model.d_model))
        flat = torch.cat(outputs)
        x = x.index_copy(0, fused_targets[i], flat.index_select(0, fused_positions[i]))
        if step_idx == n_steps - 2:
            h_sup = x
    assert h_sup is not None
    return h_sup, x, x_raw24


def _worker_load_whole_user(job):
    """Load ONE complete unbroken user history and compute strictly causal O(M) entity/session tables."""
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

    sample = create_sample(uid, df, [], torch.bfloat16, torch.device("cpu"))
    batch = prepare([sample], seed=seed + uid)

    gl = sample.global_labels.float().numpy()
    is_query = gl[:, 6] > 0.5
    has_label = gl[:, 4] > 0.5
    n_rows = sample.length

    raw_cards = sample.ids["card_id"].numpy()
    raw_notes = sample.ids["note_id"].numpy()
    raw_decks = sample.ids["deck_id"].numpy()
    days = sample.day_offsets.float().numpy()

    _, inv_c = np.unique(raw_cards, return_inverse=True)
    _, inv_n = np.unique(raw_notes, return_inverse=True)
    _, inv_d = np.unique(raw_decks, return_inverse=True)
    n_c = int(inv_c.max()) + 1
    n_n = int(inv_n.max()) + 1
    n_d = int(inv_d.max()) + 1

    ans_rows = np.nonzero(~is_query)[0].astype(np.int64)
    M = len(ans_rows)
    a_cards = inv_c[ans_rows].astype(np.int64)
    a_notes = inv_n[ans_rows].astype(np.int64)
    a_decks = inv_d[ans_rows].astype(np.int64)
    a_days = days[ans_rows].astype(np.float32)
    a_day_int = np.floor(a_days).astype(np.int64)

    # Extract exact causal rating of each answer row from sample.card_features[:, 9:13] (one-hot 1..4)!
    # Fallback verify against rating 1..4: argmax of cols 9..12 gives 0..3!
    cf_ans = sample.card_features[ans_rows].float().numpy()
    a_rating0 = np.argmax(cf_ans[:, 9:13], axis=-1).astype(np.int64)  # 0=Again, 1=Hard, 2=Good, 3=Easy
    a_again = (a_rating0 == 0).astype(np.float32)
    a_r_norm = (a_rating0.astype(np.float32) / 3.0)
    a_dur = np.clip(cf_ans[:, 8], -5.0, 5.0).astype(np.float32)

    # Single strictly causal O(M) pass computing all per-entity running histories BEFORE observing m!
    last_card = np.full(n_c, -1, dtype=np.int64)
    last_note = np.full(n_n, -1, dtype=np.int64)
    prev_ans = np.full(M, -1, dtype=np.int64)
    prev_note_ans = np.full(M, -1, dtype=np.int64)

    # Running per-deck and per-note counts strictly BEFORE answer m
    deck_cnt = np.zeros(n_d, dtype=np.int64)
    deck_ag = np.zeros(n_d, dtype=np.float32)
    deck_rsum = np.zeros(n_d, dtype=np.float32)
    deck_last_day = np.full(n_d, -999999, dtype=np.int64)
    deck_today_cnt = np.zeros(n_d, dtype=np.int64)
    note_cnt = np.zeros(n_n, dtype=np.int64)

    a_deck_cnt_before = np.zeros(M, dtype=np.int64)
    a_note_cnt_before = np.zeros(M, dtype=np.int64)
    a_cum_deck_ag = np.zeros(M, dtype=np.float32)
    a_cum_deck_rn = np.zeros(M, dtype=np.float32)
    a_user_today = np.zeros(M, dtype=np.float32)
    a_deck_today = np.zeros(M, dtype=np.float32)

    # Track intervening sibling (same note, different card) since card's prev review!
    a_has_sib = np.zeros(M, dtype=np.float32)
    a_sib_ag = np.zeros(M, dtype=np.float32)
    a_sib_rn = np.zeros(M, dtype=np.float32)
    a_sib_loggap = np.zeros(M, dtype=np.float32)

    cur_day = -999999
    u_today = 0

    for m in range(M):
        c = a_cards[m]
        nt = a_notes[m]
        dk = a_decks[m]
        dy = a_day_int[m]

        pc = last_card[c]
        pn = last_note[nt]
        prev_ans[m] = pc
        prev_note_ans[m] = pn

        # Strictly BEFORE updating tables with m:
        dc = deck_cnt[dk]
        a_deck_cnt_before[m] = dc
        a_note_cnt_before[m] = note_cnt[nt]
        if dc > 0:
            a_cum_deck_ag[m] = deck_ag[dk] / dc
            a_cum_deck_rn[m] = deck_rsum[dk] / dc

        if dy != cur_day:
            cur_day = dy
            u_today = 0
        a_user_today[m] = u_today

        if deck_last_day[dk] != dy:
            deck_last_day[dk] = dy
            deck_today_cnt[dk] = 0
        a_deck_today[m] = deck_today_cnt[dk]

        # Intervening sibling strictly in (pc, m): pn > pc implies a DIFFERENT card of same note was reviewed!
        if pc >= 0 and pn > pc:
            a_has_sib[m] = 1.0
            a_sib_ag[m] = a_again[pn]
            a_sib_rn[m] = a_r_norm[pn]
            a_sib_loggap[m] = math.log1p(m - pn) / 6.0

        # Update running tables with answer m
        last_card[c] = m
        last_note[nt] = m
        deck_cnt[dk] = dc + 1
        deck_ag[dk] += a_again[m]
        deck_rsum[dk] += a_r_norm[m]
        note_cnt[nt] += 1
        u_today += 1
        deck_today_cnt[dk] += 1

    # Map valid query rows (`is_query & has_label`) to their paired answer `m_next`
    row_to_ans = np.full(n_rows, -1, dtype=np.int64)
    row_to_ans[ans_rows] = np.arange(M, dtype=np.int64)

    all_qry_rows = np.nonzero(is_query & has_label)[0].astype(np.int64)
    next_r = np.minimum(all_qry_rows + 1, n_rows - 1)
    m_next_all = row_to_ans[next_r]
    ok_pair = (all_qry_rows + 1 < n_rows) & (m_next_all >= 0) & (inv_c[all_qry_rows] == inv_c[next_r])
    mn_clip = np.clip(m_next_all, 0, max(M - 1, 0))
    m_prev_all = np.where(ok_pair, prev_ans[mn_clip], -1)
    m_prev_note_all = np.where(ok_pair, prev_note_ans[mn_clip], -1)

    has_prev = m_prev_all >= 0
    mp_clip = np.clip(m_prev_all, 0, max(M - 1, 0))

    # Strictly causal gap features [Q, 6]
    gap_user = np.where(has_prev, np.maximum(0, mn_clip - mp_clip), 0)
    same_dk_prev = has_prev & (a_decks[mn_clip] == a_decks[mp_clip])
    gap_deck = np.where(same_dk_prev, np.maximum(0, a_deck_cnt_before[mn_clip] - a_deck_cnt_before[mp_clip] - 1), 0)
    gap_note = np.where(has_prev, np.maximum(0, a_note_cnt_before[mn_clip] - a_note_cnt_before[mp_clip] - 1), 0)
    n_valid_64 = np.where(has_prev, np.minimum(64, np.maximum(0, mn_clip - mp_clip - 1)), 0)

    q_gap_feats = np.stack([
        has_prev.astype(np.float32),
        np.log1p(gap_user).astype(np.float32) / 8.0,
        np.log1p(gap_deck).astype(np.float32) / 8.0,
        np.log1p(gap_note).astype(np.float32) / 6.0,
        np.log1p(n_valid_64).astype(np.float32) / math.log(65.0),
        (m_prev_note_all >= 0).astype(np.float32),
    ], axis=-1)

    # Intervening sibling scalar block [Q, 4] (combined with GPU 8-dim post-t_A window stats -> 12 dims total)
    q_sib_feats = np.stack([
        a_has_sib[mn_clip],
        np.log1p(gap_note).astype(np.float32) / 4.0,
        a_sib_ag[mn_clip],
        a_sib_rn[mn_clip],
    ], axis=-1)

    # Deck & today portion of session/global stats [Q, 6] (combined with GPU 8-dim user cum/recent -> 14 dims total)
    q_deck_glob = np.stack([
        np.log1p(a_user_today[mn_clip]).astype(np.float32) / 6.0,
        np.log1p(a_deck_today[mn_clip]).astype(np.float32) / 6.0,
        np.log1p(a_deck_cnt_before[mn_clip]).astype(np.float32) / 10.0,
        a_cum_deck_ag[mn_clip],
        a_cum_deck_rn[mn_clip],
        a_sib_loggap[mn_clip],
    ], axis=-1)

    q_rating = np.clip(gl[all_qry_rows, 3] - 1, 0, 3).astype(np.int64)
    q_y = gl[all_qry_rows, 2].astype(np.float32)

    meta_dict = {
        "uid": uid,
        "n_raw": n_raw,
        "ans_rows": torch.from_numpy(ans_rows),
        "a_notes": torch.from_numpy(a_notes),
        "a_decks": torch.from_numpy(a_decks),
        "a_days": torch.from_numpy(a_days),
        "a_again": torch.from_numpy(a_again),
        "a_r_norm": torch.from_numpy(a_r_norm),
        "a_dur": torch.from_numpy(a_dur),
        "all_qry_rows": torch.from_numpy(all_qry_rows),
        "m_prev": torch.from_numpy(m_prev_all),
        "m_prev_note": torch.from_numpy(m_prev_note_all),
        "m_next": torch.from_numpy(m_next_all),
        "q_gap_feats": torch.from_numpy(q_gap_feats),
        "q_sib_feats": torch.from_numpy(q_sib_feats),
        "q_deck_glob": torch.from_numpy(q_deck_glob),
        "q_rating": torch.from_numpy(q_rating),
        "q_y": torch.from_numpy(q_y),
    }
    return batch, meta_dict


def prefetch_map(pool: ProcessPoolExecutor, fn, items, depth: int = 8):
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


class UnfrozenInstantHead(nn.Module):
    """Per-arm deep copy of sm130io's Instant head (prehead_norm + head_p + p_linear)."""

    def __init__(self, model):
        super().__init__()
        self.prehead_norm = copy.deepcopy(model.prehead_norm).float()
        self.head_p = copy.deepcopy(model.head_p).float()
        self.p_linear = copy.deepcopy(model.p_linear).float()
        for p in self.parameters():
            p.requires_grad_(True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.prehead_norm(h.float())
        return self.p_linear(self.head_p(x))


class ResidualMLPArm(nn.Module):
    """O(1) / Skip Residual MLP + unfrozen Instant head (exact 0.00e+00 identity at init)."""

    def __init__(self, in_dim: int, d_model: int, hidden: int, base_model):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, d_model, bias=False)
        nn.init.zeros_(self.fc2.weight)
        self.head = UnfrozenInstantHead(base_model)

    def head_params(self):
        return list(self.head.parameters())

    def new_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith("head.")]

    def forward(self, h_qry: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        dh = self.fc2(F.silu(self.fc1(self.norm(feats))))
        return self.head(h_qry + dh)


class RichMultiHeadAttnArm(nn.Module):
    """Unconstrained 4-head Cross-Card/Note Attention over clean (h_sup_ans + x_raw_ans) + rich pair feats + MLP."""

    def __init__(
        self,
        base_in_dim: int,   # e.g., 64 + 6 + 12 = 82 (exact match to arm3!)
        d_model: int = 64,
        raw_dim: int = 24,
        pair_dim: int = 10,
        d_attn: int = 128,
        n_heads: int = 4,
        mlp_hidden: int = 128,
        base_model=None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_attn = d_attn
        self.n_heads = n_heads
        self.head_dim = d_attn // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Query combines h_qry (at t'_A) and anchor answer h_sup_ans[m_anchor]
        self.norm_q = nn.LayerNorm(d_model * 2)
        self.W_q = nn.Linear(d_model * 2, d_attn, bias=False)

        # Clean supervised KV input: [h_sup_ans[B] (64), x_raw_ans[B] (24)] = 88 dims!
        kv_in = d_model + raw_dim
        self.norm_kv = nn.LayerNorm(kv_in)
        self.W_k = nn.Linear(kv_in, d_attn, bias=False)
        self.W_v = nn.Linear(kv_in, d_attn, bias=False)
        self.W_k_meta = nn.Linear(pair_dim, d_attn, bias=False)
        self.W_v_meta = nn.Linear(pair_dim, d_attn, bias=False)
        self.k_null = nn.Parameter(torch.zeros(n_heads, self.head_dim))

        # Nonlinear 128-d MLP combining arm3's exact O(1) features + 128-d multi-head attention context
        tot_in = base_in_dim + d_attn
        self.norm_out = nn.LayerNorm(tot_in)
        self.fc1 = nn.Linear(tot_in, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, d_model, bias=False)
        nn.init.zeros_(self.fc2.weight)
        self.head = UnfrozenInstantHead(base_model)

    def head_params(self):
        return list(self.head.parameters())

    def new_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith("head.")]

    def forward(
        self,
        h_qry: torch.Tensor,          # [Qb, 64]
        base_feats: torch.Tensor,     # [Qb, base_in_dim] (exact arm3 features!)
        h_anchor: torch.Tensor,       # [Qb, 64]
        kv_all: torch.Tensor,         # [M, 88] = cat([h_sup_ans, x_raw_ans], -1)
        win_idx: torch.Tensor,        # [Qb, W]
        win_mask: torch.Tensor,       # [Qb, W]
        pair_feat: torch.Tensor,      # [Qb, W, 10]
    ) -> torch.Tensor:
        Qb, W = win_idx.shape
        H, Dh = self.n_heads, self.head_dim
        has_valid = win_mask.any(dim=-1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q = self.W_q(self.norm_q(torch.cat([h_qry, h_anchor], dim=-1))).view(Qb, H, Dh)  # [Qb, H, Dh]
            kv_n = self.norm_kv(kv_all)
            k_all = self.W_k(kv_n)
            v_all = self.W_v(kv_n)
            k_win = (k_all[win_idx] + self.W_k_meta(pair_feat)).view(Qb, W, H, Dh)
            v_win = (v_all[win_idx] + self.W_v_meta(pair_feat)).view(Qb, W, H, Dh)

            # [Qb, H, W]
            scores_w = torch.einsum("qhd,qwhd->qhw", q, k_win) * self.scale
            scores_w = scores_w.masked_fill(~win_mask.unsqueeze(1), -1e4)
            score_null = (q * self.k_null.unsqueeze(0)).sum(dim=-1, keepdim=True) * self.scale  # [Qb, H, 1]
            alpha = F.softmax(torch.cat([scores_w, score_null], dim=-1).float(), dim=-1)        # [Qb, H, W+1] fp32
            # v_null = 0 identically
            ctx = torch.einsum("qhw,qwhd->qhd", alpha[:, :, :W].to(v_win.dtype), v_win).reshape(Qb, self.d_attn).float()
            ctx = ctx * has_valid.float().unsqueeze(-1)

        mlp_in = torch.cat([base_feats, ctx], dim=-1)
        dh = self.fc2(F.silu(self.fc1(self.norm_out(mlp_in))))
        return self.head(h_qry + dh)


def compute_gpu_o1_user_and_window_feats(
    m_prev: torch.Tensor,          # [Qb]
    m_next: torch.Tensor,          # [Qb]
    a_notes: torch.Tensor,         # [M]
    a_decks: torch.Tensor,         # [M]
    a_days: torch.Tensor,          # [M]
    a_again: torch.Tensor,         # [M]
    a_r_norm: torch.Tensor,        # [M]
    a_dur: torch.Tensor,           # [M]
    cs_again: torch.Tensor,        # [M+1] prefix sum
    cs_rnorm: torch.Tensor,        # [M+1] prefix sum
    cs_dur: torch.Tensor,          # [M+1] prefix sum
    q_sib_feats: torch.Tensor,     # [Qb, 4]
    q_deck_glob: torch.Tensor,     # [Qb, 6]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly causal GPU O(1) features + consolidation W=64 window tensors in one shot.

    Returns:
      e3_post_a   [Qb, 12]
      e3_sess_glb [Qb, 14]
      c_win_idx   [Qb, 64]
      c_win_mask  [Qb, 64]
      c_pair_feat [Qb, 64, 10]
    """
    device = m_prev.device
    Qb = m_prev.numel()
    M = a_notes.numel()
    W = 64
    has_prev = m_prev >= 0
    mp_s = m_prev.clamp(min=0)
    mn_s = m_next.clamp(min=0, max=M - 1)

    # 1. Consolidation window [m_prev+1 .. min(m_prev+64, m_next-1)]
    offs = torch.arange(1, W + 1, device=device, dtype=torch.long).unsqueeze(0)
    cand = mp_s.unsqueeze(1) + offs
    mask = has_prev.unsqueeze(1) & (cand < m_next.unsqueeze(1)) & (cand < M)
    cand_c = cand.clamp(0, M - 1)

    same_note = (a_notes[cand_c] == a_notes[mp_s].unsqueeze(1)).float()
    same_deck = (a_decks[cand_c] == a_decks[mp_s].unsqueeze(1)).float()
    day_ab = (a_days[cand_c] - a_days[mp_s].unsqueeze(1)).clamp(min=0.0)
    day_ba = (a_days[mn_s].unsqueeze(1) - a_days[cand_c]).clamp(min=0.0)
    same_day = (day_ab < 1e-4).float()
    b_ag = a_again[cand_c]
    b_rn = a_r_norm[cand_c]
    b_dr = a_dur[cand_c]

    gap_ab = (torch.log1p(offs.float()) / math.log(1.0 + W)).expand(Qb, W)
    gap_ba = torch.log1p((mn_s.unsqueeze(1) - cand_c).clamp(min=0).float()) / 8.0
    pf = torch.stack([
        gap_ab, gap_ba,
        torch.log1p(day_ab) / 5.0, torch.log1p(day_ba) / 5.0,
        same_day, same_note, same_deck, b_ag, b_rn, b_dr,
    ], dim=-1) * mask.unsqueeze(-1).float()

    # 2. O(1) Post-t_A window summary (8 dims) + q_sib_feats (4 dims) = 12 dims
    wf = mask.float()
    w_cnt = wf.sum(dim=-1).clamp(min=1.0)
    dk_w = wf * same_deck
    dk_cnt = dk_w.sum(dim=-1).clamp(min=1.0)
    hv_f = mask.any(dim=-1).float()
    hdk_f = (dk_w.sum(dim=-1) > 0.5).float()

    post8 = torch.stack([
        (wf * same_day).sum(-1) / w_cnt * hv_f,
        (wf * same_deck).sum(-1) / w_cnt * hv_f,
        (wf * same_note).sum(-1) / w_cnt * hv_f,
        (wf * b_ag).sum(-1) / w_cnt * hv_f,
        (wf * b_rn).sum(-1) / w_cnt * hv_f,
        (wf * b_dr).sum(-1) / w_cnt * hv_f,
        (dk_w * b_ag).sum(-1) / dk_cnt * hdk_f,
        (dk_w * b_rn).sum(-1) / dk_cnt * hdk_f,
    ], dim=-1)
    e3_post_a = torch.cat([post8, q_sib_feats], dim=-1)  # [Qb, 12]

    # 3. O(1) Current-Session Fatigue + Un-Decayed Lifetime User Stats (8 dims) + q_deck_glob (6 dims) = 14 dims
    # Strictly BEFORE m_next: indices [lo .. m_next - 1]
    mn_cl = m_next.clamp(min=0, max=M)
    lo16 = (mn_cl - 16).clamp(min=0)
    n16 = (mn_cl - lo16).float().clamp(min=1.0)
    has16 = (mn_cl > 0).float()
    r16_ag = (cs_again[mn_cl] - cs_again[lo16]) / n16 * has16
    r16_rn = (cs_rnorm[mn_cl] - cs_rnorm[lo16]) / n16 * has16
    r16_dr = (cs_dur[mn_cl] - cs_dur[lo16]) / n16 * has16

    lo64 = (mn_cl - 64).clamp(min=0)
    n64 = (mn_cl - lo64).float().clamp(min=1.0)
    r64_ag = (cs_again[mn_cl] - cs_again[lo64]) / n64 * has16
    r64_rn = (cs_rnorm[mn_cl] - cs_rnorm[lo64]) / n64 * has16

    cum_n = mn_cl.float().clamp(min=1.0)
    cum_u_revs = torch.log1p(mn_cl.float()) / 12.0
    cum_u_ag = cs_again[mn_cl] / cum_n * has16
    cum_u_rn = cs_rnorm[mn_cl] / cum_n * has16

    u_sess8 = torch.stack([r16_ag, r16_rn, r16_dr, r64_ag, r64_rn, cum_u_revs, cum_u_ag, cum_u_rn], dim=-1)
    e3_sess_glb = torch.cat([u_sess8, q_deck_glob], dim=-1)  # [Qb, 14]

    return e3_post_a, e3_sess_glb, cand_c, mask, pf


def build_alt_window_rich_gpu(
    mode: str,               # "note_xnote" or "retrieval"
    m_prev: torch.Tensor,
    m_prev_note: torch.Tensor,
    m_next: torch.Tensor,
    a_notes: torch.Tensor,
    a_decks: torch.Tensor,
    a_days: torch.Tensor,
    a_again: torch.Tensor,
    a_r_norm: torch.Tensor,
    a_dur: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = m_prev.device
    Qb = m_prev.numel()
    M = a_notes.numel()
    W = 64
    offs = torch.arange(1, W + 1, device=device, dtype=torch.long).unsqueeze(0)
    mn_s = m_next.clamp(min=0, max=M - 1)

    if mode == "note_xnote":
        has_prev = m_prev_note >= 0
        anc = m_prev_note.clamp(min=0)
        cand = anc.unsqueeze(1) + offs
        mask = has_prev.unsqueeze(1) & (cand < m_next.unsqueeze(1)) & (cand < M)
        cand_c = cand.clamp(0, M - 1)
        same_note = (a_notes[cand_c] == a_notes[anc].unsqueeze(1))
        mask = mask & (~same_note)
        same_deck = (a_decks[cand_c] == a_decks[anc].unsqueeze(1)).float()
        day_ab = (a_days[cand_c] - a_days[anc].unsqueeze(1)).clamp(min=0.0)
        day_ba = (a_days[mn_s].unsqueeze(1) - a_days[cand_c]).clamp(min=0.0)
        same_day = (day_ab < 1e-4).float()
        gap_ab = (torch.log1p(offs.float()) / math.log(1.0 + W)).expand(Qb, W)
        gap_ba = torch.log1p((mn_s.unsqueeze(1) - cand_c).clamp(min=0).float()) / 8.0
    elif mode == "retrieval":
        has_prev = m_prev >= 0
        mp_s = m_prev.clamp(min=0)
        cand = mn_s.unsqueeze(1) - offs
        mask = has_prev.unsqueeze(1) & (cand > m_prev.unsqueeze(1)) & (cand >= 0)
        cand_c = cand.clamp(0, M - 1)
        same_note = (a_notes[cand_c] == a_notes[mn_s].unsqueeze(1))
        same_deck = (a_decks[cand_c] == a_decks[mn_s].unsqueeze(1)).float()
        day_ab = (a_days[cand_c] - a_days[mp_s].unsqueeze(1)).clamp(min=0.0)
        day_ba = (a_days[mn_s].unsqueeze(1) - a_days[cand_c]).clamp(min=0.0)
        same_day = (day_ba < 1e-4).float()
        gap_ab = torch.log1p((cand_c - mp_s.unsqueeze(1)).clamp(min=0).float()) / 8.0
        gap_ba = (torch.log1p(offs.float()) / math.log(1.0 + W)).expand(Qb, W)
    else:
        raise ValueError(mode)

    pf = torch.stack([
        gap_ab, gap_ba,
        torch.log1p(day_ab) / 5.0, torch.log1p(day_ba) / 5.0,
        same_day, same_note.float(), same_deck,
        a_again[cand_c], a_r_norm[cand_c], a_dur[cand_c],
    ], dim=-1) * mask.unsqueeze(-1).float()
    return cand_c, mask, pf


def paired_bootstrap(arm_rows: list[dict], base_rows: list[dict], n_boot: int = 2000, seed: int = 42) -> dict:
    bmap = {r["user_id"]: r for r in base_rows}
    common = [r for r in arm_rows if r["user_id"] in bmap]
    n_u = len(common)
    a_n = np.array([r["n_imm"] for r in common], dtype=np.float64)
    c_n = np.array([bmap[r["user_id"]]["n_imm"] for r in common], dtype=np.float64)
    assert np.array_equal(a_n, c_n)
    a_b = np.array([r["bce_sum"] for r in common], dtype=np.float64)
    c_b = np.array([bmap[r["user_id"]]["bce_sum"] for r in common], dtype=np.float64)
    a_c = np.array([r["ce_sum"] for r in common], dtype=np.float64)
    c_c = np.array([bmap[r["user_id"]]["ce_sum"] for r in common], dtype=np.float64)
    a_auc = np.array([r["auc"] if r["auc"] is not None else np.nan for r in common], dtype=np.float64)
    c_auc = np.array([bmap[r["user_id"]]["auc"] if bmap[r["user_id"]]["auc"] is not None else np.nan for r in common], dtype=np.float64)
    a_ok = (~np.isnan(a_auc)) & (~np.isnan(c_auc))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    pct = lambda x, y: (x - y) / y * 100.0

    rw_b = pct(a_b.sum() / a_n.sum(), c_b.sum() / c_n.sum())
    b_rw_b = pct(a_b[idx].sum(1) / a_n[idx].sum(1), c_b[idx].sum(1) / c_n[idx].sum(1))
    ua_b = pct((a_b / a_n).mean(), (c_b / c_n).mean())
    b_ua_b = pct((a_b[idx] / a_n[idx]).mean(1), (c_b[idx] / c_n[idx]).mean(1))
    rw_c = pct(a_c.sum() / a_n.sum(), c_c.sum() / c_n.sum())
    b_rw_c = pct(a_c[idx].sum(1) / a_n[idx].sum(1), c_c[idx].sum(1) / c_n[idx].sum(1))

    ok_i = np.nonzero(a_ok)[0]
    b_ai = rng.integers(0, len(ok_i), size=(n_boot, len(ok_i)))
    b_auc = (a_auc[ok_i][b_ai] - c_auc[ok_i][b_ai]).mean(1)
    wins = int((a_b < c_b).sum())

    gap_res = {}
    for gname, _, _ in GAP_BINS:
        gn = sum(r["gaps"][gname]["n"] for r in common)
        ga = sum(r["gaps"][gname]["bce"] for r in common)
        gc = sum(bmap[r["user_id"]]["gaps"][gname]["bce"] for r in common)
        gap_res[gname] = {
            "n": gn,
            "delta_pct": float(pct(ga / gn, gc / gn)) if gn > 0 else 0.0,
        }

    return {
        "n_users": n_u,
        "wins": f"{wins}/{n_u} ({wins/n_u*100:.1f}%)",
        "rw_bce_arm": float(a_b.sum() / a_n.sum()),
        "rw_bce_ctl": float(c_b.sum() / c_n.sum()),
        "rw_bce_pct": float(rw_b),
        "rw_bce_ci95": [float(np.percentile(b_rw_b, 2.5)), float(np.percentile(b_rw_b, 97.5))],
        "ua_bce_pct": float(ua_b),
        "ua_bce_ci95": [float(np.percentile(b_ua_b, 2.5)), float(np.percentile(b_ua_b, 97.5))],
        "rw_ce_pct": float(rw_c),
        "rw_ce_ci95": [float(np.percentile(b_rw_c, 2.5)), float(np.percentile(b_rw_c, 97.5))],
        "ua_auc_delta": float((a_auc[a_ok] - c_auc[a_ok]).mean()),
        "ua_auc_ci95": [float(np.percentile(b_auc, 2.5)), float(np.percentile(b_auc, 97.5))],
        "by_intervening_gap": gap_res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--eval-pool", default="eval_464")
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--max-train-reviews", type=int, default=500000)
    ap.add_argument("--max-train-q-per-user", type=int, default=16384)
    ap.add_argument("--q-batch", type=int, default=4096)
    ap.add_argument("--group-users", type=int, default=4)
    ap.add_argument("--steps-per-group", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--head-lr-mult", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = load_sm130io(Path(args.ckpt), device="cuda")
    pools = load_pools()

    # Exact baseline head in fp32 for clean base scoring (matches bf16 head_p within float noise; we also score stock bf16 base!)
    base_head_fp32 = UnfrozenInstantHead(model).cuda()
    base_head_fp32.eval()

    arms = {
        "arm1_qry_only_mlp": ResidualMLPArm(64, 64, 128, model).cuda(),
        "arm2_gap_only_mlp": ResidualMLPArm(64 + 6, 64, 128, model).cuda(),
        "arm3_e3_post_a_mlp": ResidualMLPArm(64 + 6 + 12, 64, 128, model).cuda(),
        "arm4_e3_full_o1_mlp": ResidualMLPArm(64 + 6 + 12 + 14, 64, 128, model).cuda(),
        "arm5_own_prev_a_mlp": ResidualMLPArm(64 + 6 + 64 + 24, 64, 128, model).cuda(),
        "arm6_consol_rich_4h": RichMultiHeadAttnArm(64 + 6 + 12, 64, 24, 10, 128, 4, 128, model).cuda(),
        "arm7_note_consol_xnote_4h": RichMultiHeadAttnArm(64 + 6 + 12, 64, 24, 10, 128, 4, 128, model).cuda(),
        "arm8_retrieval_rich_4h": RichMultiHeadAttnArm(64 + 6 + 12, 64, 24, 10, 128, 4, 128, model).cuda(),
    }

    opts = {
        name: torch.optim.AdamW(
            [
                {"params": arm.new_params(), "lr": args.lr, "weight_decay": 1e-4},
                {"params": arm.head_params(), "lr": args.lr * args.head_lr_mult, "weight_decay": 1e-4},
            ]
        )
        for name, arm in arms.items()
    }

    train_users = list(pools["screen_train"])
    if args.train_limit > 0:
        train_users = train_users[: args.train_limit]
    eval_users = list(pools[args.eval_pool])
    if args.eval_limit > 0:
        eval_users = eval_users[: args.eval_limit]

    rng_py = random.Random(args.seed)
    gen_gpu = torch.Generator(device="cuda").manual_seed(args.seed + 999)
    ctx = mp.get_context("spawn")

    def _prep_user_gpu(batch_cpu, md):
        batch = batch_cpu.to("cuda")
        del batch_cpu
        with torch.no_grad():
            h_sup, h_canon, x_raw24 = forward_variant_sup_and_canon(model, batch)
            ans_rows = md["ans_rows"].to("cuda")
            all_qry = md["all_qry_rows"].to("cuda")
            h_sup_ans = h_sup.index_select(0, ans_rows).float()
            x_raw_ans = x_raw24.index_select(0, ans_rows).float()
            kv_all = torch.cat([h_sup_ans, x_raw_ans], dim=-1)  # [M, 88]
            h_qry_all = h_canon.index_select(0, all_qry).float()
            del h_sup, h_canon, x_raw24, batch
            if md["n_raw"] > 200000:
                torch.cuda.empty_cache()

        a_again = md["a_again"].to("cuda")
        a_r_norm = md["a_r_norm"].to("cuda")
        a_dur = md["a_dur"].to("cuda")
        z1 = torch.zeros(1, device="cuda", dtype=torch.float32)
        cs_again = torch.cat([z1, a_again.cumsum(0)])
        cs_rnorm = torch.cat([z1, a_r_norm.cumsum(0)])
        cs_dur = torch.cat([z1, a_dur.cumsum(0)])

        return {
            "h_sup_ans": h_sup_ans,
            "x_raw_ans": x_raw_ans,
            "kv_all": kv_all,
            "h_qry_all": h_qry_all,
            "a_notes": md["a_notes"].to("cuda"),
            "a_decks": md["a_decks"].to("cuda"),
            "a_days": md["a_days"].to("cuda"),
            "a_again": a_again,
            "a_r_norm": a_r_norm,
            "a_dur": a_dur,
            "cs_again": cs_again,
            "cs_rnorm": cs_rnorm,
            "cs_dur": cs_dur,
            "m_prev_all": md["m_prev"].to("cuda"),
            "m_prev_note_all": md["m_prev_note"].to("cuda"),
            "m_next_all": md["m_next"].to("cuda"),
            "q_gap_all": md["q_gap_feats"].to("cuda"),
            "q_sib_all": md["q_sib_feats"].to("cuda"),
            "q_dkg_all": md["q_deck_glob"].to("cuda"),
            "q_rating_all": md["q_rating"].to("cuda"),
            "q_y_all": md["q_y"].to("cuda"),
            "n_raw": md["n_raw"],
            "uid": md["uid"],
        }

    def _run_slice_all_arms(ud: dict, sub_idx: torch.Tensor):
        """Build shared features + windows ONCE for a query slice, then return dict of inputs per arm."""
        hq = ud["h_qry_all"].index_select(0, sub_idx)
        mp_q = ud["m_prev_all"].index_select(0, sub_idx)
        mpn_q = ud["m_prev_note_all"].index_select(0, sub_idx)
        mn_q = ud["m_next_all"].index_select(0, sub_idx)
        gap_q = ud["q_gap_all"].index_select(0, sub_idx)
        sib_q = ud["q_sib_all"].index_select(0, sub_idx)
        dkg_q = ud["q_dkg_all"].index_select(0, sub_idx)
        qr = ud["q_rating_all"].index_select(0, sub_idx)

        e3_post_a, e3_sess_glb, c_wi, c_wm, c_pf = compute_gpu_o1_user_and_window_feats(
            mp_q, mn_q, ud["a_notes"], ud["a_decks"], ud["a_days"],
            ud["a_again"], ud["a_r_norm"], ud["a_dur"],
            ud["cs_again"], ud["cs_rnorm"], ud["cs_dur"], sib_q, dkg_q,
        )
        nx_wi, nx_wm, nx_pf = build_alt_window_rich_gpu(
            "note_xnote", mp_q, mpn_q, mn_q, ud["a_notes"], ud["a_decks"], ud["a_days"],
            ud["a_again"], ud["a_r_norm"], ud["a_dur"],
        )
        rt_wi, rt_wm, rt_pf = build_alt_window_rich_gpu(
            "retrieval", mp_q, mpn_q, mn_q, ud["a_notes"], ud["a_decks"], ud["a_days"],
            ud["a_again"], ud["a_r_norm"], ud["a_dur"],
        )

        has_p_f = (mp_q >= 0).float().unsqueeze(-1)
        has_pn_f = (mpn_q >= 0).float().unsqueeze(-1)
        h_prev_a = ud["h_sup_ans"].index_select(0, mp_q.clamp(min=0)) * has_p_f
        x_prev_a = ud["x_raw_ans"].index_select(0, mp_q.clamp(min=0)) * has_p_f
        h_prev_na = ud["h_sup_ans"].index_select(0, mpn_q.clamp(min=0)) * has_pn_f

        f_arm2 = torch.cat([hq, gap_q], dim=-1)
        f_arm3 = torch.cat([f_arm2, e3_post_a], dim=-1)
        f_arm4 = torch.cat([f_arm3, e3_sess_glb], dim=-1)
        f_arm5 = torch.cat([f_arm2, h_prev_a, x_prev_a], dim=-1)

        return {
            "hq": hq, "qr": qr, "kv_all": ud["kv_all"],
            "f_arm2": f_arm2, "f_arm3": f_arm3, "f_arm4": f_arm4, "f_arm5": f_arm5,
            "h_prev_a": h_prev_a, "h_prev_na": h_prev_na,
            "c_win": (c_wi, c_wm, c_pf),
            "nx_win": (nx_wi, nx_wm, nx_pf),
            "rt_win": (rt_wi, rt_wm, rt_pf),
        }

    def _forward_arm(name: str, pkg: dict) -> torch.Tensor:
        hq = pkg["hq"]
        if name == "arm1_qry_only_mlp":
            return arms[name](hq, hq)
        if name == "arm2_gap_only_mlp":
            return arms[name](hq, pkg["f_arm2"])
        if name == "arm3_e3_post_a_mlp":
            return arms[name](hq, pkg["f_arm3"])
        if name == "arm4_e3_full_o1_mlp":
            return arms[name](hq, pkg["f_arm4"])
        if name == "arm5_own_prev_a_mlp":
            return arms[name](hq, pkg["f_arm5"])
        if name == "arm6_consol_rich_4h":
            return arms[name](hq, pkg["f_arm3"], pkg["h_prev_a"], pkg["kv_all"], *pkg["c_win"])
        if name == "arm7_note_consol_xnote_4h":
            return arms[name](hq, pkg["f_arm3"], pkg["h_prev_na"], pkg["kv_all"], *pkg["nx_win"])
        if name == "arm8_retrieval_rich_4h":
            return arms[name](hq, pkg["f_arm3"], pkg["h_prev_a"], pkg["kv_all"], *pkg["rt_win"])
        raise ValueError(name)

    # ---- PHASE 1: TRAIN ALL 8 ARMS IN PARALLEL ON UNBROKEN WHOLE HISTORIES ----
    t0 = time.perf_counter()
    tot_users_done = 0
    tot_raw = 0
    tot_steps = 0
    est_users = len(train_users) * args.epochs
    print(
        f"[EXP-007a Train] {len(train_users)} unbroken users x {args.epochs} ep | {len(ARM_NAMES)} arms | "
        f"group={args.group_users} steps/grp={args.steps_per_group} max_q={args.max_train_q_per_user} head_lr_mult={args.head_lr_mult}",
        flush=True,
    )

    last_ce = {n: 0.0 for n in ARM_NAMES}

    def _run_group(group_buf: list[dict], lr_now: float):
        nonlocal tot_steps
        if not group_buf:
            return
        for opt in opts.values():
            opt.param_groups[0]["lr"] = lr_now
            opt.param_groups[1]["lr"] = lr_now * args.head_lr_mult

        n_steps_g = max(1, args.steps_per_group)
        for s_i in range(n_steps_g):
            slices = []
            for ud in group_buf:
                perm = ud["perm"]
                n_p = perm.numel()
                st = (s_i * n_p) // n_steps_g
                ed = ((s_i + 1) * n_p) // n_steps_g
                if ed > st:
                    slices.append((ud, perm[st:ed]))
            if not slices:
                continue
            inv_u = 1.0 / len(slices)

            for opt in opts.values():
                opt.zero_grad(set_to_none=True)

            ce_gpu = {n: torch.zeros((), device="cuda") for n in ARM_NAMES}
            for ud, q_idx in slices:
                n_q = q_idx.numel()
                n_sub = max(1, (n_q + args.q_batch - 1) // args.q_batch)
                w_scale = inv_u / n_sub
                for sub_st in range(0, n_q, args.q_batch):
                    sub_idx = q_idx[sub_st : sub_st + args.q_batch]
                    pkg = _run_slice_all_arms(ud, sub_idx)
                    qr = pkg["qr"]
                    for name in ARM_NAMES:
                        logits = _forward_arm(name, pkg)
                        ce = F.cross_entropy(logits, qr, reduction="mean")
                        (ce * w_scale).backward()
                        ce_gpu[name] = ce_gpu[name] + ce.detach() * w_scale

            for name in ARM_NAMES:
                ps = [p for pg in opts[name].param_groups for p in pg["params"]]
                torch.nn.utils.clip_grad_norm_(ps, 1.0)
                opts[name].step()
            tot_steps += 1
            if s_i == n_steps_g - 1:
                for name in ARM_NAMES:
                    last_ce[name] = float(ce_gpu[name].item())

    for ep in range(args.epochs):
        u_order = list(train_users)
        rng_py.shuffle(u_order)
        jobs = [(u, args.max_train_reviews, args.seed + ep * 10000) for u in u_order]
        group_buf: list[dict] = []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            for item in prefetch_map(pool, _worker_load_whole_user, jobs, depth=args.workers):
                if item is None:
                    continue
                batch_cpu, md = item
                ud = _prep_user_gpu(batch_cpu, md)
                Q_tot = ud["h_qry_all"].size(0)
                if Q_tot == 0:
                    continue
                if args.max_train_q_per_user > 0 and Q_tot > args.max_train_q_per_user:
                    perm = torch.randperm(Q_tot, device="cuda", generator=gen_gpu)[: args.max_train_q_per_user]
                else:
                    perm = torch.randperm(Q_tot, device="cuda", generator=gen_gpu)
                ud["perm"] = perm
                group_buf.append(ud)
                tot_users_done += 1
                tot_raw += ud["n_raw"]

                if len(group_buf) >= args.group_users:
                    prog = tot_users_done / max(est_users, 1)
                    lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))
                    _run_group(group_buf, lr_now)
                    group_buf.clear()

                if tot_users_done % args.log_every == 0 or tot_users_done == est_users:
                    if group_buf:
                        prog = tot_users_done / max(est_users, 1)
                        lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))
                        _run_group(group_buf, lr_now)
                        group_buf.clear()
                    dt = time.perf_counter() - t0
                    prog = tot_users_done / max(est_users, 1)
                    lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))
                    print(
                        f"  [Train {tot_users_done}/{est_users} | {tot_steps} steps | {tot_raw/dt:,.0f} rev/s | lr={lr_now:.2e}] "
                        f"CE: a1={last_ce['arm1_qry_only_mlp']:.4f} a3={last_ce['arm3_e3_post_a_mlp']:.4f} "
                        f"a4={last_ce['arm4_e3_full_o1_mlp']:.4f} a6={last_ce['arm6_consol_rich_4h']:.4f} a7={last_ce['arm7_note_consol_xnote_4h']:.4f}",
                        flush=True,
                    )
        if group_buf:
            prog = tot_users_done / max(est_users, 1)
            lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))
            _run_group(group_buf, lr_now)
            group_buf.clear()

    train_secs = time.perf_counter() - t0
    torch.save({"arms": {k: v.state_dict() for k, v in arms.items()}, "args": vars(args)}, out_dir / "exp007a_arms.pth")

    # ---- PHASE 2: EVALUATE BASELINE + ALL 8 ARMS ON 100% WHOLE-HISTORY UNBROKEN eval_464 ----
    print(f"\n[EXP-007a Eval] Scoring Baseline + all {len(ARM_NAMES)} arms on {len(eval_users)} UNBROKEN whole-history users...", flush=True)
    for arm in arms.values():
        arm.eval()

    keys = ["base"] + ARM_NAMES
    all_rows = {k: [] for k in keys}
    t_ev = time.perf_counter()
    ev_raw = 0
    eval_jobs = [(u, 0, args.seed) for u in eval_users]

    with torch.no_grad(), ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        for i, item in enumerate(prefetch_map(pool, _worker_load_whole_user, eval_jobs, depth=args.workers)):
            if item is None:
                continue
            batch_cpu, md = item
            ud = _prep_user_gpu(batch_cpu, md)
            uid = ud["uid"]
            ev_raw += ud["n_raw"]
            Q_tot = ud["h_qry_all"].size(0)
            gaps_all = torch.where(ud["m_prev_all"] >= 0, ud["m_next_all"] - ud["m_prev_all"], torch.zeros_like(ud["m_next_all"]))
            ys_np = ud["q_y_all"].cpu().numpy()

            acc = {
                k: {"bce": 0.0, "ce": 0.0, "probs": [], "gaps": {gn: {"n": 0, "bce": 0.0} for gn, _, _ in GAP_BINS}}
                for k in keys
            }

            for q_st in range(0, Q_tot, args.q_batch):
                q_ed = min(Q_tot, q_st + args.q_batch)
                sub_idx = torch.arange(q_st, q_ed, device="cuda", dtype=torch.long)
                pkg = _run_slice_all_arms(ud, sub_idx)
                qr = pkg["qr"]
                qy = ud["q_y_all"][q_st:q_ed]
                gq = gaps_all[q_st:q_ed]

                def _record(k_name, logits_q):
                    lf = logits_q.float()
                    acc[k_name]["ce"] += F.cross_entropy(lf, qr, reduction="sum").item()
                    pr = torch.clamp(1.0 - F.softmax(lf, dim=-1)[:, 0], min=1e-5, max=1.0 - 1e-5)
                    bce_v = F.binary_cross_entropy(pr, qy, reduction="none")
                    acc[k_name]["bce"] += bce_v.sum().item()
                    acc[k_name]["probs"].append(pr.cpu().numpy())
                    for gname, lo, hi in GAP_BINS:
                        gm = (gq >= lo) & (gq < hi)
                        gn = int(gm.sum().item())
                        if gn > 0:
                            acc[k_name]["gaps"][gname]["n"] += gn
                            acc[k_name]["gaps"][gname]["bce"] += bce_v[gm].sum().item()

                _record("base", base_head_fp32(pkg["hq"]))
                for name in ARM_NAMES:
                    _record(name, _forward_arm(name, pkg))

            for k in keys:
                yp = np.concatenate(acc[k]["probs"]) if Q_tot > 0 else np.empty(0)
                auc_v = float(roc_auc_score(ys_np, yp)) if (Q_tot > 0 and ys_np.min() < ys_np.max()) else None
                all_rows[k].append({
                    "user_id": uid, "raw_reviews": ud["n_raw"], "n_imm": Q_tot,
                    "bce_sum": acc[k]["bce"], "ce_sum": acc[k]["ce"], "auc": auc_v, "gaps": acc[k]["gaps"],
                })

            if (i + 1) % 100 == 0 or (i + 1) == len(eval_users):
                dt = time.perf_counter() - t_ev
                b_rw = sum(r["bce_sum"] for r in all_rows["base"]) / sum(r["n_imm"] for r in all_rows["base"])
                a1_rw = sum(r["bce_sum"] for r in all_rows["arm1_qry_only_mlp"]) / sum(r["n_imm"] for r in all_rows["arm1_qry_only_mlp"])
                a4_rw = sum(r["bce_sum"] for r in all_rows["arm4_e3_full_o1_mlp"]) / sum(r["n_imm"] for r in all_rows["arm4_e3_full_o1_mlp"])
                a6_rw = sum(r["bce_sum"] for r in all_rows["arm6_consol_rich_4h"]) / sum(r["n_imm"] for r in all_rows["arm6_consol_rich_4h"])
                print(
                    f"  [Eval {i+1}/{len(eval_users)} | {ev_raw/dt:,.0f} rev/s] "
                    f"base={b_rw:.6f} | a1_qry={(a1_rw-b_rw)/b_rw*100:+.4f}% | a4_o1={(a4_rw-b_rw)/b_rw*100:+.4f}% | a6_c4h={(a6_rw-b_rw)/b_rw*100:+.4f}%",
                    flush=True,
                )

    for k, rows in all_rows.items():
        with (out_dir / f"eval_{args.eval_pool}_{k}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    base_rows = all_rows["base"]
    base_tot_n = sum(r["n_imm"] for r in base_rows)
    base_summary = {
        "n_users": len(base_rows),
        "raw_reviews_total": ev_raw,
        "total_imm_labels": base_tot_n,
        "rw_instant_bce": sum(r["bce_sum"] for r in base_rows) / base_tot_n,
        "ua_instant_bce": float(np.mean([r["bce_sum"] / r["n_imm"] for r in base_rows])),
        "rw_instant_4cls_ce": sum(r["ce_sum"] for r in base_rows) / base_tot_n,
        "ua_instant_auc": float(np.mean([r["auc"] for r in base_rows if r["auc"] is not None])),
    }

    comparisons = {}
    print(f"\n================ EXP-007a UNBROKEN 8-ARM RICH CEILING & O(1) DECOMPOSITION ================")
    print(
        f"BASE (UNBROKEN FULL-HISTORY, {base_summary['n_users']} users, {base_tot_n:,} labels): "
        f"rw_BCE={base_summary['rw_instant_bce']:.6f} | ua_BCE={base_summary['ua_instant_bce']:.6f} | "
        f"rw_CE={base_summary['rw_instant_4cls_ce']:.6f} | AUC={base_summary['ua_instant_auc']:.5f}"
    )
    for name in ARM_NAMES:
        cmp = paired_bootstrap(all_rows[name], base_rows)
        comparisons[name] = cmp
        g_str = " ".join(f"{gk}:{gv['delta_pct']:+.3f}%" for gk, gv in cmp["by_intervening_gap"].items())
        print(
            f"  {name:26s} | rw_BCE={cmp['rw_bce_pct']:+.4f}% CI=[{cmp['rw_bce_ci95'][0]:+.4f},{cmp['rw_bce_ci95'][1]:+.4f}] | "
            f"ua_BCE={cmp['ua_bce_pct']:+.4f}% | rw_CE={cmp['rw_ce_pct']:+.4f}% | AUC={cmp['ua_auc_delta']:+.5f} | wins={cmp['wins']}"
        )
        print(f"    gaps: {g_str}")

    h2h_pairs = [
        ("arm2_gap_only_mlp", "arm1_qry_only_mlp"),
        ("arm3_e3_post_a_mlp", "arm2_gap_only_mlp"),
        ("arm4_e3_full_o1_mlp", "arm3_e3_post_a_mlp"),
        ("arm4_e3_full_o1_mlp", "arm1_qry_only_mlp"),
        ("arm5_own_prev_a_mlp", "arm2_gap_only_mlp"),
        ("arm6_consol_rich_4h", "arm3_e3_post_a_mlp"),
        ("arm6_consol_rich_4h", "arm4_e3_full_o1_mlp"),
        ("arm7_note_consol_xnote_4h", "arm3_e3_post_a_mlp"),
        ("arm8_retrieval_rich_4h", "arm3_e3_post_a_mlp"),
        ("arm6_consol_rich_4h", "arm8_retrieval_rich_4h"),
    ]
    head_to_head = {}
    print("\n--- Decisive Head-to-Head Paired Contrasts ---")
    for a_name, c_name in h2h_pairs:
        h2h = paired_bootstrap(all_rows[a_name], all_rows[c_name])
        head_to_head[f"{a_name}_vs_{c_name}"] = h2h
        g_str = " ".join(f"{gk}:{gv['delta_pct']:+.3f}%" for gk, gv in h2h["by_intervening_gap"].items())
        print(
            f"  {a_name:26s} vs {c_name:24s} | rw={h2h['rw_bce_pct']:+.4f}% CI=[{h2h['rw_bce_ci95'][0]:+.4f},{h2h['rw_bce_ci95'][1]:+.4f}] | "
            f"ua={h2h['ua_bce_pct']:+.4f}% | AUC={h2h['ua_auc_delta']:+.5f} | wins={h2h['wins']}"
        )
        print(f"    gaps: {g_str}")

    summary = {
        "provenance": git_provenance(),
        "args": vars(args),
        "train_seconds": train_secs,
        "train_raw_reviews": tot_raw,
        "eval_seconds": time.perf_counter() - t_ev,
        "base_summary": base_summary,
        "comparisons": comparisons,
        "head_to_head": head_to_head,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
