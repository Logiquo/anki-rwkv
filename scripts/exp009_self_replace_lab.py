#!/usr/bin/env python3
"""EXP-009: Deep Mechanistic Dissection & V2 Scaling of +0 B/card Top-Down Self-Replace on Anki-RWKV.

Following EXP-008's breakthrough (`arm1_self_replace_0b`: +0 B/card, -0.0489% vs unfrozen arm0_ctl,
-0.0637% vs frozen base, 100% causality verified, 0 exposure bias vs true sequential online RNN,
99.7% retention under s8 int8 card-state quantization) and dual external reviews (Claude Code + DeepSeek):

Supports 8 clean experimental arms via `--arm`:
  EXP-009a (Scientific Proof & Multi-Seed Verification):
    - arm0_ctl              : Exact stock w64-c1-d2p1u1 unfrozen matched control (for 5,000u scale-up too!)
    - arm1_base             : Exact EXP-008 SelfReplaceWriter0B (for seed 2026 replication!)
    - ablation_const        : Rung 1 — Writer receives ONLY a learned constant vector (null for extra write step)
    - ablation_hcard0       : Rung 2 — Writer receives ONLY h_card0 (step 0 output, ZERO parent streams!)
    - ablation_hnote0       : Rung 3 — Writer receives ONLY h_note0 (after deck:0+note:0, BEFORE preset:0+user:0!)

  EXP-009b (+0 B/card Architectural & Optimization Breakthroughs):
    - arm1_v2_unrolled      : +0 B/card V2! Un-starved per-head gated writer + residual parent input
                              [LN(h_sup), LN(h_sup - h_card0)] + 1-STEP UNROLLED PHANTOM GRADIENT
                              (Pass 1 WITH grad -> Pass 2 WITH grad so deck:0..user:0 actively learn
                              what top-down memory to pack into card:0!)
    - arm1_v2_card_and_note : +0 B/card + 0 B/note Dual-Stream V2! Writes h_sup via Delta-Rule Self-Replace
                              into BOTH card:0 AND note:0 (sibling cards on multi-card/Cloze notes inherit
                              top-down preset:0+user:0 context at Layer 2!), with 1-step unrolled grad!

  EXP-009c (Definitive Unconfounded Stage-2 Closure on Cross-Card B -> A Push):
    - arm1_v2_plus_xcard    : Stacks clean sparse cross-card B -> A write-only push (w=1, a=0, kd=0,
                              top-2 push from W=64 recent cards, per-target cap <= 4) on top of
                              arm1_v2_unrolled! Tests whether cross-card B -> A adds anything unfrozen
                              beyond private top-down self-replace.

Supports both `screen_train` (2,000u) and `gate_train` (5,000u) via `--train-pool`, and evaluation on
`eval_464` and `eval_732` (100% whole-history unbroken) via `--eval-pool`, plus exact upstream
per-tensor `s8` (`dim=[1,2,3]`) online check helper!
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
from rwkv.model.cross_card_writeback import (
    _card0_post_wkv,
    _card0_pre_wkv,
    compute_instant_losses,
    instant_head_logits,
    run_interleaved_wkv_buckets,
)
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

ALL_ARMS = [
    "arm0_ctl",
    "arm1_base",
    "ablation_const",
    "ablation_hcard0",
    "ablation_hnote0",
    "arm1_v2_unrolled",
    "arm1_v2_card_and_note",
    "arm1_v2_plus_xcard",
    "self_check",
]


def git_provenance() -> dict:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    return {"git_commit": head, "git_dirty": dirty}


def load_pools() -> dict:
    tiers = json.loads(TIERS_PATH.read_text())
    return {
        "screen_train": tiers["tiers"]["screen"]["train_users"],
        "gate_train": tiers["tiers"]["gate"]["train_users"],
        "eval_464": sorted(u for u in tiers["tiers"]["screen"]["eval_users"] if u < 5000),
        "eval_732": sorted(u for u in tiers["tiers"]["gate"]["eval_users"] if u < 5000),
    }


def _reconstruct_stream_uids(batch, n_rows: int) -> tuple[list[np.ndarray], list[int]]:
    """Reconstruct 100% exact entity partitions directly from batch.sub_gather (immune to int32 overflow!)."""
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
    return stream_uids, stream_counts


def _build_xcard_push_candidates(
    a_cards: np.ndarray,
    a_notes: np.ndarray,
    a_decks: np.ndarray,
    a_days: np.ndarray,
    n_c: int,
    W: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal push candidates for each answer m_B: past answers m_A in [m_B-W, m_B-1]
    where card[m_A] != card[m_B] AND next_ans[m_A] > m_B (Card A has NOT yet returned before m_B!)."""
    M = len(a_cards)
    if M == 0:
        return (
            np.zeros((0, W), dtype=np.int64),
            np.zeros((0, W), dtype=bool),
            np.zeros((0, W, 4), dtype=np.float32),
        )
    # Compute next_ans[m] per card in O(M)
    last_seen = np.full(n_c, -1, dtype=np.int64)
    next_ans = np.full(M, M, dtype=np.int64)
    for m in range(M):
        c = a_cards[m]
        p = last_seen[c]
        if p >= 0:
            next_ans[p] = m
        last_seen[c] = m

    m_idx = np.arange(M, dtype=np.int64)[:, None]            # [M, 1]
    offsets = np.arange(1, W + 1, dtype=np.int64)[None, :]   # [1, W]
    cand_m = m_idx - offsets                                  # [M, W]
    in_bounds = cand_m >= 0
    cand_clip = np.clip(cand_m, 0, max(M - 1, 0))
    valid = in_bounds & (a_cards[cand_clip] != a_cards[:, None]) & (next_ans[cand_clip] > m_idx)

    log_W = math.log(1.0 + W)
    gap_f = np.broadcast_to((np.log1p(offsets.astype(np.float32)) / log_W), (M, W))
    day_diff = np.maximum(0.0, a_days[:, None] - a_days[cand_clip])
    day_f = np.log1p(day_diff).astype(np.float32) / 5.0
    same_note = (a_notes[cand_clip] == a_notes[:, None]).astype(np.float32)
    same_deck = (a_decks[cand_clip] == a_decks[:, None]).astype(np.float32)
    pair_f = np.stack([gap_f, day_f, same_note, same_deck], axis=-1)
    pair_f[~valid] = 0.0
    return cand_clip, valid, pair_f


def _worker_load_user(job):
    os.environ["EXPERTIUM_END_TO_START"] = "1"
    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.set_num_threads(1)

    uid, max_reviews, seed, need_xcard = job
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

    # Exact stream partitions from batch.sub_gather: 0=card, 1=deck, 2=note, 3=preset, 4=user
    stream_uids, stream_counts = _reconstruct_stream_uids(batch, n_rows)
    inv_c = stream_uids[0]
    inv_d = stream_uids[1]
    inv_n = stream_uids[2]
    n_c = stream_counts[0]
    n_n = stream_counts[2]

    ans_rows = np.nonzero(~is_query)[0].astype(np.int64)
    M = len(ans_rows)
    a_cards = inv_c[ans_rows]
    a_notes = inv_n[ans_rows]
    a_decks = inv_d[ans_rows]
    a_days = sample.day_offsets.float().numpy()[ans_rows]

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
        "real_card_uid": torch.from_numpy(inv_c),
        "real_note_uid": torch.from_numpy(inv_n),
        "ans_rows": torch.from_numpy(ans_rows),
        "ans_card_uid": torch.from_numpy(a_cards),
        "ans_note_uid": torch.from_numpy(a_notes),
        "all_qry_rows": torch.from_numpy(all_qry_rows),
        "gaps_qry": torch.from_numpy(gaps_qry),
        "q_rating": torch.from_numpy(np.clip(gl[all_qry_rows, 3] - 1, 0, 3).astype(np.int64)),
        "q_y": torch.from_numpy(gl[all_qry_rows, 2].astype(np.float32)),
    }
    if need_xcard:
        cand_m, cand_valid, pair_f = _build_xcard_push_candidates(a_cards, a_notes, a_decks, a_days, n_c, W=64)
        meta["xc_cand_m"] = torch.from_numpy(cand_m)
        meta["xc_cand_valid"] = torch.from_numpy(cand_valid)
        meta["xc_pair_feat"] = torch.from_numpy(pair_f)
    return batch, meta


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


def reanchor_stream_maps(batch, n_canon: int, device):
    cur = torch.arange(n_canon, dtype=torch.long, device=device)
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
    return fused_gather, fused_sizes, fused_positions, fused_targets


class SelfReplaceWriterV1(nn.Module):
    """Exact EXP-008 SelfReplaceWriter0B (supports const / h_card0 / h_note0 / h_sup input modes)."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, head_dim: int = 16, hidden: int = 96, const_input: bool = False):
        super().__init__()
        self.H = n_heads
        self.K = head_dim
        self.const_input = const_input
        C = n_heads * head_dim
        if const_input:
            self.const_vec = nn.Parameter(torch.randn(1, d_model) * 0.1)
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.W_k = nn.Linear(hidden, C)
        self.W_v = nn.Linear(hidden, C)
        self.W_v_scale = nn.Linear(hidden, n_heads)
        self.W_a = nn.Linear(hidden, C)
        self.W_g = nn.Linear(hidden, 1)

        nn.init.normal_(self.W_v.weight, std=0.05)
        nn.init.zeros_(self.W_v.bias)
        nn.init.zeros_(self.W_v_scale.weight)
        nn.init.constant_(self.W_v_scale.bias, -3.0)
        nn.init.zeros_(self.W_a.weight)
        nn.init.constant_(self.W_a.bias, -2.0)
        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, -3.0)

    def forward(self, h_ans: torch.Tensor, h_card0_ans: torch.Tensor | None = None, force_zero_gate: bool = False):
        M = h_ans.size(0)
        H, K = self.H, self.K
        if M == 0:
            z = h_ans.new_empty((0, H, K), dtype=torch.float32)
            return z, z, z, z, z, z, h_ans.new_tensor(0.0)
        x_in = self.const_vec.expand(M, -1) if self.const_input else h_ans.float()
        h = F.silu(self.fc1(self.norm(x_in)))
        k_hat = F.normalize(self.W_k(h).view(M, H, K), dim=-1, p=2.0)
        v_scale = torch.sigmoid(self.W_v_scale(h)).view(M, H, 1)
        v_raw = v_scale * F.normalize(self.W_v(h).view(M, H, K), dim=-1, p=2.0)
        a_raw = torch.sigmoid(self.W_a(h)).view(M, H, K)
        g = torch.zeros((M, 1, 1), device=h_ans.device, dtype=torch.float32) if force_zero_gate else torch.sigmoid(self.W_g(h)).view(M, 1, 1)

        w_eff = torch.ones_like(k_hat)
        a_eff = g * a_raw
        kd_eff = k_hat
        k_eff = k_hat * a_eff
        v_eff = v_raw
        r_eff = torch.zeros_like(k_hat)
        return r_eff, k_eff, v_eff, w_eff, a_eff, kd_eff, a_eff.detach().mean()


class SelfReplaceWriterV2(nn.Module):
    """EXP-009 V2 +0 B/card Delta-Rule Self-Replace Writer:
      1) Rich dual input: [LN(h_sup), LN(h_sup - h_card0)] explicitly isolates the pure top-down parent delta!
      2) Per-head gate g_H in (0, 1)^4 (each head specializes independently!).
      3) Un-starved amplitude: g_H init bias -2.5 (0.076), a_raw init bias 0.0 (0.50), v_scale init bias -1.0 (0.27)
         -> initial ||v k^T|| ~ 0.010 (24x gentler than real write, 5x stronger grad than V1, exact 0 at force_zero_gate!).
    """

    def __init__(self, d_model: int = 64, n_heads: int = 4, head_dim: int = 16, hidden: int = 128):
        super().__init__()
        self.H = n_heads
        self.K = head_dim
        C = n_heads * head_dim
        self.norm_sup = nn.LayerNorm(d_model)
        self.norm_delta = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model * 2, hidden)
        self.W_k = nn.Linear(hidden, C)
        self.W_v = nn.Linear(hidden, C)
        self.W_v_scale = nn.Linear(hidden, n_heads)
        self.W_a = nn.Linear(hidden, C)
        self.W_g = nn.Linear(hidden, n_heads)  # PER-HEAD gate!

        nn.init.normal_(self.W_v.weight, std=0.08)
        nn.init.zeros_(self.W_v.bias)
        nn.init.zeros_(self.W_v_scale.weight)
        nn.init.constant_(self.W_v_scale.bias, -1.0)   # sigmoid(-1.0) ~ 0.269
        nn.init.zeros_(self.W_a.weight)
        nn.init.constant_(self.W_a.bias, 0.0)         # sigmoid(0.0) = 0.500 (matches real card:0!)
        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, -2.5)        # sigmoid(-2.5) ~ 0.076 -> a_eff ~ 0.038 at init!

    def forward(self, h_sup_ans: torch.Tensor, h_card0_ans: torch.Tensor, force_zero_gate: bool = False):
        M = h_sup_ans.size(0)
        H, K = self.H, self.K
        if M == 0:
            z = h_sup_ans.new_empty((0, H, K), dtype=torch.float32)
            return z, z, z, z, z, z, h_sup_ans.new_tensor(0.0)
        h_s = h_sup_ans.float()
        h_d = h_s - h_card0_ans.float()
        inp = torch.cat([self.norm_sup(h_s), self.norm_delta(h_d)], dim=-1)
        h = F.silu(self.fc1(inp))
        k_hat = F.normalize(self.W_k(h).view(M, H, K), dim=-1, p=2.0)
        v_scale = torch.sigmoid(self.W_v_scale(h)).view(M, H, 1)
        v_raw = v_scale * F.normalize(self.W_v(h).view(M, H, K), dim=-1, p=2.0)
        a_raw = torch.sigmoid(self.W_a(h)).view(M, H, K)
        if force_zero_gate:
            g = torch.zeros((M, H, 1), device=h_sup_ans.device, dtype=torch.float32)
        else:
            g = torch.sigmoid(self.W_g(h)).view(M, H, 1)

        w_eff = torch.ones_like(k_hat)
        a_eff = g * a_raw
        kd_eff = k_hat
        k_eff = k_hat * a_eff
        v_eff = v_raw
        r_eff = torch.zeros_like(k_hat)
        return r_eff, k_eff, v_eff, w_eff, a_eff, kd_eff, a_eff.detach().mean()


class DualStreamSelfReplaceV2(nn.Module):
    """+0 B/card + 0 B/note: independent V2 Delta-Rule writers for card:0 AND note:0!"""

    def __init__(self, d_model: int = 64, n_heads: int = 4, head_dim: int = 16, hidden: int = 128):
        super().__init__()
        self.card_writer = SelfReplaceWriterV2(d_model, n_heads, head_dim, hidden)
        self.note_writer = SelfReplaceWriterV2(d_model, n_heads, head_dim, hidden)
        # Start note writer slightly gentler (-3.0) since multiple sibling cards share one note
        nn.init.constant_(self.note_writer.W_g.bias, -3.0)


class CleanCrossCardPushModule(nn.Module):
    """EXP-009c Closure Module: stacks clean sparse B -> A write-only push (w=1, a=0, kd=0, per-target cap<=4)
    on top of SelfReplaceWriterV2 (card:0). Uses supervised h_sup for both indexing and writing!"""

    def __init__(self, d_model: int = 64, n_heads: int = 4, head_dim: int = 16, hidden: int = 128, k_top: int = 2, max_per_target: int = 4):
        super().__init__()
        self.self_writer = SelfReplaceWriterV2(d_model, n_heads, head_dim, hidden)
        self.H = n_heads
        self.K = head_dim
        self.k_top = k_top
        self.max_per_target = max_per_target
        C = n_heads * head_dim

        # Lightweight indexer on h_sup: score(B, A, pair_feat)
        self.idx_norm = nn.LayerNorm(d_model)
        self.idx_q = nn.Linear(d_model, 32, bias=False)
        self.idx_k = nn.Linear(d_model, 32, bias=False)
        self.idx_pair = nn.Linear(4, 1, bias=True)
        self.s_null = nn.Parameter(torch.tensor(2.5))  # starts conservative: most B->A edges muted unless useful!

        # Clean WRITE-ONLY cross-card writer (w=1, a=0, kd=0, k_eff = g * k_scale * k_hat -> ZERO sink card erasure!)
        self.xc_norm_b = nn.LayerNorm(d_model)
        self.xc_norm_a = nn.LayerNorm(d_model)
        self.xc_fc1 = nn.Linear(d_model * 2 + 4, 96)
        self.xc_Wk = nn.Linear(96, C)
        self.xc_Wv = nn.Linear(96, C)
        self.xc_Wks = nn.Linear(96, n_heads)
        self.xc_Wvs = nn.Linear(96, n_heads)
        nn.init.normal_(self.xc_Wv.weight, std=0.05)
        nn.init.zeros_(self.xc_Wv.bias)
        nn.init.zeros_(self.xc_Wks.weight)
        nn.init.constant_(self.xc_Wks.bias, -1.5)
        nn.init.zeros_(self.xc_Wvs.weight)
        nn.init.constant_(self.xc_Wvs.bias, -1.5)

    def push_events(self, h_sup_ans, xc_cand_m, xc_cand_valid, xc_pair_feat, ans_card_uid, ans_rows, force_zero_gate: bool = False):
        M = h_sup_ans.size(0)
        device = h_sup_ans.device
        H, K = self.H, self.K
        if M == 0 or force_zero_gate:
            z = h_sup_ans.new_empty((0, H, K), dtype=torch.float32)
            zi = torch.empty(0, dtype=torch.long, device=device)
            return z, z, z, z, z, z, zi, zi, 0.0

        hn = self.idx_norm(h_sup_ans.float())
        q = self.idx_q(hn)                                         # [M, 32]
        k_all = self.idx_k(hn)                                     # [M, 32]
        # Chunked scoring over M if M is huge to keep peak VRAM small
        W = xc_cand_m.size(1)
        kt = min(self.k_top, W)
        src_list, tgt_list, pf_list, gate_list = [], [], [], []
        chunk = 16384
        for s0 in range(0, M, chunk):
            s1 = min(M, s0 + chunk)
            cm = xc_cand_m[s0:s1]                                  # [C, W]
            cv = xc_cand_valid[s0:s1]                              # [C, W]
            pf = xc_pair_feat[s0:s1]                               # [C, W, 4]
            kc = k_all[cm]                                         # [C, W, 32]
            sc = (q[s0:s1].unsqueeze(1) * kc).sum(-1) / math.sqrt(32.0) + self.idx_pair(pf).squeeze(-1)
            sc_masked = sc.masked_fill(~cv, -1e9)
            top_sc, top_col = sc_masked.topk(kt, dim=-1)           # [C, kt]
            top_v = cv.gather(1, top_col)
            if not top_v.any():
                continue
            top_g = torch.sigmoid(top_sc - self.s_null)
            src_m = torch.arange(s0, s1, device=device).unsqueeze(1).expand(-1, kt)[top_v]
            tgt_m = cm.gather(1, top_col)[top_v]
            sel_pf = pf.gather(1, top_col.unsqueeze(-1).expand(-1, -1, 4))[top_v]
            sel_g = top_g[top_v]
            src_list.append(src_m)
            tgt_list.append(tgt_m)
            pf_list.append(sel_pf)
            gate_list.append(sel_g)

        if not src_list:
            z = h_sup_ans.new_empty((0, H, K), dtype=torch.float32)
            zi = torch.empty(0, dtype=torch.long, device=device)
            return z, z, z, z, z, z, zi, zi, 0.0

        src_m = torch.cat(src_list)
        tgt_m = torch.cat(tgt_list)
        sel_pf = torch.cat(pf_list)
        sel_g = torch.cat(gate_list)

        # Enforce strict per-target cap <= max_per_target (keep highest-gate writes per target answer m_A)
        if self.max_per_target > 0 and src_m.numel() > 0:
            # Sort by (tgt_m, -sel_g)
            order = torch.argsort(tgt_m * 1000000 - (sel_g.detach() * 999999).long())
            s_tgt = tgt_m[order]
            # Rank within each tgt_m group
            is_new = torch.ones_like(s_tgt, dtype=torch.bool)
            is_new[1:] = s_tgt[1:] != s_tgt[:-1]
            grp_start = torch.arange(s_tgt.numel(), device=device)
            grp_start = torch.cummax(torch.where(is_new, grp_start, torch.zeros_like(grp_start)), dim=0).values
            rank_in_grp = torch.arange(s_tgt.numel(), device=device) - grp_start
            keep = order[rank_in_grp < self.max_per_target]
            src_m, tgt_m, sel_pf, sel_g = src_m[keep], tgt_m[keep], sel_pf[keep], sel_g[keep]

        E = src_m.numel()
        xb = self.xc_norm_b(h_sup_ans.index_select(0, src_m).float())
        xa = self.xc_norm_a(h_sup_ans.index_select(0, tgt_m).float())
        h = F.silu(self.xc_fc1(torch.cat([xb, xa, sel_pf], dim=-1)))
        k_hat = F.normalize(self.xc_Wk(h).view(E, H, K), dim=-1, p=2.0)
        v_hat = F.normalize(self.xc_Wv(h).view(E, H, K), dim=-1, p=2.0)
        k_scale = torch.sigmoid(self.xc_Wks(h)).view(E, H, 1)
        v_scale = torch.sigmoid(self.xc_Wvs(h)).view(E, H, 1)

        # WRITE-ONLY delta: w=1, a=0, kd=0, k_eff = g * k_scale * k_hat, v_eff = v_scale * v_hat!
        # Guarantees S_new = S + g * (v_scale * v_hat) (k_scale * k_hat)^T (exact identity at g=0, ZERO erasure!)
        g_e = sel_g.view(E, 1, 1)
        r_e = torch.zeros((E, H, K), device=device, dtype=torch.float32)
        k_e = g_e * k_scale * k_hat
        v_e = v_scale * v_hat
        w_e = torch.ones((E, H, K), device=device, dtype=torch.float32)
        a_e = torch.zeros((E, H, K), device=device, dtype=torch.float32)
        kd_e = torch.zeros((E, H, K), device=device, dtype=torch.float32)

        tgt_cards = ans_card_uid.index_select(0, tgt_m)
        # Timestamp: strictly AFTER m_B (2*ans_rows[src_m] + 1) and strictly BEFORE Card A's next review!
        xc_tkey = 2 * ans_rows.index_select(0, src_m) + 1
        return r_e, k_e, v_e, w_e, a_e, kd_e, tgt_cards, xc_tkey, float(sel_g.detach().mean().item())


def build_arm_models(arm_name: str, ckpt_path: Path, device="cuda"):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    master = variants.build("w64-c1-d2p1u1").to(device)
    master.load_state_dict(sd, strict=True)
    model = variants.build("w64-c1-d2p1u1").to(device).selective_cast(torch.bfloat16)
    model.copy_downcast_(master, dtype=torch.bfloat16)
    master.curve_loss_weight = 0.0
    model.curve_loss_weight = 0.0

    if arm_name == "arm0_ctl":
        extra_mod = None
    elif arm_name in ("arm1_base", "ablation_hcard0", "ablation_hnote0"):
        extra_mod = SelfReplaceWriterV1(64, 4, 16, 96, const_input=False).to(device)
    elif arm_name == "ablation_const":
        extra_mod = SelfReplaceWriterV1(64, 4, 16, 96, const_input=True).to(device)
    elif arm_name == "arm1_v2_unrolled":
        extra_mod = SelfReplaceWriterV2(64, 4, 16, 128).to(device)
    elif arm_name == "arm1_v2_card_and_note":
        extra_mod = DualStreamSelfReplaceV2(64, 4, 16, 128).to(device)
    elif arm_name == "arm1_v2_plus_xcard":
        extra_mod = CleanCrossCardPushModule(64, 4, 16, 128, k_top=2, max_per_target=4).to(device)
    else:
        raise ValueError(f"Unknown arm: {arm_name}")
    return master, model, extra_mod


def _run_interleaved_stream_layer0(
    block,
    x_in_canon: torch.Tensor,
    fg_i: torch.Tensor,
    fs_i: list[int],
    fp_i: torch.Tensor,
    ft_i: torch.Tensor,
    sub_lens_i: list[int],
    ts_i: list[torch.Tensor],
    sk_i: list[torch.Tensor],
    real_uid: torch.Tensor,
    real_tkey: torch.Tensor,
    vr: torch.Tensor,
    vk: torch.Tensor,
    vv: torch.Tensor,
    vw: torch.Tensor,
    va: torch.Tensor,
    vkd: torch.Tensor,
    virt_uid: torch.Tensor,
    virt_tkey: torch.Tensor,
    num_entities: int,
    max_tkey: int,
) -> torch.Tensor:
    """Run any layer-0 stream block (card:0 or note:0) with chronologically interleaved virtual WKV writes."""
    device = x_in_canon.device
    n_canon, D = x_in_canon.shape
    tm = block.time_mixer
    H, K_dim = tm.H, tm.K

    c_inputs = x_in_canon.index_select(0, fg_i).split(fs_i)
    pre_cache = []
    r_sp, k_sp, v_sp, w_sp, a_sp, kd_sp, sk_sp = [], [], [], [], [], [], []
    for s_idx, x_split in enumerate(c_inputs):
        length = sub_lens_i[s_idx]
        x_in = x_split.view(-1, length, D)
        ts_bt = ts_i[s_idx].view(-1, length)
        sk_bt = sk_i[s_idx].view(-1, length)
        r_b, k_b, v_b, w_b, a_b, kd_b, g_b, _ = _card0_pre_wkv(tm, x_in, ts_bt)
        pre_cache.append((x_in, r_b, k_b, v_b, g_b, ts_bt, length))
        r_sp.append(r_b.reshape(-1, H, K_dim))
        k_sp.append(k_b.reshape(-1, H, K_dim))
        v_sp.append(v_b.reshape(-1, H, K_dim))
        w_sp.append(w_b.reshape(-1, H, K_dim))
        a_sp.append(a_b.reshape(-1, H, K_dim))
        kd_sp.append(kd_b.reshape(-1, H, K_dim))
        sk_sp.append(sk_bt.reshape(-1))

    def _to_real(sp_list, fill=0.0):
        flat = torch.cat(sp_list, dim=0)
        cb = torch.full((n_canon, H, K_dim), fill, dtype=flat.dtype, device=device)
        return cb.index_copy(0, ft_i, flat.index_select(0, fp_i))

    real_r = _to_real(r_sp, 0.0)
    real_k = _to_real(k_sp, 0.0)
    real_v = _to_real(v_sp, 0.0)
    real_w = _to_real(w_sp, 1.0)
    real_a = _to_real(a_sp, 0.0)
    real_kd = _to_real(kd_sp, 0.0)
    real_skip = torch.ones(n_canon, dtype=torch.bool, device=device).index_copy(
        0, ft_i, torch.cat(sk_sp, dim=0).index_select(0, fp_i)
    )

    real_wkv_out = run_interleaved_wkv_buckets(
        real_r, real_k, real_v, real_w, real_a, real_kd, real_skip,
        real_uid, real_tkey,
        vr, vk, vv, vw, va, vkd,
        virt_uid, virt_tkey,
        num_cards=num_entities, max_time_key=max_tkey,
    )

    bkt_wkv = real_wkv_out.index_select(0, fg_i).split(fs_i)
    c_outputs = []
    for (x_in, r_b, k_b, v_b, g_b, ts_bt, length), wkv_sp in zip(pre_cache, bkt_wkv):
        x_tm = _card0_post_wkv(tm, x_in, wkv_sp.view(-1, length, H, K_dim), r_b, k_b, v_b, g_b)
        if not getattr(block, "cmix_stripped", False):
            x_out = block.dropout(block.channel_mixer(x_tm, time_shift_select_BT=ts_bt))
        else:
            x_out = x_tm
        c_outputs.append(x_out.reshape(-1, D))
    return x_in_canon.index_copy(0, ft_i, torch.cat(c_outputs, dim=0).index_select(0, fp_i))


def forward_arm_logits(
    arm_name: str,
    model,
    extra_mod,
    batch,
    meta: dict,
    picard_k: int = 3,
    unroll_grad_passes: int = 1,
    force_zero_gate: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Run forward pass for any EXP-009 arm.

    unroll_grad_passes:
      1 = standard Picard (passes 0..K-2 no_grad, pass K-1 with grad)
      2 = 1-step unrolled phantom gradient (passes 0..K-3 no_grad, passes K-2 AND K-1 with grad!)
          so deck:0 -> note:0 -> preset:0 -> user:0 receive direct gradients through the write path!
    """
    device = batch.start.device
    batch_start = batch.start
    if model.zero_features_on:
        batch_start = batch_start.index_fill(
            -1, torch.tensor(model.zero_features, dtype=torch.long, device=device), 0.0
        )

    if arm_name == "arm0_ctl":
        x = model.features2card(batch_start)
        x = model._interleaved_streams(x, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects, batch.skips)
        return instant_head_logits(model, x.view(batch.num_data, -1, model.d_model)), {}

    # Compute x0 once if unroll_grad_passes == 1, or inside grad scope if unrolled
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

    is_dual = (arm_name == "arm1_v2_card_and_note")
    is_xcard = (arm_name == "arm1_v2_plus_xcard")
    is_v2 = arm_name in ("arm1_v2_unrolled", "arm1_v2_card_and_note", "arm1_v2_plus_xcard")

    if is_xcard:
        xc_cand_m = meta["xc_cand_m"].to(device)
        xc_cand_valid = meta["xc_cand_valid"].to(device)
        xc_pair_feat = meta["xc_pair_feat"].to(device)

    def _one_pass(prev_state: tuple[torch.Tensor, torch.Tensor] | None, need_final: bool):
        x0 = model.features2card(batch_start)
        x = x0
        v0s = [[None] * len(splits) for splits in batch.sub_gather]
        h_card0_cur = None
        h_note0_cur = None
        h_sup_cur = None
        diag_local = {}

        # Precompute writes from prev_state if present
        card_writes = None
        note_writes = None
        if prev_state is not None:
            h_src_prev, h_c0_prev = prev_state
            h_src_ans = h_src_prev.index_select(0, ans_rows)
            h_c0_ans = h_c0_prev.index_select(0, ans_rows)
            if is_dual:
                vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, am_c = extra_mod.card_writer(
                    h_src_ans, h_c0_ans, force_zero_gate=force_zero_gate
                )
                vr_n, vk_n, vv_n, vw_n, va_n, vkd_n, am_n = extra_mod.note_writer(
                    h_src_ans, h_c0_ans, force_zero_gate=force_zero_gate
                )
                card_writes = (vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, ans_card_uid, virt_tkey)
                note_writes = (vr_n, vk_n, vv_n, vw_n, va_n, vkd_n, ans_note_uid, virt_tkey)
                diag_local["a_card"] = float(am_c.item())
                diag_local["a_note"] = float(am_n.item())
            elif is_xcard:
                vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, am_c = extra_mod.self_writer(
                    h_src_ans, h_c0_ans, force_zero_gate=force_zero_gate
                )
                xr, xk, xv, xw, xa, xkd, x_cuid, x_tk, xg_m = extra_mod.push_events(
                    h_src_ans, xc_cand_m, xc_cand_valid, xc_pair_feat, ans_card_uid, ans_rows,
                    force_zero_gate=force_zero_gate,
                )
                if xr.size(0) > 0:
                    card_writes = (
                        torch.cat([vr_c, xr], 0), torch.cat([vk_c, xk], 0), torch.cat([vv_c, xv], 0),
                        torch.cat([vw_c, xw], 0), torch.cat([va_c, xa], 0), torch.cat([vkd_c, xkd], 0),
                        torch.cat([ans_card_uid, x_cuid], 0), torch.cat([virt_tkey, x_tk], 0),
                    )
                else:
                    card_writes = (vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, ans_card_uid, virt_tkey)
                diag_local["a_self"] = float(am_c.item())
                diag_local["g_xc"] = xg_m
                diag_local["E_xc"] = int(xr.size(0))
            elif is_v2:
                vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, am_c = extra_mod(
                    h_src_ans, h_c0_ans, force_zero_gate=force_zero_gate
                )
                card_writes = (vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, ans_card_uid, virt_tkey)
                diag_local["a_eff"] = float(am_c.item())
            else:
                vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, am_c = extra_mod(
                    h_src_ans, force_zero_gate=force_zero_gate
                )
                card_writes = (vr_c, vk_c, vv_c, vw_c, va_c, vkd_c, ans_card_uid, virt_tkey)
                diag_local["a_eff"] = float(am_c.item())

        n_steps = len(model.layer_steps)
        for step_idx, (i, layer) in enumerate(model.layer_steps):
            block = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
            if step_idx == 0 and card_writes is not None:
                vr, vk, vv, vw, va, vkd, vuid, vtk = card_writes
                x = _run_interleaved_stream_layer0(
                    block, x, fg[0], fs[0], fp[0], ft[0],
                    batch.sub_gather_lens[0], batch.time_shift_selects[0], batch.skips[0],
                    real_card_uid, real_tkey,
                    vr, vk, vv, vw, va, vkd, vuid, vtk,
                    meta["n_cards"], max_tkey,
                )
            elif step_idx == 2 and note_writes is not None:
                vr, vk, vv, vw, va, vkd, vuid, vtk = note_writes
                x = _run_interleaved_stream_layer0(
                    block, x, fg[2], fs[2], fp[2], ft[2],
                    batch.sub_gather_lens[2], batch.time_shift_selects[2], batch.skips[2],
                    real_note_uid, real_tkey,
                    vr, vk, vv, vw, va, vkd, vuid, vtk,
                    meta["n_notes"], max_tkey,
                )
            else:
                inputs = x.index_select(0, fg[i]).split(fs[i])
                outputs = []
                for s, x_split in enumerate(inputs):
                    length = batch.sub_gather_lens[i][s]
                    x_in = x_split.view(-1, length, D)
                    v0_in = torch.empty_like(x_in) if layer == 0 else v0s[i][s]
                    x_out, v0s[i][s] = block.forward(
                        x_in, v0_in,
                        batch.time_shift_selects[i][s].view(-1, length),
                        batch.skips[i][s].view(-1, length),
                    )
                    outputs.append(x_out.reshape(-1, D))
                flat = torch.cat(outputs)
                x = x.index_copy(0, ft[i], flat.index_select(0, fp[i]))

            if step_idx == 0:
                h_card0_cur = x
            elif step_idx == 2:
                h_note0_cur = x
            elif step_idx == n_steps - 2:
                h_sup_cur = x
                if not need_final:
                    break

        if arm_name == "ablation_hcard0":
            h_src_out = h_card0_cur
        elif arm_name == "ablation_hnote0":
            h_src_out = h_note0_cur
        else:
            h_src_out = h_sup_cur
        return (h_src_out, h_card0_cur), (x if need_final else None), diag_local

    K_iter = max(1, picard_k)
    grad_start = max(0, K_iter - max(1, unroll_grad_passes)) if torch.is_grad_enabled() else K_iter
    prev_st = None
    x_final = None
    diag = {}
    for p_idx in range(K_iter):
        is_last = (p_idx == K_iter - 1)
        if p_idx < grad_start:
            with torch.no_grad():
                prev_st, x_final, diag = _one_pass(prev_st, need_final=is_last)
        elif not is_last:
            # Non-final grad pass: gradient checkpointing cuts peak VRAM in half with exact gradients!
            if prev_st is None:
                def _ckpt_pass0(_dummy):
                    (hs_out, hc_out), _, _ = _one_pass(None, need_final=False)
                    return hs_out, hc_out
                prev_st = torch.utils.checkpoint.checkpoint(
                    _ckpt_pass0, batch_start.new_zeros(1), use_reentrant=False
                )
            else:
                def _ckpt_pass(hs_in, hc_in):
                    (hs_out, hc_out), _, _ = _one_pass((hs_in, hc_in), need_final=False)
                    return hs_out, hc_out
                prev_st = torch.utils.checkpoint.checkpoint(
                    _ckpt_pass, prev_st[0], prev_st[1], use_reentrant=False
                )
        else:
            prev_st, x_final, diag = _one_pass(prev_st, need_final=True)

    logits = instant_head_logits(model, x_final.view(batch.num_data, -1, D))
    return logits, diag


def copy_grads_to_master(master: nn.Module, model: nn.Module):
    for p_m, p_c in zip(master.parameters(), model.parameters()):
        if not p_m.requires_grad:
            continue
        if p_c.grad is None:
            continue
        g = p_c.grad.float()
        if p_m.grad is None:
            p_m.grad = g
        else:
            p_m.grad.add_(g)
        p_c.grad = None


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


def evaluate_unbroken(
    arm_name: str,
    model,
    extra_mod,
    eval_users: list[int],
    workers: int,
    seed: int,
    picard_k: int = 3,
    tag: str = "",
) -> list[dict]:
    model.eval()
    if extra_mod is not None:
        extra_mod.eval()
    rows = []
    t0 = time.perf_counter()
    ev_raw = 0
    ctx = mp.get_context("spawn")
    need_xc = (arm_name == "arm1_v2_plus_xcard")
    jobs = [(u, 0, seed, need_xc) for u in eval_users]

    with torch.no_grad(), ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for i, item in enumerate(prefetch_map(pool, _worker_load_user, jobs, depth=workers)):
            if item is None:
                continue
            batch_cpu, md = item
            ev_raw += md["n_raw"]
            batch = batch_cpu.to("cuda")
            del batch_cpu

            logits, _ = forward_arm_logits(arm_name, model, extra_mod, batch, md, picard_k=picard_k)
            flat_l = logits.float().reshape(-1, 4)
            del logits, batch
            all_qry = md["all_qry_rows"].to("cuda")
            sel_l = flat_l.index_select(0, all_qry)
            del flat_l

            qr = md["q_rating"].to("cuda")
            qy = md["q_y"].to("cuda")
            gq = md["gaps_qry"].to("cuda")

            ce_sum = float(F.cross_entropy(sel_l, qr, reduction="sum").item())
            pr = torch.clamp(1.0 - F.softmax(sel_l, dim=-1)[:, 0], min=1e-5, max=1.0 - 1e-5)
            bce_v = F.binary_cross_entropy(pr, qy, reduction="none")
            bce_sum = float(bce_v.sum().item())
            gaps_dict = {}
            for gname, lo, hi in GAP_BINS:
                gm = (gq >= lo) & (gq < hi)
                gn = int(gm.sum().item())
                gaps_dict[gname] = {"n": gn, "bce": float(bce_v[gm].sum().item()) if gn > 0 else 0.0}

            ys_np = md["q_y"].numpy()
            yp_np = pr.cpu().numpy()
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
                print(f"  [Eval {tag} {i+1}/{len(eval_users)} | {ev_raw/dt:,.0f} rev/s] rw_BCE={rw_b:.6f}", flush=True)
    return rows


def run_self_checks(ckpt_path: Path):
    print("=== EXP-009 SELF-CHECKS (INIT PARITY, STRICT CAUSALITY, UNROLLED GRADIENT & 163k VRAM) ===")
    b_cpu, md = _worker_load_user((4, 1200, 2025, True))
    b = copy.deepcopy(b_cpu).to("cuda")
    cut = md["n_rows"] // 2
    b_pert = copy.deepcopy(b_cpu).to("cuda")
    b_pert.start[cut:] += 5.0

    _, m_base, _ = build_arm_models("arm0_ctl", ckpt_path)
    m_base.eval()
    with torch.no_grad():
        l_base, _ = forward_arm_logits("arm0_ctl", m_base, None, b, md)

    for arm_name in ("arm1_base", "ablation_const", "ablation_hcard0", "ablation_hnote0",
                     "arm1_v2_unrolled", "arm1_v2_card_and_note", "arm1_v2_plus_xcard"):
        master, model, extra = build_arm_models(arm_name, ckpt_path)
        model.eval(); extra.eval()
        # 1) Init parity at force_zero_gate=True AND picard_k=1
        with torch.no_grad():
            l_z, _ = forward_arm_logits(arm_name, model, extra, b, md, picard_k=2, force_zero_gate=True)
            l_k1, _ = forward_arm_logits(arm_name, model, extra, b, md, picard_k=1)
        dz = (l_z.float() - l_base.float()).abs().max().item()
        dk1 = (l_k1.float() - l_base.float()).abs().max().item()
        assert dz < 1e-5 and dk1 < 1e-5, f"Init parity failed for {arm_name}: dz={dz}, dk1={dk1}"

        # 2) Strict causality check (half-seq + same-review ans->qry) with gates ON and K=3!
        with torch.no_grad():
            l1, _ = forward_arm_logits(arm_name, model, extra, b, md, picard_k=3)
            l2, _ = forward_arm_logits(arm_name, model, extra, b_pert, md, picard_k=3)
        d_pref = (l1.reshape(-1, 4)[:cut] - l2.reshape(-1, 4)[:cut]).abs().max().item()
        rq = int(md["all_qry_rows"][len(md["all_qry_rows"]) // 2])
        b_q = copy.deepcopy(b_cpu).to("cuda")
        b_q.start[rq + 1] += 10.0
        with torch.no_grad():
            lq, _ = forward_arm_logits(arm_name, model, extra, b_q, md, picard_k=3)
        d_same = (l1.reshape(-1, 4)[: rq + 1] - lq.reshape(-1, 4)[: rq + 1]).abs().max().item()
        assert d_pref == 0.0 and d_same == 0.0, f"CAUSALITY LEAK in {arm_name}: d_pref={d_pref}, d_same={d_same}"

        # 3) Gradient flow check (including 2-pass unrolled grad for v2 arms!)
        ugp = 2 if arm_name.startswith("arm1_v2") else 1
        model.train(); extra.train()
        logits, diag = forward_arm_logits(arm_name, model, extra, b, md, picard_k=3, unroll_grad_passes=ugp)
        ce, _, _ = compute_instant_losses(logits, b.labels)
        ce.backward()
        copy_grads_to_master(master, model)
        new_gn = sum(p.grad.norm().item()**2 for p in extra.parameters() if p.grad is not None) ** 0.5
        u0_gn = sum(p.grad.norm().item()**2 for n, p in master.named_parameters() if "rwkv_modules.4." in n and p.grad is not None) ** 0.5
        print(
            f"  [PASS] {arm_name:22s}: zero={dz:.1e} causal_pref={d_pref:.1e} same_rev={d_same:.1e} "
            f"| ugp={ugp} new_gn={new_gn:.3e} user0_gn={u0_gn:.3e} diag={diag}",
            flush=True,
        )
        assert new_gn > 0 and u0_gn > 0

    # 4) VRAM stress test for unroll_grad_passes=2 on a MAX-LENGTH 163,840-review user!
    # Find a user with >= 163,840 reviews in screen_train
    pools = load_pools()
    big_uid = None
    for u in pools["screen_train"][:200]:
        df = get_rwkv_data(DATA_PATH, u)
        if len(df) >= 163840:
            big_uid = u
            break
    if big_uid is not None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        b_big, md_big = _worker_load_user((big_uid, 163840, 2025, True))
        b_big = b_big.to("cuda")
        for check_arm in ("arm1_v2_unrolled", "arm1_v2_card_and_note", "arm1_v2_plus_xcard"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            master, model, extra = build_arm_models(check_arm, ckpt_path)
            model.train(); extra.train()
            t0 = time.perf_counter()
            logits, diag = forward_arm_logits(check_arm, model, extra, b_big, md_big, picard_k=3, unroll_grad_passes=2)
            ce, _, _ = compute_instant_losses(logits, b_big.labels)
            ce.backward()
            dt = time.perf_counter() - t0
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"  [163k VRAM STRESS] {check_arm:22s} (uid={big_uid}, n_rows={md_big['n_rows']:,}): peak={peak_gb:.2f} GB in {dt:.2f}s ({md_big['n_raw']/dt:,.0f} rev/s) diag={diag}", flush=True)
            del master, model, extra, logits, ce
            torch.cuda.empty_cache()
    print("=== ALL EXP-009 SELF-CHECKS PASSED ===\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ALL_ARMS)
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--train-pool", default="screen_train", choices=["screen_train", "gate_train"])
    ap.add_argument("--eval-pool", default="eval_464", choices=["eval_464", "eval_732"])
    ap.add_argument("--base-eval-jsonl", default="artifacts/cross-card-wb/exp006-clean-ceiling/eval_eval_464_base.jsonl")
    ap.add_argument("--ctl-eval-jsonl", default="artifacts/cross-card-wb/exp008-unfrozen/eval_eval_464_arm0_ctl_s2025_main.jsonl")
    ap.add_argument("--phase-a-users", type=int, default=500)
    ap.add_argument("--phase-b-users", type=int, default=2000)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--max-train-reviews", type=int, default=163840)
    ap.add_argument("--accum-users", type=int, default=2)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--lr-head", type=float, default=2e-4)
    ap.add_argument("--lr-trunk", type=float, default=7e-5)
    ap.add_argument("--picard-k", type=int, default=3)
    ap.add_argument("--unroll-grad-passes", type=int, default=0, help="0=auto (2 for v2 arms, 1 otherwise)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-only-ckpt", default="")
    ap.add_argument("--eval-modes", default="", help="Comma-separated e.g. k1,main_k3,k4 (empty=auto)")
    args = ap.parse_args()

    if args.arm == "self_check":
        run_self_checks(Path(args.ckpt))
        return

    assert args.out, "--out required"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    pools = load_pools()

    ugp = args.unroll_grad_passes if args.unroll_grad_passes > 0 else (2 if args.arm.startswith("arm1_v2") else 1)
    master, model, extra_mod = build_arm_models(args.arm, Path(args.ckpt), device="cuda")

    if args.eval_only_ckpt:
        saved = torch.load(args.eval_only_ckpt, map_location="cuda", weights_only=False)
        master.load_state_dict(saved["master"], strict=True)
        model.copy_downcast_(master, dtype=torch.bfloat16)
        if extra_mod is not None and saved.get("extra_mod") is not None:
            extra_mod.load_state_dict(saved["extra_mod"], strict=True)
        train_secs = 0.0
        tot_raw = 0
        print(f"[EXP-009 EVAL-ONLY] Loaded {args.eval_only_ckpt} for arm={args.arm}", flush=True)
    else:
        head_prefixes = ("prehead_norm.", "head_p.", "p_linear.")
        new_params = list(extra_mod.parameters()) if extra_mod is not None else []
        head_params, trunk_params = [], []
        for n, p in master.named_parameters():
            if n.startswith(head_prefixes):
                head_params.append(p)
            else:
                trunk_params.append(p)

        param_groups = [
            {"name": "new", "params": new_params, "lr": args.lr_new, "weight_decay": 1e-4},
            {"name": "head", "params": head_params, "lr": args.lr_head, "weight_decay": 1e-4},
            {"name": "trunk", "params": trunk_params, "lr": 0.0, "weight_decay": 1e-4},
        ]
        param_groups = [g for g in param_groups if len(g["params"]) > 0]
        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.99), eps=1e-8)

        rng_py = random.Random(args.seed)
        all_train = list(pools[args.train_pool])
        rng_py.shuffle(all_train)
        phase_a_list = all_train[: args.phase_a_users]
        phase_b_list = list(all_train[: args.phase_b_users])
        rng_py.shuffle(phase_b_list)
        total_users = len(phase_a_list) + len(phase_b_list)
        steps_a = max(1, (len(phase_a_list) + args.accum_users - 1) // args.accum_users)
        steps_b = max(1, (len(phase_b_list) + args.accum_users - 1) // args.accum_users)

        print(
            f"[EXP-009 {args.arm} | seed={args.seed} | pool={args.train_pool} | ugp={ugp}] "
            f"Phase A: {len(phase_a_list)}u ({steps_a} steps, trunk FROZEN) | "
            f"Phase B: {len(phase_b_list)}u ({steps_b} steps, trunk UNFROZEN lr={args.lr_trunk:.1e}->0) | "
            f"max_rev={args.max_train_reviews:,} accum={args.accum_users}",
            flush=True,
        )

        def _set_phase_requires_grad(trunk_on: bool):
            for p in trunk_params:
                p.requires_grad_(trunk_on)
            for n, p in model.named_parameters():
                if not n.startswith(head_prefixes):
                    p.requires_grad_(trunk_on)
                else:
                    p.requires_grad_(True)

        def _lr_schedule(in_phase_b: bool, step_in_phase: int):
            if not in_phase_b:
                warm = min(1.0, (step_in_phase + 1) / max(1, int(0.1 * steps_a)))
                prog = step_in_phase / max(1, steps_a)
                cos = 0.5 + 0.5 * 0.5 * (1.0 + math.cos(math.pi * prog))
                return args.lr_new * warm * cos, args.lr_head * warm * cos, 0.0
            warm_b = min(1.0, (step_in_phase + 1) / max(1, min(50, int(0.08 * steps_b))))
            prog_b = step_in_phase / max(1, steps_b)
            cos_b = 0.5 * (1.0 + math.cos(math.pi * min(prog_b, 1.0)))
            return args.lr_new * 0.5 * cos_b, args.lr_head * 0.75 * cos_b, args.lr_trunk * warm_b * cos_b

        ctx = mp.get_context("spawn")
        t0 = time.perf_counter()
        tot_raw = 0
        tot_u = 0
        tot_steps = 0
        need_xc = (args.arm == "arm1_v2_plus_xcard")

        for phase_name, u_list, is_b in (("A", phase_a_list, False), ("B", phase_b_list, True)):
            if not u_list:
                continue
            _set_phase_requires_grad(trunk_on=is_b)
            # In Phase A (trunk frozen), unroll_grad_passes=1 saves time since trunk has requires_grad=False
            cur_ugp = ugp if is_b else 1
            model.train()
            if extra_mod is not None:
                extra_mod.train()
            opt.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)

            acc_cnt = 0
            step_in_phase = 0
            ce_sum_log = 0.0
            ce_cnt_log = 0
            last_diag = {}
            jobs = [(u, args.max_train_reviews, args.seed + (10000 if is_b else 0), need_xc) for u in u_list]

            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
                for item in prefetch_map(pool, _worker_load_user, jobs, depth=args.workers):
                    if item is None:
                        continue
                    batch_cpu, md = item
                    batch = batch_cpu.to("cuda")
                    del batch_cpu

                    logits, diag = forward_arm_logits(
                        args.arm, model, extra_mod, batch, md,
                        picard_k=args.picard_k, unroll_grad_passes=cur_ugp,
                    )
                    ce, _, n_imm = compute_instant_losses(logits, batch.labels)
                    del logits, batch
                    if n_imm > 0 and ce.requires_grad:
                        (ce / args.accum_users).backward()
                        copy_grads_to_master(master, model)
                        ce_sum_log += float(ce.detach().item())
                        ce_cnt_log += 1
                    last_diag = diag
                    tot_raw += md["n_raw"]
                    tot_u += 1
                    acc_cnt += 1

                    if md["n_raw"] > 80000:
                        torch.cuda.empty_cache()

                    if acc_cnt >= args.accum_users:
                        lr_n, lr_h, lr_t = _lr_schedule(is_b, step_in_phase)
                        for pg in opt.param_groups:
                            pg["lr"] = lr_n if pg["name"] == "new" else (lr_h if pg["name"] == "head" else lr_t)
                        all_p = [p for pg in opt.param_groups for p in pg["params"] if p.grad is not None]
                        if all_p:
                            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        model.copy_downcast_(master, dtype=torch.bfloat16)
                        tot_steps += 1
                        step_in_phase += 1
                        acc_cnt = 0

                    if tot_u % args.log_every == 0 or tot_u == total_users or (phase_name == "A" and tot_u == len(phase_a_list)):
                        dt = time.perf_counter() - t0
                        lr_n, lr_h, lr_t = _lr_schedule(is_b, step_in_phase)
                        ce_avg = ce_sum_log / max(ce_cnt_log, 1)
                        ce_sum_log, ce_cnt_log = 0.0, 0
                        print(
                            f"  [Ph-{phase_name} {tot_u}/{total_users}u | {tot_steps} steps | {tot_raw/dt:,.0f} rev/s | "
                            f"lr_t={lr_t:.1e} lr_n={lr_n:.1e}] CE={ce_avg:.4f} diag={last_diag}",
                            flush=True,
                        )
                        if tot_u % 1000 == 0 and tot_u < total_users:
                            torch.save(
                                {
                                    "arm": args.arm,
                                    "tot_u": tot_u,
                                    "master": master.state_dict(),
                                    "extra_mod": extra_mod.state_dict() if extra_mod is not None else None,
                                    "args": vars(args),
                                },
                                out_dir / f"{args.arm}_s{args.seed}_latest.pth",
                            )

            if acc_cnt > 0:
                lr_n, lr_h, lr_t = _lr_schedule(is_b, step_in_phase)
                for pg in opt.param_groups:
                    pg["lr"] = lr_n if pg["name"] == "new" else (lr_h if pg["name"] == "head" else lr_t)
                all_p = [p for pg in opt.param_groups for p in pg["params"] if p.grad is not None]
                if all_p:
                    torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                model.copy_downcast_(master, dtype=torch.bfloat16)
                tot_steps += 1

        train_secs = time.perf_counter() - t0
        torch.save(
            {
                "arm": args.arm,
                "master": master.state_dict(),
                "extra_mod": extra_mod.state_dict() if extra_mod is not None else None,
                "args": vars(args),
            },
            out_dir / f"{args.arm}_s{args.seed}.pth",
        )

    # ---- PHASE 2: 100% WHOLE-HISTORY UNBROKEN EVALUATION ----
    eval_users = list(pools[args.eval_pool])
    if args.eval_limit > 0:
        eval_users = eval_users[: args.eval_limit]

    if args.arm == "arm0_ctl":
        eval_modes = [("main", 1)]
    elif args.eval_modes:
        m_map = {"k1": 1, "k2": 2, "main_k3": 3, "k4": 4, "k5": 5}
        eval_modes = [(m.strip(), m_map[m.strip()]) for m in args.eval_modes.split(",") if m.strip()]
    else:
        # Score k1 (zero-write ablation), main_k3 (trained depth), and k4 (convergence audit!)
        eval_modes = [("k1", 1), ("main_k3", 3), ("k4", 4)]

    base_rows = [json.loads(l) for l in Path(args.base_eval_jsonl).open()] if (args.base_eval_jsonl and Path(args.base_eval_jsonl).exists()) else None
    ctl_rows = [json.loads(l) for l in Path(args.ctl_eval_jsonl).open()] if (args.ctl_eval_jsonl and Path(args.ctl_eval_jsonl).exists()) else None

    results = {}
    t_ev = time.perf_counter()
    for mode_tag, pk in eval_modes:
        print(f"\n[EXP-009 Eval {args.arm} ({mode_tag})] Scoring {len(eval_users)} UNBROKEN {args.eval_pool} users...", flush=True)
        rows = evaluate_unbroken(
            args.arm, model, extra_mod, eval_users, args.workers, args.seed,
            picard_k=pk, tag=f"{args.arm}:{mode_tag}",
        )
        jpath = out_dir / f"eval_{args.eval_pool}_{args.arm}_s{args.seed}_{mode_tag}.jsonl"
        with jpath.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        tot_n = sum(r["n_imm"] for r in rows)
        m_sum = {
            "rw_bce": sum(r["bce_sum"] for r in rows) / tot_n,
            "ua_bce": float(np.mean([r["bce_sum"] / r["n_imm"] for r in rows])),
            "rw_ce": sum(r["ce_sum"] for r in rows) / tot_n,
            "ua_auc": float(np.mean([r["auc"] for r in rows if r["auc"] is not None])),
        }
        entry = {"metrics": m_sum}
        if base_rows is not None and len(base_rows) >= len(rows):
            cmp_b = paired_bootstrap(rows, base_rows)
            entry["vs_frozen_base"] = cmp_b
            g_str = " ".join(f"{gk}:{gv['delta_pct']:+.3f}%" for gk, gv in cmp_b["by_intervening_gap"].items())
            print(
                f"  >>> {args.arm} ({mode_tag}) vs FROZEN BASE: rw_BCE={cmp_b['rw_bce_pct']:+.4f}% "
                f"CI=[{cmp_b['rw_bce_ci95'][0]:+.4f},{cmp_b['rw_bce_ci95'][1]:+.4f}] | ua_BCE={cmp_b['ua_bce_pct']:+.4f}% | "
                f"rw_CE={cmp_b['rw_ce_pct']:+.4f}% | AUC={cmp_b['ua_auc_delta']:+.5f} | wins={cmp_b['wins']}"
            )
            print(f"      gaps: {g_str}")
        if ctl_rows is not None and len(ctl_rows) >= len(rows):
            cmp_c = paired_bootstrap(rows, ctl_rows)
            entry["vs_unfrozen_ctl"] = cmp_c
            g_str = " ".join(f"{gk}:{gv['delta_pct']:+.3f}%" for gk, gv in cmp_c["by_intervening_gap"].items())
            print(
                f"  >>> {args.arm} ({mode_tag}) vs UNFROZEN CTL: rw_BCE={cmp_c['rw_bce_pct']:+.4f}% "
                f"CI=[{cmp_c['rw_bce_ci95'][0]:+.4f},{cmp_c['rw_bce_ci95'][1]:+.4f}] | ua_BCE={cmp_c['ua_bce_pct']:+.4f}% | "
                f"rw_CE={cmp_c['rw_ce_pct']:+.4f}% | AUC={cmp_c['ua_auc_delta']:+.5f} | wins={cmp_c['wins']}"
            )
            print(f"      gaps: {g_str}")
        results[mode_tag] = entry

    summary = {
        "provenance": git_provenance(),
        "args": vars(args),
        "train_seconds": train_secs,
        "train_raw_reviews": tot_raw,
        "eval_seconds": time.perf_counter() - t_ev,
        "results": results,
    }
    (out_dir / f"summary_{args.arm}_{args.eval_pool}_s{args.seed}.json").write_text(json.dumps(summary, indent=2))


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
