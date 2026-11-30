#!/usr/bin/env python3
"""EXP-007b: Exact Attribution of arm5 (Top-Down Parent Snapshot) + Unconfounded B->A Test + Recurrent Top-Down card:1 / note:1 Ceiling.

Directly follows the EXP-007a breakthrough where `arm5_own_prev_a_mlp` (ZERO other cards B, ONLY Card A's own
previous post-user:0 state `h_sup_ans[m_A] + x_raw_ans[m_A]`) got -0.0176% (-0.0091% at gap_512_4095, AUC +0.00008),
beating 4-head cross-card attention (`arm6`), note-anchored xnote attention (`arm7`), and retrieval (`arm8`)!

Tests 8 strictly matched arms on 100% zero-cold-start unbroken whole histories (exact same 1,000 2-user AdamW steps,
unfrozen per-arm Instant head copy + 128-d zero-init residual MLP):
  1. b1_qry_only             : h_qry only + unfrozen head (control)
  2. b2_prev_xraw_only       : h_qry + x_raw_ans[m_A] (24d raw features — did card:0 forget raw features?)
  3. b3_prev_xcard0_only     : h_qry + x_card0[m_A] (64d post-card:0 — did card:0 just decay?)
  4. b4_prev_xnote0_only     : h_qry + x_note0[m_A] (64d post-note:0 — isolates deck:0 + note:0 top-down!)
  5. b5_prev_hsup_all        : h_qry + h_sup_ans[m_A] (post-user:0) + x_raw_ans[m_A] (exact arm5 anchor!)
  6. b6_hsup_plus_c64_4h     : b5 (DIRECTLY in MLP!) + 4-head cross-card attn over [m_A+1..m_A+64]
                               -> THE definitive unconfounded test of whether B->A adds ANYTHING over h_sup[m_A]!
  7. b7_topdown_card_rwkv    : Recurrent Top-Down `card:1` RWKV-7 layer over whole unbroken `h_sup` (card_id stream)
                               -> Multi-review cumulative top-down card memory ceiling!
  8. b8_topdown_note_rwkv    : Recurrent Top-Down `note:1` RWKV-7 layer over whole unbroken `h_sup` (note_id stream)
                               -> Multi-review cumulative top-down note memory ceiling (user's note-layer insight)!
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
from expertium.model.rwkv_model import RWKV7Config
from expertium.model.variant_model import VariantRWKV7Layer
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
    "b1_qry_only",
    "b2_prev_xraw_only",
    "b3_prev_xcard0_only",
    "b4_prev_xnote0_only",
    "b5_prev_hsup_all",
    "b6_hsup_plus_c64_4h",
    "b7_topdown_card_rwkv",
    "b8_topdown_note_rwkv",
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
def forward_variant_multilayer(model, batch):
    """Single unbroken pass returning (x_card0, x_note0, h_sup_user0, h_canon_deck1, x_raw24, stream_maps).

    stream_maps holds the pre-reanchored (fused_gather, fused_sizes, fused_positions, fused_targets)
    for stream 0 (card_id) and stream 2 (note_id) so Top-Down card:1 / note:1 layers run in O(T)!
    """
    batch_start = batch.start
    if model.zero_features_on:
        batch_start = batch_start.index_fill(
            -1, torch.tensor(model.zero_features, dtype=torch.long, device=batch_start.device), 0.0
        )
    x_raw24 = batch_start[:, :24].float()
    x = model.features2card(batch_start)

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
    x_card0 = x_note0 = h_sup = None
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
        if step_idx == 0:
            x_card0 = x
        elif step_idx == 2:
            x_note0 = x
        elif step_idx == 4:
            h_sup = x

    stream_maps = {}
    for sid in (0, 2):
        stream_maps[sid] = (
            fused_gather[sid],
            fused_sizes[sid],
            fused_positions[sid],
            fused_targets[sid],
            batch.sub_gather_lens[sid],
            batch.time_shift_selects[sid],
            batch.skips[sid],
        )
    return x_card0, x_note0, h_sup, x, x_raw24, stream_maps


def _worker_load_whole_user(job):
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

    ans_rows = np.nonzero(~is_query)[0].astype(np.int64)
    M = len(ans_rows)
    a_cards = inv_c[ans_rows].astype(np.int64)
    a_notes = inv_n[ans_rows].astype(np.int64)
    a_decks = inv_d[ans_rows].astype(np.int64)
    a_days = days[ans_rows].astype(np.float32)

    cf_ans = sample.card_features[ans_rows].float().numpy()
    a_rating0 = np.argmax(cf_ans[:, 9:13], axis=-1).astype(np.int64)
    a_again = (a_rating0 == 0).astype(np.float32)
    a_r_norm = (a_rating0.astype(np.float32) / 3.0)
    a_dur = np.clip(cf_ans[:, 8], -5.0, 5.0).astype(np.float32)

    last_card = np.full(n_c, -1, dtype=np.int64)
    prev_ans = np.full(M, -1, dtype=np.int64)
    for m in range(M):
        c = a_cards[m]
        prev_ans[m] = last_card[c]
        last_card[c] = m

    row_to_ans = np.full(n_rows, -1, dtype=np.int64)
    row_to_ans[ans_rows] = np.arange(M, dtype=np.int64)

    all_qry_rows = np.nonzero(is_query & has_label)[0].astype(np.int64)
    next_r = np.minimum(all_qry_rows + 1, n_rows - 1)
    m_next_all = row_to_ans[next_r]
    ok_pair = (all_qry_rows + 1 < n_rows) & (m_next_all >= 0) & (inv_c[all_qry_rows] == inv_c[next_r])
    mn_clip = np.clip(m_next_all, 0, max(M - 1, 0))
    m_prev_all = np.where(ok_pair, prev_ans[mn_clip], -1)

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
        "m_next": torch.from_numpy(m_next_all),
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
    def __init__(self, model):
        super().__init__()
        self.prehead_norm = copy.deepcopy(model.prehead_norm).float()
        self.head_p = copy.deepcopy(model.head_p).float()
        self.p_linear = copy.deepcopy(model.p_linear).float()
        for p in self.parameters():
            p.requires_grad_(True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.p_linear(self.head_p(self.prehead_norm(h.float())))


class ResidualMLPArm(nn.Module):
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


class HSupPlusCrossCard4HArm(nn.Module):
    """b6: Exact b5 inputs (`h_qry`, `h_sup_ans[m_A]`, `x_raw_ans[m_A]`) DIRECTLY in MLP + 4-head B->A attention!"""

    def __init__(
        self,
        base_in_dim: int = 64 + 64 + 24,  # 152 (exact match to b5!)
        d_model: int = 64,
        raw_dim: int = 24,
        pair_dim: int = 10,
        d_attn: int = 128,
        n_heads: int = 4,
        mlp_hidden: int = 128,
        base_model=None,
    ):
        super().__init__()
        self.d_attn = d_attn
        self.n_heads = n_heads
        self.head_dim = d_attn // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm_q = nn.LayerNorm(d_model * 2)
        self.W_q = nn.Linear(d_model * 2, d_attn, bias=False)

        kv_in = d_model + raw_dim
        self.norm_kv = nn.LayerNorm(kv_in)
        self.W_k = nn.Linear(kv_in, d_attn, bias=False)
        self.W_v = nn.Linear(kv_in, d_attn, bias=False)
        self.W_k_meta = nn.Linear(pair_dim, d_attn, bias=False)
        self.W_v_meta = nn.Linear(pair_dim, d_attn, bias=False)
        self.k_null = nn.Parameter(torch.zeros(n_heads, self.head_dim))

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
        h_qry: torch.Tensor,
        b5_feats: torch.Tensor,
        h_prev_a: torch.Tensor,
        kv_all: torch.Tensor,
        win_idx: torch.Tensor,
        win_mask: torch.Tensor,
        pair_feat: torch.Tensor,
    ) -> torch.Tensor:
        Qb, W = win_idx.shape
        H, Dh = self.n_heads, self.head_dim
        has_valid = win_mask.any(dim=-1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q = self.W_q(self.norm_q(torch.cat([h_qry, h_prev_a], dim=-1))).view(Qb, H, Dh)
            kv_n = self.norm_kv(kv_all)
            k_win = (self.W_k(kv_n)[win_idx] + self.W_k_meta(pair_feat)).view(Qb, W, H, Dh)
            v_win = (self.W_v(kv_n)[win_idx] + self.W_v_meta(pair_feat)).view(Qb, W, H, Dh)

            scores_w = torch.einsum("qhd,qwhd->qhw", q, k_win) * self.scale
            scores_w = scores_w.masked_fill(~win_mask.unsqueeze(1), -1e4)
            score_null = (q * self.k_null.unsqueeze(0)).sum(dim=-1, keepdim=True) * self.scale
            alpha = F.softmax(torch.cat([scores_w, score_null], dim=-1).float(), dim=-1)
            ctx = torch.einsum("qhw,qwhd->qhd", alpha[:, :, :W].to(v_win.dtype), v_win).reshape(Qb, self.d_attn).float()
            ctx = ctx * has_valid.float().unsqueeze(-1)

        dh = self.fc2(F.silu(self.fc1(self.norm_out(torch.cat([b5_feats, ctx], dim=-1)))))
        return self.head(h_qry + dh)


class TopDownStreamRWKVArm(nn.Module):
    """Recurrent Top-Down RWKV-7 layer (`card:1` or `note:1`) running over unbroken `h_sup` (after user:0).

    Accumulates top-down parent context (`card:0 + deck:0 + note:0 + preset:0 + user:0`) across ALL prior
    reviews of each card (stream 0) or note (stream 2) using unmodified stock Triton RWKV7_WKV!
    """

    def __init__(self, d_model: int = 64, hidden: int = 128, base_model=None):
        super().__init__()
        self.d_model = d_model
        cfg = RWKV7Config(
            d_model=d_model, n_heads=4, n_layers=1, layer_offset=0, total_layers=1,
            channel_mixer_factor=1.0, decay_lora=4, a_lora=4, v0_mix_amt_lora=2,
            gate_lora=4, dropout=0.0, dropout_layer=0.0,
        )
        # Layer 0 of top-down stream (with ChannelMixer, strip_l0_vlora=True just like sm130io!)
        self.td_block = VariantRWKV7Layer(cfg, layer_id=0, strip_cmix=False, strip_v_lora=True)
        # CRITICAL: stock VariantRWKV7Layer zero-inits W_o and channel_mixer.W_v, which combined with
        # zero-init fc2 creates a dead zero-gradient saddle point! Give W_o & W_v small non-zero init
        # while keeping fc2 strictly zero-init -> exact 0.00e+00 identity at step 0 AND full grad from step 1!
        nn.init.normal_(self.td_block.time_mixer.W_o.weight, std=0.1)
        nn.init.normal_(self.td_block.channel_mixer.W_v.weight, std=0.1)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_td = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model * 2, hidden)
        self.fc2 = nn.Linear(hidden, d_model, bias=False)
        nn.init.zeros_(self.fc2.weight)
        self.head = UnfrozenInstantHead(base_model)

    def head_params(self):
        return list(self.head.parameters())

    def new_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith("head.")]

    def compute_td_deltas_at_queries(
        self,
        h_sup_canon: torch.Tensor,   # [N_canon, 64] bf16
        stream_map: tuple,
        qry_rows: torch.Tensor,      # [Q] long
    ) -> torch.Tensor:
        """Run one unbroken top-down RWKV-7 pass on stream `sid` and return pure residual `td_out - h_sup` at qry_rows."""
        fused_gather, fused_sizes, fused_positions, fused_targets, sub_lens, ts_list, skip_list = stream_map
        D = self.d_model
        # Run td_block cleanly in float32 (exact AdamW master weights, Triton WKV supports fp32 directly!)
        # Wait: let's run in bf16 autocast or fp32? Running 1 single layer in bf16 vs fp32:
        # RWKV7_WKV supports BOTH bf16 and fp32; keeping td_block in fp32 avoids downcast mismatch!
        x_in_all = h_sup_canon.float()
        inputs = x_in_all.index_select(0, fused_gather).split(fused_sizes)
        outputs = []
        for s_idx, x_split in enumerate(inputs):
            length = sub_lens[s_idx]
            x_in = x_split.view(-1, length, D)
            v0_in = torch.empty_like(x_in)
            x_out, _ = self.td_block(
                x_in, v0_in,
                ts_list[s_idx].view(-1, length),
                skip_list[s_idx].view(-1, length),
            )
            outputs.append((x_out - x_in).reshape(-1, D))
        flat = torch.cat(outputs, dim=0)
        canon_delta = torch.zeros_like(x_in_all)
        canon_delta = canon_delta.index_copy(0, fused_targets, flat.index_select(0, fused_positions))
        return canon_delta.index_select(0, qry_rows)

    def forward_from_td(self, h_qry: torch.Tensor, td_qry: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([self.norm_q(h_qry), self.norm_td(td_qry)], dim=-1)
        dh = self.fc2(F.silu(self.fc1(inp)))
        return self.head(h_qry + dh)


def build_consol_w64_rich_gpu(
    m_prev: torch.Tensor,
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
    has_prev = m_prev >= 0
    mp_s = m_prev.clamp(min=0)
    mn_s = m_next.clamp(min=0, max=M - 1)

    offs = torch.arange(1, W + 1, device=device, dtype=torch.long).unsqueeze(0)
    cand = mp_s.unsqueeze(1) + offs
    mask = has_prev.unsqueeze(1) & (cand < m_next.unsqueeze(1)) & (cand < M)
    cand_c = cand.clamp(0, M - 1)

    same_note = (a_notes[cand_c] == a_notes[mp_s].unsqueeze(1)).float()
    same_deck = (a_decks[cand_c] == a_decks[mp_s].unsqueeze(1)).float()
    day_ab = (a_days[cand_c] - a_days[mp_s].unsqueeze(1)).clamp(min=0.0)
    day_ba = (a_days[mn_s].unsqueeze(1) - a_days[cand_c]).clamp(min=0.0)
    same_day = (day_ab < 1e-4).float()

    gap_ab = (torch.log1p(offs.float()) / math.log(1.0 + W)).expand(Qb, W)
    gap_ba = torch.log1p((mn_s.unsqueeze(1) - cand_c).clamp(min=0).float()) / 8.0
    pf = torch.stack([
        gap_ab, gap_ba,
        torch.log1p(day_ab) / 5.0, torch.log1p(day_ba) / 5.0,
        same_day, same_note, same_deck,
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
    ap.add_argument("--max-train-reviews", type=int, default=350000)
    ap.add_argument("--max-train-q-per-user", type=int, default=16384)
    ap.add_argument("--q-batch", type=int, default=4096)
    ap.add_argument("--accum-users", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--head-lr-mult", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = load_sm130io(Path(args.ckpt), device="cuda")
    pools = load_pools()

    base_head_fp32 = UnfrozenInstantHead(model).cuda()
    base_head_fp32.eval()

    arms = {
        "b1_qry_only": ResidualMLPArm(64, 64, 128, model).cuda(),
        "b2_prev_xraw_only": ResidualMLPArm(64 + 24, 64, 128, model).cuda(),
        "b3_prev_xcard0_only": ResidualMLPArm(64 + 64, 64, 128, model).cuda(),
        "b4_prev_xnote0_only": ResidualMLPArm(64 + 64, 64, 128, model).cuda(),
        "b5_prev_hsup_all": ResidualMLPArm(64 + 64 + 24, 64, 128, model).cuda(),
        "b6_hsup_plus_c64_4h": HSupPlusCrossCard4HArm(64 + 64 + 24, 64, 24, 10, 128, 4, 128, model).cuda(),
        "b7_topdown_card_rwkv": TopDownStreamRWKVArm(64, 128, model).cuda(),
        "b8_topdown_note_rwkv": TopDownStreamRWKVArm(64, 128, model).cuda(),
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

    # ---- PHASE 1: TRAIN ALL 8 ARMS (STRICTLY MATCHED 2-USER ACCUM STEPS) ----
    t0 = time.perf_counter()
    tot_users_done = 0
    tot_raw = 0
    tot_steps = 0
    accum_cnt = 0
    est_users = len(train_users) * args.epochs
    print(
        f"[EXP-007b Train] {len(train_users)} unbroken users x {args.epochs} ep | {len(ARM_NAMES)} arms | "
        f"accum_users={args.accum_users} max_q={args.max_train_q_per_user} max_rev={args.max_train_reviews}",
        flush=True,
    )

    for opt in opts.values():
        opt.zero_grad(set_to_none=True)

    last_gnorm = {"b7": 0.0, "b8": 0.0}
    last_ce = {n: 0.0 for n in ARM_NAMES}

    def _step_all(lr_now: float):
        nonlocal tot_steps
        for name, opt in opts.items():
            opt.param_groups[0]["lr"] = lr_now
            opt.param_groups[1]["lr"] = lr_now * args.head_lr_mult
            ps = [p for pg in opt.param_groups for p in pg["params"]]
            gn = torch.nn.utils.clip_grad_norm_(ps, 1.0)
            if name == "b7_topdown_card_rwkv":
                last_gnorm["b7"] = float(gn.item())
            elif name == "b8_topdown_note_rwkv":
                last_gnorm["b8"] = float(gn.item())
            opt.step()
            opt.zero_grad(set_to_none=True)
        tot_steps += 1

    for ep in range(args.epochs):
        u_order = list(train_users)
        rng_py.shuffle(u_order)
        jobs = [(u, args.max_train_reviews, args.seed + ep * 10000) for u in u_order]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            for item in prefetch_map(pool, _worker_load_whole_user, jobs, depth=args.workers):
                if item is None:
                    continue
                batch_cpu, md = item
                batch = batch_cpu.to("cuda")
                del batch_cpu

                x_card0, x_note0, h_sup, h_canon, x_raw24, stream_maps = forward_variant_multilayer(model, batch)
                del batch

                ans_rows = md["ans_rows"].to("cuda")
                all_qry = md["all_qry_rows"].to("cuda")
                Q_tot = all_qry.numel()
                if Q_tot == 0:
                    del x_card0, x_note0, h_sup, h_canon, x_raw24, stream_maps
                    continue

                x_c0_ans = x_card0.index_select(0, ans_rows).float()
                x_n0_ans = x_note0.index_select(0, ans_rows).float()
                h_sup_ans = h_sup.index_select(0, ans_rows).float()
                x_raw_ans = x_raw24.index_select(0, ans_rows).float()
                kv_all = torch.cat([h_sup_ans, x_raw_ans], dim=-1)
                h_qry_all = h_canon.index_select(0, all_qry).float()
                del x_card0, x_note0, h_canon, x_raw24

                a_notes = md["a_notes"].to("cuda")
                a_decks = md["a_decks"].to("cuda")
                a_days = md["a_days"].to("cuda")
                a_again = md["a_again"].to("cuda")
                a_r_norm = md["a_r_norm"].to("cuda")
                a_dur = md["a_dur"].to("cuda")
                m_prev_all = md["m_prev"].to("cuda")
                m_next_all = md["m_next"].to("cuda")
                q_rating_all = md["q_rating"].to("cuda")

                if args.max_train_q_per_user > 0 and Q_tot > args.max_train_q_per_user:
                    perm = torch.randperm(Q_tot, device="cuda", generator=gen_gpu)[: args.max_train_q_per_user]
                else:
                    perm = torch.arange(Q_tot, device="cuda", dtype=torch.long)

                inv_acc = 1.0 / args.accum_users

                # --- Arms b7 & b8: whole-sequence Top-Down RWKV-7 layers (1 backward per user, free graph immediately!) ---
                sel_qry_rows = all_qry.index_select(0, perm)
                hq_perm = h_qry_all.index_select(0, perm)
                qr_perm = q_rating_all.index_select(0, perm)

                td_c = arms["b7_topdown_card_rwkv"].compute_td_deltas_at_queries(h_sup, stream_maps[0], sel_qry_rows)
                logits_b7 = arms["b7_topdown_card_rwkv"].forward_from_td(hq_perm, td_c)
                ce_b7 = F.cross_entropy(logits_b7, qr_perm, reduction="mean")
                (ce_b7 * inv_acc).backward()
                last_ce["b7_topdown_card_rwkv"] = float(ce_b7.detach().item())
                del td_c, logits_b7, ce_b7

                td_n = arms["b8_topdown_note_rwkv"].compute_td_deltas_at_queries(h_sup, stream_maps[2], sel_qry_rows)
                logits_b8 = arms["b8_topdown_note_rwkv"].forward_from_td(hq_perm, td_n)
                ce_b8 = F.cross_entropy(logits_b8, qr_perm, reduction="mean")
                (ce_b8 * inv_acc).backward()
                last_ce["b8_topdown_note_rwkv"] = float(ce_b8.detach().item())
                del td_n, logits_b8, ce_b8, h_sup, stream_maps

                # --- Arms b1..b6: sub-chunked over perm ---
                n_q = perm.numel()
                n_sub = max(1, (n_q + args.q_batch - 1) // args.q_batch)
                w_scale = inv_acc / n_sub
                for sub_st in range(0, n_q, args.q_batch):
                    sub_idx = perm[sub_st : sub_st + args.q_batch]
                    hq = h_qry_all.index_select(0, sub_idx)
                    mp_q = m_prev_all.index_select(0, sub_idx)
                    mn_q = m_next_all.index_select(0, sub_idx)
                    qr = q_rating_all.index_select(0, sub_idx)

                    hp_f = (mp_q >= 0).float().unsqueeze(-1)
                    mp_s = mp_q.clamp(min=0)
                    px_raw = x_raw_ans.index_select(0, mp_s) * hp_f
                    px_c0 = x_c0_ans.index_select(0, mp_s) * hp_f
                    px_n0 = x_n0_ans.index_select(0, mp_s) * hp_f
                    px_hs = h_sup_ans.index_select(0, mp_s) * hp_f

                    f_b2 = torch.cat([hq, px_raw], dim=-1)
                    f_b3 = torch.cat([hq, px_c0], dim=-1)
                    f_b4 = torch.cat([hq, px_n0], dim=-1)
                    f_b5 = torch.cat([hq, px_hs, px_raw], dim=-1)
                    c_wi, c_wm, c_pf = build_consol_w64_rich_gpu(
                        mp_q, mn_q, a_notes, a_decks, a_days, a_again, a_r_norm, a_dur
                    )

                    for name, logits in (
                        ("b1_qry_only", arms["b1_qry_only"](hq, hq)),
                        ("b2_prev_xraw_only", arms["b2_prev_xraw_only"](hq, f_b2)),
                        ("b3_prev_xcard0_only", arms["b3_prev_xcard0_only"](hq, f_b3)),
                        ("b4_prev_xnote0_only", arms["b4_prev_xnote0_only"](hq, f_b4)),
                        ("b5_prev_hsup_all", arms["b5_prev_hsup_all"](hq, f_b5)),
                        ("b6_hsup_plus_c64_4h", arms["b6_hsup_plus_c64_4h"](hq, f_b5, px_hs, kv_all, c_wi, c_wm, c_pf)),
                    ):
                        ce = F.cross_entropy(logits, qr, reduction="mean")
                        (ce * w_scale).backward()
                        if sub_st == 0:
                            last_ce[name] = float(ce.detach().item())

                if md["n_raw"] > 150000:
                    torch.cuda.empty_cache()

                tot_users_done += 1
                tot_raw += md["n_raw"]
                accum_cnt += 1

                if accum_cnt >= args.accum_users:
                    prog = tot_users_done / max(est_users, 1)
                    lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))
                    _step_all(lr_now)
                    accum_cnt = 0

                if tot_users_done % args.log_every == 0 or tot_users_done == est_users:
                    if accum_cnt > 0:
                        prog = tot_users_done / max(est_users, 1)
                        lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))
                        _step_all(lr_now)
                        accum_cnt = 0
                    dt = time.perf_counter() - t0
                    prog = tot_users_done / max(est_users, 1)
                    lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))
                    print(
                        f"  [Train {tot_users_done}/{est_users} | {tot_steps} steps | {tot_raw/dt:,.0f} rev/s | lr={lr_now:.2e}] "
                        f"CE: b1={last_ce['b1_qry_only']:.4f} b5={last_ce['b5_prev_hsup_all']:.4f} b6={last_ce['b6_hsup_plus_c64_4h']:.4f} "
                        f"b7={last_ce['b7_topdown_card_rwkv']:.4f}(gn={last_gnorm['b7']:.2f}) b8={last_ce['b8_topdown_note_rwkv']:.4f}(gn={last_gnorm['b8']:.2f})",
                        flush=True,
                    )

    if accum_cnt > 0:
        _step_all(args.lr * 0.05)

    train_secs = time.perf_counter() - t0
    torch.save({"arms": {k: v.state_dict() for k, v in arms.items()}, "args": vars(args)}, out_dir / "exp007b_arms.pth")

    # ---- PHASE 2: EVALUATE BASELINE + ALL 8 ARMS ON 100% WHOLE-HISTORY UNBROKEN eval_464 ----
    print(f"\n[EXP-007b Eval] Scoring Baseline + all {len(ARM_NAMES)} arms on {len(eval_users)} UNBROKEN whole-history users...", flush=True)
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
            uid = md["uid"]
            ev_raw += md["n_raw"]
            batch = batch_cpu.to("cuda")
            del batch_cpu

            x_card0, x_note0, h_sup, h_canon, x_raw24, stream_maps = forward_variant_multilayer(model, batch)
            del batch

            ans_rows = md["ans_rows"].to("cuda")
            all_qry = md["all_qry_rows"].to("cuda")
            Q_tot = all_qry.numel()

            x_c0_ans = x_card0.index_select(0, ans_rows).float()
            x_n0_ans = x_note0.index_select(0, ans_rows).float()
            h_sup_ans = h_sup.index_select(0, ans_rows).float()
            x_raw_ans = x_raw24.index_select(0, ans_rows).float()
            kv_all = torch.cat([h_sup_ans, x_raw_ans], dim=-1)
            h_qry_all = h_canon.index_select(0, all_qry).float()

            td_c_all = arms["b7_topdown_card_rwkv"].compute_td_deltas_at_queries(h_sup, stream_maps[0], all_qry)
            td_n_all = arms["b8_topdown_note_rwkv"].compute_td_deltas_at_queries(h_sup, stream_maps[2], all_qry)
            del x_card0, x_note0, h_sup, h_canon, x_raw24, stream_maps
            if md["n_raw"] > 150000:
                torch.cuda.empty_cache()

            a_notes = md["a_notes"].to("cuda")
            a_decks = md["a_decks"].to("cuda")
            a_days = md["a_days"].to("cuda")
            a_again = md["a_again"].to("cuda")
            a_r_norm = md["a_r_norm"].to("cuda")
            a_dur = md["a_dur"].to("cuda")
            m_prev_all = md["m_prev"].to("cuda")
            m_next_all = md["m_next"].to("cuda")
            q_rating_all = md["q_rating"].to("cuda")
            q_y_all = md["q_y"].to("cuda")
            gaps_all = torch.where(m_prev_all >= 0, m_next_all - m_prev_all, torch.zeros_like(m_next_all))
            ys_np = q_y_all.cpu().numpy()

            acc = {
                k: {"bce": 0.0, "ce": 0.0, "probs": [], "gaps": {gn: {"n": 0, "bce": 0.0} for gn, _, _ in GAP_BINS}}
                for k in keys
            }

            for q_st in range(0, Q_tot, args.q_batch):
                q_ed = min(Q_tot, q_st + args.q_batch)
                hq = h_qry_all[q_st:q_ed]
                mp_q = m_prev_all[q_st:q_ed]
                mn_q = m_next_all[q_st:q_ed]
                qr = q_rating_all[q_st:q_ed]
                qy = q_y_all[q_st:q_ed]
                gq = gaps_all[q_st:q_ed]

                hp_f = (mp_q >= 0).float().unsqueeze(-1)
                mp_s = mp_q.clamp(min=0)
                px_raw = x_raw_ans.index_select(0, mp_s) * hp_f
                px_c0 = x_c0_ans.index_select(0, mp_s) * hp_f
                px_n0 = x_n0_ans.index_select(0, mp_s) * hp_f
                px_hs = h_sup_ans.index_select(0, mp_s) * hp_f

                f_b2 = torch.cat([hq, px_raw], dim=-1)
                f_b3 = torch.cat([hq, px_c0], dim=-1)
                f_b4 = torch.cat([hq, px_n0], dim=-1)
                f_b5 = torch.cat([hq, px_hs, px_raw], dim=-1)
                c_wi, c_wm, c_pf = build_consol_w64_rich_gpu(
                    mp_q, mn_q, a_notes, a_decks, a_days, a_again, a_r_norm, a_dur
                )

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

                _record("base", base_head_fp32(hq))
                _record("b1_qry_only", arms["b1_qry_only"](hq, hq))
                _record("b2_prev_xraw_only", arms["b2_prev_xraw_only"](hq, f_b2))
                _record("b3_prev_xcard0_only", arms["b3_prev_xcard0_only"](hq, f_b3))
                _record("b4_prev_xnote0_only", arms["b4_prev_xnote0_only"](hq, f_b4))
                _record("b5_prev_hsup_all", arms["b5_prev_hsup_all"](hq, f_b5))
                _record("b6_hsup_plus_c64_4h", arms["b6_hsup_plus_c64_4h"](hq, f_b5, px_hs, kv_all, c_wi, c_wm, c_pf))
                _record("b7_topdown_card_rwkv", arms["b7_topdown_card_rwkv"].forward_from_td(hq, td_c_all[q_st:q_ed]))
                _record("b8_topdown_note_rwkv", arms["b8_topdown_note_rwkv"].forward_from_td(hq, td_n_all[q_st:q_ed]))

            for k in keys:
                yp = np.concatenate(acc[k]["probs"]) if Q_tot > 0 else np.empty(0)
                auc_v = float(roc_auc_score(ys_np, yp)) if (Q_tot > 0 and ys_np.min() < ys_np.max()) else None
                all_rows[k].append({
                    "user_id": uid, "raw_reviews": md["n_raw"], "n_imm": Q_tot,
                    "bce_sum": acc[k]["bce"], "ce_sum": acc[k]["ce"], "auc": auc_v, "gaps": acc[k]["gaps"],
                })

            if (i + 1) % 100 == 0 or (i + 1) == len(eval_users):
                dt = time.perf_counter() - t_ev
                b_rw = sum(r["bce_sum"] for r in all_rows["base"]) / sum(r["n_imm"] for r in all_rows["base"])
                b5_rw = sum(r["bce_sum"] for r in all_rows["b5_prev_hsup_all"]) / sum(r["n_imm"] for r in all_rows["b5_prev_hsup_all"])
                b6_rw = sum(r["bce_sum"] for r in all_rows["b6_hsup_plus_c64_4h"]) / sum(r["n_imm"] for r in all_rows["b6_hsup_plus_c64_4h"])
                b7_rw = sum(r["bce_sum"] for r in all_rows["b7_topdown_card_rwkv"]) / sum(r["n_imm"] for r in all_rows["b7_topdown_card_rwkv"])
                b8_rw = sum(r["bce_sum"] for r in all_rows["b8_topdown_note_rwkv"]) / sum(r["n_imm"] for r in all_rows["b8_topdown_note_rwkv"])
                print(
                    f"  [Eval {i+1}/{len(eval_users)} | {ev_raw/dt:,.0f} rev/s] "
                    f"base={b_rw:.6f} | b5_hsup={(b5_rw-b_rw)/b_rw*100:+.4f}% | b6_+c64={(b6_rw-b_rw)/b_rw*100:+.4f}% | "
                    f"b7_tdC={(b7_rw-b_rw)/b_rw*100:+.4f}% | b8_tdN={(b8_rw-b_rw)/b_rw*100:+.4f}%",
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
    print(f"\n================ EXP-007b TOP-DOWN ATTRIBUTION & RECURRENT CEILING ================")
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
            f"  {name:24s} | rw_BCE={cmp['rw_bce_pct']:+.4f}% CI=[{cmp['rw_bce_ci95'][0]:+.4f},{cmp['rw_bce_ci95'][1]:+.4f}] | "
            f"ua_BCE={cmp['ua_bce_pct']:+.4f}% | rw_CE={cmp['rw_ce_pct']:+.4f}% | AUC={cmp['ua_auc_delta']:+.5f} | wins={cmp['wins']}"
        )
        print(f"    gaps: {g_str}")

    h2h_pairs = [
        ("b2_prev_xraw_only", "b1_qry_only"),
        ("b3_prev_xcard0_only", "b2_prev_xraw_only"),
        ("b4_prev_xnote0_only", "b3_prev_xcard0_only"),
        ("b5_prev_hsup_all", "b4_prev_xnote0_only"),
        ("b5_prev_hsup_all", "b1_qry_only"),
        ("b6_hsup_plus_c64_4h", "b5_prev_hsup_all"),
        ("b7_topdown_card_rwkv", "b5_prev_hsup_all"),
        ("b7_topdown_card_rwkv", "b1_qry_only"),
        ("b8_topdown_note_rwkv", "b5_prev_hsup_all"),
        ("b8_topdown_note_rwkv", "b7_topdown_card_rwkv"),
        ("b8_topdown_note_rwkv", "b1_qry_only"),
    ]
    head_to_head = {}
    print("\n--- Decisive Head-to-Head Paired Contrasts ---")
    for a_name, c_name in h2h_pairs:
        h2h = paired_bootstrap(all_rows[a_name], all_rows[c_name])
        head_to_head[f"{a_name}_vs_{c_name}"] = h2h
        g_str = " ".join(f"{gk}:{gv['delta_pct']:+.3f}%" for gk, gv in h2h["by_intervening_gap"].items())
        print(
            f"  {a_name:24s} vs {c_name:22s} | rw={h2h['rw_bce_pct']:+.4f}% CI=[{h2h['rw_bce_ci95'][0]:+.4f},{h2h['rw_bce_ci95'][1]:+.4f}] | "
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
