#!/usr/bin/env python3
"""EXP-006: Zero-Cold-Start Whole-History Baseline + Decisive 6-Arm Stage 1 Ceiling Test.

Eliminates the chunk-reset cold-start confound exposed in EXP-005-DIAG:
  - Every training and evaluation user runs as ONE SINGLE UNBROKEN SEQUENCE through frozen sm130io
    (exact full-history state, zero resets; verified 860k max user = 1.64s, 9.76 GB VRAM on RX 7900 XTX).
  - Enforces v_null = 0 and W_out(bias=False) so alpha_null = 1 strictly implies delta_h = 0
    (prevents global calibration cheating).
  - Compensates (W+1)-way Softmax in WriteIndexer KL via s_null_eff = s_null + log(n_valid).
  - Evaluates ALL 7 matched arms simultaneously on the EXACT same unbroken h_canon of eval_464,
    with paired 95% user-bootstrap CIs and binning by intervening review count gap = m'_A - m_A:
      1. consolidation_w64       : Attention over [m_A + 1, min(m_A + 64, m'_A - 1)]
      2. consolidation_w256      : Attention over [m_A + 1, min(m_A + 256, m'_A - 1)]
      3. consolidation_xnote_w64 : Attention over [m_A + 1, min(m_A + 64, m'_A - 1)] with note_B != note_A
      4. note_consol_xnote_w64   : Note-anchored [m_{N(A)} + 1, min(m_{N(A)} + 64, m'_A - 1)] with note_B != note_A
      5. meanpool_w64            : Uniform mean over [m_A + 1, min(m_A + 64, m'_A - 1)] (session-stat control)
      6. retrieval_w64           : Attention over [max(m_A + 1, m'_A - 64), m'_A - 1] (recency control)
      7. shuffled_b_w64          : Strictly causal wrong-timestamp B in [0, m'_A) (noise/overfit control)
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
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
from rwkv.model.cross_card_writeback import WriteIndexer, forward_variant_with_hidden, instant_head_logits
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
    "consolidation_w64",
    "consolidation_w256",
    "consolidation_xnote_w64",
    "note_consol_xnote_w64",
    "meanpool_w64",
    "retrieval_w64",
    "shuffled_b_w64",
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


def _worker_load_whole_user(job):
    """Load ONE complete unbroken user history on CPU and prepare single-sequence batch + lightweight metadata."""
    os.environ["EXPERTIUM_END_TO_START"] = "1"
    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.set_num_threads(1)

    uid, max_reviews, seed = job
    df = get_rwkv_data(DATA_PATH, uid)
    if max_reviews > 0 and len(df) > max_reviews:
        # Always start from 0 (ZERO cold-start reset!)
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

    ans_rows = np.nonzero(~is_query)[0].astype(np.int64)
    M = len(ans_rows)
    a_cards = inv_c[ans_rows].astype(np.int64)
    a_notes = inv_n[ans_rows].astype(np.int64)
    a_decks = inv_d[ans_rows].astype(np.int64)
    a_days = days[ans_rows].astype(np.float32)

    # Previous answer index per card AND per note
    last_seen = np.full(n_c, -1, dtype=np.int64)
    prev_ans = np.full(M, -1, dtype=np.int64)
    last_seen_note = np.full(n_n, -1, dtype=np.int64)
    prev_note_ans = np.full(M, -1, dtype=np.int64)
    for m in range(M):
        c = a_cards[m]
        prev_ans[m] = last_seen[c]
        last_seen[c] = m
        nt = a_notes[m]
        prev_note_ans[m] = last_seen_note[nt]
        last_seen_note[nt] = m

    # Map all valid query rows (`is_query & has_label`) to their (qry_row, m_prev, m_prev_note, m_next)
    row_to_ans = np.full(n_rows, -1, dtype=np.int64)
    row_to_ans[ans_rows] = np.arange(M, dtype=np.int64)

    all_qry_rows = np.nonzero(is_query & has_label)[0].astype(np.int64)
    next_r = np.minimum(all_qry_rows + 1, n_rows - 1)
    m_next_all = row_to_ans[next_r]
    ok_pair = (all_qry_rows + 1 < n_rows) & (m_next_all >= 0) & (inv_c[all_qry_rows] == inv_c[next_r])
    m_next_clip = np.clip(m_next_all, 0, max(M - 1, 0))
    m_prev_all = np.where(ok_pair, prev_ans[m_next_clip], -1)
    m_prev_note_all = np.where(ok_pair, prev_note_ans[m_next_clip], -1)

    q_rating = np.clip(gl[all_qry_rows, 3] - 1, 0, 3).astype(np.int64)
    q_y = gl[all_qry_rows, 2].astype(np.float32)

    meta_dict = {
        "uid": uid,
        "n_raw": n_raw,
        "ans_rows": torch.from_numpy(ans_rows),
        "a_notes": torch.from_numpy(a_notes),
        "a_decks": torch.from_numpy(a_decks),
        "a_days": torch.from_numpy(a_days),
        "all_qry_rows": torch.from_numpy(all_qry_rows),
        "m_prev": torch.from_numpy(m_prev_all),
        "m_prev_note": torch.from_numpy(m_prev_note_all),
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


class CleanWindowArm(nn.Module):
    """Clean Stage 1 arm with v_null = 0 and W_out(bias=False): alpha_null = 1 => delta_h == 0 EXACTLY."""

    def __init__(self, d_model: int = 64, d_attn: int = 64, pair_dim: int = 4, mean_pool: bool = False):
        super().__init__()
        self.d_model = d_model
        self.d_attn = d_attn
        self.mean_pool = mean_pool
        self.scale = 1.0 / math.sqrt(d_attn)

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.W_v = nn.Linear(d_model, d_attn, bias=False)
        self.W_v_meta = nn.Linear(pair_dim, d_attn, bias=False)
        if mean_pool:
            # Query-dependent scalar null gate only (no card-specific selection inside the window)
            self.null_gate = nn.Linear(d_model, 1, bias=True)
            nn.init.zeros_(self.null_gate.weight)
            nn.init.constant_(self.null_gate.bias, 1.0)
        else:
            self.W_q = nn.Linear(d_model, d_attn, bias=False)
            self.W_k = nn.Linear(d_model, d_attn, bias=False)
            self.W_k_meta = nn.Linear(pair_dim, d_attn, bias=False)
            self.k_null = nn.Parameter(torch.zeros(d_attn))
        # Strict bias=False + zero-init -> exact baseline identity at init AND zero global offset when null=1!
        self.W_out = nn.Linear(d_attn, d_model, bias=False)
        nn.init.zeros_(self.W_out.weight)

    def forward(
        self,
        h_qry: torch.Tensor,          # [Qb, D] float32
        h_ans: torch.Tensor,          # [M, D] float32
        win_idx: torch.Tensor,        # [Qb, W] long
        win_mask: torch.Tensor,       # [Qb, W] bool
        pair_feat: torch.Tensor,      # [Qb, W, 4] float32
        indexer: WriteIndexer | None = None,
        m_prev: torch.Tensor | None = None,  # [Qb] long
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        Qb, W = win_idx.shape
        has_valid = win_mask.any(dim=-1)  # [Qb]
        kv_norm = self.norm_kv(h_ans)
        v_all = self.W_v(kv_norm)
        v_win = v_all[win_idx] + self.W_v_meta(pair_feat)  # [Qb, W, d_attn]

        if self.mean_pool:
            w_f = win_mask.float()
            cnt = w_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            mean_v = (v_win * w_f.unsqueeze(-1)).sum(dim=1) / cnt  # [Qb, d_attn]
            null_prob = torch.sigmoid(self.null_gate(self.norm_q(h_qry)))  # [Qb, 1]
            active_prob = (1.0 - null_prob) * has_valid.float().unsqueeze(-1)
            ctx = active_prob * mean_v
            delta_h = self.W_out(ctx)
            loss_idx = h_qry.new_tensor(0.0)
            diag = {"null_alpha": float(null_prob[has_valid].mean().item()) if has_valid.any() else 1.0}
            return delta_h, loss_idx, diag

        q = self.W_q(self.norm_q(h_qry))  # [Qb, d_attn]
        k_all = self.W_k(kv_norm)
        k_win = k_all[win_idx] + self.W_k_meta(pair_feat)  # [Qb, W, d_attn]

        scores_win = (q.unsqueeze(1) * k_win).sum(dim=-1) * self.scale
        scores_win = scores_win.masked_fill(~win_mask, -1e9)
        score_null = (q * self.k_null.unsqueeze(0)).sum(dim=-1, keepdim=True) * self.scale
        logits = torch.cat([scores_win, score_null], dim=-1)  # [Qb, W+1]
        alpha = F.softmax(logits, dim=-1)

        # v_null = 0 identically!
        ctx = torch.bmm(alpha[:, :W].unsqueeze(1), v_win).squeeze(1)
        ctx = ctx * has_valid.float().unsqueeze(-1)
        delta_h = self.W_out(ctx)

        loss_idx = h_qry.new_tensor(0.0)
        r3 = 0.0
        g_med = 0.0
        if indexer is not None and m_prev is not None and has_valid.any():
            # Compensate (W+1)-way softmax log(n_valid) shift so g = sigmoid(s - s_null) is calibrated!
            idx_s = indexer.score_windows_a_to_b(h_ans, m_prev, win_idx, pair_feat)  # [Qb, W]
            n_val = win_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)        # [Qb, 1]
            s_null_eff = indexer.s_null + torch.log(n_val)                           # [Qb, 1]
            idx_logits = torch.cat([idx_s.masked_fill(~win_mask, -1e9), s_null_eff], dim=-1)
            loss_idx = F.kl_div(F.log_softmax(idx_logits[has_valid], dim=-1), alpha[has_valid].detach(), reduction="batchmean")
            with torch.no_grad():
                k_ev = min(3, W)
                top_t = scores_win[has_valid].topk(k_ev, dim=-1).indices
                top_s = idx_s[has_valid].masked_fill(~win_mask[has_valid], -1e9).topk(k_ev, dim=-1).indices
                r3 = float((top_s.unsqueeze(-1) == top_t.unsqueeze(-2)).any(dim=-1).float().mean().item())
                g_top = indexer.gate_from_logits(idx_s[has_valid].gather(1, top_s))
                g_med = float(g_top.median().item())

        with torch.no_grad():
            null_m = float(alpha[has_valid, W].mean().item()) if has_valid.any() else 1.0
            diag = {"null_alpha": null_m, "recall_at_3": r3, "g_top3_med": g_med}
        return delta_h, loss_idx, diag


def build_arm_window_gpu(
    arm_name: str,
    m_prev: torch.Tensor,      # [Qb] long (can be -1 if no prior rev of card)
    m_prev_note: torch.Tensor, # [Qb] long (can be -1 if no prior rev of note)
    m_next: torch.Tensor,      # [Qb] long
    a_notes: torch.Tensor,     # [M] long
    a_decks: torch.Tensor,     # [M] long
    a_days: torch.Tensor,      # [M] float32
    rng_gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct exact GPU window indices, causal masks, and 4-dim pair features for a query sub-batch."""
    device = m_prev.device
    Qb = m_prev.numel()
    M = a_notes.numel()
    anchor = m_prev_note if arm_name == "note_consol_xnote_w64" else m_prev
    has_prev = anchor >= 0
    mp_safe = anchor.clamp(min=0)
    mn_safe = m_next.clamp(min=0, max=M - 1)

    if arm_name in ("consolidation_w64", "consolidation_xnote_w64", "note_consol_xnote_w64", "meanpool_w64", "shuffled_b_w64"):
        W = 64
        offs = torch.arange(1, W + 1, device=device, dtype=torch.long).unsqueeze(0)  # [1, W]
        cand = mp_safe.unsqueeze(1) + offs                                            # [Qb, W]
        mask = has_prev.unsqueeze(1) & (cand < m_next.unsqueeze(1)) & (cand < M)
        cand_c = cand.clamp(0, M - 1)
        if arm_name == "shuffled_b_w64":
            # Strictly causal wrong-timestamp B from [0, m_next) of the same user (zero future leak!)
            upper = mn_safe.clamp(min=1).unsqueeze(1).float()
            cand_c = torch.floor(torch.rand((Qb, W), device=device, generator=rng_gen) * upper).long().clamp(0, M - 1)
        same_note = (a_notes[cand_c] == a_notes[mp_safe].unsqueeze(1))
        same_deck = (a_decks[cand_c] == a_decks[mp_safe].unsqueeze(1))
        if arm_name in ("consolidation_xnote_w64", "note_consol_xnote_w64"):
            mask = mask & (~same_note)
        gap_f = (torch.log1p(offs.float()) / math.log(1.0 + W)).expand(Qb, W)
        day_f = torch.log1p((a_days[cand_c] - a_days[mp_safe].unsqueeze(1)).clamp(min=0.0)) / 5.0
    elif arm_name == "consolidation_w256":
        W = 256
        offs = torch.arange(1, W + 1, device=device, dtype=torch.long).unsqueeze(0)
        cand = mp_safe.unsqueeze(1) + offs
        mask = has_prev.unsqueeze(1) & (cand < m_next.unsqueeze(1)) & (cand < M)
        cand_c = cand.clamp(0, M - 1)
        same_note = (a_notes[cand_c] == a_notes[mp_safe].unsqueeze(1))
        same_deck = (a_decks[cand_c] == a_decks[mp_safe].unsqueeze(1))
        gap_f = (torch.log1p(offs.float()) / math.log(1.0 + W)).expand(Qb, W)
        day_f = torch.log1p((a_days[cand_c] - a_days[mp_safe].unsqueeze(1)).clamp(min=0.0)) / 5.0
    elif arm_name == "retrieval_w64":
        W = 64
        offs = torch.arange(1, W + 1, device=device, dtype=torch.long).unsqueeze(0)
        cand = mn_safe.unsqueeze(1) - offs
        # Strictly after m_prev and strictly before m_next!
        mask = has_prev.unsqueeze(1) & (cand > m_prev.unsqueeze(1)) & (cand >= 0)
        cand_c = cand.clamp(0, M - 1)
        same_note = (a_notes[cand_c] == a_notes[mn_safe].unsqueeze(1))
        same_deck = (a_decks[cand_c] == a_decks[mn_safe].unsqueeze(1))
        gap_f = (torch.log1p(offs.float()) / math.log(1.0 + W)).expand(Qb, W)
        day_f = torch.log1p((a_days[mn_safe].unsqueeze(1) - a_days[cand_c]).clamp(min=0.0)) / 5.0
    else:
        raise ValueError(arm_name)

    pf = torch.stack([gap_f, day_f, same_note.float(), same_deck.float()], dim=-1)
    pf = pf * mask.unsqueeze(-1).float()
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

    # Gap-bin breakdown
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
    ap.add_argument("--lambda-idx", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = load_sm130io(Path(args.ckpt), device="cuda")
    pools = load_pools()

    # Build 7 matched arms + calibrated WriteIndexers for the 4 consolidation arms
    arms = {
        name: CleanWindowArm(d_model=64, d_attn=64, pair_dim=4, mean_pool=(name == "meanpool_w64")).cuda()
        for name in ARM_NAMES
    }
    indexers = {
        name: WriteIndexer(d_model=64, hidden=64, pair_dim=4, logit_cap=4.0).cuda()
        for name in ("consolidation_w64", "consolidation_w256", "consolidation_xnote_w64", "note_consol_xnote_w64")
    }
    opts = {}
    for name in ARM_NAMES:
        ps = list(arms[name].parameters()) + (list(indexers[name].parameters()) if name in indexers else [])
        opts[name] = torch.optim.AdamW(ps, lr=args.lr, weight_decay=1e-4)

    train_users = list(pools["screen_train"])
    if args.train_limit > 0:
        train_users = train_users[: args.train_limit]
    eval_users = list(pools[args.eval_pool])
    if args.eval_limit > 0:
        eval_users = eval_users[: args.eval_limit]

    rng_py = random.Random(args.seed)
    gen_gpu = torch.Generator(device="cuda").manual_seed(args.seed + 999)
    ctx = mp.get_context("spawn")

    # ---- PHASE 1: TRAIN ALL 7 ARMS IN PARALLEL ON UNBROKEN WHOLE-HISTORY h_canon ----
    t0 = time.perf_counter()
    tot_users_done = 0
    tot_raw = 0
    tot_steps = 0
    est_users = len(train_users) * args.epochs
    print(
        f"[EXP-006 Train] {len(train_users)} unbroken users x {args.epochs} ep | {len(ARM_NAMES)} arms | "
        f"group_users={args.group_users} steps/grp={args.steps_per_group} max_q/user={args.max_train_q_per_user}",
        flush=True,
    )

    last_diags = {}

    def _run_group(group_buf: list[dict], lr_now: float):
        nonlocal tot_steps, last_diags
        if not group_buf:
            return
        for opt in opts.values():
            for pg in opt.param_groups:
                pg["lr"] = lr_now

        n_steps_g = max(1, args.steps_per_group)
        for s_i in range(n_steps_g):
            # Collect each user's slice for this step (equal per-user weight!)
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
            for name in ARM_NAMES:
                opt = opts[name]
                opt.zero_grad(set_to_none=True)
                ce_acc = 0.0
                kl_acc = 0.0
                diag_last = {}
                did_bwd = False
                for ud, q_idx in slices:
                    # Sub-chunk if a user's slice exceeds q_batch
                    n_q = q_idx.numel()
                    n_sub = max(1, (n_q + args.q_batch - 1) // args.q_batch)
                    w_scale = inv_u / n_sub
                    for sub_st in range(0, n_q, args.q_batch):
                        sub_idx = q_idx[sub_st : sub_st + args.q_batch]
                        hq = ud["h_qry_all"].index_select(0, sub_idx)
                        mp_q = ud["m_prev_all"].index_select(0, sub_idx)
                        mp_note_q = ud["m_prev_note_all"].index_select(0, sub_idx)
                        mn_q = ud["m_next_all"].index_select(0, sub_idx)
                        qr = ud["q_rating_all"].index_select(0, sub_idx)

                        w_idx, w_mask, pf = build_arm_window_gpu(
                            name, mp_q, mp_note_q, mn_q, ud["a_notes"], ud["a_decks"], ud["a_days"], gen_gpu
                        )
                        idx_mod = indexers.get(name)
                        anchor_q = mp_note_q if name == "note_consol_xnote_w64" else mp_q
                        dh, l_idx, diag = arms[name](
                            hq, ud["h_ans"], w_idx, w_mask, pf, indexer=idx_mod, m_prev=anchor_q.clamp(min=0)
                        )
                        logits = instant_head_logits(model, (hq + dh).to(torch.bfloat16))
                        ce = F.cross_entropy(logits.float(), qr, reduction="mean")
                        loss = (ce + args.lambda_idx * l_idx) * w_scale
                        if loss.requires_grad:
                            loss.backward()
                            did_bwd = True
                        ce_acc += ce.item() * w_scale
                        kl_acc += l_idx.item() * w_scale
                        diag_last = diag
                if did_bwd:
                    ps = [p for pg in opt.param_groups for p in pg["params"]]
                    torch.nn.utils.clip_grad_norm_(ps, 1.0)
                    opt.step()
                last_diags[name] = (ce_acc, kl_acc, diag_last)
            tot_steps += 1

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
                batch = batch_cpu.to("cuda")
                del batch_cpu

                # Single unbroken whole-history forward pass through frozen sm130io!
                with torch.no_grad():
                    h_canon, _ = forward_variant_with_hidden(model, batch)
                    h_ans = h_canon.index_select(0, md["ans_rows"].to("cuda")).float()
                    all_qry_rows = md["all_qry_rows"].to("cuda")
                    h_qry_all = h_canon.index_select(0, all_qry_rows).float()
                    del h_canon, batch
                    if md["n_raw"] > 200000:
                        torch.cuda.empty_cache()

                Q_tot = all_qry_rows.numel()
                if Q_tot == 0:
                    continue
                if args.max_train_q_per_user > 0 and Q_tot > args.max_train_q_per_user:
                    perm = torch.randperm(Q_tot, device="cuda", generator=gen_gpu)[: args.max_train_q_per_user]
                else:
                    perm = torch.randperm(Q_tot, device="cuda", generator=gen_gpu)

                group_buf.append({
                    "h_ans": h_ans,
                    "h_qry_all": h_qry_all,
                    "a_notes": md["a_notes"].to("cuda"),
                    "a_decks": md["a_decks"].to("cuda"),
                    "a_days": md["a_days"].to("cuda"),
                    "m_prev_all": md["m_prev"].to("cuda"),
                    "m_prev_note_all": md["m_prev_note"].to("cuda"),
                    "m_next_all": md["m_next"].to("cuda"),
                    "q_rating_all": md["q_rating"].to("cuda"),
                    "perm": perm,
                })
                tot_users_done += 1
                tot_raw += md["n_raw"]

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
                    if last_diags:
                        dt = time.perf_counter() - t0
                        c64 = last_diags["consolidation_w64"]
                        c256 = last_diags["consolidation_w256"]
                        nc64 = last_diags["note_consol_xnote_w64"]
                        r64 = last_diags["retrieval_w64"]
                        prog = tot_users_done / max(est_users, 1)
                        lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))
                        print(
                            f"  [Train {tot_users_done}/{est_users} users | {tot_steps} steps | {tot_raw/dt:,.0f} rev/s | lr={lr_now:.2e}] "
                            f"c64: null={c64[2]['null_alpha']:.2f} R@3={c64[2]['recall_at_3']:.2f} g={c64[2]['g_top3_med']:.2f} | "
                            f"nc64: null={nc64[2]['null_alpha']:.2f} R@3={nc64[2]['recall_at_3']:.2f} g={nc64[2]['g_top3_med']:.2f} | "
                            f"c256: null={c256[2]['null_alpha']:.2f} | ret64: null={r64[2]['null_alpha']:.2f}",
                            flush=True,
                        )
        if group_buf:
            prog = tot_users_done / max(est_users, 1)
            lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))
            _run_group(group_buf, lr_now)
            group_buf.clear()

    train_secs = time.perf_counter() - t0
    torch.save(
        {
            "arms": {k: v.state_dict() for k, v in arms.items()},
            "indexers": {k: v.state_dict() for k, v in indexers.items()},
            "args": vars(args),
        },
        out_dir / "exp006_arms.pth",
    )

    # ---- PHASE 2: EVALUATE BASELINE + ALL 7 ARMS ON 100% WHOLE-HISTORY UNBROKEN eval_464 ----
    print(f"\n[EXP-006 Eval] Scoring Baseline + all {len(ARM_NAMES)} arms on {len(eval_users)} UNBROKEN whole-history users...", flush=True)
    for m in list(arms.values()) + list(indexers.values()):
        m.eval()

    all_rows = {"base": []}
    for name in ARM_NAMES:
        all_rows[name] = []

    t_ev = time.perf_counter()
    ev_raw = 0
    eval_jobs = [(u, 0, args.seed) for u in eval_users]  # max_reviews=0 -> 100% FULL HISTORY!

    with torch.no_grad(), ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        for i, item in enumerate(prefetch_map(pool, _worker_load_whole_user, eval_jobs, depth=args.workers)):
            if item is None:
                continue
            batch_cpu, md = item
            uid = md["uid"]
            ev_raw += md["n_raw"]
            batch = batch_cpu.to("cuda")
            del batch_cpu

            h_canon, _ = forward_variant_with_hidden(model, batch)
            h_ans = h_canon.index_select(0, md["ans_rows"].to("cuda")).float()
            all_qry_rows = md["all_qry_rows"].to("cuda")
            h_qry_all = h_canon.index_select(0, all_qry_rows).float()
            del h_canon, batch
            if md["n_raw"] > 200000:
                torch.cuda.empty_cache()

            a_notes = md["a_notes"].to("cuda")
            a_decks = md["a_decks"].to("cuda")
            a_days = md["a_days"].to("cuda")
            m_prev_all = md["m_prev"].to("cuda")
            m_prev_note_all = md["m_prev_note"].to("cuda")
            m_next_all = md["m_next"].to("cuda")
            q_rating_all = md["q_rating"].to("cuda")
            q_y_all = md["q_y"].to("cuda")
            Q_tot = all_qry_rows.numel()
            gaps_all = torch.where(m_prev_all >= 0, m_next_all - m_prev_all, torch.zeros_like(m_next_all))

            # Accumulators for base + 7 arms
            keys = ["base"] + ARM_NAMES
            acc = {
                k: {
                    "bce": 0.0, "ce": 0.0, "probs": [], "null_sum": 0.0, "r3_sum": 0.0, "g_sum": 0.0, "n_b": 0,
                    "gaps": {gname: {"n": 0, "bce": 0.0} for gname, _, _ in GAP_BINS},
                }
                for k in keys
            }
            ys_np = q_y_all.cpu().numpy()

            for q_st in range(0, Q_tot, args.q_batch):
                q_ed = min(Q_tot, q_st + args.q_batch)
                hq = h_qry_all[q_st:q_ed]
                mp_q = m_prev_all[q_st:q_ed]
                mp_note_q = m_prev_note_all[q_st:q_ed]
                mn_q = m_next_all[q_st:q_ed]
                qr = q_rating_all[q_st:q_ed]
                qy = q_y_all[q_st:q_ed]
                gq = gaps_all[q_st:q_ed]

                def _record(k_name, logits_q, diag=None):
                    lf = logits_q.float()
                    ce_s = F.cross_entropy(lf, qr, reduction="sum").item()
                    pr = torch.clamp(1.0 - F.softmax(lf, dim=-1)[:, 0], min=1e-5, max=1.0 - 1e-5)
                    bce_vec = F.binary_cross_entropy(pr, qy, reduction="none")
                    acc[k_name]["ce"] += ce_s
                    acc[k_name]["bce"] += bce_vec.sum().item()
                    acc[k_name]["probs"].append(pr.cpu().numpy())
                    for gname, lo, hi in GAP_BINS:
                        gm = (gq >= lo) & (gq < hi)
                        gn = int(gm.sum().item())
                        if gn > 0:
                            acc[k_name]["gaps"][gname]["n"] += gn
                            acc[k_name]["gaps"][gname]["bce"] += bce_vec[gm].sum().item()
                    if diag:
                        acc[k_name]["null_sum"] += diag.get("null_alpha", 0.0) * (q_ed - q_st)
                        acc[k_name]["r3_sum"] += diag.get("recall_at_3", 0.0) * (q_ed - q_st)
                        acc[k_name]["g_sum"] += diag.get("g_top3_med", 0.0) * (q_ed - q_st)
                        acc[k_name]["n_b"] += (q_ed - q_st)

                # Base
                _record("base", instant_head_logits(model, hq.to(torch.bfloat16)))
                # 7 Arms
                for name in ARM_NAMES:
                    w_idx, w_mask, pf = build_arm_window_gpu(name, mp_q, mp_note_q, mn_q, a_notes, a_decks, a_days, gen_gpu)
                    anchor_q = mp_note_q if name == "note_consol_xnote_w64" else mp_q
                    dh, _, diag = arms[name](hq, h_ans, w_idx, w_mask, pf, indexer=indexers.get(name), m_prev=anchor_q.clamp(min=0))
                    _record(name, instant_head_logits(model, (hq + dh).to(torch.bfloat16)), diag=diag)

            for k in keys:
                yp = np.concatenate(acc[k]["probs"]) if Q_tot > 0 else np.empty(0)
                auc_v = float(roc_auc_score(ys_np, yp)) if (Q_tot > 0 and ys_np.min() < ys_np.max()) else None
                nb = max(acc[k]["n_b"], 1)
                all_rows[k].append({
                    "user_id": uid,
                    "raw_reviews": md["n_raw"],
                    "n_imm": Q_tot,
                    "bce_sum": acc[k]["bce"],
                    "ce_sum": acc[k]["ce"],
                    "auc": auc_v,
                    "null_alpha": acc[k]["null_sum"] / nb,
                    "recall_at_3": acc[k]["r3_sum"] / nb,
                    "g_top3_med": acc[k]["g_sum"] / nb,
                    "gaps": acc[k]["gaps"],
                })

            if (i + 1) % 100 == 0 or (i + 1) == len(eval_users):
                dt = time.perf_counter() - t_ev
                b_rw = sum(r["bce_sum"] for r in all_rows["base"]) / sum(r["n_imm"] for r in all_rows["base"])
                c64_rw = sum(r["bce_sum"] for r in all_rows["consolidation_w64"]) / sum(r["n_imm"] for r in all_rows["consolidation_w64"])
                r64_rw = sum(r["bce_sum"] for r in all_rows["retrieval_w64"]) / sum(r["n_imm"] for r in all_rows["retrieval_w64"])
                print(
                    f"  [Eval {i+1}/{len(eval_users)} | {ev_raw/dt:,.0f} rev/s] "
                    f"base={b_rw:.6f} | c64={(c64_rw-b_rw)/b_rw*100:+.4f}% | ret64={(r64_rw-b_rw)/b_rw*100:+.4f}%",
                    flush=True,
                )

    # Save per_user JSONLs and paired bootstrap summary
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
    print(f"\n================ EXP-006 WHOLE-HISTORY UNBROKEN {len(ARM_NAMES)}-ARM RESULTS ================")
    print(f"BASE (UNBROKEN FULL-HISTORY, {base_summary['n_users']} users, {base_tot_n:,} labels): "
          f"rw_BCE={base_summary['rw_instant_bce']:.6f} | ua_BCE={base_summary['ua_instant_bce']:.6f} | "
          f"rw_CE={base_summary['rw_instant_4cls_ce']:.6f} | AUC={base_summary['ua_instant_auc']:.5f}")
    for name in ARM_NAMES:
        cmp = paired_bootstrap(all_rows[name], base_rows)
        cmp["mean_null_alpha"] = float(np.mean([r["null_alpha"] for r in all_rows[name]]))
        cmp["mean_recall_at_3"] = float(np.mean([r["recall_at_3"] for r in all_rows[name]]))
        cmp["mean_g_top3_med"] = float(np.mean([r["g_top3_med"] for r in all_rows[name]]))
        comparisons[name] = cmp
        g_str = " ".join(f"{gk}:{gv['delta_pct']:+.3f}%" for gk, gv in cmp["by_intervening_gap"].items())
        print(
            f"  {name:24s} | rw_BCE={cmp['rw_bce_pct']:+.4f}% CI=[{cmp['rw_bce_ci95'][0]:+.4f},{cmp['rw_bce_ci95'][1]:+.4f}] | "
            f"ua_BCE={cmp['ua_bce_pct']:+.4f}% | rw_CE={cmp['rw_ce_pct']:+.4f}% | AUC={cmp['ua_auc_delta']:+.5f} | "
            f"wins={cmp['wins']} | null={cmp['mean_null_alpha']:.3f} R@3={cmp['mean_recall_at_3']:.3f} g={cmp['mean_g_top3_med']:.3f}"
        )
        print(f"    gaps: {g_str}")

    head_to_head_pairs = [
        ("consolidation_w64", "meanpool_w64"),
        ("consolidation_w64", "shuffled_b_w64"),
        ("consolidation_w256", "meanpool_w64"),
        ("consolidation_w256", "consolidation_w64"),
        ("consolidation_xnote_w64", "shuffled_b_w64"),
        ("note_consol_xnote_w64", "consolidation_xnote_w64"),
        ("retrieval_w64", "consolidation_w64"),
    ]
    head_to_head = {}
    print("\n--- Head-to-Head Paired Contrasts (arm vs control) ---")
    for a_name, c_name in head_to_head_pairs:
        h2h = paired_bootstrap(all_rows[a_name], all_rows[c_name])
        head_to_head[f"{a_name}_vs_{c_name}"] = h2h
        print(
            f"  {a_name:24s} vs {c_name:24s} | rw_BCE={h2h['rw_bce_pct']:+.4f}% CI=[{h2h['rw_bce_ci95'][0]:+.4f},{h2h['rw_bce_ci95'][1]:+.4f}] | "
            f"ua_BCE={h2h['ua_bce_pct']:+.4f}% | AUC={h2h['ua_auc_delta']:+.5f} | wins={h2h['wins']}"
        )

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
