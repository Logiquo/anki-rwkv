#!/usr/bin/env python3
"""EXP-008: Unfrozen Co-Training of Top-Down Card Memory Architectures on Zero-Cold-Start Unbroken Histories.

Directly tests whether unfrozen co-training recovers the large top-down card memory gain exposed by EXP-007b
(where 100% of long-gap flushing gain came specifically from saving post-(preset:0+user:0) context into Card A's
private state, and upstream SM113 vs SM115 showed co-trained card:1 is worth ~0.186% Instant LogLoss).

Supports 4 architectures + multi-seed control via `--arm`:
  - arm0_ctl              : Exact stock w64-c1-d2p1u1 (1,055 B state) unfrozen matched control (run seed A & seed B)
  - arm2_snapshot_16b     : +16 B/card int8 (+1.5% state), 100% acyclic 1-pass deployable top-down snapshot:
                            z_A = tanh(W_down(LN(h_sup(t_A)))) in [-1, 1]^16 persisted per card, injected
                            strictly causally via zero-init residual MLP right BEFORE deck:1 (step 5).
                            Evaluated in BOTH fp32 AND simulated int8 s8 quantization (`round(z*127)/127`)!
  - arm3_native_c2_card1  : Native w64-c2-d2p1u1 (+1,024 B/card, 204,782 params): inserts card:1 (strip_cmix=True,
                            reusing v0 from card:0, zero-init W_o) after user:0 and before deck:1.
  - arm1_self_replace_0b  : +0 B/card (zero extra persisted bytes!), RWKV-7 Delta-Rule Self-Replace into card:0:
                            w_eff=1, kd_eff=k_hat, a_eff=g*a_raw, k_eff=k_hat*a_eff, v_eff=v_raw, trained with
                            Picard K=3 fixed-point iterations (2 no_grad + 1 grad) and audited at K=1,2,3 on eval!

Two-Phase Unfrozen Recipe (Claude Code reviewed, exact FP32 master weights + BF16 compute):
  - Phase A (`phase_a_users`, default 500 users = 250 steps): trunk FROZEN; train ONLY new modules (`lr_new=1e-3`)
    + Instant head (`lr_head=2e-4`) with 5% linear warmup.
  - Phase B (`epochs=1` over all 2,000 screen_train users = 1,000 steps): UNFREEZE FULL TRUNK with AdamW
    (`lr_trunk=7e-5`, 50-step linear warmup -> cosine decay strictly to 0; `lr_new: 5e-4 -> 0`; `lr_head: 1.5e-4 -> 0`).
  - Training uses unbroken start=0 histories up to `--max-train-reviews 163840` (zero cold-start resets!).
  - Evaluation uses 100% FULL UNBROKEN HISTORIES on all 464 unseen `eval_464` users (`27,867,663` labels).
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


def _worker_load_user(job):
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
    _, inv_c = np.unique(raw_cards, return_inverse=True)
    n_c = int(inv_c.max()) + 1

    # Strictly causal previous answer ROW index for EVERY canonical row r in 0..n_rows-1!
    # For any review k of card c, both its query row (r_q) and answer row (r_a) get prev_ans_row = answer row of review k-1!
    # Updating last_ans_row ONLY AFTER recording row r guarantees r NEVER sees itself (100% causal!).
    last_ans_row = np.full(n_c, -1, dtype=np.int64)
    prev_ans_row = np.full(n_rows, -1, dtype=np.int64)
    for r in range(n_rows):
        c = inv_c[r]
        prev_ans_row[r] = last_ans_row[c]
        if not is_query[r]:
            last_ans_row[c] = r

    ans_rows = np.nonzero(~is_query)[0].astype(np.int64)
    M = len(ans_rows)
    a_cards = inv_c[ans_rows].astype(np.int64)

    # Previous answer INDEX (0..M-1) per answer for gap-bin eval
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
        "real_card_uid": torch.from_numpy(inv_c.astype(np.int64)),
        "ans_rows": torch.from_numpy(ans_rows),
        "ans_card_uid": torch.from_numpy(a_cards),
        "prev_ans_row": torch.from_numpy(prev_ans_row),
        "all_qry_rows": torch.from_numpy(all_qry_rows),
        "gaps_qry": torch.from_numpy(gaps_qry),
        "q_rating": torch.from_numpy(np.clip(gl[all_qry_rows, 3] - 1, 0, 3).astype(np.int64)),
        "q_y": torch.from_numpy(gl[all_qry_rows, 2].astype(np.float32)),
    }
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
    """Re-anchor PreparedBatch.sub_gather to canonical indices (exact match to VariantSrsRWKV._interleaved_streams)."""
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


class Snapshot16BModule(nn.Module):
    """+16 B/card int8 top-down snapshot module: 100% acyclic, 1-pass parallel, exact zero-init identity."""

    def __init__(self, d_model: int = 64, snap_dim: int = 16, hidden: int = 96):
        super().__init__()
        self.d_model = d_model
        self.snap_dim = snap_dim
        self.norm_write = nn.LayerNorm(d_model)
        self.W_down = nn.Linear(d_model, snap_dim, bias=True)
        self.norm_read = nn.LayerNorm(d_model)
        self.W_fuse = nn.Linear(d_model + snap_dim, hidden, bias=True)
        self.W_up = nn.Linear(hidden, d_model, bias=False)
        nn.init.zeros_(self.W_up.weight)

    def forward(
        self,
        h_sup: torch.Tensor,          # [N_canon, D] post-user:0 hidden
        prev_ans_row: torch.Tensor,   # [N_canon] long (-1 if first review of card)
        quantize_s8: bool = False,
    ) -> torch.Tensor:
        z_all = torch.tanh(self.W_down(self.norm_write(h_sup.float())))  # [N_canon, 16] in [-1, 1]
        if quantize_s8:
            z_all = torch.round(z_all * 127.0) / 127.0
        has_prev = (prev_ans_row >= 0).float().unsqueeze(-1)
        z_prev = z_all.index_select(0, prev_ans_row.clamp(min=0)) * has_prev
        h_n = self.norm_read(h_sup.float())
        delta = self.W_up(F.silu(self.W_fuse(torch.cat([h_n, z_prev], dim=-1)))) * has_prev
        return h_sup + delta.to(h_sup.dtype)


class SelfReplaceWriter0B(nn.Module):
    """+0 B/card RWKV-7 Delta-Rule Self-Replace writer into card:0:
        w_eff = 1.0
        a_eff = g * a_raw
        kd_eff = k_hat
        k_eff = k_hat * a_eff
        v_eff = v_raw
    Guarantees S_new = S + a_eff * (v_raw - S k_hat) k_hat^T: exact identity at g=0, self-overwriting along k_hat!
    """

    def __init__(self, d_model: int = 64, n_heads: int = 4, head_dim: int = 16, hidden: int = 96):
        super().__init__()
        self.H = n_heads
        self.K = head_dim
        C = n_heads * head_dim
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.W_k = nn.Linear(hidden, C)
        self.W_v = nn.Linear(hidden, C)
        self.W_v_scale = nn.Linear(hidden, n_heads)
        self.W_a = nn.Linear(hidden, C)
        self.W_g = nn.Linear(hidden, 1)

        # Careful small-but-nonzero init: tiny initial perturbation with nonzero dL/dg and dL/dW from step 0!
        nn.init.normal_(self.W_v.weight, std=0.05)
        nn.init.zeros_(self.W_v.bias)
        nn.init.zeros_(self.W_v_scale.weight)
        nn.init.constant_(self.W_v_scale.bias, -3.0)   # sigmoid(-3) ~ 0.047
        nn.init.zeros_(self.W_a.weight)
        nn.init.constant_(self.W_a.bias, -2.0)         # sigmoid(-2) ~ 0.119
        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, -3.0)         # sigmoid(-3) ~ 0.047 -> a_eff ~ 0.0056 at init!

    def forward(self, h_ans: torch.Tensor, force_zero_gate: bool = False):
        M = h_ans.size(0)
        H, K = self.H, self.K
        if M == 0:
            z = h_ans.new_empty((0, H, K), dtype=torch.float32)
            return z, z, z, z, z, z, h_ans.new_tensor(0.0)
        h = F.silu(self.fc1(self.norm(h_ans.float())))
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


def build_arm_models(arm_name: str, ckpt_path: Path, device="cuda"):
    """Build (master_fp32_trunk, compute_bf16_trunk, extra_fp32_module, new_param_names)."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if arm_name == "arm3_native_c2_card1":
        # Native w64-c2-d2p1u1 (204,782 params): loads all sm130io weights cleanly, leaves rwkv_modules.0.blocks.1.* fresh!
        master = variants.build("w64-c2-d2p1u1").to(device)
        missing, unexpected = master.load_state_dict(sd, strict=False)
        assert not unexpected, f"Unexpected keys: {unexpected}"
        assert all(k.startswith("rwkv_modules.0.blocks.1.") for k in missing), f"Bad missing keys: {missing}"
        # Stock RWKV7TimeMixer has W_o.weight = 0 -> exact 0.00e+00 init parity AND nonzero dL/dW_o at step 0!
        model = variants.build("w64-c2-d2p1u1").to(device).selective_cast(torch.bfloat16)
        model.copy_downcast_(master, dtype=torch.bfloat16)
        new_trunk_names = set(missing)
        extra_mod = None
    else:
        master = variants.build("w64-c1-d2p1u1").to(device)
        master.load_state_dict(sd, strict=True)
        model = variants.build("w64-c1-d2p1u1").to(device).selective_cast(torch.bfloat16)
        model.copy_downcast_(master, dtype=torch.bfloat16)
        new_trunk_names = set()
        if arm_name == "arm2_snapshot_16b":
            extra_mod = Snapshot16BModule(64, 16, 96).to(device)
        elif arm_name == "arm1_self_replace_0b":
            extra_mod = SelfReplaceWriter0B(64, 4, 16, 96).to(device)
        elif arm_name == "arm0_ctl":
            extra_mod = None
        else:
            raise ValueError(f"Unknown arm: {arm_name}")
    master.curve_loss_weight = 0.0
    model.curve_loss_weight = 0.0
    return master, model, extra_mod, new_trunk_names


def forward_arm_logits(
    arm_name: str,
    model,
    extra_mod,
    batch,
    meta: dict,
    quantize_s8: bool = False,
    picard_k: int = 3,
    force_zero_gate: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Run forward pass for any EXP-008 arm, returning (p_logits [B, T, 4], diag_dict)."""
    device = batch.start.device
    batch_start = batch.start
    if model.zero_features_on:
        batch_start = batch_start.index_fill(
            -1, torch.tensor(model.zero_features, dtype=torch.long, device=device), 0.0
        )

    if arm_name in ("arm0_ctl", "arm3_native_c2_card1"):
        x = model.features2card(batch_start)
        x = model._interleaved_streams(x, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects, batch.skips)
        logits = instant_head_logits(model, x.view(batch.num_data, -1, model.d_model))
        return logits, {}

    x0 = model.features2card(batch_start)
    n_canon, D = x0.shape
    fg, fs, fp, ft = reanchor_stream_maps(batch, n_canon, device)

    if arm_name == "arm2_snapshot_16b":
        # Run steps 0..4 (card:0 -> deck:0 -> note:0 -> preset:0 -> user:0), inject 16B snapshot, then run step 5 (deck:1)!
        x = x0
        v0s = [[None] * len(splits) for splits in batch.sub_gather]
        n_steps = len(model.layer_steps)
        prev_ans_row = meta["prev_ans_row"].to(device)
        for step_idx, (i, layer) in enumerate(model.layer_steps):
            if step_idx == n_steps - 1:
                x = extra_mod(x, prev_ans_row, quantize_s8=quantize_s8)
            block = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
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
        logits = instant_head_logits(model, x.view(batch.num_data, -1, D))
        return logits, {}

    if arm_name == "arm1_self_replace_0b":
        # Picard fixed-point iteration: passes 0..(K-2) under no_grad, final pass K-1 with grad!
        ans_rows = meta["ans_rows"].to(device)
        ans_card_uid = meta["ans_card_uid"].to(device)
        real_card_uid = meta["real_card_uid"].to(device)
        real_canon = torch.arange(n_canon, device=device, dtype=torch.long)
        real_tkey = 2 * real_canon
        virt_tkey = 2 * ans_rows + 1
        num_cards = meta["n_cards"]
        max_tkey = 2 * n_canon

        def _one_pass(h_sup_prev: torch.Tensor | None, need_final: bool = True):
            card0_block = getattr(getattr(model.rwkv_modules, "0").blocks, "0")
            tm0 = card0_block.time_mixer
            H, K_dim = tm0.H, tm0.K

            if h_sup_prev is None:
                # Pass 0: standard 6-layer run with zero self-writes (skip deck:1 if not final pass)
                x = x0
                v0s = [[None] * len(splits) for splits in batch.sub_gather]
                h_sup_cur = None
                for step_idx, (i, layer) in enumerate(model.layer_steps):
                    block = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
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
                    if step_idx == len(model.layer_steps) - 2:
                        h_sup_cur = x
                        if not need_final:
                            return h_sup_cur, None, 0.0
                return h_sup_cur, x, 0.0

            # Interleaved card:0 pass with self-replace writes from h_sup_prev[ans_rows]
            h_ans_prev = h_sup_prev.index_select(0, ans_rows)
            vr, vk, vv, vw, va, vkd, a_mean = extra_mod(h_ans_prev, force_zero_gate=force_zero_gate)

            c_inputs = x0.index_select(0, fg[0]).split(fs[0])
            pre_cache = []
            r_sp, k_sp, v_sp, w_sp, a_sp, kd_sp, sk_sp = [], [], [], [], [], [], []
            for s_idx, x_split in enumerate(c_inputs):
                length = batch.sub_gather_lens[0][s_idx]
                x_in = x_split.view(-1, length, D)
                ts_bt = batch.time_shift_selects[0][s_idx].view(-1, length)
                sk_bt = batch.skips[0][s_idx].view(-1, length)
                r_b, k_b, v_b, w_b, a_b, kd_b, g_b, _ = _card0_pre_wkv(tm0, x_in, ts_bt)
                pre_cache.append((x_in, r_b, k_b, v_b, g_b, ts_bt, length))
                r_sp.append(r_b.reshape(-1, H, K_dim))
                k_sp.append(k_b.reshape(-1, H, K_dim))
                v_sp.append(v_b.reshape(-1, H, K_dim))
                w_sp.append(w_b.reshape(-1, H, K_dim))
                a_sp.append(a_b.reshape(-1, H, K_dim))
                kd_sp.append(kd_b.reshape(-1, H, K_dim))
                sk_sp.append(sk_bt.reshape(-1))

            pos0, tgt0 = fp[0], ft[0]

            def _to_real(sp_list, fill=0.0):
                flat = torch.cat(sp_list, dim=0)
                cb = torch.full((n_canon, H, K_dim), fill, dtype=flat.dtype, device=device)
                return cb.index_copy(0, tgt0, flat.index_select(0, pos0))

            real_r = _to_real(r_sp, 0.0)
            real_k = _to_real(k_sp, 0.0)
            real_v = _to_real(v_sp, 0.0)
            real_w = _to_real(w_sp, 1.0)
            real_a = _to_real(a_sp, 0.0)
            real_kd = _to_real(kd_sp, 0.0)
            real_skip = torch.ones(n_canon, dtype=torch.bool, device=device).index_copy(
                0, tgt0, torch.cat(sk_sp, dim=0).index_select(0, pos0)
            )

            real_wkv_out = run_interleaved_wkv_buckets(
                real_r, real_k, real_v, real_w, real_a, real_kd, real_skip,
                real_card_uid, real_tkey,
                vr, vk, vv, vw, va, vkd,
                ans_card_uid, virt_tkey,
                num_cards=num_cards, max_time_key=max_tkey,
            )

            bkt_wkv = real_wkv_out.index_select(0, fg[0]).split(fs[0])
            c_outputs = []
            for (x_in, r_b, k_b, v_b, g_b, ts_bt, length), wkv_sp in zip(pre_cache, bkt_wkv):
                x_tm = _card0_post_wkv(tm0, x_in, wkv_sp.view(-1, length, H, K_dim), r_b, k_b, v_b, g_b)
                if not getattr(card0_block, "cmix_stripped", False):
                    x_out = card0_block.dropout(card0_block.channel_mixer(x_tm, time_shift_select_BT=ts_bt))
                else:
                    x_out = x_tm
                c_outputs.append(x_out.reshape(-1, D))
            x = x0.index_copy(0, tgt0, torch.cat(c_outputs, dim=0).index_select(0, pos0))

            v0s = [[None] * len(splits) for splits in batch.sub_gather]
            h_sup_cur = None
            for step_idx, (i, layer) in enumerate(model.layer_steps[1:], start=1):
                block = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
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
                if step_idx == len(model.layer_steps) - 2:
                    h_sup_cur = x
                    if not need_final:
                        return h_sup_cur, None, float(a_mean.item())
            return h_sup_cur, x, float(a_mean.item())

        h_sup_k = None
        K_iter = max(1, picard_k)
        for p_idx in range(K_iter):
            is_last = (p_idx == K_iter - 1)
            if not is_last:
                with torch.no_grad():
                    h_sup_k, _, _ = _one_pass(h_sup_k, need_final=False)
            else:
                _, x_final, a_m = _one_pass(h_sup_k, need_final=True)
        logits = instant_head_logits(model, x_final.view(batch.num_data, -1, D))
        return logits, {"a_eff_mean": a_m}

    raise ValueError(arm_name)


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
    quantize_s8: bool = False,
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
    jobs = [(u, 0, seed) for u in eval_users]

    with torch.no_grad(), ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for i, item in enumerate(prefetch_map(pool, _worker_load_user, jobs, depth=workers)):
            if item is None:
                continue
            batch_cpu, md = item
            ev_raw += md["n_raw"]
            batch = batch_cpu.to("cuda")
            del batch_cpu

            logits, _ = forward_arm_logits(
                arm_name, model, extra_mod, batch, md,
                quantize_s8=quantize_s8, picard_k=picard_k,
            )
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
    """Comprehensive unit tests: init parity, causality, gradient flow across all 4 arms."""
    print("=== EXP-008 SELF-CHECKS ===")
    _, md_sample = _worker_load_user((1, 2000, 2025))
    b_cpu, md = _worker_load_user((1, 2000, 2025))
    b = b_cpu.to("cuda")

    _, m_base, _, _ = build_arm_models("arm0_ctl", ckpt_path)
    m_base.eval()
    with torch.no_grad():
        l_base, _ = forward_arm_logits("arm0_ctl", m_base, None, b, md)

    for arm_name in ("arm2_snapshot_16b", "arm3_native_c2_card1", "arm1_self_replace_0b"):
        master, model, extra, new_names = build_arm_models(arm_name, ckpt_path)
        model.eval()
        if extra is not None:
            extra.eval()
        with torch.no_grad():
            l_arm, _ = forward_arm_logits(
                arm_name, model, extra, b, md,
                picard_k=2, force_zero_gate=(arm_name == "arm1_self_replace_0b"),
            )
        diff = (l_arm.float() - l_base.float()).abs().max().item()
        print(f"  [Init Parity] {arm_name:22s}: max_logit_diff = {diff:.3e}")
        assert diff < 1e-5, f"Init parity failed for {arm_name}: {diff}"
        if arm_name == "arm1_self_replace_0b":
            with torch.no_grad():
                l_k1, _ = forward_arm_logits(arm_name, model, extra, b, md, picard_k=1)
            diff_k1 = (l_k1.float() - l_base.float()).abs().max().item()
            print(f"  [Init Parity] arm1_self_replace_0b(k1): max_logit_diff = {diff_k1:.3e}")
            assert diff_k1 < 1e-5, f"Init parity k1 failed: {diff_k1}"

        # Causality check for arm2_snapshot_16b: perturb last 100 rows -> rows before must have 0.00e+00 diff!
        if arm_name == "arm2_snapshot_16b":
            nn.init.normal_(extra.W_up.weight, std=0.1)
            with torch.no_grad():
                l1, _ = forward_arm_logits(arm_name, model, extra, b, md)
            b_pert = copy.deepcopy(b_cpu).to("cuda")
            cut = md["n_rows"] - 100
            b_pert.start[cut:] += 5.0
            with torch.no_grad():
                l2, _ = forward_arm_logits(arm_name, model, extra, b_pert, md)
            causal_diff = (l1.reshape(-1, 4)[:cut] - l2.reshape(-1, 4)[:cut]).abs().max().item()
            print(f"  [Causality]   arm2_snapshot_16b: prefix max_diff = {causal_diff:.3e}")
            assert causal_diff == 0.0, f"Causality violation: {causal_diff}"

        # Gradient flow check (unfrozen!)
        master, model, extra, new_names = build_arm_models(arm_name, ckpt_path)
        model.train()
        if extra is not None:
            extra.train()
        logits, diag = forward_arm_logits(arm_name, model, extra, b, md, picard_k=2)
        ce, _, _ = compute_instant_losses(logits, b.labels)
        ce.backward()
        copy_grads_to_master(master, model)
        user0_gn = sum(p.grad.norm().item()**2 for n, p in master.named_parameters() if "rwkv_modules.4." in n and p.grad is not None) ** 0.5
        card0_gn = sum(p.grad.norm().item()**2 for n, p in master.named_parameters() if "rwkv_modules.0.blocks.0." in n and p.grad is not None) ** 0.5
        if extra is not None:
            new_gn = sum(p.grad.norm().item()**2 for p in extra.parameters() if p.grad is not None) ** 0.5
        else:
            new_gn = sum(p.grad.norm().item()**2 for n, p in master.named_parameters() if n in new_names and p.grad is not None) ** 0.5
        print(f"  [Grad Flow]   {arm_name:22s}: new_gn={new_gn:.4e} | card0_gn={card0_gn:.4e} | user0_gn={user0_gn:.4e} | diag={diag}")
        assert new_gn > 0 and card0_gn > 0 and user0_gn > 0, f"Zero grad in {arm_name}!"
    print("=== ALL EXP-008 SELF-CHECKS PASSED ===\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["arm0_ctl", "arm2_snapshot_16b", "arm3_native_c2_card1", "arm1_self_replace_0b", "self_check"])
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--base-eval-jsonl", default="artifacts/cross-card-wb/exp006-clean-ceiling/eval_eval_464_base.jsonl")
    ap.add_argument("--ctl-eval-jsonl", default="")
    ap.add_argument("--phase-a-users", type=int, default=500)
    ap.add_argument("--phase-b-users", type=int, default=2000)
    ap.add_argument("--eval-pool", default="eval_464")
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--max-train-reviews", type=int, default=163840)
    ap.add_argument("--accum-users", type=int, default=2)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--lr-head", type=float, default=2e-4)
    ap.add_argument("--lr-trunk", type=float, default=7e-5)
    ap.add_argument("--picard-k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-only-ckpt", default="")
    args = ap.parse_args()

    if args.arm == "self_check":
        run_self_checks(Path(args.ckpt))
        return

    assert args.out, "--out required"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    pools = load_pools()

    master, model, extra_mod, new_trunk_names = build_arm_models(args.arm, Path(args.ckpt), device="cuda")

    if args.eval_only_ckpt:
        saved = torch.load(args.eval_only_ckpt, map_location="cuda", weights_only=False)
        master.load_state_dict(saved["master"], strict=True)
        model.copy_downcast_(master, dtype=torch.bfloat16)
        if extra_mod is not None and saved.get("extra_mod") is not None:
            extra_mod.load_state_dict(saved["extra_mod"], strict=True)
        train_secs = 0.0
        tot_raw = 0
        print(f"[EXP-008 EVAL-ONLY] Loaded {args.eval_only_ckpt} for arm={args.arm}", flush=True)
    else:
        # Separate master parameters into 3 clean groups: new_params, head_params, trunk_params
        head_prefixes = ("prehead_norm.", "head_p.", "p_linear.")
        new_params, head_params, trunk_params = [], [], []
        for n, p in master.named_parameters():
            if n in new_trunk_names:
                new_params.append(p)
            elif n.startswith(head_prefixes):
                head_params.append(p)
            else:
                trunk_params.append(p)
        if extra_mod is not None:
            new_params.extend(list(extra_mod.parameters()))

        param_groups = [
            {"name": "new", "params": new_params, "lr": args.lr_new, "weight_decay": 1e-4},
            {"name": "head", "params": head_params, "lr": args.lr_head, "weight_decay": 1e-4},
            {"name": "trunk", "params": trunk_params, "lr": 0.0, "weight_decay": 1e-4},
        ]
        # Filter empty group (e.g. arm0_ctl has no new_params)
        param_groups = [g for g in param_groups if len(g["params"]) > 0]
        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.99), eps=1e-8)

        # Build deterministic user order for Phase A (subset) + Phase B (full 2,000 screen_train)
        rng_py = random.Random(args.seed)
        all_train = list(pools["screen_train"])
        rng_py.shuffle(all_train)
        phase_a_list = all_train[: args.phase_a_users]
        phase_b_list = list(all_train[: args.phase_b_users])
        rng_py.shuffle(phase_b_list)
        total_users = len(phase_a_list) + len(phase_b_list)
        steps_a = max(1, (len(phase_a_list) + args.accum_users - 1) // args.accum_users)
        steps_b = max(1, (len(phase_b_list) + args.accum_users - 1) // args.accum_users)

        print(
            f"[EXP-008 {args.arm} | seed={args.seed}] Phase A: {len(phase_a_list)}u ({steps_a} steps, trunk FROZEN) | "
            f"Phase B: {len(phase_b_list)}u ({steps_b} steps, trunk UNFROZEN lr={args.lr_trunk:.1e}->0) | "
            f"max_rev={args.max_train_reviews:,} accum={args.accum_users}",
            flush=True,
        )

        def _set_phase_requires_grad(trunk_on: bool):
            for p in trunk_params:
                p.requires_grad_(trunk_on)
            for n, p in model.named_parameters():
                if (n not in new_trunk_names) and (not n.startswith(head_prefixes)):
                    p.requires_grad_(trunk_on)
                else:
                    p.requires_grad_(True)

        def _lr_schedule(step_i: int, in_phase_b: bool, step_in_phase: int):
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

        for phase_name, u_list, is_b in (("A", phase_a_list, False), ("B", phase_b_list, True)):
            if not u_list:
                continue
            _set_phase_requires_grad(trunk_on=is_b)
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
            jobs = [(u, args.max_train_reviews, args.seed + (10000 if is_b else 0)) for u in u_list]

            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
                for item in prefetch_map(pool, _worker_load_user, jobs, depth=args.workers):
                    if item is None:
                        continue
                    batch_cpu, md = item
                    batch = batch_cpu.to("cuda")
                    del batch_cpu

                    logits, diag = forward_arm_logits(args.arm, model, extra_mod, batch, md, picard_k=args.picard_k)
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

                    if md["n_raw"] > 100000:
                        torch.cuda.empty_cache()

                    if acc_cnt >= args.accum_users:
                        lr_n, lr_h, lr_t = _lr_schedule(tot_steps, is_b, step_in_phase)
                        for pg in opt.param_groups:
                            pg["lr"] = lr_n if pg["name"] == "new" else (lr_h if pg["name"] == "head" else lr_t)
                        all_p = [p for pg in opt.param_groups for p in pg["params"] if p.grad is not None]
                        gn = float(torch.nn.utils.clip_grad_norm_(all_p, 1.0).item()) if all_p else 0.0
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        model.copy_downcast_(master, dtype=torch.bfloat16)
                        tot_steps += 1
                        step_in_phase += 1
                        acc_cnt = 0

                    if tot_u % args.log_every == 0 or tot_u == total_users or (phase_name == "A" and tot_u == len(phase_a_list)):
                        dt = time.perf_counter() - t0
                        lr_n, lr_h, lr_t = _lr_schedule(tot_steps, is_b, step_in_phase)
                        ce_avg = ce_sum_log / max(ce_cnt_log, 1)
                        ce_sum_log, ce_cnt_log = 0.0, 0
                        print(
                            f"  [Ph-{phase_name} {tot_u}/{total_users}u | {tot_steps} steps | {tot_raw/dt:,.0f} rev/s | "
                            f"lr_t={lr_t:.1e} lr_n={lr_n:.1e}] CE={ce_avg:.4f} diag={last_diag}",
                            flush=True,
                        )

            if acc_cnt > 0:
                lr_n, lr_h, lr_t = _lr_schedule(tot_steps, is_b, step_in_phase)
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

    # ---- PHASE 2: 100% WHOLE-HISTORY UNBROKEN EVALUATION ON eval_464 ----
    eval_users = list(pools[args.eval_pool])
    if args.eval_limit > 0:
        eval_users = eval_users[: args.eval_limit]

    eval_modes = [("main", False, args.picard_k)]
    if args.arm == "arm2_snapshot_16b":
        eval_modes.append(("s8quant", True, args.picard_k))
    elif args.arm == "arm1_self_replace_0b":
        eval_modes = [("k1", False, 1), ("k2", False, 2), ("main_k3", False, 3), ("k4", False, 4)]

    base_rows = [json.loads(l) for l in Path(args.base_eval_jsonl).open()] if Path(args.base_eval_jsonl).exists() else None
    ctl_rows = [json.loads(l) for l in Path(args.ctl_eval_jsonl).open()] if (args.ctl_eval_jsonl and Path(args.ctl_eval_jsonl).exists()) else None

    results = {}
    t_ev = time.perf_counter()
    for mode_tag, q_s8, pk in eval_modes:
        print(f"\n[EXP-008 Eval {args.arm} ({mode_tag})] Scoring {len(eval_users)} UNBROKEN whole-history users...", flush=True)
        rows = evaluate_unbroken(
            args.arm, model, extra_mod, eval_users, args.workers, args.seed,
            quantize_s8=q_s8, picard_k=pk, tag=f"{args.arm}:{mode_tag}",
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
    (out_dir / f"summary_{args.arm}_s{args.seed}.json").write_text(json.dumps(summary, indent=2))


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
