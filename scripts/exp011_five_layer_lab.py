#!/usr/bin/env python3
"""EXP-011 & EXP-012: 5-Layer Symmetric Architecture (Removing `deck:1`, `w64-c1-d1p1u1`) +
Shared-Bottleneck Top-Down Delta-Rule Self-Replace Lab (Warm-Start Surgery & From-Scratch Muon+AdamW).

Core Hypothesis:
  Stock 6-layer Tiny (`w64-c1-d2p1u1`, 185,057 params) stacks a second deck layer `deck:1` (Step 5,
  19,725 params, ~18.4k MACs on EVERY query + update row) after `user:0` to carry high-level context
  back into the deck stream. Can we REMOVE `deck:1` completely -> strictly symmetric 5-layer
  `w64-c1-d1p1u1` (`card:0 -> deck:0 -> note:0 -> preset:0 -> user:0`, 165,332 params, -11% faster
  Query/What-If rows, -1 persisted deck state layer) and reinvest those ~19k params into a
  Shared-Bottleneck Top-Down Delta-Rule Self-Replace writer feeding `h_sup` (post-`user:0`) back
  into `card:0`, `deck:0`, and (optionally) `note:0` at `+0 B` card/note state?

Arms:
  - `d1_ctl`          : 5-layer `w64-c1-d1p1u1` (165,332 params, NO writeback)
  - `d2_ctl`          : 6-layer `w64-c1-d2p1u1` (185,057 params, NO writeback)
  - `d1_cd_shared36`  : 5-layer + Shared-Bottleneck B=36 (`card:0 + deck:0`, ~185,140 params = 6L param-matched!)
  - `d1_cdn_shared24` : 5-layer + Shared-Bottleneck B=24 (`card:0 + deck:0 + note:0`, ~183,780 params < 6L!)
  - `d1_cdn_full128`  : 5-layer + Full H=128 3-stream (`card:0 + deck:0 + note:0`, ~293,036 params ceiling)
  - `d2_cn_shared32`  : 6-layer + Shared-Bottleneck B=32 (`card:0 + note:0`, ~202,705 params, WB05 compression)
  - `d2_cdn_shared24` : 6-layer + Shared-Bottleneck B=24 (`card:0 + deck:0 + note:0`, ~203,505 params)

Supports BOTH:
  - `--init-mode warm`    : warm-start surgery from `sm130io` (Phase A head+norm+writer warmup -> Phase B joint)
  - `--init-mode scratch` : true fair random-init training using upstream hybrid `Muon + AdamW` + WSD
                            `one_minus_sin` schedule (matching `docs/EXPERTIUM_CATCH_UP.md` items 2 & 3!)
"""

from __future__ import annotations

import argparse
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

os.environ["EXPERTIUM_END_TO_START"] = "1"
os.environ["RWKV_NO_JIT"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

torch.multiprocessing.set_sharing_strategy("file_system")

from dataclasses import replace

from expertium import variants
from rwkv.data_processing import create_sample, get_rwkv_data
from rwkv.model.cross_card_writeback import (
    _card0_post_wkv,
    _card0_pre_wkv,
    compute_instant_losses,
    instant_head_logits,
    run_interleaved_wkv_buckets,
)
from rwkv.model.rwkv_ops import single_timestep
from rwkv.prepare_batch import prepare
from scripts.exp009_self_replace_lab import (
    DATA_PATH,
    DEFAULT_CKPT,
    GAP_BINS,
    SelfReplaceWriterV2,
    _reconstruct_stream_uids,
    load_pools,
    paired_bootstrap,
    prefetch_map,
    reanchor_stream_maps,
)
from scripts.verify_arm1_online_parity import _block_single_step

STREAM_NAME_TO_IDX = {"card": 0, "deck": 1, "note": 2}
STREAM_IDX_TO_NAME = {0: "card", 1: "deck", 2: "note"}

DECK_LAST_STEPS = [(0, 0), (2, 0), (3, 0), (4, 0), (1, 0)]  # card:0 -> note:0 -> preset:0 -> user:0 -> deck:0

ARM_SPECS = {
    "d1_ctl":                    {"arch": "w64-c1-d1p1u1", "streams": (),                         "kind": "none",   "B": 0,   "layer_steps": None,            "h_sup_step": 4},
    "d2_ctl":                    {"arch": "w64-c1-d2p1u1", "streams": (),                         "kind": "none",   "B": 0,   "layer_steps": None,            "h_sup_step": 4},
    "d1_cd_shared36":            {"arch": "w64-c1-d1p1u1", "streams": ("card", "deck"),           "kind": "shared", "B": 36,  "layer_steps": None,            "h_sup_step": 4},
    "d1_cdn_shared24":           {"arch": "w64-c1-d1p1u1", "streams": ("card", "deck", "note"),   "kind": "shared", "B": 24,  "layer_steps": None,            "h_sup_step": 4},
    "d1_cdn_shared24_r16cn":     {"arch": "w64-c1-d1p1u1", "streams": ("card", "deck", "note"),   "kind": "shared", "B": 24,  "layer_steps": None,            "h_sup_step": 4, "lora16_streams": ("card_id", "note_id")},
    "d1_cdn_full128":            {"arch": "w64-c1-d1p1u1", "streams": ("card", "deck", "note"),   "kind": "full",   "B": 128, "layer_steps": None,            "h_sup_step": 4},
    "d2_cn_shared32":            {"arch": "w64-c1-d2p1u1", "streams": ("card", "note"),           "kind": "shared", "B": 32,  "layer_steps": None,            "h_sup_step": 4},
    "d2_cdn_shared24":           {"arch": "w64-c1-d2p1u1", "streams": ("card", "deck", "note"),   "kind": "shared", "B": 24,  "layer_steps": None,            "h_sup_step": 4},
    "d1_deck_last_ctl":          {"arch": "w64-c1-d1p1u1", "streams": (),                         "kind": "none",   "B": 0,   "layer_steps": DECK_LAST_STEPS, "h_sup_step": 4},
    "d1_deck_last_cn_shared32":  {"arch": "w64-c1-d1p1u1", "streams": ("card", "note"),           "kind": "shared", "B": 32,  "layer_steps": DECK_LAST_STEPS, "h_sup_step": 4},
}


def git_provenance() -> dict:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"git_commit": sha, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": True}


class SharedBottleneckMultiStreamWriter(nn.Module):
    """Parameter-matched Shared-Bottleneck Top-Down Delta-Rule Self-Replace writer.

    For each target stream s in `streams` (subset of card/deck/note):
      h_s = SiLU(fc_sup(LN(h_sup)) + fc_delta(LN(h_sup - h_stream_s)) + bias_s)   [M, B]
    Then tiny per-stream heads map [M, B] -> (k_hat, v_eff, a_eff, g_head), giving an exact
    w_eff=1 RWKV-7 Delta-Rule rank-1 self-replace write into stream s's EXISTING state matrix (+0 B!).
    """

    def __init__(
        self,
        streams: tuple[str, ...],
        d_model: int = 64,
        n_heads: int = 4,
        head_dim: int = 16,
        bottleneck: int = 24,
    ):
        super().__init__()
        self.streams = tuple(streams)
        self.H = n_heads
        self.K = head_dim
        self.B = bottleneck
        C = n_heads * head_dim

        self.norm_sup = nn.LayerNorm(d_model)
        self.norm_delta = nn.LayerNorm(d_model)
        self.fc_sup = nn.Linear(d_model, bottleneck)
        self.fc_delta = nn.Linear(d_model, bottleneck, bias=False)

        self.stream_bias = nn.ParameterDict()
        self.heads = nn.ModuleDict()
        for s in self.streams:
            self.stream_bias[s] = nn.Parameter(torch.zeros(bottleneck))
            head = nn.ModuleDict({
                "W_k": nn.Linear(bottleneck, C),
                "W_v": nn.Linear(bottleneck, C),
                "W_v_scale": nn.Linear(bottleneck, n_heads),
                "W_a": nn.Linear(bottleneck, C),
                "W_g": nn.Linear(bottleneck, n_heads),
            })
            nn.init.normal_(head["W_v"].weight, std=0.08)
            nn.init.zeros_(head["W_v"].bias)
            nn.init.zeros_(head["W_v_scale"].weight)
            nn.init.constant_(head["W_v_scale"].bias, -1.0)
            nn.init.zeros_(head["W_a"].weight)
            nn.init.constant_(head["W_a"].bias, 0.0)
            nn.init.zeros_(head["W_g"].weight)
            # Slightly gentler init for shared parent streams (deck/note) than private card
            g_bias = -2.5 if s == "card" else -3.0
            nn.init.constant_(head["W_g"].bias, g_bias)
            self.heads[s] = head

    def encode_sup(self, h_sup_ans: torch.Tensor) -> torch.Tensor:
        return self.fc_sup(self.norm_sup(h_sup_ans.float()))

    def forward_stream(
        self,
        stream_name: str,
        h_sup_ans: torch.Tensor,
        h_stream_ans: torch.Tensor,
        sup_proj: torch.Tensor | None = None,
        force_zero_gate: bool = False,
    ):
        M = h_sup_ans.size(0)
        H, K = self.H, self.K
        if M == 0:
            z = h_sup_ans.new_empty((0, H, K), dtype=torch.float32)
            return z, z, z, z, z, z, h_sup_ans.new_tensor(0.0)

        h_s = h_sup_ans.float()
        if sup_proj is None:
            sup_proj = self.encode_sup(h_s)
        h_d = h_s - h_stream_ans.float()
        h = F.silu(sup_proj + self.fc_delta(self.norm_delta(h_d)) + self.stream_bias[stream_name])

        hd = self.heads[stream_name]
        k_hat = F.normalize(hd["W_k"](h).view(M, H, K), dim=-1, p=2.0)
        v_scale = torch.sigmoid(hd["W_v_scale"](h)).view(M, H, 1)
        v_eff = v_scale * F.normalize(hd["W_v"](h).view(M, H, K), dim=-1, p=2.0)
        a_raw = torch.sigmoid(hd["W_a"](h)).view(M, H, K)
        if force_zero_gate:
            g = torch.zeros((M, H, 1), device=h_s.device, dtype=torch.float32)
        else:
            g = torch.sigmoid(hd["W_g"](h)).view(M, H, 1)

        w_eff = torch.ones_like(k_hat)
        a_eff = g * a_raw
        kd_eff = k_hat
        k_eff = k_hat * a_eff
        r_eff = torch.zeros_like(k_hat)
        return r_eff, k_eff, v_eff, w_eff, a_eff, kd_eff, a_eff.detach().mean()


class FullMultiStreamWriterV2(nn.Module):
    """Unbottlenecked full-width (H=128) SelfReplaceWriterV2 per stream (capacity upper-bound)."""

    def __init__(self, streams: tuple[str, ...], d_model: int = 64, n_heads: int = 4, head_dim: int = 16, hidden: int = 128):
        super().__init__()
        self.streams = tuple(streams)
        self.writers = nn.ModuleDict()
        for s in self.streams:
            w = SelfReplaceWriterV2(d_model, n_heads, head_dim, hidden)
            if s != "card":
                nn.init.constant_(w.W_g.bias, -3.0)
            self.writers[s] = w

    def encode_sup(self, h_sup_ans: torch.Tensor):
        return None

    def forward_stream(
        self,
        stream_name: str,
        h_sup_ans: torch.Tensor,
        h_stream_ans: torch.Tensor,
        sup_proj=None,
        force_zero_gate: bool = False,
    ):
        return self.writers[stream_name](h_sup_ans, h_stream_ans, force_zero_gate=force_zero_gate)


def build_fade_d1_block(ckpt_path: Path, device: torch.device):
    """Build frozen pretrained 6L `deck:1` block (`rwkv_modules.1.blocks.1`) in BF16 for progressive fade-out."""
    raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m6_fp32 = variants.build("w64-c1-d2p1u1").float()
    m6_fp32.load_state_dict(raw_sd, strict=True)
    m6 = variants.build("w64-c1-d2p1u1").to(device).selective_cast(torch.bfloat16)
    m6.copy_downcast_(m6_fp32.to(device), dtype=torch.bfloat16)
    blk = m6.rwkv_modules[1].blocks[1]
    blk.eval()
    for p in blk.parameters():
        p.requires_grad_(False)
    return blk


def build_5l_arm(arm_name: str, init_mode: str, ckpt_path: Path, device: torch.device, seed: int = 2025):
    spec = ARM_SPECS[arm_name]
    vcfg = variants.variant(spec["arch"])
    lora16 = set(spec.get("lora16_streams", ()))
    if lora16:
        new_mods = [
            (sn, replace(sc, decay_lora=16, a_lora=16, gate_lora=16) if sn in lora16 else sc)
            for sn, sc in vcfg.base.modules
        ]
        vcfg = replace(vcfg, base=replace(vcfg.base, modules=new_mods))
    torch.manual_seed(seed)
    master = variants.build(vcfg).float()
    if init_mode in ("warm", "fade"):
        raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if spec["arch"] == "w64-c1-d2p1u1":
            master.load_state_dict(raw_sd, strict=True)
        else:
            # Drop only deck:1 (`rwkv_modules.1.blocks.1.*`); every other tensor MUST match 100%!
            cur_sd = master.state_dict()
            filtered = {k: v for k, v in raw_sd.items() if k in cur_sd}
            missing = set(cur_sd.keys()) - set(filtered.keys())
            dropped = set(raw_sd.keys()) - set(filtered.keys())
            assert not missing, f"Unexpected missing keys in warm-start 5L: {missing}"
            assert all(k.startswith("rwkv_modules.1.blocks.1.") for k in dropped), f"Unexpected dropped keys: {dropped}"
            master.load_state_dict(filtered, strict=True)
    elif init_mode == "scratch":
        pass  # Fresh seeded random init from variants.build!
    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    master = master.to(device)
    model = variants.build(vcfg).to(device).selective_cast(torch.bfloat16)
    if spec.get("layer_steps") is not None:
        master.layer_steps = list(spec["layer_steps"])
        model.layer_steps = list(spec["layer_steps"])
    model.copy_downcast_(master, dtype=torch.bfloat16)
    master.curve_loss_weight = 0.0
    model.curve_loss_weight = 0.0

    extra_mod = None
    if spec["kind"] == "shared":
        extra_mod = SharedBottleneckMultiStreamWriter(spec["streams"], bottleneck=spec["B"]).to(device)
    elif spec["kind"] == "full":
        extra_mod = FullMultiStreamWriterV2(spec["streams"], hidden=spec["B"]).to(device)
    return master, model, extra_mod


def _worker_load_user_5l(job):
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
        "real_card_uid": torch.from_numpy(inv_c),
        "real_deck_uid": torch.from_numpy(inv_d),
        "real_note_uid": torch.from_numpy(inv_n),
        "ans_rows": torch.from_numpy(ans_rows),
        "ans_card_uid": torch.from_numpy(a_cards),
        "ans_deck_uid": torch.from_numpy(a_decks),
        "ans_note_uid": torch.from_numpy(a_notes),
        "stream_uids": [torch.from_numpy(u) for u in stream_uids],
        "stream_counts": stream_counts,
        "is_query_np": is_query,
        "all_qry_rows": torch.from_numpy(all_qry_rows),
        "gaps_qry": torch.from_numpy(gaps_qry),
        "q_rating": torch.from_numpy(np.clip(gl[all_qry_rows, 3] - 1, 0, 3).astype(np.int64)),
        "q_y": torch.from_numpy(gl[all_qry_rows, 2].astype(np.float32)),
    }
    return batch, meta


def forward_5l_arm(
    arm_name: str,
    model,
    extra_mod,
    batch,
    meta: dict,
    picard_k: int = 3,
    unroll_grad_passes: int = 2,
    force_zero_gate: bool = False,
    fade_d1_blk=None,
    fade_alpha: float = 0.0,
):
    spec = ARM_SPECS[arm_name]
    target_streams = spec["streams"]
    device = batch.start.device
    batch_start = batch.start
    if model.zero_features_on:
        batch_start = batch_start.index_fill(
            -1, torch.tensor(model.zero_features, dtype=torch.long, device=device), 0.0
        )
    n_canon = batch_start.size(0)
    D = model.d_model
    fg, fs, fp, ft = reanchor_stream_maps(batch, n_canon, device)

    def _apply_fade_d1(x_in_canon, v0s_deck):
        if fade_d1_blk is None or fade_alpha <= 0.0:
            return x_in_canon
        outs_d1 = []
        for s_d1, xs_d1 in enumerate(x_in_canon.index_select(0, fg[1]).split(fs[1])):
            L_d1 = batch.sub_gather_lens[1][s_d1]
            xin_d1 = xs_d1.view(-1, L_d1, D)
            xo_d1, _ = fade_d1_blk.forward(
                xin_d1, v0s_deck[s_d1],
                batch.time_shift_selects[1][s_d1].view(-1, L_d1),
                batch.skips[1][s_d1].view(-1, L_d1),
            )
            outs_d1.append(xo_d1.reshape(-1, D))
        x_d1 = x_in_canon.index_copy(0, ft[1], torch.cat(outs_d1).index_select(0, fp[1]))
        if fade_alpha >= 1.0:
            return x_d1
        return x_in_canon + fade_alpha * (x_d1 - x_in_canon)

    # Pure control path (no writers at all)
    if not target_streams:
        x = model.features2card(batch_start)
        v0s = [[None] * len(splits) for splits in batch.sub_gather]
        for (i, layer) in model.layer_steps:
            blk = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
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
        x = _apply_fade_d1(x, v0s[1])
        return instant_head_logits(model, x.view(batch.num_data, -1, D)), {}

    ans_rows = meta["ans_rows"].to(device)
    real_uids = {
        "card": meta["real_card_uid"].to(device),
        "deck": meta["real_deck_uid"].to(device),
        "note": meta["real_note_uid"].to(device),
    }
    ans_uids = {
        "card": meta["ans_card_uid"].to(device),
        "deck": meta["ans_deck_uid"].to(device),
        "note": meta["ans_note_uid"].to(device),
    }
    num_ents = {"card": meta["n_cards"], "deck": meta["n_decks"], "note": meta["n_notes"]}
    real_tkey = 2 * torch.arange(n_canon, device=device, dtype=torch.long)
    virt_tkey = 2 * ans_rows + 1
    max_tkey = 2 * n_canon
    h_sup_step = spec.get("h_sup_step", 4)
    n_steps = len(model.layer_steps)
    assert 0 <= h_sup_step < n_steps, f"Invalid h_sup_step {h_sup_step} for {model.layer_steps}"

    def _run_layer0_with_writes(block, x_in_canon, stream_idx: int, sname: str, writes):
        """Exact layer-0 forward with optional interleaved virtual Delta-Rule writes.
        Also returns `v0_splits` so if `deck:1` exists in 6L mode, its value residual stays 100% intact!
        """
        tm = block.time_mixer
        H, K_dim = tm.H, tm.K
        c_inputs = x_in_canon.index_select(0, fg[stream_idx]).split(fs[stream_idx])
        pre_cache = []
        v0_splits = []
        r_sp, k_sp, v_sp, w_sp, a_sp, kd_sp, sk_sp = [], [], [], [], [], [], []
        for s_idx, x_split in enumerate(c_inputs):
            L = batch.sub_gather_lens[stream_idx][s_idx]
            x_in = x_split.view(-1, L, D)
            ts_bt = batch.time_shift_selects[stream_idx][s_idx].view(-1, L)
            sk_bt = batch.skips[stream_idx][s_idx].view(-1, L)
            rb, kb, vb, wb, ab, kdb, gb, v0_raw = _card0_pre_wkv(tm, x_in, ts_bt)
            pre_cache.append((x_in, rb, kb, vb, gb, ts_bt, L))
            v0_splits.append(v0_raw)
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
            return cb.index_copy(0, ft[stream_idx], flat.index_select(0, fp[stream_idx]))

        real_r, real_k, real_v = _to_real(r_sp), _to_real(k_sp), _to_real(v_sp)
        real_w, real_a, real_kd = _to_real(w_sp, 1.0), _to_real(a_sp), _to_real(kd_sp)
        real_skip = torch.ones(n_canon, dtype=torch.bool, device=device).index_copy(
            0, ft[stream_idx], torch.cat(sk_sp, 0).index_select(0, fp[stream_idx])
        )
        del r_sp, k_sp, v_sp, w_sp, a_sp, kd_sp, sk_sp
        vr, vk, vv, vw, va, vkd = writes
        real_wkv_out = run_interleaved_wkv_buckets(
            real_r, real_k, real_v, real_w, real_a, real_kd, real_skip,
            real_uids[sname], real_tkey,
            vr, vk, vv, vw, va, vkd, ans_uids[sname], virt_tkey,
            num_cards=num_ents[sname], max_time_key=max_tkey,
        )
        del real_r, real_k, real_v, real_w, real_a, real_kd, real_skip, vr, vk, vv, vw, va, vkd, writes
        bkt_wkv = real_wkv_out.index_select(0, fg[stream_idx]).split(fs[stream_idx])
        del real_wkv_out
        outs = []
        cm_stripped = getattr(block, "cmix_stripped", False)
        for (x_in, rb, kb, vb, gb, ts_bt, L), wsp in zip(pre_cache, bkt_wkv):
            x_tm = _card0_post_wkv(tm, x_in, wsp.view(-1, L, H, K_dim), rb, kb, vb, gb)
            x_out = x_tm if cm_stripped else block.channel_mixer(x_tm, time_shift_select_BT=ts_bt)
            outs.append(x_out.reshape(-1, D))
        return x_in_canon.index_copy(0, ft[stream_idx], torch.cat(outs, 0).index_select(0, fp[stream_idx])), v0_splits

    step_to_target = {
        step_idx: STREAM_IDX_TO_NAME[si]
        for step_idx, (si, li) in enumerate(model.layer_steps)
        if li == 0 and STREAM_IDX_TO_NAME.get(si) in target_streams
    }
    target_to_idx = {sname: idx_s for idx_s, sname in enumerate(target_streams)}

    def _one_pass(prev_tensors: tuple | None, need_final: bool):
        x = model.features2card(batch_start)
        v0s = [[None] * len(splits) for splits in batch.sub_gather]
        stats = {}
        hs_ans = sup_proj = None
        if prev_tensors is not None:
            hs_ans = prev_tensors[0].index_select(0, ans_rows)
            sup_proj = extra_mod.encode_sup(hs_ans)

        captured = {}
        h_sup_cur = None
        for step_idx, (i, layer) in enumerate(model.layer_steps):
            blk = getattr(getattr(model.rwkv_modules, str(i)).blocks, str(layer))
            sname = step_to_target.get(step_idx)
            if sname is not None and prev_tensors is not None:
                h_s_ans = prev_tensors[1 + target_to_idx[sname]].index_select(0, ans_rows)
                vr, vk, vv, vw, va, vkd, amean = extra_mod.forward_stream(
                    sname, hs_ans, h_s_ans, sup_proj=sup_proj, force_zero_gate=force_zero_gate
                )
                del h_s_ans
                stats[f"a_{sname}"] = float(amean.item())
                x, v0s[i] = _run_layer0_with_writes(blk, x, i, sname, (vr, vk, vv, vw, va, vkd))
                del vr, vk, vv, vw, va, vkd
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

            if step_idx in step_to_target:
                captured[step_to_target[step_idx]] = x
            if step_idx == h_sup_step:
                h_sup_cur = x
                if not need_final:
                    break
        if need_final:
            x = _apply_fade_d1(x, v0s[1])
        out_state = (h_sup_cur,) + tuple(captured[s] for s in target_streams)
        return out_state, (x if need_final else None), stats

    K_iter = max(1, picard_k)
    n_grad = min(K_iter, max(1, unroll_grad_passes)) if torch.is_grad_enabled() else 0
    grad_start = K_iter - n_grad

    prev_tensors = None
    x_final = None
    last_stats = {}
    for p in range(K_iter):
        need_final = (p == K_iter - 1)
        if p < grad_start:
            with torch.no_grad():
                prev_tensors, x_final, last_stats = _one_pass(prev_tensors, need_final=need_final)
        elif not need_final and torch.is_grad_enabled():
            if prev_tensors is None:
                def _fn_none(_dummy):
                    st, _, _ = _one_pass(None, need_final=False)
                    return st
                prev_tensors = checkpoint(_fn_none, batch_start[:1], use_reentrant=False)
            else:
                def _fn_prev(*args):
                    st, _, _ = _one_pass(args, need_final=False)
                    return st
                prev_tensors = checkpoint(_fn_prev, *prev_tensors, use_reentrant=False)
        else:
            prev_tensors, x_final, last_stats = _one_pass(prev_tensors, need_final=True)

    return instant_head_logits(model, x_final.view(batch.num_data, -1, D)), last_stats


@torch.no_grad()
def run_online_5l_fp32(arm_name: str, master, extra_mod, batch, meta: dict, force_zero_gate: bool = False):
    """True 1-row-at-a-time online sequential FP32 RNN (zero Picard!) for multi-stream card/deck/note."""
    device = next(master.parameters()).device
    spec = ARM_SPECS[arm_name]
    target_streams = spec["streams"]
    D = master.d_model
    bs = batch.start.to(device=device, dtype=torch.float32)
    if master.zero_features_on:
        bs = bs.index_fill(-1, torch.tensor(master.zero_features, dtype=torch.long, device=device), 0.0)
    x_emb = master.features2card(bs)
    n_rows = bs.size(0)
    is_query_np = meta["is_query_np"]
    stream_uids = [u.numpy() for u in meta["stream_uids"]]
    stream_counts = meta["stream_counts"]

    blocks = [(i, l, getattr(getattr(master.rwkv_modules, str(i)).blocks, str(l))) for (i, l) in master.layer_steps]
    S_dict, tm_prev, cm_prev, seen = {}, {}, {}, {}
    for (i, l, _) in blocks:
        ne = stream_counts[i]
        S_dict[(i, l)] = torch.zeros((ne, 4, 16, 16), device=device, dtype=torch.float32)
        tm_prev[(i, l)] = torch.zeros((ne, D), device=device, dtype=torch.float32)
        cm_prev[(i, l)] = torch.zeros((ne, D), device=device, dtype=torch.float32)
        seen[(i, l)] = np.zeros(ne, dtype=bool)

    step_to_target = {
        step_idx: STREAM_IDX_TO_NAME[si]
        for step_idx, (si, li) in enumerate(master.layer_steps)
        if li == 0 and STREAM_IDX_TO_NAME.get(si) in target_streams
    }
    h_sup_step = spec.get("h_sup_step", 4)
    x_finals = torch.empty((n_rows, D), device=device, dtype=torch.float32)
    for t in range(n_rows):
        is_skip = bool(is_query_np[t])
        x = x_emb[t : t + 1]
        v0s = {}
        captured = {}
        h_sup = None
        for step_idx, (i, l, blk) in enumerate(blocks):
            e = int(stream_uids[i][t])
            x, v0s[i], new_S, new_tm, new_cm = _block_single_step(
                blk, x, v0s.get(i), l,
                S_dict[(i, l)][e], tm_prev[(i, l)][e], cm_prev[(i, l)][e],
                bool(seen[(i, l)][e]), is_skip,
            )
            if not is_skip:
                S_dict[(i, l)][e] = new_S
                tm_prev[(i, l)][e] = new_tm
                cm_prev[(i, l)][e] = new_cm
                seen[(i, l)][e] = True
            if step_idx in step_to_target:
                captured[step_to_target[step_idx]] = x
            if step_idx == h_sup_step:
                h_sup = x
        x_finals[t : t + 1] = x
        if (not is_skip) and extra_mod is not None:
            sup_proj = extra_mod.encode_sup(h_sup)
            for sname in target_streams:
                si = STREAM_NAME_TO_IDX[sname]
                e = int(stream_uids[si][t])
                vr, vk, vv, vw, va, vkd, _ = extra_mod.forward_stream(
                    sname, h_sup, captured[sname], sup_proj=sup_proj, force_zero_gate=force_zero_gate
                )
                _, S_after = single_timestep(vr, vk, vv, vw, va, vkd, S_dict[(si, 0)][e].unsqueeze(0))
                S_dict[(si, 0)][e] = S_after.squeeze(0)
    return instant_head_logits(master, x_finals.view(1, n_rows, D))


def run_self_checks(arm_name: str, init_mode: str, ckpt_path: Path, device: torch.device):
    print(f"=== SELF-CHECK: {arm_name} (init={init_mode}) ===", flush=True)
    master, model, extra_mod = build_5l_arm(arm_name, init_mode, ckpt_path, device, seed=2025)
    master.eval()
    model.eval()
    if extra_mod is not None:
        extra_mod.eval()
    p_trunk = sum(p.numel() for p in master.parameters())
    p_extra = sum(p.numel() for p in extra_mod.parameters()) if extra_mod is not None else 0
    print(f"  Params: trunk={p_trunk:,} + writer={p_extra:,} = TOTAL {p_trunk+p_extra:,} (vs 6L sm130io 185,057: {p_trunk+p_extra-185057:+,})", flush=True)

    b_cpu, md = _worker_load_user_5l((44, 500, 2025))
    b_gpu = b_cpu.to(device)
    b_fp32 = copy.deepcopy(b_gpu)
    b_fp32.start = b_fp32.start.float()

    # 1) Zero-gate parity vs pure ctl of same depth & ordering
    if ARM_SPECS[arm_name].get("layer_steps") == DECK_LAST_STEPS:
        ctl_arm = "d1_deck_last_ctl"
    else:
        ctl_arm = "d1_ctl" if ARM_SPECS[arm_name]["arch"] == "w64-c1-d1p1u1" else "d2_ctl"
    with torch.no_grad():
        lg_ctl, _ = forward_5l_arm(ctl_arm, model, None, b_gpu, md, picard_k=1)
        lg_z, _ = forward_5l_arm(arm_name, model, extra_mod, b_gpu, md, picard_k=3, force_zero_gate=True)
        z_diff = float((lg_ctl.float() - lg_z.float()).abs().max().item())
        print(f"  [1] Zero-gate init parity vs {ctl_arm}: max_diff={z_diff:.3e}", flush=True)
        assert z_diff == 0.0, f"Zero-gate parity failed: {z_diff}"

        if init_mode == "fade":
            assert ARM_SPECS[arm_name]["arch"] == "w64-c1-d1p1u1" and ARM_SPECS[arm_name].get("layer_steps") is None
            fade_d1 = build_fade_d1_block(ckpt_path, device)
            _, m6_ref, _ = build_5l_arm("d2_ctl", "warm", ckpt_path, device, seed=2025)
            m6_ref.eval()
            lg_6ref, _ = forward_5l_arm("d2_ctl", m6_ref, None, b_gpu, md, picard_k=1)
            lg_a1, _ = forward_5l_arm(arm_name, model, extra_mod, b_gpu, md, picard_k=3, force_zero_gate=True, fade_d1_blk=fade_d1, fade_alpha=1.0)
            lg_a0, _ = forward_5l_arm(arm_name, model, extra_mod, b_gpu, md, picard_k=3, force_zero_gate=True, fade_d1_blk=fade_d1, fade_alpha=0.0)
            d_a1 = float((lg_6ref.float() - lg_a1.float()).abs().max().item())
            d_a0 = float((lg_ctl.float() - lg_a0.float()).abs().max().item())
            print(f"  [1b] Fade parity: alpha=1.0 vs 6L sm130io={d_a1:.3e} | alpha=0.0 vs 5L {ctl_arm}={d_a0:.3e}", flush=True)
            assert d_a1 == 0.0 and d_a0 == 0.0, (d_a1, d_a0)
            del fade_d1, m6_ref

        # 2) Strict causality: half-seq prefix + same-review answer -> query
        n_rows = b_gpu.start.size(0)
        half = n_rows // 2
        b_mut = copy.deepcopy(b_gpu)
        b_mut.start[half:] = b_mut.start[half:] + 1.5
        lg_orig, _ = forward_5l_arm(arm_name, model, extra_mod, b_gpu, md, picard_k=4)
        lg_mut, _ = forward_5l_arm(arm_name, model, extra_mod, b_mut, md, picard_k=4)
        pref_diff = float((lg_orig[0, :half].float() - lg_mut[0, :half].float()).abs().max().item())

        ans_r = int(md["ans_rows"][min(30, len(md["ans_rows"]) - 1)].item())
        b_ans = copy.deepcopy(b_gpu)
        b_ans.start[ans_r] = b_ans.start[ans_r] + 2.0
        lg_ans, _ = forward_5l_arm(arm_name, model, extra_mod, b_ans, md, picard_k=4)
        same_diff = float((lg_orig[0, :ans_r].float() - lg_ans[0, :ans_r].float()).abs().max().item())
        print(f"  [2] Causality (K=4): prefix={pref_diff:.3e} | ans->prev_qry={same_diff:.3e}", flush=True)
        assert pref_diff == 0.0 and same_diff == 0.0

        # 3) True FP32 1-row-at-a-time online sequential parity
        lg_par_f32, _ = forward_5l_arm(arm_name, master, extra_mod, b_fp32, md, picard_k=4)
        lg_onl_f32 = run_online_5l_fp32(arm_name, master, extra_mod, b_cpu, md)
        onl_diff = (lg_par_f32.float() - lg_onl_f32.float()).abs()
        print(f"  [3] True FP32 Online Sequential vs Parallel k4: max={onl_diff.max().item():.3e} mean={onl_diff.mean().item():.3e}", flush=True)
        assert onl_diff.mean().item() < 2e-5, f"Online parity drift: {onl_diff.mean().item()}"

    # 4) Gradient flow + 163,840-review VRAM stress check (real giant user uid=1479!)
    if init_mode == "scratch":
        # Upstream RWKV-7 zero-inits p_linear.weight & W_o.weight: take 3 real Muon+AdamW steps on uid=44
        # to verify the actual scratch optimizer works on ROCm, loss drops, and writer grads activate cleanly!
        opt_m, opt_a = _build_scratch_optimizers(master, extra_mod, 7e-4, 2.5e-3)
        model.train()
        if extra_mod is not None:
            extra_mod.train()
        losses = []
        for _st in range(3):
            opt_m.zero_grad(set_to_none=True)
            opt_a.zero_grad(set_to_none=True)
            lg_s, _ = forward_5l_arm(arm_name, model, extra_mod, b_gpu, md, picard_k=3, unroll_grad_passes=2)
            ls, _, _ = compute_instant_losses(lg_s, b_gpu.labels)
            ls.backward()
            losses.append(float(ls.item()))
            for pm, pb in zip(master.parameters(), model.parameters()):
                if pb.grad is not None:
                    pm.grad = pb.grad.float()
                    pb.grad = None
            opt_m.step()
            opt_a.step()
            model.copy_downcast_(master, dtype=torch.bfloat16)
        opt_m.zero_grad(set_to_none=True)
        opt_a.zero_grad(set_to_none=True)
        print(f"  [3b] Scratch 3-step Muon+AdamW smoke: CE {[round(v, 4) for v in losses]}", flush=True)
        assert losses[-1] < losses[0], f"Scratch CE did not drop: {losses}"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    b_big, md_big = _worker_load_user_5l((1479, 163840, 2025))
    b_bg = b_big.to(device)
    t0 = time.perf_counter()
    lg_tr, st_tr = forward_5l_arm(arm_name, model, extra_mod, b_bg, md_big, picard_k=3, unroll_grad_passes=2)
    loss, _, _ = compute_instant_losses(lg_tr, b_bg.labels)
    loss.backward()
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    w_gnorm = 0.0
    if extra_mod is not None:
        gn = [p.grad.float().norm().item() for p in extra_mod.parameters() if p.grad is not None and p.grad.float().norm().item() > 0.0]
        w_gnorm = sum(gn)
        assert len(gn) == sum(1 for _ in extra_mod.parameters()) and w_gnorm > 0.0, f"Missing writer grads: {len(gn)}/{sum(1 for _ in extra_mod.parameters())}"
    print(f"  [4] 163k-rev Grad+VRAM check: peak={peak_gb:.2f} GiB | {md_big['n_raw']/dt:,.0f} rev/s ({dt:.2f}s) | writer_grad_sum={w_gnorm:.3e} | stats={st_tr}", flush=True)
    del master, model, extra_mod, b_gpu, b_fp32, b_bg
    torch.cuda.empty_cache()


def _evaluate_unbroken(arm_name: str, model, extra_mod, eval_users: list[int], workers: int, seed: int, picard_k: int, tag: str) -> list[dict]:
    model.eval()
    if extra_mod is not None:
        extra_mod.eval()
    rows = []
    t0 = time.perf_counter()
    ev_raw = 0
    ctx = mp.get_context("spawn")
    jobs = [(u, 0, seed) for u in eval_users]
    with torch.no_grad(), ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for i, item in enumerate(prefetch_map(pool, _worker_load_user_5l, jobs, depth=workers)):
            if item is None:
                continue
            b_cpu, md = item
            ev_raw += md["n_raw"]
            if md["n_raw"] > 150_000:
                torch.cuda.empty_cache()
            batch = b_cpu.to("cuda")
            del b_cpu
            logits, _ = forward_5l_arm(arm_name, model, extra_mod, batch, md, picard_k=picard_k)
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
            if md["n_raw"] > 200_000:
                torch.cuda.empty_cache()
            if (i + 1) % 100 == 0 or (i + 1) == len(eval_users):
                dt = time.perf_counter() - t0
                rw_b = sum(r["bce_sum"] for r in rows) / sum(r["n_imm"] for r in rows)
                print(f"  [Eval {tag} {i+1}/{len(eval_users)} | {ev_raw/dt:,.0f} rev/s] rw_BCE={rw_b:.6f}", flush=True)
    return rows


def _build_scratch_optimizers(master, extra_mod, peak_adamw_lr: float, peak_muon_lr: float):
    """Exact upstream hybrid Muon (all 2D matrix weights) + AdamW (norms/biases/lerps/scales)."""
    muon_params, adamw_decay, adamw_nodecay = [], [], []
    for prefix, mod in [("trunk", master), ("extra", extra_mod)]:
        if mod is None:
            continue
        for name, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            is_scale = ("scale" in name) or ("W_g" in name)
            if p.dim() == 2 and name.endswith(".weight") and (not is_scale) and min(p.shape) >= 2:
                muon_params.append(p)
            elif p.dim() >= 2 and (not is_scale):
                adamw_decay.append(p)
            else:
                adamw_nodecay.append(p)
    opt_muon = torch.optim.Muon(
        muon_params, lr=peak_muon_lr, momentum=0.95, weight_decay=0.01, adjust_lr_fn="original"
    )
    opt_adamw = torch.optim.AdamW(
        [
            {"params": adamw_decay, "lr": peak_adamw_lr, "weight_decay": 0.01},
            {"params": adamw_nodecay, "lr": peak_adamw_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.99),
        eps=1e-8,
    )
    print(
        f"  Hybrid Muon+AdamW: Muon={sum(p.numel() for p in muon_params):,} params (lr={peak_muon_lr}) | "
        f"AdamW={sum(p.numel() for p in adamw_decay+adamw_nodecay):,} params (lr={peak_adamw_lr})",
        flush=True,
    )
    return opt_muon, opt_adamw


def _wsd_mult(step: int, total_steps: int, warmup_steps: int = 20, decay_start_frac: float = 0.70) -> float:
    """Upstream WSD `one_minus_sin` schedule: linear warmup -> constant -> one_minus_sin to 0."""
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    prog = step / max(1, total_steps)
    if prog <= decay_start_frac:
        return 1.0
    u = min(1.0, (prog - decay_start_frac) / max(1e-6, 1.0 - decay_start_frac))
    return max(0.0, 1.0 - math.sin(0.5 * math.pi * u))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARM_SPECS.keys()), required=True)
    ap.add_argument("--init-mode", choices=["warm", "scratch", "fade"], default="warm")
    ap.add_argument("--fade-users", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--train-pool", choices=["screen_train", "gate_train"], default="screen_train")
    ap.add_argument("--eval-pool", choices=["eval_464", "eval_732"], default="eval_464")
    ap.add_argument("--base-eval-jsonl", default="")
    ap.add_argument("--ctl-eval-jsonl", default="")
    ap.add_argument("--phase-a-users", type=int, default=250)
    ap.add_argument("--phase-b-users", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-train-reviews", type=int, default=163840)
    ap.add_argument("--accum-users", type=int, default=2)
    ap.add_argument("--lr-new", type=float, default=1.5e-3)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--lr-trunk", type=float, default=1.5e-4)
    ap.add_argument("--muon-lr", type=float, default=2.5e-3)
    ap.add_argument("--adamw-lr", type=float, default=7e-4)
    ap.add_argument("--picard-k", type=int, default=3)
    ap.add_argument("--unroll-grad-passes", type=int, default=2)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--eval-only-ckpt", default="")
    ap.add_argument("--eval-modes", default="main_k3,k4")
    ap.add_argument("--self-check-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    prov = git_provenance()

    run_self_checks(args.arm, args.init_mode, Path(args.ckpt), device)
    if args.self_check_only:
        print("=== SELF-CHECK ONLY COMPLETE ===", flush=True)
        return

    pools = load_pools()
    train_pool = pools[args.train_pool]
    eval_users = pools[args.eval_pool]

    master, model, extra_mod = build_5l_arm(args.arm, args.init_mode, Path(args.ckpt), device, seed=args.seed)
    p_trunk = sum(p.numel() for p in master.parameters())
    p_extra = sum(p.numel() for p in extra_mod.parameters()) if extra_mod is not None else 0
    ckpt_out = out_dir / f"{args.arm}_{args.init_mode}_s{args.seed}.pth"

    train_s = 0.0
    train_raw = 0

    if args.eval_only_ckpt:
        sd = torch.load(args.eval_only_ckpt, map_location="cpu", weights_only=False)
        master.load_state_dict(sd["master"])
        model.copy_downcast_(master, dtype=torch.bfloat16)
        if extra_mod is not None and sd.get("extra_mod") is not None:
            extra_mod.load_state_dict(sd["extra_mod"])
        print(f"Loaded --eval-only-ckpt {args.eval_only_ckpt}", flush=True)
    else:
        rng = random.Random(args.seed)
        t_tr0 = time.perf_counter()
        ctx = mp.get_context("spawn")

        if args.init_mode == "warm":
            # Phase A: warm-up head + prehead_norm + writers (heal any deck:1 removal shock!)
            order_a = list(train_pool)
            rng.shuffle(order_a)
            users_a = order_a[: args.phase_a_users]
            order_b = list(train_pool)
            rng.shuffle(order_b)
            users_b = order_b[: args.phase_b_users]

            head_params = [p for n, p in master.named_parameters() if ("head" in n or "prehead" in n)]
            head_ids = {id(p) for p in head_params}
            trunk_params = [p for p in master.parameters() if id(p) not in head_ids]
            new_params = list(extra_mod.parameters()) if extra_mod is not None else []

            def _run_warm_phase(tag, ulist, unfreeze_trunk: bool, lr_new_base: float, lr_head_base: float, lr_trunk_base: float):
                nonlocal train_raw
                groups = [{"params": head_params, "lr": lr_head_base, "weight_decay": 0.01}]
                if new_params:
                    groups.append({"params": new_params, "lr": lr_new_base, "weight_decay": 0.01})
                if unfreeze_trunk:
                    groups.append({"params": trunk_params, "lr": lr_trunk_base, "weight_decay": 0.01})
                opt = torch.optim.AdamW(groups, betas=(0.9, 0.99), eps=1e-8)
                total_steps = max(1, len(ulist) // args.accum_users)
                step = 0
                acc_cnt = 0
                acc_loss = 0.0
                opt.zero_grad(set_to_none=True)
                t_p0 = time.perf_counter()
                p_raw = 0
                last_st = {}
                jobs = [(u, args.max_train_reviews, args.seed + (0 if tag == "A" else 100000)) for u in ulist]
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
                    for u_idx, item in enumerate(prefetch_map(pool, _worker_load_user_5l, jobs, depth=args.workers), 1):
                        if item is None:
                            continue
                        b_cpu, md = item
                        p_raw += md["n_raw"]
                        train_raw += md["n_raw"]
                        batch = b_cpu.to(device)
                        del b_cpu
                        model.train()
                        if extra_mod is not None:
                            extra_mod.train()
                        # In Phase A, detach trunk params via requires_grad=False
                        for p in model.parameters():
                            p.requires_grad_(True)
                        logits, st = forward_5l_arm(
                            args.arm, model, extra_mod, batch, md,
                            picard_k=args.picard_k, unroll_grad_passes=args.unroll_grad_passes,
                        )
                        loss, bce_val, n_imm = compute_instant_losses(logits, batch.labels)
                        if n_imm > 0:
                            (loss / args.accum_users).backward()
                        acc_loss += float(bce_val.item())
                        last_st = st
                        acc_cnt += 1
                        del logits, batch, loss
                        if acc_cnt >= args.accum_users or u_idx == len(ulist):
                            # Copy bf16 model grads -> fp32 master grads
                            for pm, pb in zip(master.parameters(), model.parameters()):
                                if pb.grad is not None:
                                    if unfreeze_trunk or (id(pm) in head_ids):
                                        pm.grad = pb.grad.float()
                                    pb.grad = None
                            all_p = head_params + new_params + (trunk_params if unfreeze_trunk else [])
                            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                            if tag == "B":
                                prog = step / max(1, total_steps)
                                mult = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                                for g, base in zip(opt.param_groups, [lr_head_base] + ([lr_new_base] if new_params else []) + [lr_trunk_base]):
                                    g["lr"] = base * mult
                            opt.step()
                            opt.zero_grad(set_to_none=True)
                            model.copy_downcast_(master, dtype=torch.bfloat16)
                            step += 1
                            acc_cnt = 0
                            if step % 100 == 0 or u_idx == len(ulist):
                                dt = time.perf_counter() - t_p0
                                print(
                                    f"  [{args.arm} Ph{tag} {u_idx}/{len(ulist)} step={step}/{total_steps} | "
                                    f"{p_raw/max(dt,1e-6):,.0f} rev/s] bce={acc_loss/max(1,args.accum_users):.5f} st={last_st}",
                                    flush=True,
                                )
                            acc_loss = 0.0
                            if u_idx % 1000 == 0:
                                torch.save(
                                    {"arm": args.arm, "init_mode": args.init_mode, "master": master.state_dict(),
                                     "extra_mod": extra_mod.state_dict() if extra_mod is not None else None, "args": vars(args)},
                                    out_dir / f"{args.arm}_{args.init_mode}_s{args.seed}_latest.pth",
                                )

            print(f"=== TRAIN WARM-START {args.arm} (PhA={args.phase_a_users}u, PhB={args.phase_b_users}u) ===", flush=True)
            _run_warm_phase("A", users_a, False, args.lr_new, args.lr_head, 0.0)
            _run_warm_phase("B", users_b, True, args.lr_new * 0.5, args.lr_head * 0.5, args.lr_trunk)

        elif args.init_mode == "fade":
            # Progressive deck:1 residual fade-out (alpha: 1.0 -> 0.0 over first fade_users, then strictly alpha=0.0 pure 5L!)
            order_f = list(train_pool)
            rng.shuffle(order_f)
            ulist = order_f[: args.phase_b_users]
            fade_d1_blk = build_fade_d1_block(Path(args.ckpt), device)

            head_params = [p for n, p in master.named_parameters() if ("head" in n or "prehead" in n)]
            head_ids = {id(p) for p in head_params}
            trunk_params = [p for p in master.parameters() if id(p) not in head_ids]
            new_params = list(extra_mod.parameters()) if extra_mod is not None else []

            groups = [{"params": head_params, "lr": args.lr_head, "weight_decay": 0.01}]
            base_lrs = [args.lr_head]
            if new_params:
                groups.append({"params": new_params, "lr": args.lr_new, "weight_decay": 0.01})
                base_lrs.append(args.lr_new)
            groups.append({"params": trunk_params, "lr": args.lr_trunk, "weight_decay": 0.01})
            base_lrs.append(args.lr_trunk)
            opt = torch.optim.AdamW(groups, betas=(0.9, 0.99), eps=1e-8)

            total_steps = max(1, len(ulist) // args.accum_users)
            fade_steps = max(1, min(total_steps - 1, args.fade_users // args.accum_users))
            pure5_steps = max(1, total_steps - fade_steps)
            print(
                f"=== TRAIN PROGRESSIVE FADE-OUT {args.arm} ({len(ulist)}u, fade_steps={fade_steps} [alpha 1->0], "
                f"pure5_steps={pure5_steps} [alpha==0], lrs=head:{args.lr_head}/new:{args.lr_new}/trunk:{args.lr_trunk}) ===",
                flush=True,
            )

            step = 0
            acc_cnt = 0
            acc_bce = 0.0
            last_st = {}
            opt.zero_grad(set_to_none=True)
            all_p = head_params + new_params + trunk_params
            jobs = [(u, args.max_train_reviews, args.seed + 200000) for u in ulist]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
                for u_idx, item in enumerate(prefetch_map(pool, _worker_load_user_5l, jobs, depth=args.workers), 1):
                    if item is None:
                        continue
                    b_cpu, md = item
                    train_raw += md["n_raw"]
                    batch = b_cpu.to(device)
                    del b_cpu
                    model.train()
                    if extra_mod is not None:
                        extra_mod.train()

                    if step < fade_steps:
                        alpha = 0.5 * (1.0 + math.cos(math.pi * step / fade_steps))
                        cur_d1 = fade_d1_blk
                    else:
                        alpha = 0.0
                        cur_d1 = None

                    logits, st = forward_5l_arm(
                        args.arm, model, extra_mod, batch, md,
                        picard_k=args.picard_k, unroll_grad_passes=args.unroll_grad_passes,
                        fade_d1_blk=cur_d1, fade_alpha=alpha,
                    )
                    loss, bce_val, n_imm = compute_instant_losses(logits, batch.labels)
                    if n_imm > 0:
                        (loss / args.accum_users).backward()
                    acc_bce += float(bce_val.item())
                    last_st = st
                    acc_cnt += 1
                    del logits, batch, loss

                    if acc_cnt >= args.accum_users or u_idx == len(ulist):
                        for pm, pb in zip(master.parameters(), model.parameters()):
                            if pb.grad is not None:
                                pm.grad = pb.grad.float()
                                pb.grad = None
                        torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                        if step < 20:
                            mult = (step + 1) / 20.0
                        elif step < fade_steps:
                            mult = 1.0
                        else:
                            prog = (step - fade_steps) / pure5_steps
                            mult = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                        for g, blr in zip(opt.param_groups, base_lrs):
                            g["lr"] = blr * mult
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        model.copy_downcast_(master, dtype=torch.bfloat16)
                        step += 1
                        acc_cnt = 0
                        if step % 100 == 0 or u_idx == len(ulist):
                            dt = time.perf_counter() - t_tr0
                            print(
                                f"  [{args.arm} FADE {u_idx}/{len(ulist)} step={step}/{total_steps} | "
                                f"{train_raw/max(dt,1e-6):,.0f} rev/s | alpha={alpha:.3f} mult={mult:.3f}] "
                                f"bce={acc_bce/max(1,args.accum_users):.5f} st={last_st}",
                                flush=True,
                            )
                        acc_bce = 0.0
                        if u_idx % 1000 == 0:
                            torch.save(
                                {"arm": args.arm, "init_mode": args.init_mode, "master": master.state_dict(),
                                 "extra_mod": extra_mod.state_dict() if extra_mod is not None else None, "args": vars(args)},
                                out_dir / f"{args.arm}_{args.init_mode}_s{args.seed}_latest.pth",
                            )
            del fade_d1_blk

        else:
            # FROM-SCRATCH training using exact upstream hybrid Muon + AdamW + WSD one_minus_sin!
            print(f"=== TRAIN FROM-SCRATCH {args.arm} ({args.epochs} ep x {args.phase_b_users}u, Muon+AdamW WSD) ===", flush=True)
            opt_muon, opt_adamw = _build_scratch_optimizers(master, extra_mod, args.adamw_lr, args.muon_lr)
            all_users = []
            for ep in range(args.epochs):
                ep_u = list(train_pool)
                rng.shuffle(ep_u)
                all_users.extend(ep_u[: args.phase_b_users])
            total_steps = max(1, len(all_users) // args.accum_users)
            step = 0
            acc_cnt = 0
            acc_bce = 0.0
            opt_muon.zero_grad(set_to_none=True)
            opt_adamw.zero_grad(set_to_none=True)
            last_st = {}
            all_p = list(master.parameters()) + (list(extra_mod.parameters()) if extra_mod is not None else [])
            jobs = [(u, args.max_train_reviews, args.seed + i) for i, u in enumerate(all_users)]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
                for u_idx, item in enumerate(prefetch_map(pool, _worker_load_user_5l, jobs, depth=args.workers), 1):
                    if item is None:
                        continue
                    b_cpu, md = item
                    train_raw += md["n_raw"]
                    batch = b_cpu.to(device)
                    del b_cpu
                    model.train()
                    if extra_mod is not None:
                        extra_mod.train()
                    logits, st = forward_5l_arm(
                        args.arm, model, extra_mod, batch, md,
                        picard_k=args.picard_k, unroll_grad_passes=args.unroll_grad_passes,
                    )
                    loss, bce_val, n_imm = compute_instant_losses(logits, batch.labels)
                    if n_imm > 0:
                        (loss / args.accum_users).backward()
                    acc_bce += float(bce_val.item())
                    last_st = st
                    acc_cnt += 1
                    del logits, batch, loss
                    if acc_cnt >= args.accum_users or u_idx == len(all_users):
                        for pm, pb in zip(master.parameters(), model.parameters()):
                            if pb.grad is not None:
                                pm.grad = pb.grad.float()
                                pb.grad = None
                        torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                        mult = _wsd_mult(step, total_steps, warmup_steps=20, decay_start_frac=0.70)
                        for g in opt_muon.param_groups:
                            g["lr"] = args.muon_lr * mult
                        for g in opt_adamw.param_groups:
                            g["lr"] = args.adamw_lr * mult
                        opt_muon.step()
                        opt_adamw.step()
                        opt_muon.zero_grad(set_to_none=True)
                        opt_adamw.zero_grad(set_to_none=True)
                        model.copy_downcast_(master, dtype=torch.bfloat16)
                        step += 1
                        acc_cnt = 0
                        if step % 100 == 0 or u_idx == len(all_users):
                            dt = time.perf_counter() - t_tr0
                            print(
                                f"  [{args.arm} SCRATCH {u_idx}/{len(all_users)} step={step}/{total_steps} | "
                                f"{train_raw/max(dt,1e-6):,.0f} rev/s | mult={mult:.3f}] "
                                f"bce={acc_bce/max(1,args.accum_users):.5f} st={last_st}",
                                flush=True,
                            )
                        acc_bce = 0.0
                        if u_idx % 1000 == 0:
                            torch.save(
                                {"arm": args.arm, "init_mode": args.init_mode, "master": master.state_dict(),
                                 "extra_mod": extra_mod.state_dict() if extra_mod is not None else None, "args": vars(args)},
                                out_dir / f"{args.arm}_{args.init_mode}_s{args.seed}_latest.pth",
                            )

        train_s = time.perf_counter() - t_tr0
        torch.save(
            {"arm": args.arm, "init_mode": args.init_mode, "master": master.state_dict(),
             "extra_mod": extra_mod.state_dict() if extra_mod is not None else None, "args": vars(args)},
            ckpt_out,
        )
        print(f"Saved checkpoint {ckpt_out} ({train_s:.1f}s, {train_raw:,} raw rev)", flush=True)

    # Evaluate unbroken whole-history
    t_ev0 = time.perf_counter()
    base_rows = [json.loads(l) for l in Path(args.base_eval_jsonl).read_text().splitlines() if l.strip()] if args.base_eval_jsonl else None
    ctl_rows = [json.loads(l) for l in Path(args.ctl_eval_jsonl).read_text().splitlines() if l.strip()] if args.ctl_eval_jsonl else None

    modes = ["main"] if not ARM_SPECS[args.arm]["streams"] else [m.strip() for m in args.eval_modes.split(",") if m.strip()]
    results = {}
    for m in modes:
        pk = 1 if m in ("main", "k1") else (3 if m in ("main_k3", "k3") else 4)
        rows = _evaluate_unbroken(args.arm, model, extra_mod, eval_users, args.workers, args.seed, pk, f"{args.arm}_{m}")
        jp = out_dir / f"eval_{args.eval_pool}_{args.arm}_{args.init_mode}_s{args.seed}_{m}.jsonl"
        jp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        tot_n = sum(r["n_imm"] for r in rows)
        rw_b = sum(r["bce_sum"] for r in rows) / tot_n
        ua_b = float(np.mean([r["bce_sum"] / r["n_imm"] for r in rows]))
        rw_c = sum(r["ce_sum"] for r in rows) / tot_n
        ua_a = float(np.nanmean([r["auc"] for r in rows if r["auc"] is not None]))
        entry = {"metrics": {"rw_bce": rw_b, "ua_bce": ua_b, "rw_ce": rw_c, "ua_auc": ua_a}}
        if base_rows is not None:
            entry["vs_frozen_base"] = paired_bootstrap(rows, base_rows)
        if ctl_rows is not None:
            entry["vs_ctl"] = paired_bootstrap(rows, ctl_rows)
        results[m] = entry
        print(f"\n=== RESULT {args.arm} ({args.init_mode}) [{m}] on {args.eval_pool} ({tot_n:,} labels) ===", flush=True)
        print(f"  rw_BCE={rw_b:.6f} | ua_BCE={ua_b:.6f} | rw_CE={rw_c:.6f} | ua_AUC={ua_a:.5f}", flush=True)
        for k_cmp in ("vs_frozen_base", "vs_ctl"):
            if k_cmp in entry:
                c = entry[k_cmp]
                print(
                    f"  {k_cmp}: rw_BCE={c['rw_bce_pct']:+.4f}% CI=[{c['rw_bce_ci95'][0]:+.4f},{c['rw_bce_ci95'][1]:+.4f}] | "
                    f"ua={c['ua_bce_pct']:+.4f}% | ce={c['rw_ce_pct']:+.4f}% | auc={c['ua_auc_delta']:+.5f} | wins={c['wins']} | "
                    f"gap_4096p={c['by_intervening_gap']['gap_4096p']['delta_pct']:+.4f}%",
                    flush=True,
                )

    summary = {
        "provenance": prov,
        "params": {"trunk": p_trunk, "writer": p_extra, "total": p_trunk + p_extra},
        "args": vars(args),
        "train_seconds": train_s,
        "train_raw_reviews": train_raw,
        "eval_seconds": time.perf_counter() - t_ev0,
        "results": results,
    }
    sp = out_dir / f"summary_{args.arm}_{args.init_mode}_{args.eval_pool}_s{args.seed}.json"
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary to {sp}", flush=True)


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
