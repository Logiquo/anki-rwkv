#!/usr/bin/env python3
"""EXP-014: Full-Convergence 8,000-User Multi-Epoch + Leak-Free KD Showdown (~0.280x floor).

Directly resolves the key scientific question from Phase II:
  When BOTH stock 6-layer `d2_ctl` (`w64-c1-d2p1u1`, 185,057 params) and our
  5-layer Self-Replace `d1_cdn_shared24` (`w64-c1-d1p1u1` + B=24 shared 3-stream
  writer, 183,756 params < 6L) are trained from scratch under the exact upstream
  `sm130io` full-convergence recipe (8,000 `final_train` users = 581.9M unbroken
  reviews/epoch, carried-state 32,768-review chunks + short-user packing,
  `expertium-iter53` Muon+AdamW, WSD `one_minus_sin` schedule, leak-free `sm72e25`
  offline Instant-Only KD `alpha: 0.9 -> 0.5`), driving 6L `d2_ctl` all the way
  down to the converged ~0.280x floor — does 5L `d1_cdn_shared24` still match or
  beat 6L `d2_ctl` (and pretrained `sm130io`)?

All runs use:
  - Identical 8,000-user `tiers["final"]["train_users"]` split (0 overlap with `eval_732`)
  - Identical deterministic per-epoch user ordering & packing (`seed + ep * 10007`)
  - Identical offline `sm72e25` KD cache (`artifacts/cache/kd-replay/sm72e25-final8k-e2s`)
  - Identical `expertium_iter53` optimizer (`Muon 2.5e-3`, `AdamW 7e-4`, `CLIP=0.5`)
  - Identical WSD schedule: Epochs 1..ws_epochs (`alpha=0.9`, constant peak LR after 20-step warmup),
    Epochs ws_epochs+1..total_epochs (`alpha=0.5`, `one_minus_sin` LR decay `peak -> 0.0`).
  - Full unbroken / carried-state `eval_732` (42.73M Instant labels across 732 unseen users).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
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

torch.multiprocessing.set_sharing_strategy("file_system")

from dataclasses import replace

from expertium import variants
from rwkv.model.state_carry_chunks import (
    BilinearTokenShift,
    CardFastToSlowConsolidation,
    SimpleCarryTable,
    build_chunk_batch,
    featurize_user_full,
    forward_chunk_self_replace,
    forward_chunk_stock,
    review_aligned_chunk_ranges,
)
from scripts.expertium_options import decay_factor
from scripts.exp009_self_replace_lab import (
    DATA_PATH,
    GAP_BINS,
    load_pools,
    paired_bootstrap,
    prefetch_map,
)
from scripts.exp011_five_layer_lab import SharedBottleneckMultiStreamWriter

# Exact upstream hyperparameters from rwkv/train_rwkv.py & scripts/muon_optimizer.py
ADAMW_BETAS = (0.90, 0.999)
ADAMW_EPS = 1e-18
WEIGHT_DECAY = 0.01
CLIP = 0.5


class HybridOptimizer:
    """Exact copy of `scripts/muon_optimizer.HybridOptimizer` (avoids rwkv/train_rwkv's top-level wandb import)."""

    def __init__(self, adamw, muon):
        self.adamw, self.muon = adamw, muon
        self.param_groups = adamw.param_groups + muon.param_groups

    def zero_grad(self, set_to_none=True):
        self.adamw.zero_grad(set_to_none=set_to_none)
        self.muon.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        self.adamw.step()
        written = [group["lr"] for group in self.muon.param_groups]
        for group in self.muon.param_groups:
            group["lr"] = group["lr"] * group["lr_scale"]
        try:
            self.muon.step()
        finally:
            for group, lr in zip(self.muon.param_groups, written):
                group["lr"] = lr

    def state_dict(self):
        return {"adamw": self.adamw.state_dict(), "muon": self.muon.state_dict()}

    def load_state_dict(self, state):
        self.adamw.load_state_dict(state["adamw"])
        self.muon.load_state_dict(state["muon"])
        self.param_groups = self.adamw.param_groups + self.muon.param_groups

TIERS_PATH = ROOT / "artifacts/accuracy/tiers.json"
KD_CACHE_DEFAULT = ROOT / "artifacts/cache/kd-replay/sm72e25-final8k-e2s"
OUT_DIR_DEFAULT = ROOT / "artifacts/cross-card-wb/exp014-converged8k"
SM130_EVAL_JSONL = ROOT / "artifacts/cross-card-wb/exp010-scale5k/eval_eval_732_base.jsonl"

ARM_CFG = {
    "d2_ctl": {
        "arch": "w64-c1-d2p1u1",
        "writer": None,
        "wb_streams": (),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": False,
        "desc": "6L stock w64-c1-d2p1u1 (185,057 params)",
    },
    "d1_cdn_shared24": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": False,
        "desc": "5L w64-c1-d1p1u1 + B=24 shared 3-stream Self-Replace (183,756 params)",
    },
    "d1_cdn_shared24_hh": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 2.0,
        "use_surprise": False,
        "desc": "5L + B=24 3-stream SR + Householder a in (0,2) (183,756 params, +0 extra)",
    },
    "d1_cdn_shared24_ucm": {
        "arch": {"base": "w64-c1-d1p1u1", "strip_cmix": ("preset_id:0",)},
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": False,
        "desc": "5L + user:0 ChannelMixer + B=24 3-stream SR (192,135 params / 178,360 active, +0 B/card)",
    },
    "d1_cdn_shared24_surp": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": True,
        "desc": "5L + B=24 3-stream SR + Causal Surprise y-p (183,876 params, +120 extra)",
    },
    "d1_cdn_shared24_ucm_hh": {
        "arch": {"base": "w64-c1-d1p1u1", "strip_cmix": ("preset_id:0",)},
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 2.0,
        "use_surprise": False,
        "desc": "5L + user:0 CM + B=24 3-stream SR + Householder a in (0,2) (192,135 params)",
    },
    "d1_cdn_shared24_ucm_surp": {
        "arch": {"base": "w64-c1-d1p1u1", "strip_cmix": ("preset_id:0",)},
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": True,
        "desc": "5L + user:0 CM + B=24 3-stream SR + Causal Surprise y-p (192,255 params)",
    },
    "d1_cdn_shared24_v0": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": True,
        "a_scale": 1.0,
        "use_surprise": False,
        "desc": "5L + B=24 3-stream SR + Cross-Stream v0 Value Residual (185,024 params)",
    },
    "d1_cdn_shared24_v0_hh": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": True,
        "a_scale": 2.0,
        "use_surprise": False,
        "desc": "5L + B=24 3-stream SR + Cross-Stream v0 + Householder a in (0,2) (183,756 params)",
    },
    "d1_cdn_shared24_v0_surp": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": True,
        "a_scale": 1.0,
        "use_surprise": True,
        "desc": "5L + B=24 3-stream SR + Cross-Stream v0 + Causal Surprise y-p (183,876 params)",
    },
    "d1_cdn_shared24_v0_hh_surp": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": True,
        "a_scale": 2.0,
        "use_surprise": True,
        "desc": "5L + B=24 3-stream SR + Cross-Stream v0 + Householder + Causal Surprise (183,876 params)",
    },
    "d1_ctl": {
        "arch": "w64-c1-d1p1u1",
        "writer": None,
        "wb_streams": (),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": False,
        "desc": "5L stock w64-c1-d1p1u1 without Self-Replace (165,332 params)",
    },
    # ---- EXP-017 Wave-1 3-Way Architectural Brainstorm Candidates (WB14, WB15, WB16a, WB17) ----
    "d1_cdn_shared24_u2k32": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": False,
        "user_n_heads": 2,
        "desc": "WB16a: 5L+SR + user:0 re-headed H=2,K=32 (-260 active params, +4KB/user, +0 B card/note)",
    },
    "d1_cdn_shared24_r16cn": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": False,
        "lora16_streams": ("card_id", "note_id"),
        "desc": "WB15: 5L+SR + card:0/note:0 a/d/g_lora rank 4->16 (+9,216 active params, +0 B state)",
    },
    "d1_cdn_shared24_bshift": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": False,
        "bshift_streams": (0,),
        "desc": "WB17: 5L+SR + card:0 Bilinear Token-Shift rank-16 (+3,616 active params, +0 B state)",
    },
    "d1_cdn_shared24_tdr": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": False,
        "use_tdr": True,
        "tdr_context_free": False,
        "desc": "WB14: 5L+SR + Writer-Tied Query-Only TDR on card/deck/note (+9,792 active params, +0 B state)",
    },
    "d1_cdn_shared24_tdr_ctl": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": False,
        "use_tdr": True,
        "tdr_context_free": True,
        "desc": "WB14-ctl: Context-Free Query-Only TDR (q from x0 instead of h_user, +9,792 active params)",
    },
    # ---- EXP-019 Wave-2 Survivors & Stacking Screen (WB15-cnu, WB21-B2, WB15+WB21-B2) ----
    "d1_cdn_shared24_r16cnu": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": False,
        "lora16_streams": ("card_id", "note_id", "user_id"),
        "desc": "WB15-cnu: 5L+SR + card/note/user a/d/g_lora rank 4->16 (+13,824 active -> 183,805, +0 B state)",
    },
    "d1_cdn_shared24_b2": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": False,
        "f2s_streams": (0,),
        "f2s_gate_bias": -1.0,
        "desc": "WB21-B2: 5L+SR + card:0 One-Way Fast(H2,H3)->Slow(H0,H1) Consolidation (+2,674 active -> 172,655, +0 B state)",
    },
    "d1_cdn_shared24_r16cn_b2": {
        "arch": "w64-c1-d1p1u1",
        "writer": ("card", "deck", "note"),
        "bottleneck": 24,
        "wb_streams": (0, 1, 2),
        "cross_stream_v0": False,
        "a_scale": 1.0,
        "use_surprise": False,
        "lora16_streams": ("card_id", "note_id"),
        "f2s_streams": (0,),
        "f2s_gate_bias": -1.0,
        "desc": "WB15+WB21-B2: 5L+SR + card/note rank-16 LoRA + card:0 Fast->Slow (+11,890 active -> 181,871, +0 B state)",
    },
}


class SharedBottleneckMultiStreamWriterV2(SharedBottleneckMultiStreamWriter):
    """Extends `SharedBottleneckMultiStreamWriter` with optional:
    - `a_scale = 2.0` (WB12 Householder reflection Delta-Rule: `a_eff in (0, 2)`, +0 params)
    - `use_surprise = True` (WB11 causal `[y_true_4 - p_query, has_query]` -> `fc_surp(5->B)`, +120 params).
    When `a_scale=1.0, use_surprise=False`, matches `SharedBottleneckMultiStreamWriter` bit-for-bit.
    """

    def __init__(
        self,
        streams: tuple[str, ...],
        d_model: int = 64,
        n_heads: int = 4,
        head_dim: int = 16,
        bottleneck: int = 24,
        a_scale: float = 1.0,
        use_surprise: bool = False,
    ):
        super().__init__(streams, d_model=d_model, n_heads=n_heads, head_dim=head_dim, bottleneck=bottleneck)
        self.a_scale = float(a_scale)
        self.use_surprise = bool(use_surprise)
        if self.use_surprise:
            self.fc_surp = nn.Linear(5, bottleneck, bias=False)
            nn.init.zeros_(self.fc_surp.weight)
        else:
            self.fc_surp = None

    def forward_stream(
        self,
        stream_name: str,
        h_sup_ans: torch.Tensor,
        h_stream_ans: torch.Tensor,
        sup_proj: torch.Tensor | None = None,
        force_zero_gate: bool = False,
        surprise: torch.Tensor | None = None,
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
        pre = sup_proj + self.fc_delta(self.norm_delta(h_d)) + self.stream_bias[stream_name]
        if self.fc_surp is not None and surprise is not None:
            pre = pre + self.fc_surp(surprise.float())
        h = F.silu(pre)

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
        a_eff = (self.a_scale * g) * a_raw
        kd_eff = k_hat
        k_eff = k_hat * a_eff
        r_eff = torch.zeros_like(k_hat)
        return r_eff, k_eff, v_eff, w_eff, a_eff, kd_eff, a_eff.detach().mean()


class SharedBottleneckMultiStreamWriterTDR(SharedBottleneckMultiStreamWriter):
    """WB14: Extends `SharedBottleneckMultiStreamWriter` with Writer-Tied Query-Only Top-Down Re-Read (TDR).

    On Query rows (`skip=True`) after `user:0` finishes, reuses the writer's own bottleneck and key
    projection `W_k[s]` to build an encoding-specificity probe:
        q_s = L2Norm_perhead(W_k[s](h_s(h_sup, h_stream))) * tdr_rho[s]
    Reads existing `S_s^{t-1}` via `y_s = S_s^{t-1} @ q_s`, projects `o_s = tdr_proj[s](tdr_gn[s](y_s))`
    (64 -> 16), and feeds `tdr_head(cat(o_s))` (48 -> 128, zero-init) into `head_p` pre-ReLU.

    - Exact active params added: 3 * (64 + 128 + 1024) + 48 * 128 = +9,792.
    - `tdr_rho[s]` is 1D `(C,)` so `build_optimizer` routes it cleanly to AdamW (not Muon!).
    - Zero-init `tdr_head` guarantees bit-for-bit identity with baseline at step 0.
    """

    def __init__(
        self,
        streams: tuple[str, ...],
        d_model: int = 64,
        n_heads: int = 4,
        head_dim: int = 16,
        bottleneck: int = 24,
        tdr_out_dim: int = 16,
        head_p_dim: int = 128,
    ):
        super().__init__(streams, d_model=d_model, n_heads=n_heads, head_dim=head_dim, bottleneck=bottleneck)
        C = n_heads * head_dim
        self.tdr_out_dim = int(tdr_out_dim)
        self.tdr_rho = nn.ParameterDict()
        self.tdr_gn = nn.ModuleDict()
        self.tdr_proj = nn.ModuleDict()
        for s in self.streams:
            self.tdr_rho[s] = nn.Parameter(torch.ones(C))
            self.tdr_gn[s] = nn.GroupNorm(n_heads, C, eps=64e-5)
            self.tdr_proj[s] = nn.Linear(C, tdr_out_dim, bias=False)
        self.tdr_head = nn.Linear(len(self.streams) * tdr_out_dim, head_p_dim, bias=False)
        nn.init.zeros_(self.tdr_head.weight)

    def compute_tdr_query(
        self,
        stream_name: str,
        h_sup_q: torch.Tensor,
        h_stream_q: torch.Tensor,
        sup_proj_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_s = h_sup_q.float()
        if sup_proj_q is None:
            sup_proj_q = self.encode_sup(h_s)
        h_d = h_s - h_stream_q.float()
        h = F.silu(sup_proj_q + self.fc_delta(self.norm_delta(h_d)) + self.stream_bias[stream_name])
        hd = self.heads[stream_name]
        q_raw = F.normalize(hd["W_k"](h).view(-1, self.H, self.K), dim=-1, p=2.0)
        return q_raw * self.tdr_rho[stream_name].view(1, self.H, self.K)

    def project_tdr_out(self, stream_name: str, y_canon: torch.Tensor) -> torch.Tensor:
        return self.tdr_proj[stream_name](self.tdr_gn[stream_name](y_canon.float()))


def git_info():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return sha, dirty
    except Exception:
        return "unknown", True


def _install_cross_stream_v0_loras(model: nn.Module, d_lora: int = 2, init_bias: float = -1.0):
    """Replace 1x1 dummy `v_lora_simple` on streams 1..4 (`deck, note, preset, user`) with
    compact rank-2 `LoraSimple` (+1,268 net params -> total 185,024 < 6L 185,057)."""
    from expertium.model.rwkv_model import LoraSimple
    D = model.d_model
    for si in (1, 2, 3, 4):
        tm = model.rwkv_modules[si].blocks[0].time_mixer
        lora = LoraSimple(name="v", d_model=D, d_lora=d_lora, layer_id=1)
        with torch.no_grad():
            lora.B_and_lamb.bias.fill_(init_bias)
        tm.v_lora_simple = lora


def _resolve_arm_variant(cfg: dict):
    """Build a `VariantConfig` applying optional `WB16a` (`user_n_heads`) and `WB15` (`lora16_streams`)."""
    vcfg = variants.variant(cfg["arch"])
    user_h = cfg.get("user_n_heads")
    lora16 = set(cfg.get("lora16_streams", ()))
    if user_h is None and not lora16:
        return vcfg
    new_mods = []
    for sname, scfg in vcfg.base.modules:
        updated = scfg
        if user_h is not None and sname == "user_id":
            updated = replace(updated, n_heads=int(user_h))
        if sname in lora16:
            updated = replace(updated, decay_lora=16, a_lora=16, gate_lora=16)
        new_mods.append((sname, updated))
    return replace(vcfg, base=replace(vcfg.base, modules=new_mods))


def _install_bilinear_shifts(model: nn.Module, stream_indices: tuple[int, ...], rank: int = 16, init_lam: float = 0.1):
    """Attach `WB17` `BilinearTokenShift` to the specified stream layers' `time_mixer.bshift`."""
    D = model.d_model
    for si in stream_indices:
        tm = model.rwkv_modules[si].blocks[0].time_mixer
        tm.bshift = BilinearTokenShift(d_model=D, rank=rank, init_lam=init_lam)


def _install_f2s_bridges(model: nn.Module, stream_indices: tuple[int, ...], bottleneck: int = 16, gate_init_bias: float = -1.0):
    """Attach `WB21-B2` `CardFastToSlowConsolidation` to the specified stream layers' `time_mixer.f2s_bridge`."""
    D = model.d_model
    for si in stream_indices:
        tm = model.rwkv_modules[si].blocks[0].time_mixer
        tm.f2s_bridge = CardFastToSlowConsolidation(
            d_model=D, head_dim=tm.K, bottleneck=bottleneck, gate_init_bias=gate_init_bias
        )


def build_arm_models(arm: str, device: torch.device, seed: int):
    cfg = ARM_CFG[arm]
    vcfg = _resolve_arm_variant(cfg)
    torch.manual_seed(seed)
    master = variants.build(vcfg).float()
    model = variants.build(vcfg)
    if cfg.get("cross_stream_v0", False):
        _install_cross_stream_v0_loras(master, d_lora=2, init_bias=-1.0)
        _install_cross_stream_v0_loras(model, d_lora=2, init_bias=-1.0)
    bshift_streams = cfg.get("bshift_streams", ())
    if bshift_streams:
        _install_bilinear_shifts(master, bshift_streams, rank=16, init_lam=0.1)
        _install_bilinear_shifts(model, bshift_streams, rank=16, init_lam=0.1)
    f2s_streams = cfg.get("f2s_streams", ())
    if f2s_streams:
        gb = float(cfg.get("f2s_gate_bias", -1.0))
        _install_f2s_bridges(master, f2s_streams, bottleneck=16, gate_init_bias=gb)
        _install_f2s_bridges(model, f2s_streams, bottleneck=16, gate_init_bias=gb)
    master = master.to(device)
    model = model.to(device).selective_cast(torch.bfloat16)
    model.copy_downcast_(master, dtype=torch.bfloat16)
    master.curve_loss_weight = 0.0
    model.curve_loss_weight = 0.0
    writer = None
    if cfg["writer"] is not None:
        if cfg.get("use_tdr", False):
            writer = SharedBottleneckMultiStreamWriterTDR(
                cfg["writer"], bottleneck=cfg["bottleneck"], tdr_out_dim=16, head_p_dim=master.p_head_dim
            ).float().to(device)
        elif cfg["a_scale"] == 1.0 and not cfg["use_surprise"]:
            writer = SharedBottleneckMultiStreamWriter(
                cfg["writer"], bottleneck=cfg["bottleneck"]
            ).float().to(device)
        else:
            writer = SharedBottleneckMultiStreamWriterV2(
                cfg["writer"],
                bottleneck=cfg["bottleneck"],
                a_scale=cfg["a_scale"],
                use_surprise=cfg["use_surprise"],
            ).float().to(device)
    return master, model, writer


def build_optimizer(master: nn.Module, writer: nn.Module | None, peak_lr: float = 7e-4, muon_peak_lr: float = 2.5e-3):
    """Exact `expertium_iter53` Muon+AdamW grouping (`scripts/muon_optimizer.py` + `rwkv/train_rwkv.py`).
    Applies the identical 2D-matrix (Muon, wd at AdamW rate) / 1D (AdamW, wd=0) split to `writer`."""
    lr_scale = muon_peak_lr / peak_lr
    head_targets = (
        "head", "p_linear", "s_linear", "d_linear", "w_linear", "ahead_linear",
        "head_ahead_logit", "head_w", "head_s", "head_d", "head_p",
    )
    decay_params, cm_params, head_params, encode_params, lora_params, other_params = [], [], [], [], [], []
    for name, p in master.named_parameters():
        if not p.requires_grad:
            continue
        is_2d_w = ("weight" in name) and ("scale" not in name) and (len(p.squeeze().shape) >= 2)
        if is_2d_w and ("lora" not in name):
            if any(ht in name for ht in head_targets):
                head_params.append(p)
            elif "features2card" in name:
                encode_params.append(p)
            elif "channel_mixer" in name:
                cm_params.append(p)
            else:
                decay_params.append(p)
        elif is_2d_w and ("lora" in name):
            lora_params.append(p)
        else:
            other_params.append(p)

    wd_muon = WEIGHT_DECAY / lr_scale
    muon_groups = [
        {"params": g, "weight_decay": wd_muon, "lr": peak_lr, "lr_scale": lr_scale}
        for g in (decay_params, cm_params, head_params, encode_params) if g
    ]
    if lora_params:
        muon_groups.append({"params": lora_params, "weight_decay": 0.0, "lr": peak_lr, "lr_scale": lr_scale})
    adamw_groups = [{"params": other_params, "weight_decay": 0.0, "lr": peak_lr}]

    if writer is not None:
        w_2d = [p for p in writer.parameters() if p.requires_grad and p.dim() == 2]
        w_1d = [p for p in writer.parameters() if p.requires_grad and p.dim() != 2]
        if w_2d:
            muon_groups.append({"params": w_2d, "weight_decay": wd_muon, "lr": peak_lr, "lr_scale": lr_scale})
        if w_1d:
            adamw_groups.append({"params": w_1d, "weight_decay": 0.0, "lr": peak_lr})

    adamw = torch.optim.AdamW(adamw_groups, eps=ADAMW_EPS, betas=ADAMW_BETAS)
    muon = torch.optim.Muon(muon_groups, lr=peak_lr, momentum=0.95, adjust_lr_fn="original")
    return HybridOptimizer(adamw, muon)


def transfer_child_grad_to_master(master: nn.Module, model: nn.Module):
    for mp_p, cp_p in zip(master.parameters(), model.parameters()):
        if cp_p.grad is not None:
            mp_p.grad = cp_p.grad.detach().float()
        else:
            mp_p.grad = None


def estimate_user_reviews_from_kd_cache(train_users: list[int], kd_dir: Path) -> dict[int, int]:
    """Read `.npy` file sizes in ~50ms to estimate `n_raw` (~1.15x n_qry) for deterministic pre-packing."""
    est = {}
    for u in train_users:
        p = kd_dir / f"{u}.npy"
        if not p.exists():
            raise FileNotFoundError(f"Missing KD cache file: {p}")
        sz = p.stat().st_size
        # float16 [n_qry, 4] = 8 bytes per query + 128-byte .npy header
        n_q = max(0, (sz - 128) // 8)
        est[u] = int(n_q * 1.15) + 64
    return est


def build_epoch_jobs(
    train_users: list[int],
    est_reviews: dict[int, int],
    chunk_reviews: int,
    seed: int,
    epoch: int,
    kd_dir: str,
):
    """Deterministically shuffle `train_users` and group consecutive short users into packed `~chunk_reviews` jobs."""
    rng = np.random.default_rng(seed + epoch * 10007)
    order = [int(u) for u in rng.permutation(train_users)]
    jobs = []
    pack_uids: list[int] = []
    pack_est = 0

    def flush_pack():
        nonlocal pack_uids, pack_est
        if pack_uids:
            jobs.append(("pack", list(pack_uids), seed + epoch * 1_000_003, chunk_reviews, kd_dir))
            pack_uids = []
            pack_est = 0

    for u in order:
        er = est_reviews[u]
        if er > chunk_reviews:
            flush_pack()
            jobs.append(("long", [u], seed + epoch * 1_000_003, chunk_reviews, kd_dir))
        else:
            if pack_uids and (pack_est + er > chunk_reviews):
                flush_pack()
            pack_uids.append(u)
            pack_est += er
    flush_pack()
    return jobs


def _worker_load_train_job(job):
    os.environ["EXPERTIUM_END_TO_START"] = "1"
    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.set_num_threads(1)

    kind, uids, ep_seed, chunk_reviews, kd_dir_s = job
    kd_dir = Path(kd_dir_s)

    if kind == "pack":
        users = []
        for u in uids:
            kd = np.load(kd_dir / f"{u}.npy")
            fu = featurize_user_full(DATA_PATH, u, seed=ep_seed + u, kd_probs=kd, dtype=torch.bfloat16)
            if fu is not None and int(fu.qry_prefix[-1]) > 0:
                users.append(fu)
        if not users:
            return ("empty", None, None)
        # If actual total raw reviews still fits in 1.25x chunk_reviews, pack as 1 batch; else split cleanly
        tot_raw = sum(u.n_raw for u in users)
        if tot_raw <= int(chunk_reviews * 1.25) or len(users) == 1:
            if len(users) == 1 and users[0].n_raw > chunk_reviews:
                fu = users[0]
                ranges = review_aligned_chunk_ranges(fu, chunk_reviews)
                if len(ranges) <= 8:
                    cbs = [build_chunk_batch([(fu, r0, r1)]) for (r0, r1) in ranges]
                    return ("long_ready", cbs, {"uid": fu.uid, "entities": fu.stream_n_entities, "n_raw": fu.n_raw})
                return ("long_lazy", fu, {"uid": fu.uid, "entities": fu.stream_n_entities, "n_raw": fu.n_raw, "ranges": ranges})
            cb = build_chunk_batch([(u, 0, u.n_rows) for u in users])
            return ("pack_ready", [cb], {"n_raw": tot_raw, "n_users": len(users)})
        # Split packed list into <= chunk_reviews sub-packs
        sub_batches = []
        cur = []
        cur_raw = 0
        for fu in users:
            if cur and cur_raw + fu.n_raw > chunk_reviews:
                sub_batches.append(build_chunk_batch([(x, 0, x.n_rows) for x in cur]))
                cur = []
                cur_raw = 0
            cur.append(fu)
            cur_raw += fu.n_raw
        if cur:
            sub_batches.append(build_chunk_batch([(x, 0, x.n_rows) for x in cur]))
        return ("pack_ready", sub_batches, {"n_raw": tot_raw, "n_users": len(users)})

    # kind == "long" (single user with carried state)
    u = uids[0]
    kd = np.load(kd_dir / f"{u}.npy")
    fu = featurize_user_full(DATA_PATH, u, seed=ep_seed + u, kd_probs=kd, dtype=torch.bfloat16)
    if fu is None or int(fu.qry_prefix[-1]) == 0:
        return ("empty", None, None)
    ranges = review_aligned_chunk_ranges(fu, chunk_reviews)
    if len(ranges) == 1:
        cb = build_chunk_batch([(fu, 0, fu.n_rows)])
        return ("pack_ready", [cb], {"n_raw": fu.n_raw, "n_users": 1})
    if len(ranges) <= 8:
        cbs = [build_chunk_batch([(fu, r0, r1)]) for (r0, r1) in ranges]
        return ("long_ready", cbs, {"uid": fu.uid, "entities": fu.stream_n_entities, "n_raw": fu.n_raw})
    return ("long_lazy", fu, {"uid": fu.uid, "entities": fu.stream_n_entities, "n_raw": fu.n_raw, "ranges": ranges})


def _worker_load_eval_user(job):
    os.environ["EXPERTIUM_END_TO_START"] = "1"
    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.set_num_threads(1)

    uid, seed, eval_chunk_reviews = job
    fu = featurize_user_full(DATA_PATH, uid, seed=seed + uid, need_gaps=True, dtype=torch.bfloat16)
    if fu is None:
        return uid, None, None, None
    ranges = review_aligned_chunk_ranges(fu, eval_chunk_reviews)
    if len(ranges) <= 8:
        cbs = [build_chunk_batch([(fu, r0, r1)]) for (r0, r1) in ranges]
        meta = {
            "uid": fu.uid,
            "n_raw": fu.n_raw,
            "n_qry": int(fu.qry_prefix[-1]),
            "entities": fu.stream_n_entities,
            "gaps_qry": fu.gaps_qry,
        }
        return uid, cbs, None, meta
    meta = {
        "uid": fu.uid,
        "n_raw": fu.n_raw,
        "n_qry": int(fu.qry_prefix[-1]),
        "entities": fu.stream_n_entities,
        "gaps_qry": fu.gaps_qry,
        "ranges": ranges,
    }
    return uid, None, fu, meta


@torch.no_grad()
def evaluate_eval_732(
    arm: str,
    model: nn.Module,
    writer: nn.Module | None,
    eval_users: list[int],
    device: torch.device,
    seed: int,
    picard_k: int,
    workers: int,
    eval_chunk_reviews: int = 65536,
    label: str = "",
):
    model.eval()
    if writer is not None:
        writer.eval()
    cfg = ARM_CFG[arm]
    wb_streams = cfg["wb_streams"]
    cross_v0 = bool(cfg.get("cross_stream_v0", False))
    use_surp = bool(cfg.get("use_surprise", False))
    use_tdr = bool(cfg.get("use_tdr", False))
    tdr_cf = bool(cfg.get("tdr_context_free", False))
    H = model.rwkv_modules[0].blocks[0].time_mixer.H
    K = model.rwkv_modules[0].blocks[0].time_mixer.K

    t0 = time.perf_counter()
    rows = []
    ev_raw = 0
    gate_acc: dict[str, list[float]] = {}
    ctx = mp.get_context("spawn")
    jobs = [(u, seed, eval_chunk_reviews) for u in eval_users]
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for idx, (uid, cbs, u_lazy, meta) in enumerate(
            prefetch_map(ex, _worker_load_eval_user, jobs, depth=workers), 1
        ):
            if meta is None:
                continue
            n_chunks = len(cbs) if cbs is not None else len(meta["ranges"])
            ct = (
                None
                if n_chunks == 1
                else SimpleCarryTable(
                    meta["entities"], model.layer_steps, model.d_model, H, K, device, gpu_budget_mib=4096.0
                )
            )
            q_lg_parts, q_rat_parts, q_y_parts = [], [], []
            chunk_iter = (
                (cb_cpu.to(device) for cb_cpu in cbs)
                if cbs is not None
                else (build_chunk_batch([(u_lazy, r0, r1)]).to(device) for (r0, r1) in meta["ranges"])
            )
            for cb in chunk_iter:
                if writer is None:
                    lg = forward_chunk_stock(
                        model, cb, carry_table=ct, commit_carry=(ct is not None), cross_stream_v0=cross_v0
                    )
                else:
                    lg, gm = forward_chunk_self_replace(
                        model, writer, cb,
                        wb_streams=wb_streams,
                        picard_k=picard_k,
                        unroll_steps=1,
                        carry_table=ct,
                        commit_carry=(ct is not None),
                        use_answer_only_nonfinal=True,
                        cross_stream_v0=cross_v0,
                        use_surprise=use_surp,
                        use_tdr=use_tdr,
                        tdr_context_free=tdr_cf,
                    )
                    for k_g, v_g in gm.items():
                        gate_acc.setdefault(k_g, []).append(v_g)
                if cb.qry_rows.numel() > 0:
                    q_lg_parts.append(lg.index_select(0, cb.qry_rows).float())
                    q_rat_parts.append(cb.q_rating)
                    q_y_parts.append(cb.q_y)
                del cb, lg
            del ct, cbs, u_lazy

            sel = torch.cat(q_lg_parts, dim=0)
            qr = torch.cat(q_rat_parts, dim=0)
            qy = torch.cat(q_y_parts, dim=0)
            gq = torch.from_numpy(meta["gaps_qry"]).to(device)

            ce_sum = float(F.cross_entropy(sel, qr, reduction="sum").item())
            pr = torch.clamp(1.0 - F.softmax(sel, dim=-1)[:, 0], min=1e-5, max=1.0 - 1e-5)
            bce_v = F.binary_cross_entropy(pr, qy, reduction="none")
            bce_sum = float(bce_v.sum().item())
            gaps = {}
            for gname, lo, hi in GAP_BINS:
                gm_m = (gq >= lo) & (gq < hi)
                gn = int(gm_m.sum().item())
                gaps[gname] = {"n": gn, "bce": float(bce_v[gm_m].sum().item()) if gn > 0 else 0.0}
            ys_np = qy.cpu().numpy()
            yp_np = pr.cpu().numpy()
            q_tot = len(ys_np)
            auc = float(roc_auc_score(ys_np, yp_np)) if (q_tot > 0 and ys_np.min() < ys_np.max()) else None
            rows.append({
                "user_id": uid,
                "raw_reviews": meta["n_raw"],
                "n_imm": q_tot,
                "bce_sum": bce_sum,
                "ce_sum": ce_sum,
                "auc": auc,
                "gaps": gaps,
            })
            ev_raw += meta["n_raw"]
            del sel, qr, qy, gq, pr, bce_v
            if idx % 150 == 0 or idx == len(eval_users):
                dt = time.perf_counter() - t0
                rw_b = sum(r["bce_sum"] for r in rows) / sum(r["n_imm"] for r in rows)
                print(
                    f"  [Eval {label} K={picard_k} {idx}/{len(eval_users)} | {ev_raw/dt:,.0f} rev/s | {dt:.0f}s] rw_BCE={rw_b:.6f}",
                    flush=True,
                )

    tot_n = sum(r["n_imm"] for r in rows)
    rw_b = sum(r["bce_sum"] for r in rows) / tot_n
    ua_b = float(np.mean([r["bce_sum"] / r["n_imm"] for r in rows]))
    rw_c = sum(r["ce_sum"] for r in rows) / tot_n
    ua_a = float(np.nanmean([r["auc"] for r in rows if r["auc"] is not None]))
    gates_mean = {k: float(np.mean(v)) for k, v in gate_acc.items()} if gate_acc else {}
    return rows, {
        "rw_bce": rw_b,
        "ua_bce": ua_b,
        "rw_ce": rw_c,
        "ua_auc": ua_a,
        "n_imm": tot_n,
        "eval_seconds": time.perf_counter() - t0,
        "picard_k": picard_k,
        "gates": gates_mean,
    }


def compute_lr_and_kd_alpha(
    epoch: int,
    ws_epochs: int,
    total_epochs: int,
    cd_reviews_done: int,
    cd_total_reviews: int,
    updates_done: int,
    peak_lr: float,
    warmup_updates: int,
    kd_alpha_ws: float,
    kd_alpha_cd: float,
):
    """Exact upstream WSD schedule:
    - Epochs 1..ws_epochs: linear warmup over `warmup_updates`, then constant `peak_lr`, `kd_alpha_ws` (0.9).
    - Epochs ws_epochs+1..total_epochs: `one_minus_sin` decay from `peak_lr -> 0.0` over exact CD reviews, `kd_alpha_cd` (0.5).
    """
    if epoch <= ws_epochs:
        if updates_done < warmup_updates:
            lr = peak_lr * float(updates_done + 1) / float(warmup_updates)
        else:
            lr = peak_lr
        return lr, kd_alpha_ws, False
    x = float(cd_reviews_done) / max(1.0, float(cd_total_reviews))
    lr = peak_lr * decay_factor(x, "one_minus_sin")
    return lr, kd_alpha_cd, True


def compute_kd_loss(logits: torch.Tensor, cb, kd_alpha: float) -> torch.Tensor:
    q_lg = logits.index_select(0, cb.qry_rows).float()
    if cb.q_kd is not None and kd_alpha > 0.0:
        target = kd_alpha * cb.q_kd.float() + (1.0 - kd_alpha) * F.one_hot(cb.q_rating, 4).float()
        return -(target * F.log_softmax(q_lg, dim=-1)).sum(dim=-1).mean()
    return F.cross_entropy(q_lg, cb.q_rating)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARM_CFG.keys()))
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--ws-epochs", type=int, default=6, help="Warmup+Stable epochs at alpha=0.9 before Cool-Down")
    ap.add_argument("--chunk-reviews", type=int, default=32768)
    ap.add_argument("--eval-chunk-reviews", type=int, default=65536)
    ap.add_argument("--peak-lr", type=float, default=7e-4)
    ap.add_argument("--muon-peak-lr", type=float, default=2.5e-3)
    ap.add_argument("--warmup-updates", type=int, default=20)
    ap.add_argument("--kd-alpha-ws", type=float, default=0.9)
    ap.add_argument("--kd-alpha-cd", type=float, default=0.5)
    ap.add_argument("--picard-k", type=int, default=3)
    ap.add_argument("--ws-unroll", type=int, default=1, help="Picard unroll during WS epochs (1=DEQ 2x faster)")
    ap.add_argument("--cd-unroll", type=int, default=2, help="Picard unroll during Cool-Down epochs")
    ap.add_argument("--eval-epochs", default="1,2,4,6,7,8", help="Comma-separated epoch numbers to run eval_732")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--kd-cache", default=str(KD_CACHE_DEFAULT))
    ap.add_argument("--teacher-tag", default="sm99", help="Teacher tag for eval jsonl lookup inside kd-cache")
    ap.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--train-users-cap", type=int, default=0, help="If >0, use first N final_train users (e.g. 5000 for fast screen)")
    ap.add_argument("--smoke-users", type=int, default=0, help="If >0, train on first N users for smoke test only")
    ap.add_argument("--eval-only-sm130", action="store_true", help="Evaluate pretrained sm130io under this exact harness")
    ap.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if present")
    args = ap.parse_args()

    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kd_dir = Path(args.kd_cache)
    sha, dirty = git_info()

    pools = load_pools()
    eval_732 = pools["eval_732"]
    eval_464_set = set(pools["eval_464"])
    fresh_268_set = set(eval_732) - eval_464_set
    assert len(eval_464_set) == 464 and len(fresh_268_set) == 268, f"Unexpected pool sizes: {len(eval_464_set)}, {len(fresh_268_set)}"

    # Optional sanity check: evaluate pretrained sm130io under this exact harness
    if args.eval_only_sm130:
        ckpt_p = ROOT / "artifacts/models/rwkv-tiny-io-2026-11-28/rwkv-tiny-instant-only/master.pth"
        m6_f32 = variants.build("w64-c1-d2p1u1").float()
        m6_f32.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=False), strict=True)
        m6 = variants.build("w64-c1-d2p1u1").to(device).selective_cast(torch.bfloat16)
        m6.copy_downcast_(m6_f32.to(device), dtype=torch.bfloat16)
        del m6_f32
        rows, metrics = evaluate_eval_732(
            "d2_ctl", m6, None, eval_732, device, args.seed, picard_k=1,
            workers=args.workers, eval_chunk_reviews=args.eval_chunk_reviews, label="sm130io_harness"
        )
        p_j = out_dir / "eval_732_sm130io_harness.jsonl"
        p_j.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        print(f"=== sm130io (EXP-014 harness) eval_732: {metrics} ===", flush=True)
        return

    tiers = json.loads(TIERS_PATH.read_text(encoding="utf-8"))
    final_train = [int(u) for u in tiers["tiers"]["final"]["train_users"]]
    assert len(set(final_train) & set(eval_732)) == 0, "Train/eval overlap!"
    if args.smoke_users > 0:
        train_users = final_train[: args.smoke_users]
    elif args.train_users_cap > 0:
        train_users = final_train[: args.train_users_cap]
    else:
        train_users = final_train

    eval_epoch_set = {int(x.strip()) for x in args.eval_epochs.split(",") if x.strip()}
    if args.epochs not in eval_epoch_set:
        eval_epoch_set.add(args.epochs)

    exp_tag = out_dir.name
    print(
        f"=== [{exp_tag}] START: arm={args.arm} ({ARM_CFG[args.arm]['desc']}) | seed={args.seed} | "
        f"users={len(train_users)} | epochs={args.epochs} (WS={args.ws_epochs}, CD={args.epochs - args.ws_epochs}) | "
        f"kd={kd_dir.name} | git={sha} dirty={dirty} ===",
        flush=True,
    )

    est_reviews = estimate_user_reviews_from_kd_cache(train_users, kd_dir)
    reviews_per_epoch = sum(est_reviews.values())
    print(f"Estimated reviews/epoch: ~{reviews_per_epoch:,} | total ({args.epochs} ep): ~{reviews_per_epoch * args.epochs:,}", flush=True)

    master, model, writer = build_arm_models(args.arm, device, args.seed)
    assert len(list(master.parameters())) == len(list(model.parameters())), "Master/model param mismatch!"
    n_bb = sum(p.numel() for p in master.parameters())
    n_wr = sum(p.numel() for p in writer.parameters()) if writer is not None else 0
    n_dead_curve = (
        sum(p.numel() for p in master.head_ahead_logits.parameters())
        + sum(p.numel() for p in master.ahead_linear.parameters())
        + sum(p.numel() for p in master.head_w.parameters())
        + sum(p.numel() for p in master.w_linear.parameters())
        + sum(
            getattr(master, attr).numel()
            for attr in ("gru_w_weight", "gru_w_bias", "gru_s_weight", "gru_s_bias", "gru_d_weight", "gru_d_bias")
            if hasattr(master, attr)
        )
    )
    n_active = n_bb - n_dead_curve + n_wr
    print(
        f"Params: backbone={n_bb:,} + writer={n_wr:,} = TOTAL {n_bb + n_wr:,} "
        f"(ACTIVE Instant-Only={n_active:,}, dead_curve={n_dead_curve:,})",
        flush=True,
    )

    opt = build_optimizer(master, writer, peak_lr=args.peak_lr, muon_peak_lr=args.muon_peak_lr)
    all_clip_params = list(master.parameters()) + (list(writer.parameters()) if writer is not None else [])

    # Load reference baselines for live comparisons during eval milestones
    sm130_rows = None
    if SM130_EVAL_JSONL.exists():
        sm130_rows = [json.loads(l) for l in SM130_EVAL_JSONL.read_text().splitlines() if l.strip()]
    teacher_jsonl = kd_dir / f"eval_eval_732_{args.teacher_tag}.jsonl"
    if not teacher_jsonl.exists():
        teacher_jsonl = kd_dir / "eval_eval_732_sm72e25.jsonl"
    teacher_rows = None
    if teacher_jsonl.exists():
        teacher_rows = [json.loads(l) for l in teacher_jsonl.read_text().splitlines() if l.strip()]

    latest_ckpt = out_dir / f"{args.arm}_s{args.seed}_latest.pth"
    history_path = out_dir / f"{args.arm}_s{args.seed}_history.json"
    start_epoch = 1
    updates_done = 0
    reviews_done = 0
    cd_reviews_done = 0
    history = {
        "arm": args.arm,
        "desc": ARM_CFG[args.arm]["desc"],
        "seed": args.seed,
        "params": {"backbone": n_bb, "writer": n_wr, "total": n_bb + n_wr},
        "git_sha": sha,
        "git_dirty": dirty,
        "args": vars(args),
        "epochs": [],
    }

    if args.resume and latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        master.load_state_dict(ck["master"], strict=True)
        model.copy_downcast_(master, dtype=torch.bfloat16)
        if writer is not None and ck.get("writer") is not None:
            writer.load_state_dict(ck["writer"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        opt.param_groups = opt.adamw.param_groups + opt.muon.param_groups
        start_epoch = int(ck["epoch"]) + 1
        updates_done = int(ck["updates_done"])
        reviews_done = int(ck["reviews_done"])
        cd_reviews_done = int(ck.get("cd_reviews_done", 0))
        if ck.get("reviews_per_epoch"):
            reviews_per_epoch = int(ck["reviews_per_epoch"])
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
            history["epochs"] = [e for e in history.get("epochs", []) if int(e["epoch"]) < start_epoch]
        print(
            f"RESUMED from {latest_ckpt}: start_epoch={start_epoch}, updates={updates_done:,}, "
            f"reviews={reviews_done:,}, cd_reviews={cd_reviews_done:,}, rev/ep={reviews_per_epoch:,}",
            flush=True,
        )

    cfg = ARM_CFG[args.arm]
    wb_streams = cfg["wb_streams"]
    cross_v0 = bool(cfg.get("cross_stream_v0", False))
    use_surp = bool(cfg.get("use_surprise", False))
    use_tdr = bool(cfg.get("use_tdr", False))
    tdr_cf = bool(cfg.get("tdr_context_free", False))
    H = model.rwkv_modules[0].blocks[0].time_mixer.H
    K = model.rwkv_modules[0].blocks[0].time_mixer.K
    ctx = mp.get_context("spawn")

    for ep in range(start_epoch, args.epochs + 1):
        in_cd = (ep > args.ws_epochs)
        cd_total_reviews = max(1, reviews_per_epoch * max(1, args.epochs - args.ws_epochs))
        cur_unroll = args.cd_unroll if in_cd else args.ws_unroll
        jobs = build_epoch_jobs(train_users, est_reviews, args.chunk_reviews, args.seed, ep, str(kd_dir))
        print(
            f"\n--- EPOCH {ep}/{args.epochs} ({'COOL-DOWN' if in_cd else 'WS'}) | "
            f"arm={args.arm} | jobs={len(jobs):,} | unroll={cur_unroll} | K={args.picard_k} | "
            f"v0={cross_v0} a_scale={cfg['a_scale']} surp={use_surp} tdr={use_tdr}(cf={tdr_cf}) wb08={not use_surp} ---",
            flush=True,
        )

        model.train()
        if writer is not None:
            writer.train()

        ep_t0 = time.perf_counter()
        ep_reviews = 0
        ep_updates = 0
        ep_loss_sum = 0.0
        ep_loss_n = 0
        ep_nan_skips = 0
        ep_gates: dict[str, list[float]] = {}

        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for job_idx, (res_kind, payload, meta) in enumerate(
                prefetch_map(ex, _worker_load_train_job, jobs, depth=max(8, args.workers + 2)), 1
            ):
                if res_kind == "empty":
                    continue

                if res_kind == "pack_ready":
                    for cb_cpu in payload:
                        cb = cb_cpu.to(device)
                        if cb.qry_rows.numel() == 0:
                            del cb
                            continue
                        lr, kd_a, _ = compute_lr_and_kd_alpha(
                            ep, args.ws_epochs, args.epochs, cd_reviews_done, cd_total_reviews,
                            updates_done, args.peak_lr, args.warmup_updates, args.kd_alpha_ws, args.kd_alpha_cd,
                        )
                        opt.zero_grad(set_to_none=True)
                        model.zero_grad(set_to_none=True)
                        if writer is None:
                            lg = forward_chunk_stock(
                                model, cb, carry_table=None, commit_carry=False, cross_stream_v0=cross_v0
                            )
                        else:
                            lg, gm = forward_chunk_self_replace(
                                model, writer, cb, wb_streams=wb_streams,
                                picard_k=args.picard_k, unroll_steps=cur_unroll,
                                carry_table=None, commit_carry=False,
                                use_answer_only_nonfinal=True,
                                cross_stream_v0=cross_v0,
                                use_surprise=use_surp,
                                use_tdr=use_tdr,
                                tdr_context_free=tdr_cf,
                            )
                            for kg, vg in gm.items():
                                ep_gates.setdefault(kg, []).append(vg)
                        loss = compute_kd_loss(lg, cb, kd_a)
                        if torch.isfinite(loss):
                            loss.backward()
                            transfer_child_grad_to_master(master, model)
                            gnorm = torch.nn.utils.clip_grad_norm_(all_clip_params, CLIP)
                            if torch.isfinite(gnorm):
                                for g in opt.param_groups:
                                    g["lr"] = lr
                                opt.step()
                                model.copy_downcast_(master, dtype=torch.bfloat16)
                                ep_loss_sum += float(loss.item())
                                ep_loss_n += 1
                            else:
                                ep_nan_skips += 1
                        else:
                            ep_nan_skips += 1
                        updates_done += 1
                        ep_updates += 1
                        reviews_done += cb.n_raw
                        ep_reviews += cb.n_raw
                        if in_cd:
                            cd_reviews_done += cb.n_raw
                        del cb, lg, loss
                else:
                    # Carried-state long user (long_ready or long_lazy)
                    ct = SimpleCarryTable(
                        meta["entities"], model.layer_steps, model.d_model, H, K, device, gpu_budget_mib=4096.0
                    )
                    chunk_iter = (
                        (cb_cpu.to(device) for cb_cpu in payload)
                        if res_kind == "long_ready"
                        else (build_chunk_batch([(payload, r0, r1)]).to(device) for (r0, r1) in meta["ranges"])
                    )
                    for cb in chunk_iter:
                        if cb.qry_rows.numel() == 0:
                            with torch.no_grad():
                                if writer is None:
                                    forward_chunk_stock(
                                        model, cb, carry_table=ct, commit_carry=True, cross_stream_v0=cross_v0
                                    )
                                else:
                                    forward_chunk_self_replace(
                                        model, writer, cb, wb_streams=wb_streams,
                                        picard_k=args.picard_k, unroll_steps=1,
                                        carry_table=ct, commit_carry=True,
                                        use_answer_only_nonfinal=True,
                                        cross_stream_v0=cross_v0,
                                        use_surprise=use_surp,
                                    )
                            del cb
                            continue
                        lr, kd_a, _ = compute_lr_and_kd_alpha(
                            ep, args.ws_epochs, args.epochs, cd_reviews_done, cd_total_reviews,
                            updates_done, args.peak_lr, args.warmup_updates, args.kd_alpha_ws, args.kd_alpha_cd,
                        )
                        opt.zero_grad(set_to_none=True)
                        model.zero_grad(set_to_none=True)
                        if writer is None:
                            lg = forward_chunk_stock(
                                model, cb, carry_table=ct, commit_carry=True, cross_stream_v0=cross_v0
                            )
                        else:
                            lg, gm = forward_chunk_self_replace(
                                model, writer, cb, wb_streams=wb_streams,
                                picard_k=args.picard_k, unroll_steps=cur_unroll,
                                carry_table=ct, commit_carry=True,
                                use_answer_only_nonfinal=True,
                                cross_stream_v0=cross_v0,
                                use_surprise=use_surp,
                                use_tdr=use_tdr,
                                tdr_context_free=tdr_cf,
                            )
                            for kg, vg in gm.items():
                                ep_gates.setdefault(kg, []).append(vg)
                        loss = compute_kd_loss(lg, cb, kd_a)
                        if torch.isfinite(loss):
                            loss.backward()
                            transfer_child_grad_to_master(master, model)
                            gnorm = torch.nn.utils.clip_grad_norm_(all_clip_params, CLIP)
                            if torch.isfinite(gnorm):
                                for g in opt.param_groups:
                                    g["lr"] = lr
                                opt.step()
                                model.copy_downcast_(master, dtype=torch.bfloat16)
                                ep_loss_sum += float(loss.item())
                                ep_loss_n += 1
                            else:
                                ep_nan_skips += 1
                        else:
                            ep_nan_skips += 1
                        updates_done += 1
                        ep_updates += 1
                        reviews_done += cb.n_raw
                        ep_reviews += cb.n_raw
                        if in_cd:
                            cd_reviews_done += cb.n_raw
                        del cb, lg, loss
                    del ct
                del payload

                if job_idx % 500 == 0 or job_idx == len(jobs):
                    dt = time.perf_counter() - ep_t0
                    avg_l = ep_loss_sum / max(1, ep_loss_n)
                    lr_now, kd_now, _ = compute_lr_and_kd_alpha(
                        ep, args.ws_epochs, args.epochs, cd_reviews_done, cd_total_reviews,
                        updates_done, args.peak_lr, args.warmup_updates, args.kd_alpha_ws, args.kd_alpha_cd,
                    )
                    g_str = ""
                    if ep_gates:
                        g_str = " | gates=" + ",".join(f"{k}:{np.mean(v[-100:]):.4f}" for k, v in ep_gates.items())
                    print(
                        f"  [Ep{ep} job {job_idx}/{len(jobs)} | upd={ep_updates:,} | {ep_reviews/max(dt,1e-6):,.0f} rev/s | {dt/60:.1f}m] "
                        f"loss={avg_l:.5f} lr={lr_now:.2e} kd={kd_now:.1f} nans={ep_nan_skips}{g_str}",
                        flush=True,
                    )

        ep_dt = time.perf_counter() - ep_t0
        # Calibrate exact reviews/epoch after epoch 1 so Cool-Down decay matches exact review count!
        if ep == 1:
            reviews_per_epoch = ep_reviews
            print(f"Calibrated exact reviews_per_epoch = {reviews_per_epoch:,}", flush=True)

        # Save atomic epoch checkpoint + latest checkpoint
        ck_payload = {
            "arm": args.arm,
            "seed": args.seed,
            "epoch": ep,
            "updates_done": updates_done,
            "reviews_done": reviews_done,
            "cd_reviews_done": cd_reviews_done,
            "reviews_per_epoch": reviews_per_epoch,
            "master": {k: v.cpu() for k, v in master.state_dict().items()},
            "writer": None if writer is None else {k: v.cpu() for k, v in writer.state_dict().items()},
            "optimizer": opt.state_dict(),
            "args": vars(args),
        }
        ep_ckpt = out_dir / f"{args.arm}_s{args.seed}_ep{ep}.pth"
        tmp_ck = out_dir / f"{args.arm}_s{args.seed}_ep{ep}.tmp.pth"
        torch.save(ck_payload, tmp_ck)
        tmp_ck.replace(ep_ckpt)
        tmp_lat = out_dir / f"{args.arm}_s{args.seed}_latest.tmp.pth"
        torch.save(ck_payload, tmp_lat)
        tmp_lat.replace(latest_ckpt)
        del ck_payload

        ep_rec = {
            "epoch": ep,
            "phase": "CD" if in_cd else "WS",
            "unroll": cur_unroll,
            "train_seconds": ep_dt,
            "train_reviews": ep_reviews,
            "train_updates": ep_updates,
            "train_rev_per_s": ep_reviews / max(ep_dt, 1e-6),
            "train_loss_avg": ep_loss_sum / max(1, ep_loss_n),
            "nan_skips": ep_nan_skips,
            "gates_mean": {k: float(np.mean(v)) for k, v in ep_gates.items()} if ep_gates else {},
            "evals": {},
        }

        if (ep in eval_epoch_set) and (args.smoke_users == 0):
            eval_ks = [1] if writer is None else ([4, 6] if ep == args.epochs else [4])
            for ek in eval_ks:
                rows, metrics = evaluate_eval_732(
                    args.arm, model, writer, eval_732, device, args.seed,
                    picard_k=ek, workers=args.workers, eval_chunk_reviews=args.eval_chunk_reviews,
                    label=f"{args.arm}_ep{ep}",
                )
                j_name = (
                    f"eval_732_{args.arm}_s{args.seed}_ep{ep}.jsonl"
                    if (writer is None or ek == 4)
                    else f"eval_732_{args.arm}_s{args.seed}_ep{ep}_K{ek}.jsonl"
                )
                (out_dir / j_name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

                # Slice eval_464 & fresh_268
                r464 = [r for r in rows if r["user_id"] in eval_464_set]
                r268 = [r for r in rows if r["user_id"] in fresh_268_set]
                metrics["eval_464_rw_bce"] = sum(r["bce_sum"] for r in r464) / sum(r["n_imm"] for r in r464)
                metrics["fresh_268_rw_bce"] = sum(r["bce_sum"] for r in r268) / sum(r["n_imm"] for r in r268)

                vs_sm130 = paired_bootstrap(rows, sm130_rows) if sm130_rows is not None else None
                vs_teacher = paired_bootstrap(rows, teacher_rows) if teacher_rows is not None else None
                # Also compare vs 6L d2_ctl at the exact same epoch if it already exists!
                d2_same_ep = out_dir / f"eval_732_d2_ctl_s{args.seed}_ep{ep}.jsonl"
                vs_d2_same = None
                if args.arm != "d2_ctl" and d2_same_ep.exists():
                    d2_rows = [json.loads(l) for l in d2_same_ep.read_text().splitlines() if l.strip()]
                    vs_d2_same = paired_bootstrap(rows, d2_rows)

                ep_rec["evals"][f"K{ek}"] = {
                    "metrics": metrics,
                    "vs_sm130io": vs_sm130,
                    "vs_teacher": vs_teacher,
                    "vs_d2_ctl_same_ep": vs_d2_same,
                }
                print(
                    f"=== [Ep{ep} {args.arm} K={ek}] eval_732: rw_BCE={metrics['rw_bce']:.6f} | "
                    f"ua_BCE={metrics['ua_bce']:.6f} | rw_CE={metrics['rw_ce']:.6f} | AUC={metrics['ua_auc']:.5f} | "
                    f"eval_464={metrics['eval_464_rw_bce']:.6f} | fresh_268={metrics['fresh_268_rw_bce']:.6f} ===",
                    flush=True,
                )
                if vs_sm130:
                    print(
                        f"    vs sm130io (0.280566): rw={vs_sm130['rw_bce_pct']:+.4f}% "
                        f"CI=[{vs_sm130['rw_bce_ci95'][0]:+.4f},{vs_sm130['rw_bce_ci95'][1]:+.4f}] | "
                        f"ua={vs_sm130['ua_bce_pct']:+.4f}% | wins={vs_sm130['wins']}",
                        flush=True,
                    )
                if vs_d2_same:
                    print(
                        f"    vs 6L d2_ctl (Ep{ep}): rw={vs_d2_same['rw_bce_pct']:+.4f}% "
                        f"CI=[{vs_d2_same['rw_bce_ci95'][0]:+.4f},{vs_d2_same['rw_bce_ci95'][1]:+.4f}] | "
                        f"ua={vs_d2_same['ua_bce_pct']:+.4f}% | wins={vs_d2_same['wins']}",
                        flush=True,
                    )

        history["epochs"].append(ep_rec)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"\n=== [{exp_tag}] COMPLETE: arm={args.arm} s{args.seed} -> {history_path} ===", flush=True)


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
