#!/usr/bin/env python3
"""EXP-018: Function-Preserving Warm-Start Architectural Lab on Mature Converged EXP-016 Base (0.279962).

Loads our converged 10-epoch 5-layer `EXP-016` champion (`d1_cdn_shared24_s2025_ep10.pth`,
`eval_732 = 0.279962` BF16 / `0.279960` exact `w8+s8`, `-0.2264%` vs frozen 6L `sm130io`)
with EXACT `0.000e+00` step-0 function preservation and compares strictly matched arms:

  - `ctrl_ep10`   : Matched continued-training control (`169,981` active, `+0` params)
  - `ep10_attn6`  : WB20a Query-Only Looped (`L=2`) 6-Token Cross-Entity Attention Readout
                    (`+14,752` active -> `184,733 <= 185,057`, `+0 B` state, zero writer weight sharing)
  - `ep10_b2`     : WB21-B2 One-Way Fast (H2,H3) -> Slow (H0,H1) Consolidation inside `card:0`
                    (`+2,674` active -> `172,655 <= 185,057`, `+0 B` state, zero new Triton kernels)
  - `ep10_r16cnu` : WB15-cnu Function-Preserving rank `4 -> 16` expansion on `card:0 + note:0 + user:0`
                    (`+13,824` active -> `183,805 <= 185,057`, `+0 B` state)

Two-Phase Protocol (disjoint `final_train` slices, 0 overlap with `eval_732`):
  - Phase A (Warmup for new modules only, `1,000` users `final_train[0:1000]`, trunk & writer 100% FROZEN):
    Immediate zero-confound `eval_732` check proving whether the new module improves on `0.279962`
    without moving a single converged trunk/writer weight!
  - Phase B (Joint gentle fine-tuning `one_minus_sin -> 0`, `2,500` users `final_train[1000:3500]`,
    identical user order across all arms including `ctrl_ep10`, `kd_alpha=0.5`, `picard_k=4`, `unroll=2`):
    Evaluated on full `eval_732` (`42.73M` labels) at BOTH `K=6` and `K=10`, with paired bootstrap
    against frozen `EXP-016 ep10`, frozen `sm130io`, and matched unfrozen `ctrl_ep10`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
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

from expertium import variants
from rwkv.model.state_carry_chunks import (
    CardFastToSlowConsolidation,
    EntityCrossAttentionReadout,
    SimpleCarryTable,
    build_chunk_batch,
    forward_chunk_self_replace,
)
from scripts.expertium_options import decay_factor
from scripts.exp009_self_replace_lab import GAP_BINS, load_pools, paired_bootstrap, prefetch_map
from scripts.exp011_five_layer_lab import SharedBottleneckMultiStreamWriter
from scripts.exp014_full_convergence_lab import (
    ADAMW_BETAS,
    ADAMW_EPS,
    CLIP,
    SM130_EVAL_JSONL,
    TIERS_PATH,
    WEIGHT_DECAY,
    HybridOptimizer,
    _worker_load_eval_user,
    _worker_load_train_job,
    build_epoch_jobs,
    compute_kd_loss,
    estimate_user_reviews_from_kd_cache,
    transfer_child_grad_to_master,
)

EXP16_CKPT_DEFAULT = ROOT / "artifacts/cross-card-wb/exp016-5l-sm99-full/d1_cdn_shared24_s2025_ep10.pth"
EXP16_EVAL_K6_JSONL = ROOT / "artifacts/cross-card-wb/exp016-5l-sm99-full/eval_732_d1_cdn_shared24_s2025_ep10_K6.jsonl"
SM99_KD_DIR_DEFAULT = ROOT / "artifacts/cache/kd-replay/sm99-final8k-e2s"
OUT_DIR_DEFAULT = ROOT / "artifacts/cross-card-wb/exp018-ep16-warm"

WARM_ARMS = {
    "ctrl_ep10": {
        "kind": "ctrl",
        "desc": "Matched continued-training control from EXP-016 ep10 (169,981 active, +0 params)",
    },
    "ep10_attn6": {
        "kind": "attn6",
        "desc": "WB20a: Query-Only Looped (L=2) 6-Token Cross-Entity Attention Readout atop EXP-016 (+14,752 active -> 184,733)",
    },
    "ep10_b2": {
        "kind": "b2",
        "desc": "WB21-B2: card:0 One-Way Fast(H2,H3)->Slow(H0,H1) Consolidation atop EXP-016 (+2,674 active -> 172,655)",
    },
    "ep10_r16cnu": {
        "kind": "r16cnu",
        "desc": "WB15-cnu: Function-preserving rank 4->16 a/d/g_lora on card+note+user atop EXP-016 (+13,824 active -> 183,805)",
    },
}


def git_info():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return sha, dirty
    except Exception:
        return "unknown", True


def count_active_params(master: nn.Module, writer: nn.Module, readout: nn.Module | None) -> dict:
    n_bb = sum(p.numel() for p in master.parameters())
    n_wr = sum(p.numel() for p in writer.parameters())
    n_ro = sum(p.numel() for p in readout.parameters()) if readout is not None else 0
    n_dead = (
        sum(p.numel() for p in master.head_ahead_logits.parameters())
        + sum(p.numel() for p in master.ahead_linear.parameters())
        + sum(p.numel() for p in master.head_w.parameters())
        + sum(p.numel() for p in master.w_linear.parameters())
        + sum(
            getattr(master, a).numel()
            for a in ("gru_w_weight", "gru_w_bias", "gru_s_weight", "gru_s_bias", "gru_d_weight", "gru_d_bias")
            if hasattr(master, a)
        )
    )
    return {
        "backbone": n_bb,
        "writer": n_wr,
        "readout": n_ro,
        "dead_curve": n_dead,
        "total": n_bb + n_wr + n_ro,
        "active": n_bb - n_dead + n_wr + n_ro,
    }


def _load_r16cnu_function_preserving(master: nn.Module, raw_master_sd: dict, seed: int):
    """Load rank-4 EXP-016 master weights into rank-16 `card/note/user` model with exact 0.000e+00 init parity."""
    gen = torch.Generator(device="cpu").manual_seed(seed + 4242)
    dst_sd = master.state_dict()
    loaded = {}
    for k, dst_t in dst_sd.items():
        src_t = raw_master_sd[k]
        if src_t.shape == dst_t.shape:
            loaded[k] = src_t.clone()
        else:
            # Expanded LoRA weight: either A (16, 64) from (4, 64) or B (64, 16) from (64, 4)
            out_t = torch.zeros_like(dst_t)
            if src_t.shape[0] == 4 and dst_t.shape[0] == 16 and src_t.shape[1] == dst_t.shape[1]:
                out_t[:4, :] = src_t
                out_t[4:, :] = torch.randn((12, dst_t.shape[1]), generator=gen, dtype=dst_t.dtype) * 0.01
            elif src_t.shape[1] == 4 and dst_t.shape[1] == 16 and src_t.shape[0] == dst_t.shape[0]:
                out_t[:, :4] = src_t
                # New columns stay exact zero -> 0.000e+00 function preservation at step 0!
            else:
                raise ValueError(f"Unexpected shape mismatch for {k}: {src_t.shape} vs {dst_t.shape}")
            loaded[k] = out_t
    master.load_state_dict(loaded, strict=True)


def build_warm_arm(arm: str, base_ckpt_path: Path, device: torch.device, seed: int):
    """Build `(master, model, writer, readout, new_param_ids)` initialized from EXP-016 ep10."""
    kind = WARM_ARMS[arm]["kind"]
    ck = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    raw_master_sd = ck["master"]
    raw_writer_sd = ck["writer"]

    torch.manual_seed(seed)
    vcfg = variants.variant("w64-c1-d1p1u1")
    if kind == "r16cnu":
        new_mods = []
        for sname, scfg in vcfg.base.modules:
            if sname in ("card_id", "note_id", "user_id"):
                scfg = replace(scfg, decay_lora=16, a_lora=16, gate_lora=16)
            new_mods.append((sname, scfg))
        vcfg = replace(vcfg, base=replace(vcfg.base, modules=new_mods))

    master = variants.build(vcfg).float()
    model = variants.build(vcfg)
    if kind == "b2":
        master.rwkv_modules[0].blocks[0].time_mixer.f2s_bridge = CardFastToSlowConsolidation(64, 16, bottleneck=16).float()
        model.rwkv_modules[0].blocks[0].time_mixer.f2s_bridge = CardFastToSlowConsolidation(64, 16, bottleneck=16)

    if kind == "r16cnu":
        _load_r16cnu_function_preserving(master, raw_master_sd, seed=seed)
    else:
        missing, unexpected = master.load_state_dict(raw_master_sd, strict=False)
        assert not unexpected, f"Unexpected keys loading base ckpt: {unexpected}"
        if kind != "b2":
            assert not missing, f"Missing keys loading base ckpt: {missing}"

    master = master.to(device)
    model = model.to(device).selective_cast(torch.bfloat16)
    model.copy_downcast_(master, dtype=torch.bfloat16)
    master.curve_loss_weight = 0.0
    model.curve_loss_weight = 0.0

    writer = SharedBottleneckMultiStreamWriter(("card", "deck", "note"), bottleneck=24).float()
    writer.load_state_dict(raw_writer_sd, strict=True)
    writer = writer.to(device)

    readout = None
    if kind == "attn6":
        torch.manual_seed(seed + 101)
        readout = EntityCrossAttentionReadout(
            d_model=64, d_attn=32, n_heads=4, ffn_dim=56, n_loops=2
        ).float().to(device)

    # Identify "new" parameter IDs (get higher LR in Phase B, and are the sole trainable params in Phase A)
    new_param_ids: set[int] = set()
    if kind == "attn6" and readout is not None:
        for p in readout.parameters():
            new_param_ids.add(id(p))
    elif kind == "b2":
        for p in master.rwkv_modules[0].blocks[0].time_mixer.f2s_bridge.parameters():
            new_param_ids.add(id(p))
    elif kind == "r16cnu":
        for si in (0, 2, 4):
            tm = master.rwkv_modules[si].blocks[0].time_mixer
            for sub in (tm.a_lora_simple, tm.d_lora_mlp, tm.lora_A_g, tm.lora_B_g):
                for p in sub.parameters():
                    new_param_ids.add(id(p))

    return master, model, writer, readout, new_param_ids


def build_split_optimizer(
    master: nn.Module,
    writer: nn.Module,
    readout: nn.Module | None,
    new_param_ids: set[int],
    lr_trunk: float,
    lr_new: float,
    muon_ratio: float = 2.5e-3 / 7e-4,
    only_new: bool = False,
):
    """Exact `expertium_iter53` Muon/AdamW grouping with separate trunk vs new-module LR scales."""
    muon_groups = []
    adamw_groups = []

    def add_params(named_params, is_master_trunk: bool):
        m_tr_wd, m_tr_nowd, a_tr = [], [], []
        m_nw_wd, m_nw_nowd, a_nw = [], [], []
        for name, p in named_params:
            is_new = id(p) in new_param_ids
            if only_new and not is_new:
                p.requires_grad_(False)
                continue
            p.requires_grad_(True)
            is_2d = (p.dim() == 2) and (min(p.shape) >= 2) and ("scale" not in name)
            if is_master_trunk:
                is_2d = is_2d and ("weight" in name)
            no_wd = is_master_trunk and ("lora" in name)
            if is_new:
                if is_2d:
                    (m_nw_nowd if no_wd else m_nw_wd).append(p)
                else:
                    a_nw.append(p)
            else:
                if is_2d:
                    (m_tr_nowd if no_wd else m_tr_wd).append(p)
                else:
                    a_tr.append(p)

        wd_muon = WEIGHT_DECAY / muon_ratio
        if m_tr_wd:
            muon_groups.append({"params": m_tr_wd, "weight_decay": wd_muon, "lr": lr_trunk, "lr_scale": muon_ratio, "base_lr": lr_trunk})
        if m_tr_nowd:
            muon_groups.append({"params": m_tr_nowd, "weight_decay": 0.0, "lr": lr_trunk, "lr_scale": muon_ratio, "base_lr": lr_trunk})
        if a_tr:
            adamw_groups.append({"params": a_tr, "weight_decay": 0.0, "lr": lr_trunk, "base_lr": lr_trunk})
        if m_nw_wd:
            muon_groups.append({"params": m_nw_wd, "weight_decay": wd_muon, "lr": lr_new, "lr_scale": muon_ratio, "base_lr": lr_new})
        if m_nw_nowd:
            muon_groups.append({"params": m_nw_nowd, "weight_decay": 0.0, "lr": lr_new, "lr_scale": muon_ratio, "base_lr": lr_new})
        if a_nw:
            adamw_groups.append({"params": a_nw, "weight_decay": 0.0, "lr": lr_new, "base_lr": lr_new})

    add_params(list(master.named_parameters()), is_master_trunk=True)
    add_params(list(writer.named_parameters()), is_master_trunk=False)
    if readout is not None:
        add_params(list(readout.named_parameters()), is_master_trunk=False)

    # Mirror requires_grad on child BF16 model during forward_chunk_self_replace
    adamw = torch.optim.AdamW(adamw_groups, eps=ADAMW_EPS, betas=ADAMW_BETAS)
    muon = torch.optim.Muon(muon_groups, lr=lr_new, momentum=0.95, adjust_lr_fn="original")
    return HybridOptimizer(adamw, muon)


def sync_child_requires_grad(master: nn.Module, model: nn.Module):
    for mp_p, cp_p in zip(master.parameters(), model.parameters()):
        cp_p.requires_grad_(mp_p.requires_grad)


@torch.no_grad()
def evaluate_eval_732_warm(
    model: nn.Module,
    writer: nn.Module,
    readout: nn.Module | None,
    eval_users: list[int],
    device: torch.device,
    seed: int,
    picard_k: int,
    workers: int,
    eval_chunk_reviews: int = 65536,
    label: str = "",
):
    model.eval()
    writer.eval()
    if readout is not None:
        readout.eval()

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
                else SimpleCarryTable(meta["entities"], model.layer_steps, model.d_model, 4, 16, device, gpu_budget_mib=4096.0)
            )
            q_lg_parts, q_rat_parts, q_y_parts = [], [], []
            chunk_iter = (
                (cb_cpu.to(device) for cb_cpu in cbs)
                if cbs is not None
                else (build_chunk_batch([(u_lazy, r0, r1)]).to(device) for (r0, r1) in meta["ranges"])
            )
            for cb in chunk_iter:
                lg, gm = forward_chunk_self_replace(
                    model, writer, cb,
                    wb_streams=(0, 1, 2),
                    picard_k=picard_k,
                    unroll_steps=1,
                    carry_table=ct,
                    commit_carry=(ct is not None),
                    use_answer_only_nonfinal=True,
                    attn_readout=readout,
                )
                for kg, vg in gm.items():
                    gate_acc.setdefault(kg, []).append(vg)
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
    return rows, {
        "rw_bce": sum(r["bce_sum"] for r in rows) / tot_n,
        "ua_bce": float(np.mean([r["bce_sum"] / r["n_imm"] for r in rows])),
        "rw_ce": sum(r["ce_sum"] for r in rows) / tot_n,
        "ua_auc": float(np.nanmean([r["auc"] for r in rows if r["auc"] is not None])),
        "n_imm": tot_n,
        "eval_seconds": time.perf_counter() - t0,
        "picard_k": picard_k,
        "gates": {k: float(np.mean(v)) for k, v in gate_acc.items()} if gate_acc else {},
    }


def run_phase(
    phase_name: str,
    master: nn.Module,
    model: nn.Module,
    writer: nn.Module,
    readout: nn.Module | None,
    opt: HybridOptimizer,
    train_users: list[int],
    est_reviews: dict[int, int],
    kd_dir: Path,
    device: torch.device,
    seed: int,
    epoch_tag: int,
    chunk_reviews: int,
    picard_k: int,
    unroll_steps: int,
    kd_alpha: float,
    warmup_updates: int,
    decay_to_zero: bool,
    freeze_trunk_for_attn: bool,
    frozen_trunk_eval_mode: bool,
    workers: int,
):
    jobs = build_epoch_jobs(train_users, est_reviews, chunk_reviews, seed, epoch_tag, str(kd_dir))
    est_tot_rev = max(1, sum(est_reviews[u] for u in train_users))
    print(
        f"\n--- {phase_name} | users={len(train_users):,} | jobs={len(jobs):,} | K={picard_k} u={unroll_steps} "
        f"| kd={kd_alpha} | decay0={decay_to_zero} | freeze_attn={freeze_trunk_for_attn} ---",
        flush=True,
    )

    if frozen_trunk_eval_mode:
        model.eval()
        writer.eval()
    else:
        model.train()
        writer.train()
    if readout is not None:
        readout.train()

    all_clip_params = [
        p for m in (master, writer, readout) if m is not None for p in m.parameters() if p.requires_grad
    ]

    t0 = time.perf_counter()
    done_rev = 0
    updates = 0
    loss_sum = 0.0
    loss_n = 0
    nans = 0
    gates_log: dict[str, list[float]] = {}
    ctx = mp.get_context("spawn")

    def step_chunk(cb, ct, commit_c):
        nonlocal done_rev, updates, loss_sum, loss_n, nans
        if cb.qry_rows.numel() == 0:
            if ct is not None:
                with torch.no_grad():
                    forward_chunk_self_replace(
                        model, writer, cb, wb_streams=(0, 1, 2),
                        picard_k=picard_k, unroll_steps=1,
                        carry_table=ct, commit_carry=True,
                        use_answer_only_nonfinal=True,
                        attn_readout=None,
                    )
            return

        if updates < warmup_updates:
            mult = float(updates + 1) / float(max(1, warmup_updates))
        elif decay_to_zero:
            x_prog = min(1.0, float(done_rev) / float(est_tot_rev))
            mult = decay_factor(x_prog, "one_minus_sin")
        else:
            x_prog = min(1.0, float(done_rev) / float(est_tot_rev))
            mult = 0.2 + 0.8 * decay_factor(x_prog, "one_minus_sin")

        opt.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        lg, gm = forward_chunk_self_replace(
            model, writer, cb, wb_streams=(0, 1, 2),
            picard_k=picard_k, unroll_steps=unroll_steps,
            carry_table=ct, commit_carry=commit_c,
            use_answer_only_nonfinal=True,
            attn_readout=readout,
            freeze_trunk_for_attn=freeze_trunk_for_attn,
        )
        for kg, vg in gm.items():
            gates_log.setdefault(kg, []).append(vg)
        loss = compute_kd_loss(lg, cb, kd_alpha)
        if torch.isfinite(loss):
            loss.backward()
            if not freeze_trunk_for_attn:
                transfer_child_grad_to_master(master, model)
            gnorm = torch.nn.utils.clip_grad_norm_(all_clip_params, CLIP)
            if torch.isfinite(gnorm):
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * mult
                opt.step()
                if not freeze_trunk_for_attn:
                    model.copy_downcast_(master, dtype=torch.bfloat16)
                loss_sum += float(loss.item())
                loss_n += 1
            else:
                nans += 1
        else:
            nans += 1
        updates += 1
        done_rev += cb.n_raw
        del lg, loss

    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for job_idx, (res_kind, payload, meta) in enumerate(
            prefetch_map(ex, _worker_load_train_job, jobs, depth=max(8, workers + 2)), 1
        ):
            if res_kind == "empty":
                continue
            if res_kind == "pack_ready":
                for cb_cpu in payload:
                    cb = cb_cpu.to(device)
                    step_chunk(cb, None, False)
                    del cb
            else:
                ct = SimpleCarryTable(meta["entities"], model.layer_steps, model.d_model, 4, 16, device, gpu_budget_mib=4096.0)
                chunk_iter = (
                    (cb_cpu.to(device) for cb_cpu in payload)
                    if res_kind == "long_ready"
                    else (build_chunk_batch([(payload, r0, r1)]).to(device) for (r0, r1) in meta["ranges"])
                )
                for cb in chunk_iter:
                    step_chunk(cb, ct, True)
                    del cb
                del ct
            del payload
            if job_idx % 300 == 0 or job_idx == len(jobs):
                dt = time.perf_counter() - t0
                g_str = ",".join(f"{k}:{np.mean(v[-100:]):.4f}" for k, v in gates_log.items())
                print(
                    f"  [{phase_name} {job_idx}/{len(jobs)} | upd={updates:,} | {done_rev/max(dt,1e-6):,.0f} rev/s | {dt/60:.1f}m] "
                    f"loss={loss_sum/max(1,loss_n):.5f} nans={nans} gates={g_str}",
                    flush=True,
                )

    dt = time.perf_counter() - t0
    return {
        "seconds": dt,
        "reviews": done_rev,
        "updates": updates,
        "rev_per_s": done_rev / max(dt, 1e-6),
        "loss_avg": loss_sum / max(1, loss_n),
        "nan_skips": nans,
        "gates_mean": {k: float(np.mean(v)) for k, v in gates_log.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(WARM_ARMS.keys()))
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--base-ckpt", default=str(EXP16_CKPT_DEFAULT))
    ap.add_argument("--kd-cache", default=str(SM99_KD_DIR_DEFAULT))
    ap.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--phase-a-users", type=int, default=1000)
    ap.add_argument("--phase-b-users", type=int, default=2500)
    ap.add_argument("--lr-trunk", type=float, default=1.4e-4)
    ap.add_argument("--lr-new-a", type=float, default=7e-4)
    ap.add_argument("--lr-new-b", type=float, default=3.5e-4)
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--picard-k-a", type=int, default=6)
    ap.add_argument("--picard-k-b", type=int, default=4)
    ap.add_argument("--chunk-reviews", type=int, default=32768)
    ap.add_argument("--eval-chunk-reviews", type=int, default=65536)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--skip-phase-a", action="store_true")
    ap.add_argument("--phase-a-only", action="store_true")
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

    tiers = json.loads(TIERS_PATH.read_text(encoding="utf-8"))
    final_train = [int(u) for u in tiers["tiers"]["final"]["train_users"]]
    assert len(set(final_train) & set(eval_732)) == 0
    users_a = final_train[: args.phase_a_users]
    users_b = final_train[args.phase_a_users : args.phase_a_users + args.phase_b_users]

    print(
        f"=== [EXP-018] START: arm={args.arm} ({WARM_ARMS[args.arm]['desc']}) | base={Path(args.base_ckpt).name} | "
        f"PhA={len(users_a)}u PhB={len(users_b)}u | git={sha} dirty={dirty} ===",
        flush=True,
    )

    est_reviews = estimate_user_reviews_from_kd_cache(users_a + users_b, kd_dir)
    master, model, writer, readout, new_param_ids = build_warm_arm(args.arm, Path(args.base_ckpt), device, args.seed)
    pcounts = count_active_params(master, writer, readout)
    print(f"Params: {pcounts}", flush=True)

    sm130_rows = [json.loads(l) for l in SM130_EVAL_JSONL.read_text().splitlines() if l.strip()] if SM130_EVAL_JSONL.exists() else None
    exp16_rows = [json.loads(l) for l in EXP16_EVAL_K6_JSONL.read_text().splitlines() if l.strip()] if EXP16_EVAL_K6_JSONL.exists() else None
    ctrl_k6_path = out_dir / f"eval_732_ctrl_ep10_s{args.seed}_phB_K6.jsonl"
    ctrl_k10_path = out_dir / f"eval_732_ctrl_ep10_s{args.seed}_phB_K10.jsonl"

    kind = WARM_ARMS[args.arm]["kind"]
    report = {
        "arm": args.arm,
        "desc": WARM_ARMS[args.arm]["desc"],
        "seed": args.seed,
        "base_ckpt": str(args.base_ckpt),
        "params": pcounts,
        "git_sha": sha,
        "git_dirty": dirty,
        "args": vars(args),
        "phases": {},
    }

    def run_eval_and_log(tag: str, ks: list[int]):
        ev_out = {}
        ctrl_map = {6: ctrl_k6_path, 10: ctrl_k10_path}
        for ek in ks:
            rows, m = evaluate_eval_732_warm(
                model, writer, readout, eval_732, device, args.seed,
                picard_k=ek, workers=args.workers, eval_chunk_reviews=args.eval_chunk_reviews,
                label=f"{args.arm}_{tag}",
            )
            j_path = out_dir / f"eval_732_{args.arm}_s{args.seed}_{tag}_K{ek}.jsonl"
            j_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            r464 = [r for r in rows if r["user_id"] in eval_464_set]
            r268 = [r for r in rows if r["user_id"] in fresh_268_set]
            m["eval_464_rw_bce"] = sum(r["bce_sum"] for r in r464) / sum(r["n_imm"] for r in r464)
            m["fresh_268_rw_bce"] = sum(r["bce_sum"] for r in r268) / sum(r["n_imm"] for r in r268)

            vs_exp16 = paired_bootstrap(rows, exp16_rows) if exp16_rows is not None else None
            vs_sm130 = paired_bootstrap(rows, sm130_rows) if sm130_rows is not None else None
            vs_ctrl = None
            cp = ctrl_map.get(ek)
            if args.arm != "ctrl_ep10" and cp is not None and cp.exists():
                c_rows = [json.loads(l) for l in cp.read_text().splitlines() if l.strip()]
                vs_ctrl = paired_bootstrap(rows, c_rows)
            ev_out[f"K{ek}"] = {"metrics": m, "vs_exp16_ep10": vs_exp16, "vs_sm130io": vs_sm130, "vs_ctrl_ep10": vs_ctrl}
            print(
                f"=== [{tag} {args.arm} K={ek}] eval_732: rw_BCE={m['rw_bce']:.6f} | ua_BCE={m['ua_bce']:.6f} | "
                f"rw_CE={m['rw_ce']:.6f} | AUC={m['ua_auc']:.5f} | fresh_268={m['fresh_268_rw_bce']:.6f} ===",
                flush=True,
            )
            if vs_exp16:
                g_s = " ".join(f"{k}:{v['delta_pct']:+.4f}%" for k, v in vs_exp16["by_intervening_gap"].items())
                print(
                    f"    vs frozen EXP-016 (0.279962): rw={vs_exp16['rw_bce_pct']:+.4f}% "
                    f"CI=[{vs_exp16['rw_bce_ci95'][0]:+.4f},{vs_exp16['rw_bce_ci95'][1]:+.4f}] | "
                    f"ua={vs_exp16['ua_bce_pct']:+.4f}% | ce={vs_exp16['rw_ce_pct']:+.4f}% | "
                    f"auc={vs_exp16['ua_auc_delta']:+.5f} | wins={vs_exp16['wins']}",
                    flush=True,
                )
                print(f"    vs frozen EXP-016 gaps: {g_s}", flush=True)
            if vs_ctrl:
                print(
                    f"    vs unfrozen ctrl_ep10:        rw={vs_ctrl['rw_bce_pct']:+.4f}% "
                    f"CI=[{vs_ctrl['rw_bce_ci95'][0]:+.4f},{vs_ctrl['rw_bce_ci95'][1]:+.4f}] | "
                    f"ua={vs_ctrl['ua_bce_pct']:+.4f}% | wins={vs_ctrl['wins']}",
                    flush=True,
                )
        return ev_out

    # ---- PHASE A: Frozen-trunk new-module warmup (zero-confound test!) ----
    if (kind in ("attn6", "b2")) and (not args.skip_phase_a) and args.phase_a_users > 0:
        opt_a = build_split_optimizer(
            master, writer, readout, new_param_ids,
            lr_trunk=0.0, lr_new=args.lr_new_a, only_new=True,
        )
        sync_child_requires_grad(master, model)
        stats_a = run_phase(
            "PhaseA_FrozenTrunk",
            master, model, writer, readout, opt_a,
            users_a, est_reviews, kd_dir, device,
            seed=args.seed, epoch_tag=101,
            chunk_reviews=args.chunk_reviews,
            picard_k=args.picard_k_a if kind == "attn6" else 4,
            unroll_steps=1,
            kd_alpha=args.kd_alpha,
            warmup_updates=20,
            decay_to_zero=args.phase_a_only,
            freeze_trunk_for_attn=(kind == "attn6"),
            frozen_trunk_eval_mode=True,
            workers=args.workers,
        )
        ck_a = out_dir / f"{args.arm}_s{args.seed}_phA.pth"
        torch.save({
            "arm": args.arm, "phase": "A", "params": pcounts,
            "master": {k: v.cpu() for k, v in master.state_dict().items()},
            "writer": {k: v.cpu() for k, v in writer.state_dict().items()},
            "readout": None if readout is None else {k: v.cpu() for k, v in readout.state_dict().items()},
        }, ck_a)
        ev_a = run_eval_and_log("phA", [6, 10] if args.phase_a_only else [6])
        report["phases"]["A"] = {"train": stats_a, "evals": ev_a}
        (out_dir / f"{args.arm}_s{args.seed}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.phase_a_only:
            return

    # ---- PHASE B: Joint gentle fine-tuning (one_minus_sin -> 0, matched across all arms) ----
    opt_b = build_split_optimizer(
        master, writer, readout, new_param_ids,
        lr_trunk=args.lr_trunk, lr_new=args.lr_new_b, only_new=False,
    )
    sync_child_requires_grad(master, model)
    stats_b = run_phase(
        "PhaseB_Joint",
        master, model, writer, readout, opt_b,
        users_b, est_reviews, kd_dir, device,
        seed=args.seed, epoch_tag=202,
        chunk_reviews=args.chunk_reviews,
        picard_k=args.picard_k_b,
        unroll_steps=2,
        kd_alpha=args.kd_alpha,
        warmup_updates=20,
        decay_to_zero=True,
        freeze_trunk_for_attn=False,
        frozen_trunk_eval_mode=False,
        workers=args.workers,
    )
    ck_b = out_dir / f"{args.arm}_s{args.seed}_phB.pth"
    torch.save({
        "arm": args.arm, "phase": "B", "params": pcounts,
        "master": {k: v.cpu() for k, v in master.state_dict().items()},
        "writer": {k: v.cpu() for k, v in writer.state_dict().items()},
        "readout": None if readout is None else {k: v.cpu() for k, v in readout.state_dict().items()},
    }, ck_b)
    ev_b = run_eval_and_log("phB", [6, 10])
    report["phases"]["B"] = {"train": stats_b, "evals": ev_b}
    rep_path = out_dir / f"{args.arm}_s{args.seed}_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== [EXP-018] COMPLETE: arm={args.arm} -> {rep_path} ===", flush=True)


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
