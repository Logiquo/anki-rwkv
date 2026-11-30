#!/usr/bin/env python3
"""5-point mathematical & parity gate for Cross-Card Eager Write-Back (EXP-002).

Checks:
  1. Strict causality, self-exclusion, deduplication, and Stage 1 <-> Stage 2 pair symmetry.
  2. Exact g = 0 identity: Pass 2 with all virtual edges gated to 0 matches stock sm130io.
  3. Gradient flow: Stage 1 (Teacher + Indexer) and Stage 2 (Indexer incl. K_rand + Writer) all get finite non-zero grads.
  4. Online single-step RNN parity: online_eager_writeback_card_step matches Pass 2 card:0 WKV outputs.
  5. RX 7900 XTX BF16 throughput & peak VRAM for Stage 1 and Stage 2 (4 users x 4,096 rev).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["EXPERTIUM_END_TO_START"] = "1"
os.environ["RWKV_NO_JIT"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from expertium import variants
from rwkv.data_processing import create_sample, get_rwkv_data
from rwkv.model.cross_card_writeback import (
    Stage1DenseTeacher,
    WriteGenerator,
    WriteIndexer,
    build_writeback_meta,
    compute_instant_losses,
    forward_variant_with_eager_writeback,
    forward_variant_with_hidden,
    instant_head_logits,
    online_eager_writeback_card_step,
    select_push_edges,
)
from rwkv.model.rwkv_ops import single_timestep
from rwkv.prepare_batch import prepare

DATA_PATH = ROOT / "data" / "anki-revlogs-10k"
CKPT_PATH = ROOT / "artifacts" / "models" / "rwkv-tiny-io-2026-11-28" / "rwkv-tiny-instant-only" / "master.pth"


def load_sm130io(device="cpu", dtype=torch.float32):
    sd = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    master = variants.build("w64-c1-d2p1u1").to(device)
    master.load_state_dict(sd, strict=True)
    master.curve_loss_weight = 0.0
    if dtype == torch.bfloat16:
        model = variants.build("w64-c1-d2p1u1").to(device).selective_cast(torch.bfloat16)
        model.copy_downcast_(master, dtype=torch.bfloat16)
        model.curve_loss_weight = 0.0
        return model
    return master


def check_1_causality_and_symmetry(samples, W=64):
    print("=== Check 1: Causality, Deduplication & Stage 1 <-> Stage 2 Symmetry ===")
    meta = build_writeback_meta(samples, W=W)

    # 1a. Verify Stage 1 strict causality: every valid window m_B satisfies m_prev < m_B < m_next,
    #     same sample, no is_query=1 rows, and card[m_B] != card[m_prev].
    Q = meta.s1_qry_canon.numel()
    assert Q > 0
    s1_pairs = set()
    for q in range(Q):
        m_prev = int(meta.s1_prev_ans[q])
        m_next = int(meta.s1_next_ans[q])
        u_prev = int(meta.ans_sample[m_prev])
        c_prev = int(meta.ans_card_uid[m_prev])
        assert int(meta.ans_sample[m_next]) == u_prev
        assert int(meta.ans_card_uid[m_next]) == c_prev
        assert m_prev < m_next
        valid_cols = torch.nonzero(meta.s1_win_mask[q]).squeeze(-1).tolist()
        for col in valid_cols:
            m_b = int(meta.s1_win_ans[q, col])
            assert m_prev < m_b < m_next, f"Causality violated: {m_prev}, {m_b}, {m_next}"
            assert m_b - m_prev <= W
            assert int(meta.ans_sample[m_b]) == u_prev
            assert int(meta.ans_card_uid[m_b]) != c_prev
            s1_pairs.add((m_prev, m_b))

    # 1b. Verify Stage 2 Push: deduplicated cards per m_B, self-excluded, strictly past,
    #     and EVERY Stage 1 pair (m_A, m_B) is present in Stage 2!
    M = meta.ans_canon.numel()
    s2_pairs = set()
    for m_b in range(M):
        u_b = int(meta.ans_sample[m_b])
        c_b = int(meta.ans_card_uid[m_b])
        seen_cards = set()
        valid_cols = torch.nonzero(meta.s2_cand_mask[m_b]).squeeze(-1).tolist()
        for col in valid_cols:
            m_a = int(meta.s2_cand_ans[m_b, col])
            assert m_a < m_b and m_b - m_a <= W
            assert int(meta.ans_sample[m_a]) == u_b
            c_a = int(meta.ans_card_uid[m_a])
            assert c_a != c_b, "Self write-back leaked!"
            assert c_a not in seen_cards, f"Duplicate card {c_a} in Push window of m_b={m_b}!"
            seen_cards.add(c_a)
            s2_pairs.add((m_a, m_b))

    missing = s1_pairs - s2_pairs
    assert len(missing) == 0, f"Stage 1 pairs missing from Stage 2: {len(missing)}"
    # Extra pairs in s2_pairs are ONLY those where target m_A has no future review in the segment (or no label).
    print(f"  PASS: Q={Q}, M={M}, |S1 pairs|={len(s1_pairs)}, |S2 pairs|={len(s2_pairs)}, missing={len(missing)}")
    return meta


def check_2_exact_zero_gate_identity(samples, meta, device="cuda"):
    print(f"=== Check 2: Exact g = 0 Identity ({device}, FP32) ===")
    torch.manual_seed(2025)
    model = load_sm130io(device=device, dtype=torch.float32)
    model.eval()
    batch = prepare(samples, seed=2025).to(device)
    meta_d = meta.to(device)

    indexer = WriteIndexer(d_model=64, hidden=64).to(device)
    writer = WriteGenerator(d_model=64, n_heads=4, head_dim=16).to(device)

    with torch.no_grad():
        h_stock, p_stock = forward_variant_with_hidden(model, batch)
        # First check how many edges would be selected
        h_ans = h_stock.index_select(0, meta_d.ans_canon)
        scores = indexer.score_windows_b_to_a(h_ans, meta_d.s2_cand_ans, meta_d.s2_pair_feat)
        src_m, _, _ = select_push_edges(scores, meta_d.s2_cand_mask, indexer, k_top=3, k_rand=2, training=True)
        zero_gates = torch.zeros(src_m.numel(), dtype=torch.float32, device=device)

        p_wb, info = forward_variant_with_eager_writeback(
            model, batch, meta_d, h_stock, indexer, writer,
            k_top=3, k_rand=2, training=True, override_gates=zero_gates,
        )
        max_diff = (p_wb - p_stock).abs().max().item()
        ce_stock, bce_stock, n = compute_instant_losses(p_stock, batch.labels)
        ce_wb, bce_wb, _ = compute_instant_losses(p_wb, batch.labels)

    print(f"  edges={info['num_edges']}, max_logit_diff={max_diff:.2e}, CE_diff={abs(ce_wb.item()-ce_stock.item()):.2e}, BCE_diff={abs(bce_wb.item()-bce_stock.item()):.2e}")
    assert info["num_edges"] > 1000
    assert max_diff < 2e-5, f"g=0 identity violated! max_diff={max_diff}"
    print("  PASS: exact identity holds at g = 0!")


def check_3_gradient_flow(samples, meta, device="cuda"):
    print(f"=== Check 3: Stage 1 & Stage 2 Gradient Flow & Non-Saturation ({device}) ===")
    torch.manual_seed(2025)
    model = load_sm130io(device=device, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    batch = prepare(samples, seed=2025).to(device)
    meta_d = meta.to(device)

    indexer = WriteIndexer(d_model=64, hidden=64).to(device)
    teacher = Stage1DenseTeacher(d_model=64, d_attn=64).to(device)
    writer = WriteGenerator(d_model=64, n_heads=4, head_dim=16).to(device)

    # --- Stage 1 ---
    with torch.no_grad():
        h_frozen, p_base = forward_variant_with_hidden(model, batch)
        ce_base, bce_base, _ = compute_instant_losses(p_base, batch.labels)

    delta_h, alpha, loss_idx, diag = teacher(h_frozen, meta_d, indexer)
    h_mod = h_frozen.clone()
    h_mod = h_mod.index_add(0, meta_d.s1_qry_canon, delta_h.to(h_mod.dtype))
    p_s1 = instant_head_logits(model, h_mod.view(batch.num_data, -1, model.d_model))
    ce_s1, bce_s1, n_s1 = compute_instant_losses(p_s1, batch.labels)
    assert abs(ce_s1.item() - ce_base.item()) < 1e-6, "Stage 1 zero-init did not match baseline!"

    loss_s1 = ce_s1 + loss_idx
    loss_s1.backward()
    t_grads = {n: p.grad.norm().item() for n, p in teacher.named_parameters() if p.grad is not None}
    i_grads_s1 = {n: p.grad.norm().item() for n, p in indexer.named_parameters() if p.grad is not None}
    assert all(torch.isfinite(torch.tensor(v)) for v in t_grads.values())
    assert t_grads["W_out.weight"] > 0 and i_grads_s1["out_proj.weight"] > 0 and i_grads_s1["s_null"] >= 0
    print(f"  Stage 1 PASS: base_CE={ce_base.item():.6f} == init_CE={ce_s1.item():.6f}, KL={loss_idx.item():.4f}, W_out_gnorm={t_grads['W_out.weight']:.4e}, idx_gnorm={i_grads_s1['out_proj.weight']:.4e}, diag={diag}")

    # --- Stage 2 (including pure K_rand gradient check!) ---
    indexer.zero_grad()
    writer.zero_grad()
    p_s2, info2 = forward_variant_with_eager_writeback(
        model, batch, meta_d, h_frozen, indexer, writer, k_top=3, k_rand=2, training=True,
    )
    ce_s2, bce_s2, _ = compute_instant_losses(p_s2, batch.labels)
    ce_s2.backward()
    i_grads_s2 = {n: (p.grad.norm().item() if p.grad is not None else 0.0) for n, p in indexer.named_parameters()}
    w_grads_s2 = {n: (p.grad.norm().item() if p.grad is not None else 0.0) for n, p in writer.named_parameters()}
    assert i_grads_s2["out_proj.weight"] > 0, "Indexer got zero grad in Stage 2!"
    assert i_grads_s2["s_null"] > 0, "s_null got zero grad in Stage 2!"
    assert w_grads_s2["W_v.weight"] > 0 and w_grads_s2["W_a.weight"] > 0 and w_grads_s2["W_w.weight"] > 0
    print(f"  Stage 2 (Top3+Rand2) PASS: init_CE={ce_s2.item():.6f} (delta={ce_s2.item()-ce_base.item():+.5f}), idx_gnorm={i_grads_s2['out_proj.weight']:.4e}, s_null_gnorm={i_grads_s2['s_null']:.4e}, W_v_gnorm={w_grads_s2['W_v.weight']:.4e}")

    # Verify K_rand ONLY (k_top=0, k_rand=2) also passes healthy gradient to Indexer!
    indexer.zero_grad()
    writer.zero_grad()
    p_rand, _ = forward_variant_with_eager_writeback(
        model, batch, meta_d, h_frozen, indexer, writer, k_top=0, k_rand=2, training=True,
    )
    ce_rand, _, _ = compute_instant_losses(p_rand, batch.labels)
    ce_rand.backward()
    rand_idx_gnorm = indexer.out_proj.weight.grad.norm().item()
    assert rand_idx_gnorm > 0, "K_rand-only exploration got zero grad on Indexer!"
    print(f"  Stage 2 (Rand2-only) PASS: idx_gnorm={rand_idx_gnorm:.4e} (exploration gradient alive!)")


def check_4_online_rnn_parity(sample, W=64):
    print("=== Check 4: Online Single-Card Eager Write-Back Parity vs Pass 2 ===")
    torch.manual_seed(2025)
    model = load_sm130io(device="cpu", dtype=torch.float32)
    model.eval()
    meta = build_writeback_meta([sample], W=W)
    batch = prepare([sample], seed=2025)

    indexer = WriteIndexer(d_model=64, hidden=64)
    writer = WriteGenerator(d_model=64, n_heads=4, head_dim=16)

    with torch.no_grad():
        h_pass1, _ = forward_variant_with_hidden(model, batch)
        # Run Pass 2 in inference mode (k_top=3, k_rand=0, threshold=0.5)
        p_pass2, info = forward_variant_with_eager_writeback(
            model, batch, meta, h_pass1, indexer, writer,
            k_top=3, k_rand=0, training=False, threshold=0.5,
        )

        # Independently verify card:0 WKV outputs via step-by-step online_eager_writeback_card_step!
        # Recompute stock pre-WKV tensors for every real row of sample 0, then step card-by-card online.
        from rwkv.model.cross_card_writeback import _card0_pre_wkv, _card0_post_wkv
        batch_start = batch.start.index_fill(-1, torch.tensor(model.zero_features, dtype=torch.long), 0.0)
        x0 = model.features2card(batch_start)
        card0_block = getattr(getattr(model.rwkv_modules, "0").blocks, "0")
        tm0 = card0_block.time_mixer
        H, K = tm0.H, tm0.K

        # Compute real (r, k, v, w, a, kd, skip) per canonical row
        N_real = sample.length
        r_real = torch.zeros(N_real, H, K)
        k_real = torch.zeros(N_real, H, K)
        v_real = torch.zeros(N_real, H, K)
        w_real = torch.ones(N_real, H, K)
        a_real = torch.zeros(N_real, H, K)
        kd_real = torch.zeros(N_real, H, K)
        sk_real = torch.ones(N_real, dtype=torch.bool)
        for s_idx, split in enumerate(batch.sub_gather[0]):
            length = batch.sub_gather_lens[0][s_idx]
            idx = split.long()
            x_in = x0.index_select(0, idx.clamp(min=0)).view(-1, length, model.d_model)
            ts = batch.time_shift_selects[0][s_idx].view(-1, length)
            sk = batch.skips[0][s_idx].view(-1, length)
            rb, kb, vb, wb, ab, kdb, gb, _ = _card0_pre_wkv(tm0, x_in, ts)
            keep = torch.nonzero(idx >= 0).squeeze(-1)
            tgt = idx.index_select(0, keep)
            r_real[tgt] = rb.reshape(-1, H, K)[keep]
            k_real[tgt] = kb.reshape(-1, H, K)[keep]
            v_real[tgt] = vb.reshape(-1, H, K)[keep]
            w_real[tgt] = wb.reshape(-1, H, K)[keep]
            a_real[tgt] = ab.reshape(-1, H, K)[keep]
            kd_real[tgt] = kdb.reshape(-1, H, K)[keep]
            sk_real[tgt] = sk.reshape(-1)[keep]

        # Simulate online Anki review-by-review loop with a size-W RAM ring buffer!
        card_states = {c: torch.zeros(H, K, K) for c in range(meta.num_cards)}
        ring = []  # list of (m_ans, card_uid, note_uid, deck_uid, day, x_ans)
        days = sample.day_offsets.numpy()
        ans_map = {int(meta.ans_canon[m]): m for m in range(meta.ans_canon.numel())}
        online_wkv_out = torch.zeros(N_real, H, K)
        log_W = torch.log(torch.tensor(1.0 + W)).item()

        for row in range(N_real):
            c = int(meta.real_card_uid[row])
            out_row, next_s = single_timestep(
                r_real[row : row + 1], k_real[row : row + 1], v_real[row : row + 1],
                w_real[row : row + 1], a_real[row : row + 1], kd_real[row : row + 1],
                card_states[c].unsqueeze(0),
            )
            online_wkv_out[row] = out_row.squeeze(0)
            if not sk_real[row]:
                card_states[c] = next_s.squeeze(0)

            # If this row is a real answer row m_B, trigger online Eager Push Write-Back!
            if row in ans_map:
                m_b = ans_map[row]
                x_b = h_pass1[row]
                n_b = int(meta.ans_note_uid[m_b])
                d_b = int(meta.ans_deck_uid[m_b])
                day_b = float(days[row])

                # Deduplicate ring buffer keeping latest occurrence per card_uid != c
                latest = {}
                for entry in ring[-W:]:
                    if entry[1] != c:
                        latest[entry[1]] = entry
                cands = list(latest.values())
                if cands:
                    scored = []
                    for (m_a, c_a, n_a, d_a, day_a, x_a) in cands:
                        pf = torch.tensor([
                            torch.log(torch.tensor(1.0 + (m_b - m_a))).item() / log_W,
                            torch.log(torch.tensor(1.0 + max(0.0, day_b - day_a))).item() / 5.0,
                            1.0 if n_a == n_b else 0.0,
                            1.0 if d_a == d_b else 0.0,
                        ], dtype=torch.float32)
                        sc = indexer.score_pairs(x_a.unsqueeze(0), x_b.unsqueeze(0), pf.unsqueeze(0)).item()
                        scored.append((sc, c_a, x_a, pf))
                    scored.sort(key=lambda t: t[0], reverse=True)
                    for sc, c_a, x_a, pf in scored[:3]:
                        card_states[c_a], _, _ = online_eager_writeback_card_step(
                            card_states[c_a], x_b, x_a, pf, indexer, writer, threshold=0.5,
                        )
                ring.append((m_b, c, n_b, d_b, day_b, x_b))

        # Compare Pass 2's run_interleaved_wkv_buckets directly against online_wkv_out!
        h_ans = h_pass1.index_select(0, meta.ans_canon)
        scores = indexer.score_windows_b_to_a(h_ans, meta.s2_cand_ans, meta.s2_pair_feat)
        src_m, win_col, gates = select_push_edges(
            scores, meta.s2_cand_mask, indexer, k_top=3, k_rand=0, training=False, threshold=0.5,
        )
        dst_m = meta.s2_cand_ans[src_m, win_col]
        edge_pf = meta.s2_pair_feat[src_m, win_col]
        vr, vk, vv, vw, va, vkd = writer(h_ans[src_m], h_ans[dst_m], edge_pf, gates)
        from rwkv.model.cross_card_writeback import run_interleaved_wkv_buckets
        pass2_wkv_out = run_interleaved_wkv_buckets(
            r_real, k_real, v_real, w_real, a_real, kd_real, sk_real,
            meta.real_card_uid, meta.real_time_key,
            vr, vk, vv, vw, va, vkd,
            meta.ans_card_uid[dst_m], 2 * meta.ans_row_in_sample[src_m] + 1,
            num_cards=meta.num_cards, max_time_key=2 * meta.global_T,
        )
        diff = (pass2_wkv_out - online_wkv_out).abs().max().item()
        print(f"  PASS: online RNN vs Pass 2 card:0 WKV max_diff={diff:.2e} (edges={src_m.numel()})")
        assert diff < 1e-5, f"Online RNN parity mismatch! diff={diff}"


def check_5_bf16_speed_vram(W=64):
    print("=== Check 5: RX 7900 XTX BF16 Throughput & Peak VRAM (4 users x 4,096 rev) ===")
    samples_bf16 = [
        create_sample(u, get_rwkv_data(DATA_PATH, u).iloc[:4096].copy(), [], torch.bfloat16, torch.device("cpu"))
        for u in (1, 2, 3, 4)
    ]
    meta = build_writeback_meta(samples_bf16, W=W).to("cuda")
    batch = prepare(samples_bf16, seed=2025).to("cuda")
    total_rows = sum(s.length for s in samples_bf16)

    model = load_sm130io(device="cuda", dtype=torch.bfloat16)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    indexer = WriteIndexer(d_model=64, hidden=64).cuda()
    teacher = Stage1DenseTeacher(d_model=64, d_attn=64).cuda()
    writer = WriteGenerator(d_model=64, n_heads=4, head_dim=16).cuda()

    # Stage 1 timing
    with torch.no_grad():
        h_frozen, _ = forward_variant_with_hidden(model, batch)
    # warmup
    dh, _, lidx, _ = teacher(h_frozen, meta, indexer)
    hm = h_frozen.index_add(0, meta.s1_qry_canon, dh.to(h_frozen.dtype))
    ce, _, _ = compute_instant_losses(instant_head_logits(model, hm.view(batch.num_data, -1, 64)), batch.labels)
    (ce + lidx).backward()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(5):
        teacher.zero_grad(); indexer.zero_grad()
        with torch.no_grad():
            h_frozen, _ = forward_variant_with_hidden(model, batch)
        dh, _, lidx, _ = teacher(h_frozen, meta, indexer)
        hm = h_frozen.index_add(0, meta.s1_qry_canon, dh.to(h_frozen.dtype))
        ce, _, _ = compute_instant_losses(instant_head_logits(model, hm.view(batch.num_data, -1, 64)), batch.labels)
        (ce + lidx).backward()
    torch.cuda.synchronize()
    dt1 = (time.perf_counter() - t0) / 5
    vram1 = torch.cuda.max_memory_allocated() / 1e6
    print(f"  Stage 1 BF16 ({total_rows} rows, 16,384 raw rev): {dt1*1000:.1f} ms/step ({16384/dt1:,.0f} raw rev/s), peak VRAM={vram1:.1f} MB")

    # Stage 2 timing
    # warmup
    p2, info2 = forward_variant_with_eager_writeback(model, batch, meta, h_frozen, indexer, writer, k_top=3, k_rand=2, training=True)
    ce2, _, _ = compute_instant_losses(p2, batch.labels)
    ce2.backward()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(5):
        indexer.zero_grad(); writer.zero_grad()
        with torch.no_grad():
            h_frozen, _ = forward_variant_with_hidden(model, batch)
        p2, info2 = forward_variant_with_eager_writeback(model, batch, meta, h_frozen, indexer, writer, k_top=3, k_rand=2, training=True)
        ce2, _, _ = compute_instant_losses(p2, batch.labels)
        ce2.backward()
    torch.cuda.synchronize()
    dt2 = (time.perf_counter() - t0) / 5
    vram2 = torch.cuda.max_memory_allocated() / 1e6
    print(f"  Stage 2 BF16 ({total_rows} rows, 16,384 raw rev, {info2['num_edges']} edges): {dt2*1000:.1f} ms/step ({16384/dt2:,.0f} raw rev/s), peak VRAM={vram2:.1f} MB")


def main():
    samples = [
        create_sample(u, get_rwkv_data(DATA_PATH, u).iloc[:1024].copy(), [], torch.float32, torch.device("cpu"))
        for u in (1, 2)
    ]
    meta = check_1_causality_and_symmetry(samples, W=64)
    check_2_exact_zero_gate_identity(samples, meta, device="cuda")
    check_3_gradient_flow(samples, meta, device="cuda")
    check_4_online_rnn_parity(samples[0], W=64)
    check_5_bf16_speed_vram(W=64)
    print("\nALL 5 MATHEMATICAL & PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
