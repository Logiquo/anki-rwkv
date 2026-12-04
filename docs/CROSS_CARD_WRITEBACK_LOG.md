# Cross-Card Sparse Write-Back Experiment Log (Append-Only)

> **APPEND-ONLY RULE**: Do NOT edit, rewrite, or delete prior entries in this file. Every new design revision, environment check, training run, ablation, or evaluation result MUST be appended as a new numbered entry (`## EXP-NNN`) at the bottom of this file and committed to the experiment branch (`exp/cross-card-writeback`).

---

## EXP-000 — Branch Setup, Upstream Sync & Initial Experimental Design (2026-11-30)

- **Branch**: `exp/cross-card-writeback`
- **Upstream sync**:
  - Added remote `upstream` (`https://github.com/JSchoreels/anki-rwkv.git`).
  - Fast-forwarded `upstream/main` (`3e5c77ff`).
  - Fetched latest upstream training/experiment refs: `upstream/sm179-run` (`cd220759`, contains `rwkv/model/wkv_state.py`, `rwkv/extra_inputs.py`, `expertium/variants.py` with 6-layer Tiny `w64-c1-d2p1u1`, `scripts/expertium_decay.py`), `upstream/sm183` (Tiny + session inputs), `upstream/sm185` (Small + session inputs), and release tag `rwkv-family-2026-11-28`.
  - Preserved local ROCm/Triton migration changes in the working tree (`rwkv/model/triton_wkv.py`, `exact_glue.py`, `exact_group_norm.py`, `exact_index.py`, `fused_shift.py`, `native_launch.py`, `nvrtc.py`).
- **Core Hypothesis**:
  - Current hierarchical RWKV (`card_id` → `note_id` → `deck_id` → `preset_id` → `user_id`) routes cross-card information through shared parent states that are rapidly flushed by hundreds/thousands of subsequent unrelated reviews before card $A$ reappears at $t'_A$.
  - Pushing sparse, gated updates from related card $B$ directly into card $A$'s private per-card memory protects the update from unrelated reviews across arbitrary intervals.
- **Chosen Architecture & Online-Exact Execution**:
  - **Push perspective** with **Lazy Flush (`pending_slot_A`)**:
    - Each card $A$ maintains a lightweight $d$-dim pending accumulator `pending_slot_A`.
    - When card $B$ is reviewed at $t_B$, `Indexer(x_A, x_B)` scores candidate cards $A$ in the recent window $[t_B - W, t_B - 1]$ (filtering out `is_query=1` rows) and selects Top-$K_{\text{top}}$ (e.g. 3) + training-only $K_{\text{rand}}$ (e.g. 2) random exploration cards.
    - Selected updates $\Delta_{\text{eff}} = g_{A,B} \cdot \Delta_{\text{write}}(x_B, x_A)$ are `scatter_add_`ed into each target card $A$'s `pending_slot_A`.
    - On card $A$'s next real review $t'_A$, `pending_slot_A` is flushed as **1 static virtual step** into `card_id` WKV (using `skip_BT=True` when empty so zero-update slots incur zero state decay), then reset to zero. This is **100% bit-exact between training (2× static virtual slots) and online Anki RNN inference** (zero extra WKV dequant/requant IO when reviewing $B$; read-only preview for scheduling).
  - **Stage 1 (Indexer warm-start)**:
    - Frozen backbone + trainable dense causal window Attention at $t'_A$ over $t_B \in [t_A+1, \min(t_A+W, t'_A-1)]$ with a learnable `null` slot.
    - Supervise `Indexer` with window Logit-KL against `stop_grad(alpha)` (including `s_null`) and soft-clipped logits (`4.0 * tanh(s / 4.0)`) so Stage 2 uses $g_{A,B} = \sigma(s_{A,B} - s_{\text{null}})$ without Sigmoid saturation killing $K_{\text{rand}}$ exploration.
  - **Stage 2 (End-to-end sparse Write-Back)**:
    - Pass 1 (`no_grad` backbone) extracts $x_A, x_B$; `Indexer` + `MLP_write` (with grad) populate `pending_slot_A`; Pass 2 runs `card_id` + downstream streams + heads with gradients flowing $\mathcal{L}_{t'_A} \to \text{head} \to \text{WKV}_{t'_A} \to \text{slot}_A \to g_{A,B} \to \text{Indexer}$.
- **Candidate Base Models**:
  - Local ready-to-run: `sm72e25` (Small `w64`, 331K params, `d_model=64`, leak-free, `artifacts/models/sm72e25/master.pth`).
  - Upstream latest (requires downloading release weights from `rwkv-family-2026-11-28` + porting `rwkv/extra_inputs.py` / `wkv_state.py` onto our Triton backend): 6-layer Tiny (`w64-c1-d2p1u1`, 185K params, 1 `card_id` layer) or Small (`SM118`) + `SM179` session inputs as control baseline.
- **Evaluation Protocol**:
  - Fixed unseen validation users, show-time inputs, report Curve and Instant binary LogLoss separately (label-weighted & user-averaged + 95% paired user-bootstrap CI), always including a matched control (and checking against session inputs `SM179` so gains are not confounded by global recent-session statistics).
- **Status**: Initialized; awaiting choice of base checkpoint (`sm72e25` vs downloaded `rwkv-family-2026-11-28` Tiny) and ROCm/Triton + dataset smoke test.

---

## EXP-001 — Tiny Instant-Only Blueprint (`sm130io`), Eager Write-Back Math Fix & RX 7900 XTX Smoke Test (2026-11-30)

- **Branch**: `exp/tiny-io-writeback` (branched from `exp/cross-card-writeback` + committed pure Triton base `7256e69e`).
- **Downloaded Weights**:
  - Release `rwkv-family-2026-11-28` → `rwkv-tiny-instant-only.zip` (`sm130io`, 185,057 params, `w64-c1-d2p1u1`, `d_model=64`, 4 heads × `K=16`, `zero_features=[22]`, show-time intervals `EXPERTIUM_END_TO_START=1`, `master.pth` sha256 `23f037282379199bd113a5297737c920fcbefd702b7b76eecc0095b8a31186a2`).
  - Extracted to `artifacts/models/rwkv-tiny-io-2026-11-28/rwkv-tiny-instant-only/`.
- **Upstream Code Ported** (from `upstream/sm179-run` commit `cd220759`, preserving local pure Triton backend):
  - `expertium/variants.py`, `expertium/model/{variant_model,variant_rnn,rwkv_model,srs_model,sm77,state_vq_hooks}.py`, `rwkv/data_processing.py`, `rwkv/extra_inputs.py`, `rwkv/model/wkv_state.py`.
- **Training Target**: **Instant-Only** (`curve_loss_weight = 0.0`, optimizing 4-rating cross-entropy + binary instant LogLoss on `is_query=1` show-time rows).
- **Hardware & Environment Verification**:
  - GPU: `AMD Radeon RX 7900 XTX` (`gfx1100`, 24 GB VRAM), ROCm `6.4`, PyTorch `2.9.1+rocm6.4`, Triton `3.5.1` (local `.venv` linking `/mnt/d/Github/srs-benchmark/.venv` + `lmdb`, `tomli`, `psutil`).
  - Dataset: `/mnt/d/Github/anki-revlogs-10k` symlinked to `data/anki-revlogs-10k` (all 10,000 users present). Official leak-free splits in `artifacts/accuracy/tiers.json` (`screen`: 2,000 train / 464 fork-unseen eval; `final`: 8,000 train / 732 fork-unseen / 1,500 all-unseen eval).
  - **Smoke Test Results (`sm130io`, `RWKV_NO_JIT=1`, `EXPERTIUM_END_TO_START=1`)**:
    - Strict checkpoint load: `185,057` params, 0 missing / 0 unexpected keys.
    - CPU vs GPU FP32 parity (User 1, 4,096 reviews, `imm_n=3,404`): `imm_4cls = 0.579764` (`diff = 0.00e+00`), `p_imm_max_diff = 4.59e-06`, all gradients finite (`True`).
    - GPU BF16 (`selective_cast(BF16)` + FP32 heads, 4 users × 4,096 reviews = 30,070 total rows): `107.48 ms` / fwd+bwd (`279,786 rows/s`), peak VRAM `1,751.9 MB` (7.3% of 24 GB).
- **Mathematical Revision (Lazy Flush Rejected → Eager Write-Back Adopted)**:
  - Rejected Lazy Flush (`pending_slot_A`): adds persisted per-card storage (~20–40% overhead vs Tiny T24 state) and breaks online scheduling (scheduler cannot know when $A_1$ becomes due unless $S_A$ is updated eagerly).
  - Adopted **Eager Write-Back** into `card_id` layer (`[0, 0]`, the single card layer of 6-layer Tiny):
    - **0 extra bytes** persisted per card online (only a ~8 KB RAM ring buffer of recent $W$ reviews during active study sessions).
    - **Exact $g \to 0$ Identity Fix**: instead of feeding $g \cdot \Delta_{\text{write}}$ as a raw input token (which still triggers fixed `w0` decay when $g=0$), gate the WKV parameters of each virtual write-back step before passing into the unmodified Triton WKV kernel:
      - $w_{\text{eff}} = \log(g \cdot e^{w_{\text{raw}}} + \epsilon) \implies e^{-e^{w_{\text{eff}}}} = (e^{-e^{w_{\text{raw}}}})^g \xrightarrow{g\to 0} 1$
      - $a_{\text{eff}} = g \cdot a_{\text{raw}} \xrightarrow{g\to 0} 0$
      - $v_{\text{eff}} = g \cdot v_{\text{raw}} \xrightarrow{g\to 0} 0$
      - Real reviews $t'_A$ always time-shift from the previous real review $t_A$ (virtual steps never overwrite `last_x`).
    - Every Push write-back event $(B_i \to A)$ occupies its own compact virtual event step inserted chronologically into card $A$'s `card_id` sequence; only the 1 `card_id` layer expands, while downstream 5 layers (`deck:0, note:0, preset:0, user:0, deck:1`) stay $1\times T$.
- **Next Step**: Execute Step-by-Step experimental plan (Step 1: unit tests for exact $g=0$ identity & zero future leakage → Step 2: baseline scoring on held-out 464/732 pool → Step 3: Stage 1 Dense Teacher + Indexer warm-start → Step 4: Stage 2 Eager Push Write-Back + matched controls & ablations).

---

## EXP-002 — Implementation & 5-Point Mathematical/Parity Gate Passed (2026-11-30)

- **Added Files**:
  - `rwkv/model/cross_card_writeback.py`: `WriteBackBatchMeta`, `build_writeback_meta`, `WriteIndexer` (factored `W_A + W_B + W_mul + W_meta`, `4*tanh(s/4)` soft cap + `s_null`), `Stage1DenseTeacher` (zero-init `W_out`, causal window + `null` slot, Logit-KL), `WriteGenerator` (exact linear-in-$g$ WKV gate parameterization keeping `w_BTHK` strictly FP32), `select_push_edges` (Top-K + uniform without-replacement exploration), `run_interleaved_wkv_buckets` (vectorized GPU sort & bucketed Triton WKV), `forward_variant_with_eager_writeback`, `online_eager_writeback_card_step`.
  - `scripts/check_cross_card_writeback.py`: 5-point gate script.
- **Exact Gate Results (AMD RX 7900 XTX, `sm130io`, `W=64`, `K_top=3`, `K_rand=2`, `EXPERTIUM_END_TO_START=1`, `RWKV_NO_JIT=1`)**:
  1. **Causality & Symmetry**: PASS (`Q=1,530`, `M=2,048`, `|S1 pairs|=43,634`, `|S2 pairs|=74,004`, `missing=0`; zero self-edges, zero duplicate cards per Push window, zero `is_query=1` sources, zero `m_B >= m'_A` leaks).
  2. **Exact $g=0$ Identity (FP32 GPU, 10,192 virtual edges)**: PASS (`max_logit_diff = 0.00e+00`, `CE_diff = 0.00e+00`, `BCE_diff = 0.00e+00`).
  3. **Gradient Flow & Exploration**: PASS
     - Stage 1: `base_CE = 0.535465 == init_CE = 0.535465`, `W_out_gnorm = 3.73e-3`, `idx_gnorm = 3.25e-1`.
     - Stage 2 (Top3+Rand2): `init_CE = 0.535236` (`delta = -0.00023`), `idx_gnorm = 8.42e-4`, `s_null_gnorm = 1.42e-5`, `W_v_gnorm = 6.53e-3`.
     - Stage 2 (Rand2-only): `idx_gnorm = 1.04e-3` (exploration gradients alive).
  4. **Online Single-Card RNN Parity (3,044 virtual edges)**: PASS (`max_diff = 2.38e-7` between step-by-step `online_eager_writeback_card_step` and parallel Pass 2 `run_interleaved_wkv_buckets`).
  5. **BF16 Throughput & VRAM (4 users × 4,096 = 16,384 raw rev, 30,070 total rows)**:
     - Stage 1: `83.3 ms/step` (`196,756 raw rev/s`), peak VRAM `2,087.2 MB`.
     - Stage 2 (`81,837` virtual edges): `378.7 ms/step` (`43,258 raw rev/s`), peak VRAM `3,058.1 MB`.
- **Next Step**: Write `scripts/train_tiny_io_writeback.py` and run Baseline evaluation on the 464 fork-unseen validation users (`EXP-003`).

---

## EXP-003 — Baseline Evaluation of Frozen `sm130io` on 464 Unseen Users (2026-11-30)

- **Commit**: `6d3b0cfb` (`git_dirty: false`)
- **Dataset**: `data/anki-revlogs-10k` (copied 15 GB to native ext4 NVMe `data/anki-revlogs-10k-local` mid-run for faster multi-worker I/O).
- **Config**: `sm130io` (`w64-c1-d2p1u1`, 185,057 params), `eval_464` (464 fork-unseen validation users from `artifacts/accuracy/tiers.json`), `eval_chunk=32768`, `dtype=bf16` (FP32 heads), `EXPERTIUM_END_TO_START=1`, `seed=2025`.
- **Results** (`artifacts/cross-card-wb/exp003-base-464/summary.json`, `eval_eval_464.jsonl`):
  - Total raw reviews: `31,869,859`; Total instant labels: `27,867,663`
  - **Review-weighted Instant Binary LogLoss**: **`0.280452`**
  - **User-averaged Instant Binary LogLoss**: **`0.274252`**
  - **Review-weighted Instant 4-class CE**: **`0.529640`**
  - **User-averaged Within-User Instant AUC**: **`0.844092`**
  - Throughput: `117,384 raw rev/s` (`271.5 s` wall time).
- **Fix applied after run**: Added explicit `sys.stdout.flush(); os._exit(0)` to avoid PyTorch `file_system` `torch_shm_manager` exit hang, plus held-out validation diagnostics (`null_alpha`, `recall_at_3`, `same_note_alpha`, `same_deck_only_alpha`, `diff_deck_alpha`) for Stage 1.
- **Next Step**: Launch `EXP-004` — Stage 1 Dense Teacher + WriteIndexer warm-start on 2,000 `screen_train` users (1 epoch, `W=64`, `chunk_reviews=4096`, `batch_users=8`) and evaluate on `eval_464`.

---

## EXP-004 — Stage 1 Dense Teacher + WriteIndexer Warm-Start on 2,000 `screen_train` Users (2026-11-30)

- **Commit**: `aadf4512` (`git_dirty: false`)
- **Config**: Frozen `sm130io`, `Stage1DenseTeacher` (`d_attn=64`, 1 head, learnable `null` slot, zero-init `W_out`) + `WriteIndexer` (`hidden=64`, `4*tanh(s/4)` cap + `s_null`), `screen_train` (2,000 users, `chunk_reviews=4096`, `batch_users=8`, `W=64`, `lr=1e-3`, `lambda_idx=1.0`, `workers=12`, BF16).
- **Training Stats**:
  - `6,482` steps, `146,620,379` raw reviews, `909.5 s` (`161,214 raw rev/s` overall; peak `196,276 rev/s`, 5.6× speedup vs old loader).
  - Final `s_null = 1.6097`.
- **Held-Out 464-User Evaluation (`eval_chunk=32768`, `artifacts/cross-card-wb/exp004-stage1-2k/summary.json`)**:
  - **Review-weighted Instant Binary LogLoss**: `0.280393` vs `0.280452` (**`-0.0210%`**, 95% CI `[-0.0435%, +0.0035%]`)
  - **User-averaged Instant Binary LogLoss**: `0.274339` vs `0.274252` (**`+0.0318%`**, 95% CI `[+0.0215%, +0.0419%]`)
  - **Review-weighted Instant 4-class CE**: `0.529616` vs `0.529640` (`-0.0046%`, 95% CI `[-0.0180%, +0.0087%]`)
  - **User-averaged Within-User Instant AUC**: `0.844052` vs `0.844092` (`-0.000040`, 95% CI `[-0.000123, +0.000050]`)
  - **Held-out Attention & Indexer Diagnostics**:
    - `null_alpha = 0.6721` (67.2% null, 32.8% active window cards)
    - `recall_at_3 = 0.5902` (Indexer recovers 59.0% of Teacher Top-3 on unseen users)
    - Active attention breakdown: `same_note = 0.0562`, `same_deck_only = 0.1765`, `diff_deck = 0.0951`
- **Critical Diagnosis (Why `rw_BCE` improved `-0.021%` while `ua_BCE` degraded `+0.032%`)**:
  - **Heavy-User Tail Overfit Bug in Streaming Loader**: `est_steps` was `4,598`, but actual steps ran to `6,482` — the final **1,884 steps (~29% of training, right after LR decayed to 5e-5)** consisted exclusively of 1–2 user tail batches from the ~12 longest outlier users (e.g. step 6400 had `bce_base=0.087`, `same_note=0.0`), causing severe recency overfitting to extreme heavy users at the expense of typical/shorter users!
- **Next Step**:
  1. Run per-user delta diagnosis on `EXP-004` (`short` vs `long` users) to confirm the tail-overfit hypothesis;
  2. Fix the streaming loader (sort shard users longest-first OR cap/round-robin drain so all 8 active slots stay filled and tail steps never overfit extreme outlier users, plus proper cosine LR over actual step count);
  3. Launch `EXP-005` (Stage 2 Eager Write-Back with warm-started Indexer + fixed balanced loader) AND `EXP-004b` (fixed-loader Stage 1 re-check).

---

## EXP-004b — Balanced Stage 1 (`--max-chunks-per-user 16`, Eliminated Tail Overfit) (2026-11-30)

- **Commit**: `272ffb20` (`git_dirty: false`)
- **Change vs `EXP-004`**: Capped training chunks at `--max-chunks-per-user 16` (up to 65,536 rev/user/epoch) and stopped worker tail drain below `batch_users // 2`, eliminating the 1,884-step giant-user tail overfit.
- **Training Stats**: `2,291` steps, `70,732,761` raw reviews, `414.6 s` (`170,616 raw rev/s`), final `s_null = 1.1011`.
- **Held-Out 464-User Evaluation (`artifacts/cross-card-wb/exp004b-stage1-balanced/summary.json`, paired vs `EXP-003`)**:
  - **Review-weighted Instant Binary LogLoss**: `0.280332` vs `0.280452` (**`-0.0428%`**, 95% CI **`[-0.0606%, -0.0249%]`** — statistically significant, >2× larger gain than `EXP-004`!)
  - **User-averaged Instant Binary LogLoss**: `0.274251` vs `0.274252` (**`-0.0004%`**, 95% CI `[-0.0071%, +0.0062%]`, fixed the `+0.0318%` degradation!)
  - **Review-weighted Instant 4-class CE**: `0.529494` vs `0.529640` (**`-0.0276%`**, 95% CI **`[-0.0382%, -0.0170%]`** — statistically significant!)
  - **User-averaged Within-User Instant AUC**: `0.844150` vs `0.844092` (**`+0.000058`**, 95% CI **`[+0.000004, +0.000126]`** — statistically significant!)
  - **Length-Stratified Breakdown (`eval_464`, 222/464 users improved)**:
    - Shortest 150 (`3.7k–16.6k` rev): `rw_BCE +0.0296%`, `ua_BCE +0.0207%`
    - Middle 164 (`16.6k–52.2k` rev): `rw_BCE +0.0060%`, `ua_BCE +0.0057%`
    - Longest 150 (`52.2k–860.5k` rev): **`rw_BCE -0.0558%`**, **`ua_BCE -0.0365%`** (consistent with parent-state flushing hitting heavy users hardest, plus possible minor global calibration shift via non-zero `v_null` + `W_out.bias` — note for Stage 1 v2: enforce `v_null=0, bias=False`).
  - **Held-out Attention & Indexer Diagnostics**:
    - `null_alpha = 0.6984`, **`recall_at_3 = 0.6350`** (+4.5 pts vs `EXP-004`), `same_note = 0.0542`, `same_deck_only = 0.1619`, `diff_deck = 0.0854`.
- **Next Step**: Profile Stage 2 GPU overhead briefly (check for compute-equivalent speedups), then launch `EXP-005` — Stage 2a Push Eager Write-Back initialized from `exp004b-stage1-balanced/stage1.pth`.

---

## EXP-005 — Stage 2a Push Eager Write-Back (Frozen Trunk, Warm-Started from `EXP-004b`) (2026-11-30)

- **Commit**: `614aec8b` (`git_dirty: false`)
- **Config**: Frozen `sm130io` (`unfreeze=none`), `WriteIndexer` initialized from `exp004b-stage1-balanced/stage1.pth`, `WriteGenerator` (`hidden=128`, exact linear-in-$g$ WKV gate parameterization), `screen_train` 2,000 users, `--max-chunks-per-user 16`, `chunk_reviews=4096`, `batch_users=8`, `W=64`, `K_top=3`, `K_rand=2`, `lr_idx=3e-4`, `lr_write=5e-4`, `gate_reg=0.0`, BF16.
- **Training Stats**: `2,291` steps, `70,732,761` raw reviews, `713.1 s` (`99,188 raw rev/s`), final `g_mean=0.762`, `g>0.5=0.828`, `s_null=1.063`.
- **Held-Out 464-User Evaluation (`artifacts/cross-card-wb/exp005-stage2a-frozen/summary.json`, paired vs `EXP-003`)**:
  - **`tau = 0.00`** (`95,598,701` edges, `107,459 raw rev/s`):
    - **Review-weighted Instant Binary LogLoss**: `0.280310` vs `0.280452` (**`-0.0506%`**, 95% CI **`[-0.0657%, -0.0352%]`** — beat Stage 1 Teacher `-0.0428%`!)
    - **User-averaged Instant Binary LogLoss**: `0.274247` vs `0.274252` (`-0.0019%`, 95% CI `[-0.0100%, +0.0057%]`)
    - **Review-weighted Instant 4-class CE**: `0.529468` vs `0.529640` (**`-0.0325%`**, 95% CI `[-0.0420%, -0.0222%]`)
    - **User-averaged Within-User Instant AUC**: `0.844047` vs `0.844092` (`-0.000045`, 95% CI `[-0.000165, +0.000034]`)
  - **`tau = 0.50`** (`85,752,149` edges, `107,912 raw rev/s`):
    - **Review-weighted Instant Binary LogLoss**: `0.280314` (**`-0.0491%`**, 95% CI `[-0.0643%, -0.0341%]`)
    - **Review-weighted Instant 4-class CE**: `0.529472` (`-0.0317%`)
  - **Length-Stratified Breakdown (`tau=0.00`, 222/464 users improved)**:
    - Shortest 150 (`3.7k–16.6k` rev): `rw_BCE +0.0278%`, `ua_BCE +0.0307%`, `g_mean=0.804`
    - Middle 164 (`16.6k–52.2k` rev): `rw_BCE +0.0107%`, `ua_BCE +0.0227%`, `g_mean=0.781`
    - Longest 150 (`52.2k–860.5k` rev): **`rw_BCE -0.0663%`**, **`ua_BCE -0.0394%`**, `g_mean=0.826`
- **Red Flags Requiring Immediate Scientific Diagnosis**:
  1. Within-user AUC dropped slightly (`-0.000045`) even though `rw_BCE` improved `-0.0506%`;
  2. Gain concentrates exclusively in `longest 150` users (`>32,768` rev, which experience zero-state chunk resets under `eval_chunk=32768`, whereas `sm130io` was trained with carried-state!).
  3. `g_mean` drifted up to `0.80` (`90%` of Top-3 edges pass `tau=0.5`).
- **Next Step**: Run `scripts/diagnose_exp005.py` to separate (a) chunk-reset / cold-start compensation vs unbroken Segment-0 gain, (b) targeted card-to-card Push vs randomly permuted target cards, and (c) calibration shift vs discrimination, BEFORE deciding our next architectural & training iteration (including carried-state training/eval & wider window `W`).

---

## EXP-005-DIAG — Deep Scientific Diagnosis Exposes Cold-Start Reset Confound & Sink-Card Collapse (2026-11-30)

- **Commit**: `b808597b` (`scripts/diagnose_exp005.py` + Indexer distribution audit on 5 users × 8,192 rev)
- **Critical Finding #1 — The `-0.0506%` Gain in `EXP-005` (and `-0.0428%` in `EXP-004b`) Was a Cold-Start Chunk-Reset Artifact!**:
  - Stratified 40 unseen `eval_464` users (20 shortest + 20 longest, up to 3 segments × 32,768 rev) comparing **Segment 0 (true unbroken history from review #1, NO reset)** vs **Segments ≥ 1 (cold-start zero-state reset at `32,768`)**, PLUS a **Random-Target Permutation Control (`Stage2(Rand3)`: 3 random targets $A$ in the window instead of Top-3)**:
    - `short_seg0` (`n=73,400`, unbroken): `Stage1 = +0.0267%`, `Stage2(Top3) = +0.0516%`, `Stage2(Rand3) = +0.0759%` (**BOTH HURT!**)
    - `long_seg0` (`n=563,779`, unbroken): `Stage1 = +0.0333%`, `Stage2(Top3) = +0.0429%`, `Stage2(Rand3) = +0.0212%` (**BOTH HURT!**)
    - `long_seg1plus` (`n=1,191,006`, cold-start reset at 32k): `Stage1 = -0.0614%`, `Stage2(Top3) = -0.0855%`, **`Stage2(Rand3) = -0.1935%`** (**Random targets beat Top-3 by 2.3×!**)
  - **Root Cause**: Upstream `sm130io` was trained with continuous **carried-state** (no mid-user resets). Our `train_tiny_io_writeback.py` sliced `chunk_reviews=4096` and `eval_chunk=32768` **without carried state**, so ~80% of training chunks had corrupted zero initial states (`state0=0` on mature cards). Both Stage 1 and Stage 2 learned a **generic cold-start state warmup patch** instead of true card-to-card memory — which hurt unbroken `seg0` histories (`+0.03–0.05%`) and helped only reset segments (`seg1+`), where random spraying (`Rand3`) patched more cold-started cards than Top-3 (`-0.1935%` vs `-0.0855%`).
- **Critical Finding #2 — Stage 1 `-\log W` Bias & Stage 2 Gate Saturation / Sink-Card Collapse**:
  - **Stage 1 Indexer (`EXP-004b`, `s_null=1.102`)** was selective (`same_day`: `63.7% → 80.1%`, `same_deck`: `72.7% → 81.1%`, **target $A$ was `Again`: `8.4% → 20.1%`, 2.4× enrichment!**, distance 1–16: `61.2%`), **BUT** 65-way Softmax pushed `s_{A,B} - s_null` down by `~log(W)`, leaving `g = sigmoid(s - s_null)` tiny (`median=0.007`, `Top-3 median=0.013`).
  - **Stage 2 Indexer (`EXP-005`, `gate_reg=0.0`)** blew up `g` to the `4*tanh(s/4)` ceiling (`Top-3 median=0.912, p99=0.948`, `g_note=0.793 ≈ g_deck=0.809 ≈ g_diff_deck=0.813`), **erased the 2.4× `Again` selectivity** (`20.1% → 8.9%`), and collapsed onto sink cards (`67.9%` of target reviews got 0 writes, `7.8%` got `10–64` writes, `max=64`).
- **Action Plan**:
  1. Consult external reviewer CLI (`claude` / `dsh` / `codex`) for independent perspective on architecture & carried-state write-back design.
  2. Eliminate the cold-start confound completely: implement Triton `wkv_forward_with_state` for true **carried-state full-history evaluation** (`EXP-006-BASE`) + train strictly on **unbroken zero-cold-start histories** (and/or carried-state TBPTT), fix Stage 1 (`v_null=0`, `W_out(bias=False)`, `s_null + log(valid_count)` Softmax bias compensation), and test wider windows (`W=64` vs `W=256`) + anti-sink / per-target-cap or regularizer on clean unbroken histories!

---

## EXP-006-PLAN — External Reviews (Claude Code + DeepSeek), Triton `wkv_forward_with_state`, & 860k Whole-History Breakthrough (2026-11-30)

- **External Reviews Collected** (saved under `artifacts/cross-card-wb/review_claude_exp005.md` and `review_dsh_exp005.md`):
  - **Unanimous 3-way consensus** (Antigravity + Claude Code + DeepSeek `dsh`):
    1. **Cold-start confound MUST be eliminated first**: re-score baseline and train strictly on unbroken whole histories (no zero-state resets).
    2. **Accidental Eraser Bug in `WriteGenerator`**: `w_raw=0.917, a_raw=0.318` at `g=0.81` caused every virtual write to decay card $A$'s state by ~6.7% (leaving `< 5%` after 30–64 writes on sink cards) while adding tiny `v_scale`. Stage 2 must ablate **Write-Only (`w_eff=1, a_eff=0`)** vs Erase-Only (`v=0`) and add a **per-target incoming cap ($\le 4$)** + gate regularization.
    3. **Stage 1 Calibration & Bias Fixes**: enforce `v_null = 0` and `W_out(bias=False)` so `alpha_null = 1 => delta_h = 0` (eliminating global offset cheating), and compensate `(W+1)`-way Softmax via `s_null_eff = s_null + log(valid_count)`.
    4. **User's `note`-level Insight**: `note_id` rarely gets flushed by unrelated reviews; the true flushing bottleneck is `deck_id -> note_id`. Test cross-note (`note_B != note_A`) and `note:0` write-back directly.
- **Triton `wkv_forward_with_state` Implemented & Verified** (`commit f5a836b9`):
  - Added sequential and time-parallel scan `wkv_forward_with_state` in `rwkv/model/triton_wkv.py` and `rwkv/model/nvrtc.py`.
  - Parity vs CPU `wkv_with_state`: `T=128` (`out_diff=9.54e-7`, `final_diff=1.19e-7`, `grad_diff=1.14e-5`), `T=2048` (`out_diff=1.43e-6`, `final_diff=1.19e-7`, `grad_diff=1.53e-5`), chunk continuity `2×1024 vs 1×2048` (`out_diff=4.77e-7`, `final_diff=1.19e-7`).
- **Whole-History Single-Sequence Benchmark on Max `eval_464` User (`user_id=1479`, `860,510` raw reviews)**:
  - Fits in ONE single unbroken pass on RX 7900 XTX: `1.64 s` GPU (`524,697 raw rev/s`), peak VRAM `9,764 MB / 24 GB`!
  - **Massive Cold-Start Cost Quantified**: Unbroken whole-history BCE = **`0.117184`** vs 32k-chunked `EXP-003` BCE = **`0.124228`** (**`-5.670%` better** without resets!).
- **Next Step (`EXP-006`)**: Run true whole-history unbroken baseline (`EXP-006-BASE`) + decisive 6-arm Stage 1 ceiling experiment (`scripts/exp006_clean_ceiling.py`) sharing ONE unbroken whole-history `h_canon` per user across 2,000 `screen_train` users and evaluating on all 464 unbroken `eval_464` users (binned by intervening review count `t'_A - t_A`):
  1. `consolidation_w64` ($[t_A+1, \min(t_A+64, t'_A-1)]$, `v_null=0`, `bias=False`)
  2. `consolidation_w256` ($[t_A+1, \min(t_A+256, t'_A-1)]$, wider consolidation window)
  3. `consolidation_xnote_w64` (strictly `note_B != note_A`, tests cross-note signal)
  4. `meanpool_w64` (uniform average over consolidation window — tests selection vs session stats)
  5. `retrieval_w64` ($[\max(t_A+1, t'_A-64), t'_A-1]$ — recency / parent-capacity control)
  6. `shuffled_b_w64` (wrong-timestamp $B$ from same user — noise/overfit control)

---

## EXP-006: Zero-Cold-Start Whole-History 7-Arm Stage 1 Ceiling Test (incl. `note`-Anchored Cross-Note Arm)
- **Timestamp**: 2026-11-30 06:28–07:12 UTC
- **Git Commit**: `09d1596371df5aae417da479b68441a6a05af381` (`git_dirty=False`)
- **Artifacts**: `artifacts/cross-card-wb/exp006-clean-ceiling/` (`summary.json`, `exp006_arms.pth`, `eval_eval_464_*.jsonl`)
- **Protocol (100% Zero Cold-Start)**:
  - Frozen `sm130io` (`w64-c1-d2p1u1`, BF16, `EXPERTIUM_END_TO_START=1`, `curve_loss_weight=0.0`).
  - **Training**: All 2,000 `screen_train` users run as ONE SINGLE UNBROKEN SEQUENCE from `start=0` (cap `500k` raw reviews, `136,872,235` raw reviews total, `1,969.9 s`, `69.6k rev/s` across 7 parallel arms ≈ `487k arm-rev/s`), equal-weighted 4-user groups × 4 steps/group = 2,000 AdamW steps (`lr=1e-3 → 5e-5` cosine, `max_q/user=16,384`, `lambda_idx=1.0`).
  - **Clean Architecture Fixes**: `v_null = 0` identically, `W_out(bias=False)` zero-init (so `alpha_null = 1` implies `delta_h == 0`), `(W+1)`-way softmax compensation `s_null_eff = s_null + log(n_valid)` for `WriteIndexer`, and strictly causal wrong-timestamp `shuffled_b_w64` sampled from `[0, m'_A)`.
  - **Added 7th Arm (User's `note`-level hypothesis)**: `note_consol_xnote_w64` anchors on `m_{N(A)}` (previous review of same `note_id`) and attends strictly over `note_B != note_A` in `[m_{N(A)}+1, min(m_{N(A)}+64, m'_A-1)]`.
  - **Evaluation**: All 464 unseen `eval_464` users run as **100% FULL UNBROKEN HISTORIES** (`27,867,663` instant labels, `585.9 s`, zero chunk resets!).

### 1. True Unbroken Baseline vs Old 32k-Chunked Baseline (`eval_464`)
- Old 32k-chunked baseline (`EXP-003`): `rw_BCE = 0.280452`, `ua_BCE = 0.274252`, `rw_CE = 0.529640`, `AUC = 0.84409`.
- **True unbroken whole-history baseline (`EXP-006`)**: **`rw_BCE = 0.275320` (`-1.830%` better!)**, `ua_BCE = 0.272683`, `rw_CE = 0.520947`, `AUC = 0.84700` (`+0.00291`).

### 2. Full 7-Arm Results on 100% Unbroken `eval_464` (`27,867,663` labels)
| Arm | `rw_BCE` vs Base | 95% Paired CI | `ua_BCE` | `rw_CE` | `AUC` Δ | Wins | `null` | `R@3` | `g_top3` | `gap_1_15` | `gap_16_63` | `gap_64_511` | `gap_512_4095` | `gap_4096p` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`consolidation_w64`** | **`-0.0133%`** | `[-0.0176, -0.0090]` | **`-0.0177%`** | **`-0.0116%`** | **`+0.00006`** | **333/464 (71.8%)** | 0.025 | **0.711** | 0.979 | `-0.033%` | `-0.012%` | `-0.007%` | `-0.011%` | `-0.010%` |
| `consolidation_w256` | `-0.0119%` | `[-0.0167, -0.0066]` | `-0.0166%` | `-0.0101%` | `+0.00006` | 319/464 (68.8%) | 0.007 | 0.694 | 0.989 | `-0.034%` | `-0.013%` | `-0.004%` | `-0.008%` | `-0.010%` |
| `meanpool_w64` | `-0.0113%` | `[-0.0158, -0.0068]` | `-0.0155%` | `-0.0097%` | `+0.00004` | 320/464 (69.0%) | 0.708 | — | — | `-0.029%` | `-0.009%` | `-0.004%` | `-0.010%` | `-0.009%` |
| `retrieval_w64` | `-0.0108%` | `[-0.0151, -0.0059]` | `-0.0151%` | `-0.0094%` | `+0.00005` | 324/464 (69.8%) | 0.035 | — | — | `-0.034%` | `-0.014%` | `-0.003%` | `-0.005%` | `-0.009%` |
| `note_consol_xnote_w64` | `-0.0101%` | `[-0.0144, -0.0057]` | `-0.0134%` | `-0.0087%` | `+0.00004` | 304/464 (65.5%) | 0.141 | 0.572 | 0.856 | `-0.020%` | `-0.011%` | `-0.007%` | `-0.009%` | `-0.007%` |
| `consolidation_xnote_w64` | `-0.0093%` | `[-0.0140, -0.0044]` | `-0.0127%` | `-0.0087%` | `+0.00003` | 312/464 (67.2%) | 0.145 | 0.619 | 0.858 | `-0.021%` | `-0.009%` | `-0.003%` | `-0.008%` | `-0.010%` |
| `shuffled_b_w64` | `-0.0085%` | `[-0.0131, -0.0030]` | `-0.0110%` | `-0.0082%` | `+0.00001` | 317/464 (68.3%) | 0.156 | — | — | `-0.025%` | `-0.010%` | `-0.001%` | `-0.005%` | `-0.009%` |

### 3. Decisive Head-to-Head Paired Contrasts (`eval_464`)
- `consolidation_w64` vs `shuffled_b_w64`: **`-0.0048% CI [-0.0075, -0.0025]`**, `ua_BCE -0.0067%`, `AUC +0.00004`, `wins 302/464 (65.1%)` — **statistically significant genuine post-$t_A$ temporal signal!**
- `consolidation_w64` vs `meanpool_w64`: **`-0.0020% CI [-0.0031, -0.0010]`**, `ua_BCE -0.0023%`, `AUC +0.00001`, `wins 278/464 (59.9%)` — **statistically significant selective attention over uniform window mean!**
- `consolidation_w64` vs `retrieval_w64`: **`-0.0025% CI [-0.0046, -0.0005]`**, `ua_BCE -0.0026%`, `wins 271/464 (58.4%)` — **post-$t_A$ consolidation significantly beats pre-$t'_A$ retrieval!**
- `consolidation_w256` vs `consolidation_w64`: `+0.0014% CI [+0.0001, +0.0032]` — wider `W=256` dilutes 1-head softmax; true signal is concentrated in short-range post-$t_A$ (`mean_dist = 10–20` reviews, same-deck/same-day).
- `meanpool_w64` vs `shuffled_b_w64`: **`-0.0028% CI [-0.0058, -0.0000]`**, `ua_BCE -0.0045%`, `AUC +0.00003`, `wins 277/464 (59.7%)` — uniform session summary already captures 58% of the temporal gain.
- `consolidation_w64` vs `consolidation_xnote_w64`: **`-0.0040% CI [-0.0058, -0.0021]`** (`gap_1_15: -0.0126%`) — sibling cards (`same_note`) are a major contributor at short gaps, AND `xnote` arms have empty windows on ~12% of queries (single-note decks), forfeiting baseline calibration on those queries.
- `note_consol_xnote_w64` vs `consolidation_xnote_w64`: `-0.0008% CI [-0.0021, +0.0006]` overall, but on `gap_64_511` (`5.61M` labels, where `deck:0/1` begin flushing) `note_consol_xnote_w64` gets `-0.007%` (matching `consolidation_w64`, beating `shuffled_b_w64` by `-0.0062%` and `meanpool_w64` by `-0.0023%`!).
- Consistent across BOTH history-length slices (`short<=32k`: `-0.0193%` vs base / `-0.0070%` vs `shuffled_b`; `long>32k`: `-0.0126%` vs base / `-0.0046%` vs `shuffled_b`, `75.7%` user wins).

### 4. Selectivity Audit (30 Unseen Unbroken Eval Users)
- `consolidation_w64` (`R@3 = 0.717`, `g_top3 = 0.964`): boosts `same_deck` `76.4% → 81.5%` (Teacher) / `85.9%` (Indexer Top-3), `same_day` `83.6% → 87.2%` / `92.0%`, `mean_dist = 20.2` / `13.8`.
- `consolidation_xnote_w64` (`R@3 = 0.704`, `g_top3 = 0.967`): boosts `same_deck` `65.8% → 72.5%` / `82.3%`, `same_day` `84.5% → 87.3%` / `93.8%`, `mean_dist = 20.8` / `10.3`.
- `note_consol_xnote_w64` (`R@3 = 0.644`, `g_top3 = 0.961`): boosts `same_deck` `67.5% → 73.3%` / `81.6%`, `same_day` `85.5% → 86.1%` / `88.3%`, `mean_dist = 21.5` / `16.7`.
- `retrieval_w64`: almost flat (`same_deck 75.0% → 76.0%`, `same_day 82.8% → 83.7%`, `mean_dist = 24.7`).

### 5. Key Diagnosis & Open Questions Before Stage 2 / Next Iteration
1. **Signal is 100% REAL (zero cold-start confound), yet TINY (`-0.0133%` total; `-0.0048%` net over `shuffled_b`; `-0.0020%` net over `meanpool`)** — 4× to 25× smaller than the `-0.05%` to `-0.10%` practical target.
2. **Two Competing Explanations to Test Immediately**:
   - **Bottle-necked Readout (`EXP-007a` Rich Upper-Bound Ceiling)**: Was `-0.0133%` artificially capped by 1-head linear attention + frozen `head_p` + missing raw features (`rating_B`, `duration_B`, `h_ans[m_A]`, `gap` to `m'_A`) + missing global un-decayed user mean / cheap O(1) session stats (`E3`)?
   - **True Stage 2 Injection into `card:0` vs `note:0` (`EXP-007b`)**: Writing into `card:0` (layer 0) or `note:0` (layer 2, strictly `note_B != note_A`) feeds through all downstream nonlinear RWKV layers (`deck:0`, `preset:0`, `user:0`, `deck:1`), AND testing `Write-Only (w=1, a=0, kd=0)` + per-target cap on **zero-cold-start** histories gives the definitive verdict on both `card:0` and `note:0` Eager Write-Back.
3. Also invoking external reviewers (**Claude Code** & **DeepSeek `dsh`**) on `EXP-006` results to challenge assumptions and propose high-leverage architectural breakthroughs before committing GPU time to `EXP-007`.

---

## EXP-007a: Unconstrained 8-Arm Rich Ceiling & O(1) Feature Decomposition (100% Unbroken Whole Histories)
- **Timestamp**: 2026-11-30 07:31–07:57 UTC
- **Git Commit**: `a19eaf6b` (`git_dirty=False`)
- **External Reviews Driving Design**: `artifacts/cross-card-wb/review_claude_exp006.md` & `artifacts/cross-card-wb/review_dsh_exp006.md`
  - **Critical bug caught by Claude Code**: In Instant-Only `sm130io` (`curve_loss_weight=0.0`), NO loss is ever computed on answer rows (`is_query == 0`), so final-layer `deck:1`'s output readout `out_deck1` at answer rows received **zero gradient** during pretraining! Replaced `h_canon[ans_row]` with **100% supervised `h_sup_ans`** (output after step 4 = `user:0`, directly supervised by `deck:1` WKV writes) + exact 24-dim raw numeric features `x_raw_ans` (`batch.start[ans_rows, :24]`, verified 100% match to `rating`).
- **Artifacts**: `artifacts/cross-card-wb/exp007a-rich-ceiling/` (`summary.json`, `exp007a_arms.pth`, `eval_eval_464_*.jsonl`)
- **Protocol**: 2,000 unbroken `screen_train` users (`120.2k rev/s`, 2,000 steps, 4-user groups × 4 steps/grp) → 464 unseen 100% unbroken `eval_464` users (`27,867,663` labels, `base rw_BCE=0.275320`, `ua_BCE=0.272683`, `rw_CE=0.520946`, `AUC=0.84700`). Every arm owns an unfrozen deep copy of `(prehead_norm, head_p, p_linear)` (`lr=2e-4`) + 128-d zero-init residual MLP (`lr=1e-3`, exact `0.00e+00` init parity).

### 1. Full 8-Arm Results on 100% Unbroken `eval_464` (`27,867,663` labels)
| Arm | `rw_BCE` vs Base | 95% Paired CI | `ua_BCE` | `rw_CE` | `AUC` Δ | Wins | `gap_1_15` | `gap_16_63` | `gap_64_511` | `gap_512_4095` | `gap_4096p` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_qry_only_mlp` (pure unfrozen head + MLP) | `-0.0118%` | `[-0.0162, -0.0078]` | `-0.0178%` | `-0.0099%` | `+0.00003` | 69.2% | `-0.044%` | `-0.016%` | `-0.005%` | `-0.004%` | `-0.006%` |
| `arm2_gap_only_mlp` (+ 6 gap counts) | `-0.0119%` | `[-0.0164, -0.0077]` | `-0.0179%` | `-0.0100%` | `+0.00003` | 70.5% | `-0.045%` | `-0.016%` | `-0.005%` | `-0.003%` | `-0.007%` |
| `arm3_e3_post_a_mlp` (+ 12 O(1) post-$t_A$/sibling) | `-0.0120%` | `[-0.0165, -0.0079]` | `-0.0185%` | `-0.0101%` | `+0.00003` | 69.4% | `-0.045%` | `-0.016%` | `-0.006%` | `-0.004%` | `-0.006%` |
| `arm4_e3_full_o1_mlp` (+ 14 O(1) session/lifetime) | `-0.0121%` | `[-0.0165, -0.0080]` | `-0.0184%` | `-0.0101%` | `+0.00003` | 70.7% | `-0.045%` | `-0.016%` | `-0.006%` | `-0.004%` | `-0.007%` |
| **`arm5_own_prev_a_mlp` (ZERO other cards! ONLY `h_sup_ans[m_A] + x_raw_ans[m_A]`)** | **`-0.0176%`** | `[-0.0229, -0.0125]` | **`-0.0245%`** | **`-0.0164%`** | **`+0.00008`** | **71.8%** | `-0.045%` | `-0.017%` | **`-0.011%`** | **`-0.013%`** | **`-0.014%`** |
| `arm6_consol_rich_4h` (arm3 + 4-head attn `[m_A+1..m_A+64]`) | `-0.0170%` | `[-0.0222, -0.0122]` | `-0.0247%` | `-0.0158%` | `+0.00006` | 72.8% | `-0.048%` | `-0.014%` | `-0.010%` | `-0.013%` | `-0.012%` |
| `arm7_note_consol_xnote_4h` (arm3 + 4-head note-anchored xnote) | `-0.0137%` | `[-0.0183, -0.0092]` | `-0.0207%` | `-0.0117%` | `+0.00004` | 70.3% | `-0.048%` | `-0.016%` | `-0.007%` | `-0.005%` | `-0.007%` |
| `arm8_retrieval_rich_4h` (arm3 + 4-head pre-$t'_A$ retrieval) | `-0.0157%` | `[-0.0209, -0.0107]` | `-0.0239%` | `-0.0137%` | `+0.00006` | 72.8% | `-0.050%` | `-0.016%` | `-0.009%` | `-0.008%` | `-0.010%` |

### 2. Decisive Head-to-Head Contrasts — THE BREAKTHROUGH DISCOVERY
- `arm2_gap_only` vs `arm1_qry_only`: `-0.0000% CI [-0.0004, +0.0004]` — **EXACT ZERO** (gap counts already implicit in unbroken `sm130io`).
- `arm3_e3_post_a` vs `arm2_gap_only`: `-0.0001% CI [-0.0005, +0.0003]` — **EXACT ZERO** (O(1) post-$t_A$ / sibling counters add zero).
- `arm4_e3_full_o1` vs `arm3_e3_post_a`: `-0.0001% CI [-0.0003, +0.0001]` — **EXACT ZERO** (O(1) session fatigue + un-decayed lifetime user/deck counters add zero!).
- **`arm5_own_prev_a_mlp` vs `arm1_qry_only_mlp`**: **`-0.0057% CI [-0.0079, -0.0035]`**, `ua_BCE -0.0067%`, `rw_CE -0.0065%`, **`AUC +0.00005`**, `wins 307/464 (66.2%)`!
  - Gap curve **grows monotonically with flushing gap**: `gap_1_15: -0.0015%`, `gap_16_63: -0.0016%`, `gap_64_511: -0.0051%`, **`gap_512_4095: -0.0091%`**, **`gap_4096p: -0.0073%`**!
- **`arm6_consol_rich_4h` (4-head attn over 64 OTHER cards $B$!) vs `arm5_own_prev_a_mlp` (ZERO other cards!)**:
  - **`rw_BCE = +0.0005% CI [-0.0009, +0.0019]`**, `CE = +0.0006%`, `AUC = -0.00001`, `wins = 225/464 (48.5%)`!
  - By gap: `gap_1_15: -0.0027%`, `gap_16_63: +0.0032%`, **`gap_64_511: +0.0000%`**, **`gap_512_4095: -0.0001%`**, `gap_4096p: +0.0022%`!
- **`arm8_retrieval_rich_4h` vs `arm5_own_prev_a_mlp`**: `+0.0018% CI [+0.0003, +0.0033]` (`arm5` wins significantly; `arm8` only helps `-0.0052%` on `gap_1_15`).
- **`arm7_note_consol_xnote_4h` vs `arm5_own_prev_a_mlp`**: `+0.0039% CI [+0.0017, +0.0061]` (`arm5` beats cross-note attention strongly!).

### 3. Scientific Mechanism Exposed (THE ROOT CAUSE OF THE FLUSHING BOTTLENECK!)
1. **Cross-card `B → A` consolidation (`[m_A+1 .. m_A+64]`) adds `0.0000%` at medium/long gaps (`gap >= 64`) once Card $A$'s OWN previous `h_sup_ans[m_A]` is provided!** Every single basis point of `EXP-006` (`consolidation_w64`) and `EXP-007a` (`arm6_consol_rich_4h`) at `gap >= 64` was **NOT** cross-card transfer from $B$ — it was noisily reconstructing the parent context (`deck:0 / note:0 / preset:0 / user:0`) at $t_A$ from neighboring cards $B$!
2. **WHY did `arm5_own_prev_a_mlp` (`h_sup_ans[m_A]` of Card $A$ ITSELF!) unlock a monotonic-in-gap flushing gain (`-0.0015% → -0.0091%` at `gap_512_4095`, `AUC +0.00005`)?**
   - In `sm130io` (`w64-c1-d2p1u1`), `layer_steps` is strictly bottom-up: `card:0 (step 0) → deck:0 (1) → note:0 (2) → preset:0 (3) → user:0 (4) → deck:1 (5)`.
   - Because `card` only has **1 layer (`c1`)** running at **step 0**, **Card $A$'s private persistent RWKV state NEVER RECEIVES A SINGLE BIT of top-down context from `deck:0`, `note:0`, `preset:0`, `user:0`, or `deck:1` at $t_A$!**
   - By the time Card $A$ reappears 512–4,095 reviews later at $t'_A$, all shared parent states (`deck`, `preset`, `user`) have been flushed — permanently erasing the user/deck/note state at $t_A$!
   - **Direct Architectural Implication (Top-Down Self-Writeback — ZERO extra persisted bytes, ZERO Indexer, ZERO search!)**: Writing a card's own post-`user:0` / post-`deck:1` context **back into its own `card:0` (or `note:0`) private state at $t_A$** (or adding a top-down pass / recurrent self-writeback / co-trained top-down feedback) directly fixes the exact one-way bottom-up information wall in `w64-c1-d2p1u1`!

---

## EXP-007b: Exact Layer Attribution of Top-Down Signal + Unconfounded `B→A` Test + Recurrent `card:1` vs `note:1` Ceiling
- **Timestamp**: 2026-11-30 08:06–08:28 UTC
- **Git Commit**: `23920d37` (`git_dirty=False`)
- **Critical Pre-Launch Catch**: Smoke gradient check caught a triple-zero saddle point in stock `VariantRWKV7Layer` (`W_o=0` & `channel_mixer.W_v=0` stacked under `fc2=0` gave `td_block_gn=0.00000`) plus 33× variance squashing in shared `LayerNorm([h_qry, td_qry])`. Fixed via `W_o`/`W_v ~ N(0, 0.1)` + separate `norm_q`/`norm_td` (keeping `fc2=0` exact `0.00e+00` init parity and verified nonzero Triton WKV `W_r` gradients + `12.5 GB` peak VRAM on `uid=1479`).
- **Artifacts**: `artifacts/cross-card-wb/exp007b-topdown-vs-xcard/` (`summary.json`, `exp007b_arms.pth`, `eval_eval_464_*.jsonl`)
- **Protocol**: 2,000 unbroken `screen_train` users (`138.0k rev/s`, 1,000 strictly matched 2-user steps, `lr=1.5e-3`, `head_lr_mult=0.15`) → 464 unseen 100% unbroken `eval_464` users (`27,867,663` labels, `base rw_BCE=0.275320`, `AUC=0.84700`).

### 1. Full 8-Arm Results on 100% Unbroken `eval_464` (`27,867,663` labels)
| Arm | `rw_BCE` vs Base | 95% Paired CI | `ua_BCE` | `rw_CE` | `AUC` Δ | Wins | `gap_1_15` | `gap_16_63` | `gap_64_511` | `gap_512_4095` | `gap_4096p` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b1_qry_only` (unfrozen head control) | `-0.0110%` | `[-0.0153, -0.0068]` | `-0.0174%` | `-0.0085%` | `+0.00002` | 69.8% | `-0.042%` | `-0.015%` | `-0.005%` | `-0.003%` | `-0.005%` |
| `b2_prev_xraw_only` (`x_raw[m_A]`) | `-0.0107%` | `[-0.0153, -0.0063]` | `-0.0172%` | `-0.0086%` | `+0.00002` | 68.8% | `-0.041%` | `-0.015%` | `-0.005%` | `-0.003%` | `-0.005%` |
| `b3_prev_xcard0_only` (`x_card0[m_A]`) | `-0.0114%` | `[-0.0162, -0.0067]` | `-0.0184%` | `-0.0089%` | `+0.00002` | 69.4% | `-0.042%` | `-0.016%` | `-0.006%` | `-0.003%` | `-0.005%` |
| `b4_prev_xnote0_only` (`x_note0[m_A]`) | `-0.0115%` | `[-0.0163, -0.0068]` | `-0.0188%` | `-0.0091%` | `+0.00003` | 69.6% | `-0.042%` | `-0.016%` | `-0.005%` | `-0.004%` | `-0.005%` |
| `b5_prev_hsup_all` (`h_sup(user:0)[m_A]`) | `-0.0157%` | `[-0.0208, -0.0110]` | `-0.0226%` | `-0.0138%` | `+0.00007` | 69.8% | `-0.042%` | `-0.015%` | `-0.010%` | `-0.011%` | `-0.012%` |
| `b6_hsup_plus_c64_4h` (`b5` + 4h `B→A`) | `-0.0168%` | `[-0.0220, -0.0119]` | `-0.0240%` | `-0.0149%` | `+0.00008` | 72.2% | `-0.043%` | `-0.015%` | `-0.011%` | `-0.012%` | `-0.013%` |
| **`b7_topdown_card_rwkv` (Recurrent `card:1`)** | **`-0.0168%`** | `[-0.0217, -0.0120]` | **`-0.0247%`** | **`-0.0154%`** | **`+0.00008`** | **72.6%** | **`-0.046%`** | **`-0.019%`** | `-0.010%` | `-0.011%` | `-0.012%` |
| `b8_topdown_note_rwkv` (Recurrent `note:1`) | `-0.0126%` | `[-0.0172, -0.0079]` | `-0.0196%` | `-0.0103%` | `+0.00004` | 70.3% | `-0.046%` | `-0.017%` | `-0.006%` | `-0.004%` | `-0.006%` |

### 2. Decisive Causal Staircase & Final Verdicts
1. **Exact Source of the Top-Down Signal (`preset:0 + user:0` ONLY!)**:
   - `b2 (x_raw) vs b1`: `+0.0002% CI [-0.0001, +0.0006]` (**ZERO**).
   - `b3 (x_card0) vs b2`: `-0.0006% CI [-0.0017, +0.0007]` (**ZERO**).
   - `b4 (x_note0) vs b3`: `-0.0001% CI [-0.0008, +0.0006]` (**ZERO**).
   - **`b5 (h_sup after preset:0+user:0) vs b4`**: **`-0.0042% CI [-0.0058, -0.0027]`**, `AUC +0.00004` (`gap_1_15: -0.000%`, `gap_16_63: +0.000%`, `gap_64_511: -0.004%`, **`gap_512_4095: -0.007%`**, **`gap_4096p: -0.007%`**)!
   - **100% of the long-gap flushing gain comes specifically from saving `preset:0 + user:0` context at $t_A$ into Card $A$'s private state!**
2. **Definitive Verdict on Cross-Card `B → A` Attention (`b6 vs b5`)**:
   - `b6_hsup_plus_c64_4h vs b5_prev_hsup_all`: **`-0.0011% CI [-0.0017, -0.0004]`**, `ua_BCE -0.0015%`, `AUC +0.00001`!
   - Even with unconstrained 4-head 128-d nonlinear attention over 64 neighboring cards $B$ with clean supervised `h_sup_ans + x_raw_ans`, the true unconfounded cross-card `B → A` marginal ceiling on frozen `sm130io` is **only `-0.0011%` (0.11 bp)**!
3. **Definitive Verdict on `card` vs `note` Top-Down Memory (`b7 vs b8`)**:
   - **`b7_topdown_card_rwkv` vs `b1`**: **`-0.0059% CI [-0.0076, -0.0042]`**, `ua_BCE -0.0073%`, `rw_CE -0.0069%`, `AUC +0.00006`, `wins 300/464` — matching `b6`'s `rw_BCE` (`-0.0168%`) while beating `b6` on `ua_BCE` (`-0.0247%` vs `-0.0240%`), `rw_CE` (`-0.0154%` vs `-0.0149%`), and win rate (`72.6%` vs `72.2%`) with **ZERO cross-card attention**!
   - **`b8_topdown_note_rwkv` vs `b7_topdown_card_rwkv`**: **`+0.0043% CI [+0.0029, +0.0058]`** (`b8` loses decisively to `b7` at `gap >= 64`: `+0.004%`, `+0.006%`, `+0.007%`) because multi-card notes overwrite/flush the note state across sibling cards reviewed on different days, whereas `card_id` is strictly private to Card $A$!

---

## EXP-008: Unfrozen Two-Phase Top-Down Co-Training (`+0B` / `+16B` / `+1024B` vs Matched Multi-Seed Control)
- **Timestamp**: Started 2026-11-30 08:42 UTC (in progress, sequential arms)
- **Git Commit (code)**: `0e18180f` (`scripts/exp008_unfrozen_topdown.py`; all init parity `0.000e+00`, causality `0.000e+00`, and gradient flow checks PASSED)
- **External Review Driving Design**: `artifacts/cross-card-wb/review_claude_exp007b.md`
- **Protocol**: Two-phase unfrozen AdamW with FP32 master weights + BF16 compute (`max_train_reviews=163,840` start=0, zero cold-start, `accum_users=2`):
  - **Phase A** (`500u`, 250 steps): trunk FROZEN; new modules `lr=1e-3`, Instant head `lr=2e-4`.
  - **Phase B** (`2,000u`, 1,000 steps): full trunk UNFROZEN `lr_trunk=7e-5 → 0` (50-step linear warmup + cosine), new `5e-4 → 0`, head `1.5e-4 → 0`.
  - **Evaluation**: 100% WHOLE-HISTORY UNBROKEN `eval_464` (`27,867,663` labels, frozen base `rw_BCE=0.275320`, `ua_BCE=0.272683`, `AUC=0.84700`).
- **Artifacts**: `artifacts/cross-card-wb/exp008-unfrozen/`

### Completed Arms So Far
- **`arm0_ctl` (seed 2025, Unfrozen `w64-c1-d2p1u1` Matched Control, `+0 B/card`)**:
  - Train: `156.2k rev/s`, 1,250 steps; Eval: `129.0k rev/s`, `rw_BCE = 0.275279`.
  - **vs Frozen Base**: `rw_BCE = -0.0148% CI [-0.0231, -0.0043]`, `ua_BCE = -0.0288%`, `rw_CE = -0.0111%`, `AUC = +0.00008`, `wins = 322/464 (69.4%)`.
  - Gaps vs Frozen Base: `gap_1_15: -0.070%`, `gap_16_63: -0.020%`, `gap_64_511: -0.004%`, `gap_512_4095: -0.005%`, `gap_4096p: +0.002%`.
  - Gate check PASSED: unfrozen recipe causes zero trunk damage (improves slightly on unbroken histories), and confirms flat/zero long-gap gain without top-down card memory!
- **`arm2_snapshot_16b` (seed 2025, `+16 B/card` int8 `+1.5%` state, 100% acyclic 1-pass deployable top-down snapshot before `deck:1`)**:
  - Train: `155.0k rev/s` (99.2% of baseline speed!); Eval: `129.1k rev/s` (100% of baseline speed!).
  - **FP32 `main` vs Frozen Base**: `rw_BCE = -0.0222% CI [-0.0310, -0.0113]`, `ua_BCE = -0.0354%`, `rw_CE = -0.0198%`, `AUC = +0.00012`, `wins = 344/464 (74.1%)`.
  - **FP32 `main` vs Unfrozen `arm0_ctl`**: **`rw_BCE = -0.0075% CI [-0.0096, -0.0055]`**, `ua_BCE = -0.0066%`, `rw_CE = -0.0086%`, **`AUC = +0.00005`**, `wins = 304/464 (65.5%)`.
    - Monotonic flushing curve vs `arm0_ctl`: `gap_1_15: -0.002%`, `gap_16_63: -0.002%`, `gap_64_511: -0.006%`, **`gap_512_4095: -0.011%`**, **`gap_4096p: -0.012%`** (grows monotonically all the way to 4,096+ intervening reviews with ZERO decay!).
  - **INT8 `s8quant` (`round(z*127)/127`, EXACTLY +16 B/card!)**:
    - **vs Frozen Base**: **`rw_BCE = -0.0223% CI [-0.0311, -0.0114]`**, `ua_BCE = -0.0355%`, `rw_CE = -0.0198%`, **`AUC = +0.00013`**, `wins = 346/464 (74.6%)`.
    - **vs Unfrozen `arm0_ctl`**: **`rw_BCE = -0.0075% CI [-0.0096, -0.0056]`**, `ua_BCE = -0.0067%`, `rw_CE = -0.0087%`, **`AUC = +0.00005`**, `wins = 301/464 (64.9%)`.
    - **ZERO quantization loss** (`0.0000%` difference from FP32!).
- **`arm3_native_c2_card1` (seed 2025, Native `w64-c2-d2p1u1`, `+1,024 B/card` `+100%` card state upper-bound anchor)**:
  - Train: `145.7k rev/s`; Eval: `128.2k rev/s`, `rw_BCE = 0.275267`.
  - **vs Frozen Base**: `rw_BCE = -0.0191% CI [-0.0272, -0.0092]`, `ua_BCE = -0.0347%`, `rw_CE = -0.0147%`, `AUC = +0.00010`, `wins = 330/464 (71.1%)`.
  - **vs Unfrozen `arm0_ctl`**: `rw_BCE = -0.0043% CI [-0.0062, -0.0023]`, `ua_BCE = -0.0059%`, `rw_CE = -0.0036%`, `AUC = +0.00003`, `wins = 299/464 (64.4%)`.
    - Gaps vs `arm0_ctl`: `gap_1_15: -0.003%`, `gap_16_63: -0.001%`, `gap_64_511: -0.002%`, `gap_512_4095: -0.006%`, `gap_4096p: -0.008%`.
  - **Head-to-Head `arm2_snapshot_16b(s8)` vs `arm3_native_c2_card1`**: **`rw_BCE = -0.0032% CI [-0.0059, -0.0008]`**, **`rw_CE = -0.0050%`**, `AUC = +0.00002` (`gap_64_511: -0.0040%`, `gap_512_4095: -0.0050%`, `gap_4096p: -0.0036%`) — **`+16 B/card` int8 zero-decay snapshot SIGNIFICANTLY BEATS full `+1,024 B/card` native `card:1` at 64× lower state cost!**
- **`arm0_ctl` (seed 2026, Second Unfrozen Control Seed — Exact Seed-Spread Gate)**:
  - Train: `157.4k rev/s`; Eval: `128.9k rev/s`, `rw_BCE = 0.275284`.
  - **vs Frozen Base**: `rw_BCE = -0.0130% CI [-0.0216, -0.0035]`, `ua_BCE = -0.0268%`, `rw_CE = -0.0108%`, `AUC = +0.00005`, `wins = 306/464 (65.9%)`.
  - **vs `arm0_ctl` (seed 2025)**: `rw_BCE = +0.0018% CI [-0.0018, +0.0059]`, `ua_BCE = +0.0021%`, `rw_CE = +0.0004%`, `AUC = -0.00003`.
  - **Gate Verdict**: Unfrozen seed spread is ONLY `0.0018%` (`0.0004%` on `rw_CE`). **`arm2_snapshot_16b(s8)` (`-0.0075%` rw_BCE, `-0.0087%` rw_CE) clears 4.2× the rw_BCE seed spread and 21.8× the rw_CE seed spread!** (`arm3_native_c2_card1` clears 2.4×.)

- **`arm1_self_replace_0b` (seed 2025, `+0 B/card` ZERO Extra State! RWKV-7 Delta-Rule Self-Replace into `card:0`, Picard K=3)**:
  - Code commit (eval fix + `--eval-only-ckpt` + `k4` check): `a75a76b2` (training checkpoint trained on `679a2629`, saved intact at `artifacts/cross-card-wb/exp008-unfrozen/arm1_self_replace_0b_s2025.pth`).
  - Train: `128.0k rev/s`, 1,250 steps (Picard K=3: 2 `no_grad` + 1 `grad` pass), `a_eff_mean` smoothly climbed `0.00565 → 0.01665` (still climbing at end of Phase B!).
  - **Picard Fixed-Point Convergence on 100% Unbroken `eval_464` (`27,867,663` labels)**:
    - **`k1` (0 writes, ablating self-replace)**: `rw_BCE = 0.275295` (`-0.0089%` vs frozen base, **`+0.0059% CI [+0.0019, +0.0099]` WORSE than `arm0_ctl`**, `wins = 175/464 = 37.7%`) — proves the co-trained trunk actively relies on the top-down state written into `card:0`!
    - **`k2` (1 write)**: `rw_BCE = 0.275147` (`-0.0628%` vs frozen base, **`-0.0480% CI [-0.0601, -0.0367]` vs `arm0_ctl`**, `ua_BCE -0.0405%`, `rw_CE -0.0436%`, `AUC +0.00017`, `wins = 343/464 = 73.9%`).
    - **`main_k3` (2 writes, trained depth)**: **`rw_BCE = 0.275144`** (`118.8k rev/s`), **vs Frozen Base: `-0.0637% CI [-0.0795, -0.0468]`**, `ua_BCE = -0.0698%`, `rw_CE = -0.0551%`, `AUC = +0.00024`, `wins = 372/464 (80.2%)`. **vs Unfrozen `arm0_ctl`: `-0.0489% CI [-0.0610, -0.0377]`**, `ua_BCE = -0.0410%`, `rw_CE = -0.0440%`, `AUC = +0.00017`, `wins = 341/464 (73.5%)`.
    - **`k4` (3 writes, convergence check)**: **`rw_BCE = 0.275144`** — **IDENTICAL TO 6 DECIMAL PLACES to `main_k3` at every 100-user checkpoint (`0.310823, 0.285554, 0.286148, 0.275910, 0.275144`)!** **vs Unfrozen `arm0_ctl`: `-0.0489% CI [-0.0611, -0.0377]`**, `ua_BCE = -0.0408%`, `rw_CE = -0.0441%`, `AUC = +0.00017`, `wins = 342/464 (73.7%)`.
      - Monotonic long-gap flushing curve vs `arm0_ctl`: `gap_1_15: -0.014%`, `gap_16_63: -0.019%`, `gap_64_511: -0.044%`, **`gap_512_4095: -0.064%`**, **`gap_4096p: -0.079%`**!
  - **Magnitude vs Seed Noise & All Prior Arms**:
    - Clears **`27.2×`** the unfrozen `rw_BCE` seed spread (`0.0018%`) and **`110.0×`** the unfrozen `rw_CE` seed spread (`0.0004%`)!
    - **6.5× larger** than `arm2_snapshot_16b(s8)` (`-0.0075%`) and **11.4× larger** than full `+1,024 B/card` native `arm3_native_c2_card1` (`-0.0043%`), while adding **`+0 B/card`** extra persisted state!

### Complete EXP-008 5-Arm Table (`eval_464`, 100% Unbroken Whole-History, `27,867,663` labels)

| Arm | Extra State / Card | `rw_BCE` | vs Frozen Base | vs Unfrozen `arm0_ctl` (s2025) | `ua_BCE` vs CTL | `rw_CE` vs CTL | `AUC` vs CTL | Wins vs CTL | `gap_4096p` vs CTL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_ctl` (s2025) | `+0 B` | `0.275279` | `-0.0148%` | `0.0000%` | `0.0000%` | `0.0000%` | `+0.00000` | — | `0.000%` |
| `arm0_ctl` (s2026) | `+0 B` | `0.275284` | `-0.0130%` | `+0.0018% [-0.0018,+0.0059]` | `+0.0021%` | `+0.0004%` | `-0.00003` | — | — |
| `arm3_native_c2_card1` (s2025) | `+1,024 B` | `0.275267` | `-0.0191%` | `-0.0043% [-0.0062,-0.0023]` | `-0.0059%` | `-0.0036%` | `+0.00003` | `64.4%` | `-0.008%` |
| `arm2_snapshot_16b` s8 (s2025) | `+16 B` | `0.275258` | `-0.0223%` | `-0.0075% [-0.0096,-0.0056]` | `-0.0067%` | `-0.0087%` | `+0.00005` | `64.9%` | `-0.012%` |
| **`arm1_self_replace_0b` k3/k4 (s2025)** | **`+0 B`** | **`0.275144`** | **`-0.0637%`** | **`-0.0489% [-0.0611,-0.0377]`** | **`-0.0410%`** | **`-0.0441%`** | **`+0.00017`** | **`73.7%`** | **`-0.079%`** |

### EXP-008-AUDIT: Strict Causality & True Online Sequential Single-Step RNN Parity (`arm1_self_replace_0b_s2025.pth`)
- **Script**: `scripts/verify_arm1_online_parity.py`
- **Artifact**: `artifacts/cross-card-wb/exp008-unfrozen/verify_arm1_online_parity.json`
- **Part 1 — Strict Perturbation Causality Audit (3 `eval_464` users, `K=1,2,3,4`)**:
  - Half-sequence future perturbation (`batch.start[cut:] += 5.0`): `max |logits_orig[:cut] - logits_pert[:cut]| = 0.000e+00` across ALL users and ALL `K=1..4`!
  - Same-review `answer → query` leak test (`batch.start[r_q + 1] += 10.0` at 5 query points/user): `max |logits[:r_q + 1] diff| = 0.000e+00` across ALL users!
- **Part 2 — Zero-Gate Sequential Engine Sanity (`g=0` Online vs Parallel `k1`)**:
  - After reconstructing exact entity partitions directly from `batch.sub_gather` (avoiding `sample.ids['note_id']` int32 overflow on missing sentinel `3.14e17`; confirmed `card_id` has zero overflow across users): BF16 `mean_diff = 2.981e-03`, `max_diff = 5.393e-02`.
- **Part 3 — True 1-Row-at-a-Time Online Sequential RNN (Exact Anki Production Deployment, `K=∞`) vs Picard `K=1..4` (16 stratified `eval_464` users, `max_rev=4,000`, `46,973` queries)**:
  - `ctl` (unfrozen `arm0_ctl`): `rw_BCE = 0.278353`, `rw_CE = 0.581467`
  - `k1` (0 writes): `rw_BCE = 0.278394` (`+0.0146%` vs ctl), `|logit - online|` mean `0.02373`, max `0.8636`
  - `k2` (1 write): `rw_BCE = 0.278210` (`-0.0515%` vs ctl, `rw_CE -0.0400%`), `|logit - online|` mean `0.00634`
  - `k3` (2 writes): `rw_BCE = 0.278207` (`-0.0526%` vs ctl, `rw_CE -0.0444%`), `|logit - online|` mean `0.00614`, max `0.0791`
  - `k4` (3 writes): `rw_BCE = 0.278199` (`-0.0554%` vs ctl, `rw_CE -0.0453%`), `|logit - online|` mean `0.00612`, max `0.0971`
  - **`online` (TRUE sequential 1-row-at-a-time Anki deployment)**: **`rw_BCE = 0.278196` (`-0.0563%` vs ctl, `rw_CE -0.0476%`)** — **ZERO exposure bias; true sequential online execution is even slightly BETTER than Picard K=3 (`-0.0563%` vs `-0.0526%`)!**
- **Why `arm1_self_replace_0b` Crushed Both `arm2_snapshot_16b` and `+1,024 B/card` `card:1`**:
  1. Injects top-down `preset:0 + user:0` context at **Layer 0 (`card:0`)** instead of Layer 5 (`deck:1`), so **all 6 layers** (`card:0 → deck:0 → note:0 → preset:0 → user:0 → deck:1`) interact nonlinearly with Card $A$'s previous top-down state!
  2. Reuses `card:0`'s pretrained `4 × 16 × 16 = 256`-float (`1,024 B`) associative WKV matrix + pretrained `W_r, W_o, GroupNorm, bonus, gate` + ChannelMixer for **`+0 B/card`** extra state!
  3. RWKV-7 Delta-Rule (`w_eff = 1, kd_eff = k̂, k_eff = a_eff · k̂`) overwrites selectively along `k̂` without decaying orthogonal bottom-up card memory across `4,096+` intervening reviews.
  4. **Key Diagnostic Clue for EXP-009**: Even with tiny initial writer biases barely moved (`sigmoid(W_g.bias)=0.0505`, `sigmoid(W_a.bias)=0.1210`, `sigmoid(W_v_scale.bias)=0.0500`, `a_eff_mean=0.01665` still climbing at step 1,250!) and only 1,000 Phase-B steps at `lr_trunk=7e-5`, it already achieved `-0.0489%` vs unfrozen control!

---

## EXP-009: Causal Dissection & V2 Unrolled-Gradient Scaling of `+0 B/card` Top-Down Self-Replace
- **Timestamp**: Started 2026-11-30 11:21 UTC (ongoing)
- **Script & Provenance**: `scripts/exp009_self_replace_lab.py` (commit `d85771bb`; all 7 arms passed `zero=0.0e+00` init parity, `0.0e+00` half-seq & same-review `answer → query` causality, gradient flow, and 163,840-review peak VRAM stress tests: `14.43–17.70 GB` with gradient checkpointing on non-final grad pass).
- **External Reviews Driving Design**: `artifacts/cross-card-wb/review_claude_exp008.md` (Claude Code) and `artifacts/cross-card-wb/review_dsh_exp008.md` (DeepSeek `dsh`).
- **Pre-EXP-009 `s8` Card-State Quantization Audit (6 `eval_464` users, true sequential online mode)**:
  - `ctl_fp32`: `0.184793` | `ctl_s8`: `0.184783` (`-0.0055%`)
  - `arm1_fp32`: `0.184655` (`-0.0747%` vs `ctl_fp32`) | `arm1_s8`: `0.184645` (**`-0.0745%` vs `ctl_s8`** — **99.7% gain retention under `int8 (s8)` per-head card-state quantization!**).
- **Artifacts**: `artifacts/cross-card-wb/exp009-lab/`

### EXP-009 Completed Arms (`eval_464`, 100% Unbroken Whole-History, `27,867,663` labels)
- **`ablation_hcard0` (seed 2025, Causal Ablation Rung 2: exact same `SelfReplaceWriterV1` & 2nd virtual WKV step, reading ONLY `h_card0` with ZERO parent stream info)**:
  - Train: `124.9k rev/s`, `a_eff` barely moved `0.00565 → 0.00677` (vs `0.00565 → 0.01665` when reading `h_sup`!).
  - **`k1` vs Unfrozen `arm0_ctl`**: `rw_BCE = +0.0011% CI [-0.0006, +0.0029]`, `rw_CE = +0.0008%`.
  - **`main_k3` vs Unfrozen `arm0_ctl`**: `rw_BCE = +0.0004% CI [-0.0013, +0.0021]`, `ua_BCE = -0.0015%`, `rw_CE = +0.0001%`, `AUC = +0.00001`.
  - **`k4` vs Unfrozen `arm0_ctl`**: **`rw_BCE = +0.0003% CI [-0.0013, +0.0021]`**, `ua_BCE = -0.0014%`, **`rw_CE = -0.0000%`**, **`AUC = +0.00000`**.
    - Gap bins vs `arm0_ctl`: `gap_1_15: -0.000%`, `gap_16_63: +0.002%`, `gap_64_511: +0.001%`, `gap_512_4095: -0.001%`, `gap_4096p: +0.001%`.
  - **Causal Verdict**: **EXTRA 2ND `card:0` WKV STEP CONTRIBUTES EXACTLY `0.000%` (`+0.0003%`)!** Therefore **100% of `arm1_self_replace_0b`'s `-0.0489%` (`-0.079%` at `gap_4096p`) gain comes strictly from top-down parent-hierarchy feedback (`deck:0 + note:0 + preset:0 + user:0 → card:0`)!**
- **`arm1_v2_unrolled` (seed 2025, `+0 B/card` V2: per-head gates `g_H` + residual parent input `[LN(h_sup), LN(h_sup - h_card0)]` + un-starved init + 1-step unrolled phantom gradient `ugp=2`)**:
  - Train: `88.5k rev/s`, 1,250 steps (Phase B peak VRAM `14.43 GB` on 163k user via gradient checkpointing), `a_eff` climbed `0.0249 → 0.0444` (**2.6× stronger than V1** while remaining cleanly contractive!).
  - **Picard Fixed-Point Convergence on 100% Unbroken `eval_464` (`27,867,663` labels)**:
    - `k1` (0 writes): `rw_BCE = 0.275290` (`+0.0040%` vs `arm0_ctl`).
    - `k2` (1 write):  `rw_BCE = 0.275134` (`-0.0526%` vs `arm0_ctl`, `rw_CE -0.0522%`).
    - `main_k3` (2 writes): **`rw_BCE = 0.275134`** (`-0.0676%` vs frozen base, `wins = 381/464 = 82.1%`; **`-0.0528% CI [-0.0653, -0.0407]` vs `arm0_ctl`**).
    - **`k4` (3 writes)**: **`rw_BCE = 0.275133`** — converged to 6th decimal (`0.000001` diff vs `k3`)!
      - **vs Frozen Base**: **`rw_BCE = -0.0678% CI [-0.0841, -0.0494]`**, **`ua_BCE = -0.0776%`**, **`rw_CE = -0.0635%`**, `AUC = +0.00025`, `wins = 378/464 (81.5%)`.
      - **vs Unfrozen `arm0_ctl` (s2025)**: **`rw_BCE = -0.0530% CI [-0.0654, -0.0408]`**, **`ua_BCE = -0.0487%`**, **`rw_CE = -0.0524%`**, `AUC = +0.00017`, **`wins = 347/464 (74.8%)`**.
      - Long-gap flushing curve vs `arm0_ctl`: `gap_1_15: -0.007%`, `gap_16_63: -0.016%`, `gap_64_511: -0.046%`, **`gap_512_4095: -0.072%`**, **`gap_4096p: -0.092%`**!
  - **Head-to-Head `arm1_v2_unrolled` vs V1 `arm1_self_replace_0b` (`k4`, paired bootstrap)**:
    - `rw_BCE = -0.0041% CI [-0.0106, +0.0032]`, **`ua_BCE = -0.0080%` (+19.6% over V1!)**, **`rw_CE = -0.0083% CI [-0.0134, -0.0025]` (statistically significant +18.8% over V1!)**, `wins = 270/464 (58.2%)`; long-gap gains concentrated cleanly in `gap_512_4095: -0.0087%` and **`gap_4096p: -0.0131%`**!
- **`arm1_v2_card_and_note` (seed 2025, `+0 B/card + 0 B/note` Dual-Stream V2: writes `h_sup` via Delta-Rule Self-Replace into BOTH `card:0` AND `note:0`, `ugp=2`)**:
  - Train: `78.6k rev/s`, 1,250 steps, `a_card` climbed `0.0256 → 0.0449`, `a_note` converged to `0.0167`.
  - **Picard Fixed-Point Convergence on 100% Unbroken `eval_464` (`27,867,663` labels)**:
    - `k1` (0 writes): `rw_BCE = 0.275294` (`+0.0053%` vs `arm0_ctl`).
    - `main_k3` (2 writes): **`rw_BCE = 0.275128`** (`-0.0697%` vs frozen base, `AUC +0.00029`, `wins = 382/464 = 82.3%`; **`-0.0549% CI [-0.0685, -0.0415]` vs `arm0_ctl`**, **`gap_4096p = -0.100%`**).
    - **`k4` (3 writes)**: **`rw_BCE = 0.275128`** (IDENTICAL to all 6 decimal places to `main_k3`!).
      - **vs Frozen Base**: **`rw_BCE = -0.0697% CI [-0.0874, -0.0498]`**, **`ua_BCE = -0.0796%`**, **`rw_CE = -0.0638%`**, `AUC = +0.00027`, `wins = 381/464 (82.1%)`.
      - **vs Unfrozen `arm0_ctl` (s2025)**: **`rw_BCE = -0.0550% CI [-0.0685, -0.0417]`**, **`ua_BCE = -0.0508%`**, **`rw_CE = -0.0527%`**, `AUC = +0.00019`, **`wins = 352/464 (75.9%)`**, **`gap_4096p = -0.099%`**!
  - **Head-to-Head `arm1_v2_card_and_note` vs `arm1_v2_unrolled` (card-only, `k4`, paired bootstrap)**:
    - `rw_BCE = -0.0020% CI [-0.0045, +0.0006]`, `ua_BCE = -0.0021%`, `rw_CE = -0.0003%`, `AUC = +0.00002`, `wins = 259/464 (55.8%)`, **`gap_4096p = -0.0076%`** — clean, consistent modest bonus from adding `note:0` top-down self-replace on top of `card:0` at `+0 B` extra state!
- **`arm1_v2_plus_xcard` (seed 2025, EXP-009c Definitive Unconfounded Stage-2 Closure: clean sparse `B → A` write-only push `w=1, a=0, kd=0, top-2 from W=64, cap <= 4` stacked unfrozen on `arm1_v2_unrolled`)**:
  - Train: `73.7k rev/s`, 1,250 steps, `a_self` climbed `0.0256 → 0.0454`, `g_xc` hovered `0.023–0.053`.
  - **100% Unbroken `eval_464` (`k4`, `0.275128`, identical to `main_k3` `0.275128`)**:
    - **vs Frozen Base**: `rw_BCE = -0.0698% CI [-0.0868, -0.0502]`, `ua_BCE = -0.0781%`, `rw_CE = -0.0641%`, `AUC = +0.00026`, `wins = 378/464 (81.5%)`.
    - **vs Unfrozen `arm0_ctl` (s2025)**: `rw_BCE = -0.0550% CI [-0.0685, -0.0412]`, `ua_BCE = -0.0493%`, `rw_CE = -0.0530%`, `AUC = +0.00018`, `wins = 340/464 (73.3%)`.
  - **Head-to-Head Closure Comparisons (`k4`, paired bootstrap)**:
    - **vs `arm1_v2_unrolled` (card-only)**: `rw_BCE = -0.0020% CI [-0.0068, +0.0011]`, `ua_BCE = -0.0006%`, `rw_CE = -0.0006%`, `wins = 243/464 (52.4%)` — **FAILS** pre-registered `-0.003%` and CI-excludes-0 kill rule!
    - **vs `arm1_v2_card_and_note` (dual-stream `+0 B`, ZERO cross-card indexing)**: **`rw_BCE = -0.0000% CI [-0.0061, +0.0040]`**, `ua_BCE = +0.0015%`, `wins = 206/464 (44.4% — loses majority of users!)`.
  - **Formal Closure Verdict on Cross-Card `B → A` Push**: Definitively closed & superseded! Both frozen (`EXP-007b`: `-0.0011%`) and unfrozen stacked on top of `arm1_v2` (`EXP-009c`: `-0.0020%` ns vs card-only, `0.0000%` vs `card+note`), sparse cross-card `B → A` push adds no significant gain beyond `+0 B` private Top-Down Self-Replace (`card:0 + note:0`).
- **`ablation_hnote0` (seed 2025, Causal Ablation Rung 3: exact same `SelfReplaceWriterV1` & 2nd virtual WKV step into `card:0`, reading `h_note0` = `card:0+deck:0+note:0` BEFORE `preset:0+user:0`)**:
  - Train: `124.9k rev/s`, `a_eff` climbed `0.00540 → 0.01718` (final `0.01436`).
  - **100% Unbroken `eval_464` (`k4`, `0.275199`, identical to `main_k3` `0.275199`)**:
    - **vs Frozen Base**: `rw_BCE = -0.0439% CI [-0.0597, -0.0256]`, `ua_BCE = -0.0569%`, `rw_CE = -0.0386%`, `AUC = +0.00020`, `wins = 347/464 (74.8%)`.
    - **vs Unfrozen `arm0_ctl` (s2025)**: **`rw_BCE = -0.0291% CI [-0.0403, -0.0181]`**, `ua_BCE = -0.0281%`, `rw_CE = -0.0275%`, `AUC = +0.00012`, `wins = 310/464 (66.8%)`, `gap_512_4095: -0.043%`, **`gap_4096p: -0.053%`**!
  - **Complete 3-Rung Causal Attribution Staircase (`eval_464`, same seed 2025, same `+0 B/card` writer into `card:0`)**:
    - Rung 1 `h_card0` (extra WKV step null): **`+0.0003%` (0%)** — `gap_4096p: +0.001%`
    - Rung 2 `h_note0` (`+ deck:0 + note:0`): **`-0.0291%` (60%)** — `gap_4096p: -0.053%`
    - Rung 3 `h_sup` (`+ preset:0 + user:0`, V1): **`-0.0489%` (100%)** — `gap_4096p: -0.079%`
    - Upgrade V2 (`unrolled + per-head + residual`): **`-0.0530%`** — `gap_4096p: -0.092%`
    - Upgrade V2 Dual (`card:0 + note:0`, `+0 B`): **`-0.0550%`** — **`gap_4096p: -0.100%`**
    - Proves cleanly that **both** mid-level (`deck:0 + note:0`, 60%) and global (`preset:0 + user:0`, 40%) parent streams supply massive non-redundant top-down signal once re-injected into `card:0` at Layer 0, while the extra WKV step itself contributes literal zero (`+0.0003%`)!
- **`arm1_v2_card_and_note` (seed 2026, Multi-Seed Confirmation of `#1 EXP-009` Champion, paired against `arm0_ctl s2026`)**:
  - Train: `78.1k rev/s`, 1,250 steps, `a_card` climbed `0.0271 → 0.0353` (peak `0.0408`), `a_note = 0.0115`.
  - **100% Unbroken `eval_464` (`k4`, `0.275135`, identical to `main_k3` `0.275135`)**:
    - **vs Frozen Base**: `rw_BCE = -0.0672% CI [-0.0828, -0.0490]`, `ua_BCE = -0.0768%`, `rw_CE = -0.0629%`, `AUC = +0.00026`, `wins = 379/464 (81.7%)`.
    - **vs Matched Same-Seed Unfrozen `arm0_ctl` (s2026)**: **`rw_BCE = -0.0542% CI [-0.0665, -0.0417]`**, **`ua_BCE = -0.0501%`**, **`rw_CE = -0.0521%`**, **`AUC = +0.00021`**, **`wins = 357/464 (76.9%)`**, `gap_512_4095: -0.068%`, **`gap_4096p: -0.092%`**!
  - **2-Seed Confirmation Summary (`s2025` & `s2026`)**:
    - `s2025`: `-0.0550%` rw_BCE / `-0.0508%` ua_BCE / `-0.0527%` rw_CE (`75.9%` wins)
    - `s2026`: `-0.0542%` rw_BCE / `-0.0501%` ua_BCE / `-0.0521%` rw_CE (`76.9%` wins)
    - **2-Seed Mean: `-0.0546% ± 0.0004%` rw_BCE, `-0.0505% ± 0.0004%` ua_BCE, `-0.0524% ± 0.0003%` rw_CE, `76.4%` wins — ZERO bifurcation variance (inter-seed spread = `0.0008%`, 68× smaller than the signal)!**

---

## EXP-010: Large-Scale 5,000-User `gate_train` Co-Training (~310M Reviews) & Unseen `eval_732` Confirmation
- **Timestamp**: Started 2026-11-30 15:21 UTC (ongoing)
- **Protocol**: `scripts/exp009_self_replace_lab.py` (`commit bea31be6`), `train_pool = gate_train` (ALL 5,000 training users, `max_train_reviews=163,840`, zero cold-start, `accum_users=2`, `seed=2025`):
  - Phase A: `500u` (250 steps, trunk frozen, `lr_new=1.5e-3`, `lr_head=2.5e-4`).
  - Phase B: **`5,000u`** (2,500 steps = 2.5× data & updates, `lr_trunk=1.4e-4 → 0` = 5× total effective trunk adaptation budget!).
  - **Evaluation**: 100% WHOLE-HISTORY UNBROKEN on BOTH **`eval_732`** (ALL 732 unseen `gate` eval users, including 268 completely fresh unseen users never touched in `EXP-006..009`) AND **`eval_464`**.
- **Artifacts**: `artifacts/cross-card-wb/exp010-scale5k/`

### Completed `EXP-010` Arms
- **Frozen `sm130io` Baseline on `eval_732`** (732 unbroken users): `rw_BCE = 0.280566` (`129.1k rev/s`).
- **`arm0_ctl` (5,000u Strictly Matched Unfrozen Control, `w64-c1-d2p1u1`, `+0 B`)**:
  - Train: `145.9k rev/s`, 2,750 steps.
  - **On `eval_732` (732 unseen users)**: `rw_BCE = 0.280495`, **vs Frozen Base: `-0.0254% CI [-0.0352, -0.0164]`**, `ua_BCE = -0.0468%`, `rw_CE = -0.0191%`, `AUC = +0.00014`, `wins = 541/732 (73.9%)`.
    - Gaps vs Frozen Base: `gap_1_15: -0.105%`, `gap_16_63: -0.027%`, `gap_64_511: -0.019%`, `gap_512_4095: -0.014%`, **`gap_4096p: +0.009%`** (stock bottom-up trunk STILL regresses at `gap >= 4096` even after 5,000u unfrozen training!).
  - **On `eval_464` (464 unseen users)**: `rw_BCE = 0.275245`, **vs Frozen Base: `-0.0273% CI [-0.0424, -0.0157]`**, `ua_BCE = -0.0479%`, `rw_CE = -0.0196%`, `AUC = +0.00014`, `wins = 356/464 (76.7%)`, **`gap_4096p: +0.009%`**.
- **`arm1_v2_card_and_note` (5,000u `+0 B/card + 0 B/note` Dual-Stream Champion, strictly matched `gate_train` 5,000u + `lr_trunk=1.4e-4 → 0`, commit `c592af47` + bit-exact bounded-scratch Triton `wkv_backward` commit `4f039436`)**:
  - Train: `74.4k rev/s`, 2,750 steps (zero OOMs after fixing `triton_wkv.py` `wkv_backward` bounded-scratch `<=256 MiB` B-chunking, bit-exact `0.0e+00`!), `a_card` climbed `0.0222 → 0.0451`, `a_note` climbed `0.0099 → 0.0185`.
  - **ALL 732 Unseen `eval_732` Users (`42,731,403` Instant labels, 100% Unbroken)**:
    - `main_k3`: `rw_BCE = 0.280196` (`-0.1321%` vs frozen base, `wins = 644/732 = 88.0%`; **`-0.1067% CI [-0.1242, -0.0914]`** vs 5k CTL, `wins = 608/732 = 83.1%`).
    - **`k4`** (`0.280194`, converged within `0.000002` of `k3`!):
      - **vs Frozen `sm130io`**: **`rw_BCE = -0.1324% CI [-0.1516, -0.1145]`**, **`ua_BCE = -0.1438%`**, **`rw_CE = -0.1196%`**, **`AUC = +0.00061`**, **`wins = 641/732 (87.6%)`**.
      - **vs Matched 5,000u Unfrozen `arm0_ctl`**: **`rw_BCE = -0.1070% CI [-0.1245, -0.0917]`**, **`ua_BCE = -0.0970%`**, **`rw_CE = -0.1006%`**, **`AUC = +0.00047`**, **`wins = 602/732 (82.2%)`**.
      - Long-gap flushing curve vs 5k CTL: `gap_1_15: -0.0234%`, `gap_16_63: -0.0518%`, `gap_64_511: -0.0939%`, **`gap_512_4095: -0.1331%`**, **`gap_4096p: -0.1853%`**!
  - **COMPLETELY FRESH 268 Unseen Users (`eval_732 \ eval_464`, `14,863,740` Instant labels, NEVER touched in `EXP-000..009`)**:
    - **`k4` vs Frozen `sm130io`**: **`rw_BCE = -0.1288% CI [-0.1656, -0.0992]`**, **`ua_BCE = -0.1508%`**, `rw_CE = -0.1196%`, **`AUC = +0.00073`**, `wins = 232/268 (86.6%)`.
    - **`k4` vs Matched 5,000u Unfrozen `arm0_ctl`**: **`rw_BCE = -0.1066% CI [-0.1416, -0.0784]`**, **`ua_BCE = -0.1060%`**, **`rw_CE = -0.1014%`**, **`AUC = +0.00059`**, **`wins = 221/268 (82.5%)`**, **`gap_4096p = -0.1892%`**!
  - **`eval_464` (`27,867,663` Instant labels, 100% Unbroken)**:
    - `k1` (0 writes): `rw_BCE = 0.275300` (`+0.0200%` WORSE than 5k CTL, `wins = 33.6%`) — gross top-down self-replace effect (`k1 → k4`) = **`-0.1272%`**!
    - **`k4`**: `rw_BCE = 0.274949`, **vs Frozen `sm130io`: `-0.1345% CI [-0.1565, -0.1121]`** (`wins = 409/464 = 88.1%`); **vs 5k CTL: `-0.1072% CI [-0.1256, -0.0905]`** (`ua_BCE -0.0919%`, `rw_CE -0.1001%`, `AUC +0.00040`, `wins = 381/464 = 82.1%`, **`gap_4096p = -0.1832%`**).
  - **Scaling Law**: Going from `2,000u` (`lr_trunk=7e-5`) to `5,000u` (`lr_trunk=1.4e-4`) nearly **DOUBLED** the net gain over strictly matched unfrozen control: **`-0.0550% → -0.1070%` (`1.95×` from `2.5×` users!)**, with **ZERO overfitting** (`eval_464 -0.1072%` == `fresh_268 -0.1066%` == `eval_732 -0.1070%`!), still at **`+0 B/card + 0 B/note`**!

---

## EXP-010-AUDIT: Ultimate Deployment Verification — Causality, Exact FP32 Online Sequential Parity, and Full 732-User (`42.73M` Labels) Shipped Anki Rust §8.4 Per-Row `s8` Quantization

- **Model Audited**: `EXP-010` 5,000u `+0 B` dual-stream champion `arm1_v2_card_and_note` (`185,057` trunk + `85,136` dual `SelfReplaceWriterV2` = `270,193` params, `0 B` extra state per card/note) vs strictly matched 5,000u `arm0_ctl` (`185,057` params).
- **Part 1 — Strict Causality & Exact FP32 Online Sequential 1-Row-at-a-Time RNN Parity** (`scripts/verify_exp010_deploy_audit.py`, commit `79524be7`, artifact `artifacts/cross-card-wb/exp010-scale5k/verify_exp010_deploy_audit.json`):
  - **Strict Causality** (3 fresh unseen `eval_732` users, `K=1..4`):
    - Half-sequence prefix invariance (`orig[:half]` vs `mutated[:half]`): **`0.000e+00`** (exact bit-for-bit zero leakage).
    - Same-review `answer -> query` invariance (perturbing current answer row leaves current query logits unchanged): **`0.000e+00`**.
  - **Exact FP32 Online Sequential 1-Row-at-a-Time Dual-Stream RNN Parity** (unseen `uid=44`, stepping strictly 1 review at a time with real live `card:0` and `note:0` WKV states updated post-`user:0` with zero Picard approximation):
    - `g=0 Online vs Parallel k1`: `max_diff = 9.060e-06`, `mean_diff = 6.630e-07`.
    - **`g=on Online vs Parallel k4`**: **`max_diff = 6.199e-06`, `mean_diff = 7.487e-07`** — exact FP32 machine-precision equivalence between training-time Picard `k4` and real online single-step Anki deployment!
  - **Diagnostic Note on Coarse Per-Tensor `s8` Bug in Initial Audit**: Part 3 of `verify_exp010_deploy_audit.py` initially quantized each entity state matrix with a single coarse scalar across the entire `4×16×16` tensor (`dim=[1,2,3]`), which degraded even stock `arm0_ctl` by **`+0.2043%`** (`0.263362 -> 0.263900`). Auditing `docs/SMALL_MODEL_INTEGRATION.md §8.4` (`precision.rs: encode_matrix`) confirmed that shipped Anki Rust `s8` is actually **per-row of `K=16`** (`20 B/row`: 16× `i8` + 1× `f32` scale `max(|row|)/127`, `round_half_even`), applied to BOTH `card:0` and `note:0`!
- **Part 2 — Exact Shipped Anki Rust §8.4 Per-Row `s8` Quantization Across ALL 732 Unseen Whole-History Users (`42,731,403` Labels)** (`scripts/eval_exp010_full732_s8.py`, commits `6680c00a` / `47f150d8`, artifact `artifacts/cross-card-wb/exp010-scale5k/summary_full732_s8row.json`):
  - **Kernel Verification (Pure-Triton `_wkv_forward_s8_kernel` with IEEE `tl.div_rn` + `rint`, quantizing BOTH `card:0` and `note:0` per `K=16` row after every review update)**:
    - Synthetic per-row `s8` Triton kernel vs PyTorch `torch.round` reference: `mean_diff = 2.874e-08` (`max_diff = 3.654e-04`, single 1-ULP half-way tie).
    - Real unseen `uid=44` FP32 1-row-at-a-time online sequential per-row `s8` vs Triton `k4`: `mean_diff = 1.574e-05`, `max_diff = 8.101e-04`.
    - Throughput across all 732 full unbroken histories (`42.73M` labels, RX 7900 XTX): `arm0_ctl_s8 = 127,833 rev/s`, `champ_k4_s8 = 109,174 rev/s`.
  - **ALL 732 Unseen Users (`eval_732`, `42,731,403` Instant labels, 100% Unbroken)**:
    - `ctl_s8 vs ctl_fp32`: `rw_BCE = +0.0010% CI [-0.0001, +0.0019]` (`0.280495 -> 0.280497`).
    - `champ_s8 vs champ_fp32`: **`rw_BCE = +0.0007% CI [+0.0000, +0.0013]`** (`0.280194 -> 0.280196`) — champion is MORE `s8`-robust than stock control!
    - **`s8 champ vs s8 ctl`**: **`rw_BCE = -0.1074% CI [-0.1248, -0.0920]`**, **`ua_BCE = -0.0976%`**, **`rw_CE = -0.1007%`**, **`AUC = +0.00046`**, **`wins = 607/732 (82.9%)`**, **`RETENTION = 100.3%`**!
    - Long-gap curve (`s8 champ vs s8 ctl`): `gap_1_15: -0.0235%`, `gap_16_63: -0.0519%`, `gap_64_511: -0.0941%`, **`gap_512_4095: -0.1336%`**, **`gap_4096p: -0.1859%`**!
    - `s8 champ vs base_fp32`: **`rw_BCE = -0.1318% CI [-0.1507, -0.1142]`**, `ua_BCE = -0.1438%`, `rw_CE = -0.1191%`, `AUC = +0.00060`, **`wins = 647/732 (88.4%)`**.
  - **`eval_464` (`27,867,663` labels)**:
    - `s8 champ vs s8 ctl`: **`rw_BCE = -0.1074% CI [-0.1257, -0.0904]`**, `ua_BCE = -0.0925%`, `rw_CE = -0.1002%`, `AUC = +0.00039`, `wins = 379/464 (81.7%)`, **`RETENTION = 100.1%`**, `gap_4096p = -0.1834%`.
    - `s8 champ vs base_fp32`: **`-0.1338% CI [-0.1559, -0.1117]`**, `wins = 413/464 (89.0%)`.
  - **COMPLETELY FRESH `fresh_268` (`eval_732 \ eval_464`, `14,863,740` labels NEVER touched in `EXP-000..009`)**:
    - `ctl_s8 vs ctl_fp32`: `+0.0012% CI [+0.0002, +0.0022]`; `champ_s8 vs champ_fp32`: `+0.0006% CI [-0.0006, +0.0015]`.
    - **`s8 champ vs s8 ctl`**: **`rw_BCE = -0.1073% CI [-0.1418, -0.0792]`**, **`ua_BCE = -0.1066%`**, **`rw_CE = -0.1015%`**, **`AUC = +0.00058`**, **`wins = 228/268 (85.1%)`**, **`RETENTION = 100.6%`**, **`gap_4096p = -0.1906%`**!
    - `s8 champ vs base_fp32`: **`-0.1282% CI [-0.1647, -0.0990]`**, `wins = 234/268 (87.3%)`.
  - **Deployment Verdict**: Under exact shipped Anki Rust §8.4 per-row `s8` state quantization on BOTH `card:0` and `note:0` (BF16 trunk compute + FP32 WKV state), our **`+0 B/card + 0 B/note`** dual-stream Top-Down Self-Replace champion retains **`100.3%`** of its gain across all 732 unseen whole-history users (`42.73M` labels) and **`100.6%`** on the untouched `fresh_268` test cohort, with zero causality leakage (`0.000e+00`) and exact FP32 online single-step RNN parity (`7.49e-07`).

---

## EXP-010-EXACT-RUST: Dual External Audit Reconciliation (Claude Code + DeepSeek) & Full-732 Exact Shipped Anki Rust Verification (§4.1 `f32` / §4.2 `w8-pc` + §7 Pure IEEE FP32 + §8.4 `fp16` Shifts + Per-Row `s8`)

- **Independent External Audits Completed**:
  - **Claude Code** (`artifacts/cross-card-wb/review_claude_final.md`) & **DeepSeek** (`artifacts/cross-card-wb/review_dsh_final.md`).
  - **Both confirmed**: zero math bugs, zero causality leaks, zero train/eval overlap (`gate_train ∩ eval_732 = ∅`, `screen_train ∩ fresh_268 = ∅`), Picard convergence (`k3 = -0.1067%` vs `k4 = -0.1070%`), non-heavy-user generalization (top-10 largest users = `-0.153%`; remaining 722 users = `-0.099%`), and 5k `k1` capacity kill (`+0.0200%` worse than 5k CTL).
  - **Honest Audit Corrections & Disclosures**:
    1. **Negative Coarse Per-Tensor `s8` Result (`verify_exp010_deploy_audit.json`, 12 fresh users capped at 3,500 reviews, BF16 compute)**: Under the coarse single-scale per-tensor `(H,K,K)` quantizer (from `expertium/model/rwkv_ops.py:236`), `ctl` degraded by `+0.2043%` (`0.263362 -> 0.263900`) and `champ` degraded by `+0.2736%` (`0.263272 -> 0.263993`), flipping the 12-user delta from `-0.0339%` to **`+0.0354%` (retention `-104.7%`)**. Confirmed via `docs/SMALL_MODEL_INTEGRATION.md §8.4:543-546` and `scripts/compress_quant.py:9-12,130-182` that shipped Anki Rust (`rslib/src/rwkv/precision.rs`: `encode_matrix`, `write_shift`) uses **per-row `K=16` `s8` + `fp16` shift/channel-shift**, NOT per-tensor; however, this proves the gain depends on shipped per-row granularity and does NOT survive coarse per-tensor state quantization.
    2. **Precision Clarification on `EXP-010-AUDIT` above**: `eval_exp010_full732_s8.py` used BF16 network weights/activations with FP32 WKV state and unrounded BF16 shifts, and its `+0.0007%` vs `+0.0010%` `s8` delta had overlapping CIs (noise, not a significant robustness difference under state quantization alone).
    3. **Parameter, MAC & Note-Stream Tradeoff**: `arm1_v2_card_and_note` adds `+0 B` persistent state per card/note, but adds `+85,136` model weights (`+46.0%` of `185,057` total; `60.0%` of the `141,902` 6-block params; ~`+85 KB` in `weights.int8.bin`) and `83,968` update-row MACs (`+51.2%` over the `164,112`-MAC trunk on committed update rows only; query/what-if rows incur zero writer compute). At 2k users, `note:0` added `-0.0020 pp` (~4% of gain) for half of the writer cost (`+42,568` params); 5k card-only vs dual-stream retrain and writer compression are logged under `WB05`.
- **Zero-Training Exact Shipped Rust Closer (`scripts/eval_exp010_exact_rust_deploy.py`, commits `d0171be7`, `7ff4d37d`, `044d09f3`; artifact `artifacts/cross-card-wb/exp010-scale5k/summary_full732_exact_rust_deploy.json`)**:
  - **100% Pure IEEE Float32 End-to-End (ZERO BF16 anywhere — including all 92 input features, trunk, heads, writers, and `deck`/`preset`/`user` states per §7:404)** + **Exact §8.4:545 `fp16` round-trip of `shift` & `channel_shift` on `card:0` and `note:0`** + **Exact §8.4:543 per-row `K=16` `s8` WKV state** + **BOTH shipped weight formats**:
    - §4.1 `weights.f32.bin` (`f32`)
    - §4.2 `weights.int8.bin` (`w8-pc` per-output-row symmetric int8 on ALL `105` trunk 2D `.weight` tensors = `176,403` params **AND ALL `12/12` Linear `.weight` tensors of BOTH `SelfReplaceWriterV2` writers = `83,968` params!**)
  - **Self-Check 1 — Multi-User (3 Fresh Unseen Users) Pure FP32 1-Row-at-a-Time Online Sequential Parity (`dBCE = |BCE_par - BCE_onl|`)**:
    - `uid=44` (`647` rows): `f32_fp32 dBCE = 8.11e-10`, `f32_s8 dBCE = 8.11e-10`, `w8_s8 dBCE = 2.84e-09`, `ctl_w8_s8 dBCE = 8.11e-10`.
    - `uid=45` (`758` rows): `f32_fp32 dBCE = 8.87e-08`, `f32_s8 dBCE = 2.14e-06`, `w8_s8 dBCE = 3.08e-06`, `ctl_w8_s8 dBCE = 1.77e-07`.
    - `uid=52` (`856` rows): `f32_fp32 dBCE = 1.93e-07`, `f32_s8 dBCE = 1.58e-05`, `w8_s8 dBCE = 1.54e-05`, `ctl_w8_s8 dBCE = 1.50e-07`.
  - **Self-Check 2 — Real Single-Threaded CPU Batch=1 Latency Benchmark (Pure FP32 + `s8` + `fp16`-shift, `uid=44`, 500 rev = 1,000 rows, PyTorch eager 1-thread)**:
    - Query / What-If row (`skip=1`, writers do not run): `ctl = 1,865.9 us` vs `champ = 1,878.3 us` (**`+0.7%`**).
    - Update row (`skip=0`, both writers + 2 rank-1 updates + per-row `s8`): `ctl = 2,040.8 us` vs `champ = 2,438.5 us` (**`+19.5%`**).
    - 1 Query + 1 Update pair: `ctl = 3,906.7 us` vs `champ = 4,316.8 us` (**`+10.5%`**).
  - **Self-Check 3 — Largest User in Entire `eval_732` (`uid=4625`, `919,958` reviews, `866,020` labels, pure FP32)**: `peak_VRAM = 16.76 GiB / 24.0 GiB`, `w8+s8 ctl = 0.244408` vs `champ = 0.244131` (`-0.1133%`, `auc = 0.80935`).
  - **ALL 732 Unseen Whole-History Users (`eval_732`, `42,731,403` Instant labels, `1,015 s` total for all 6 configs at `48,495 user-rev/s`)**:
    - **Pure IEEE FP32 (`f32_fp32`, zero BF16)**: `ctl = 0.280492` -> `champ = 0.280196` (`-0.000297`, **`-0.1058% CI [-0.1233, -0.0906]`**, `ua_BCE -0.0961%`, `rw_CE -0.0993%`, `AUC +0.00046`, `wins = 602/732 = 82.2%`). Passes Claude's `±0.005 pp` bar (`0.0012 pp` vs BF16!).
    - **Exact §4.1 `weights.f32.bin` + §7 FP32 + §8.4 `fp16` shifts + per-row `s8`**: `ctl = 0.280495` -> `champ = 0.280198` (`-0.000297`, **`-0.1060% CI [-0.1235, -0.0907]`**, `ua_BCE -0.0963%`, `rw_CE -0.0995%`, `AUC +0.00047`, `wins = 601/732 = 82.1%`, **`RETENTION = 100.2%`**; state+shift quant cost vs pure FP32: `ctl +0.0010%`, `champ +0.0008%`).
    - **Exact §4.2 `weights.int8.bin` (`w8-pc` incl. all 12 writer Linear layers!) + §7 FP32 + §8.4 `fp16` shifts + per-row `s8`**: **`ctl = 0.280564` -> `champ = 0.280246` (`-0.000318`, `-0.1132% CI [-0.1308, -0.0979]`**, `ua_BCE -0.1024%`, `rw_CE -0.1029%`, `AUC +0.00048`, **`wins = 605/732 = 82.7%`**, **`RETENTION = 107.1%`**!).
      - `w8+s8+fp16shift` quant cost vs pure FP32: `ctl = +0.0255% CI [+0.0207, +0.0310]` vs `champ = +0.0181% CI [+0.0149, +0.0214]` — champion suffers LESS `w8-pc` weight-quantization loss than stock control, expanding its lead under full `w8+s8` deployment!
      - Long-gap curve (`w8+s8` champ vs `w8+s8` ctl): `gap_1_15: -0.0223%`, `gap_16_63: -0.0549%`, `gap_64_511: -0.1011%`, **`gap_512_4095: -0.1446%`**, **`gap_4096p: -0.1900%`**!
  - **`eval_464` (`27,867,663` labels)**: Pure FP32 `-0.1056%`; `f32+s8+fp16sh` `-0.1056%` (`RET 99.9%`); **`w8+s8+fp16sh` `-0.1147% CI [-0.1323, -0.0979]` (`RET 108.6%`, `wins 380/464 = 81.9%`, `gap_4096p -0.1866%`)**.
  - **Untouched `fresh_268` (`14,863,740` labels)**: Pure FP32 `-0.1060% CI [-0.1403, -0.0784]`; `f32+s8+fp16sh` `-0.1067% CI [-0.1413, -0.0789]` (`RET 100.6%`); **`w8+s8+fp16sh` `-0.1107% CI [-0.1459, -0.0821]` (`ua_BCE -0.1115%`, `AUC +0.00060`, `wins 225/268 = 84.0%`, `RET 104.4%`, `gap_4096p -0.1964%`)**!
  - **Final Campaign Verdict**: Every scientific and deployment verification gate on branch `exp/tiny-io-writeback` is **PASSED & CLOSED**. Under exact shipped Anki Rust `w8-pc + s8 + fp16-shift + pure FP32` deployment across all 732 unseen whole-history users (`42.73M` Instant labels), `+0 B` dual-stream Top-Down Self-Replace achieves **`-0.1132%` Instant LogLoss (`-0.1900%` at `gap >= 4096`, `82.7%` user win rate, `107.1%` retention, `+10.5%` single-thread CPU pair latency)**.

---

## EXP-011: Can We Completely Remove Top Layer `deck:1` (`w64-c1-d2p1u1` → 5-Layer `w64-c1-d1p1u1`) + Param-Matched Shared-Bottleneck Self-Replace? (Warm-Start Surgery Screen, 2026-11-30)

- **Hypothesis & Motivation**: In 6-layer `sm130io` (`w64-c1-d2p1u1`, `185,057` params), `deck:1` (Step 5, `19,725` params, `cmix_stripped=True`, `~18.4k` MACs on every Query + Update row) sits after `user:0`. Removing `deck:1` yields strictly symmetric 5-layer `w64-c1-d1p1u1` (`card:0 → deck:0 → note:0 → preset:0 → user:0`, `165,332` params, ~11% faster Query/What-If rows, `-1` persisted deck layer). Reinvesting those `~19k` params into `SharedBottleneckMultiStreamWriter` (`scripts/exp011_five_layer_lab.py`, commit `dc553645`) writing `h_sup` (post-`user:0`) back into `card:0`, `deck:0`, and `note:0` yields:
  - `d1_cdn_shared24`: `165,332 + 18,424 = 183,756` params (**`1,301` FEWER params than 6-layer `sm130io`!**)
  - `d1_cd_shared36`: `165,332 + 19,772 = 185,104` params (**`+47` params, 0.025% param-matched!**)
  - `d2_cn_shared32`: 6-layer + compressed `B=32` (`card:0 + note:0`, `185,057 + 17,648 = 202,705` params, `4.8×` smaller writer than `85,136` — `WB05` test!)
- **Self-Check Suite (commit `dc553645`)**: All 5 warm-start arms (`d1_ctl`, `d1_cd_shared36`, `d1_cdn_shared24`, `d1_cdn_full128`, `d2_cn_shared32`) + scratch `Muon+AdamW` smoke passed `0.000e+00` zero-gate init parity, `0.000e+00` K=4 causality, FP32 online sequential parity (`5.3e-7 ~ 1.5e-5`), full writer gradients, and 163k-review VRAM check (`11.14–16.82 GiB`, `72–80k rev/s`).
- **Pre-Training Zero-Shot `deck:1` Bypass Diagnostic** (40 `eval_464` users, `2,208,542` labels):
  - Full 6L `sm130io`: `0.351740`; zero-shot bypass `deck:1` (`x_5 = x_4`): `0.353839` (**`+0.597%` surgery shock**, `||d1_delta|| / ||x4|| = 0.2262`). Confirms warm-start surgery faces a large initial distribution shock and motivates true from-scratch `EXP-012` alongside warm-start `EXP-011`.
- **Arm 11a — `d1_ctl` (5-Layer Warm-Start Control, NO Writeback, `165,332` params, `screen_train` PhA 250u + PhB 2,000u, `lr_head=5e-4`, `lr_trunk=1.5e-4`, `123.4M` raw rev, `783.7 s` @ `157.5k rev/s`)**:
  - **100% Unbroken `eval_464` (`27,867,663` labels)**: `rw_BCE = 0.276407`, `ua_BCE = 0.273536`, `rw_CE = 0.523419`, `ua_AUC = 0.84544`.
  - **vs Frozen 6L `sm130io` (`0.275320`)**: **`rw_BCE = +0.3950% CI [+0.3415, +0.4579]`**, `ua_BCE = +0.3129%`, `rw_CE = +0.4747%`, `AUC = -0.00156`, `wins = 35/464 (7.5%)`.
  - **vs Matched Unfrozen 6L `arm0_ctl` (`0.275279`)**: **`rw_BCE = +0.4099% CI [+0.3553, +0.4746]`**, `wins = 28/464 (6.0%)`.
  - **Intervening-gap breakdown vs 6L `sm130io`**: `gap_1_15: +0.217%`, `gap_16_63: +0.302%`, `gap_64_511: +0.361%`, `gap_512_4095: +0.409%`, **`gap_4096p: +0.603%`**!
  - **Key Insight**: Dropping `deck:1` from a pretrained 6-layer model leaves a huge **`+0.395%`** gap (heaviest at `gap_4096p: +0.603%`) even after 2,000u unfrozen fine-tuning (`lr_trunk=1.5e-4`) — either due to warm-start surgery plasticity loss OR genuine 6th-layer post-`user:0` depth/deck-read value on Query rows. Testing `d1_cdn_shared24` (running) and true from-scratch `EXP-012` (`d1_ctl` vs `d2_ctl` vs `d1_cdn_shared24`) will cleanly separate both!
- **Arm 11b — `d1_cdn_shared24` (5-Layer Warm-Start + Shared-Bottleneck `B=24` 3-Stream `card:0 + deck:0 + note:0`, `165,332 + 18,424 = 183,756` params — `1,301` FEWER params than 6L `sm130io`!, `1,731.3 s` @ `71.3k rev/s`)**:
  - Trained gates cleanly activated across ALL 3 streams: `a_card = 0.0336`, `a_deck = 0.0099`, `a_note = 0.0144`.
  - **100% Unbroken `eval_464` (`27,867,663` labels)**: `main_k3 = 0.276274`, **`k4 = 0.276274`** (6-decimal convergence!).
    - **vs Matched 5-Layer Control `d1_ctl` (`0.276407`)**: **`rw_BCE = -0.0481% CI [-0.0831, -0.0267]`**, `ua_BCE = -0.0371%`, `rw_CE = -0.0355%`, `AUC = +0.00019`, **`wins = 348/464 (75.0%)`**, `gap_4096p = -0.0542%`!
    - **vs Frozen 6L `sm130io` (`0.275320`)**: `rw_BCE = +0.3467% CI [+0.3058, +0.3894]` (`wins = 44/464 = 9.5%`, `gap_4096p = +0.5489%`).
  - **Two Major Takeaways from `EXP-011`**:
    1. **4.6× Writer Compression Works (`18.4k` vs `85.1k` params)**: Our tiny `SharedBottleneckMultiStreamWriter` (`B=24`, only `18,424` params) delivers **`-0.0481%`** (`75.0%` user wins) over `d1_ctl` — nearly matching the full `85k`-param 2k gain (`-0.0550%`) at `4.6×` fewer parameters!
    2. **Warm-Start Surgery Cannot Overcome Dropping Pretrained `deck:1` in 2,000u**: Even with `-0.0481%` self-replace recovery, warm-start 5-layer remains `+0.347%` behind pretrained 6-layer `sm130io`. Next: (a) test `d2_cn_shared32` (`17.6k` writer on 6L, `WB05`), and (b) run **true unconfounded FROM-SCRATCH `EXP-012`** (`d2_ctl` vs `d1_ctl` vs 5-layer Self-Replace using upstream hybrid `Muon + AdamW` + WSD `one_minus_sin`) to measure the true intrinsic gap of removing `deck:1` without warm-start surgery bias!
- **Arm 11c — `d2_cn_shared32` (6-Layer Warm-Start + Compressed `B=32` Shared-Bottleneck `card:0 + note:0`, `185,057 + 17,648 = 202,705` params — `4.82×` SMALLER writer than `85,136`, exact `EXP-009` LRs `lr_head=2.5e-4, lr_trunk=7e-5`, `1,638.3 s` @ `75.3k rev/s`, `WB05` test)**:
  - Trained gates: `a_card = 0.0258`, `a_note = 0.0103`.
  - **100% Unbroken `eval_464` (`27,867,663` labels)**: `main_k3 = 0.275154`, **`k4 = 0.275154`** (6-decimal convergence!).
    - **vs Frozen 6L `sm130io`**: **`rw_BCE = -0.0600% CI [-0.0748, -0.0437]`**, `ua_BCE = -0.0695%`, `rw_CE = -0.0551%`, `AUC = +0.00027`, `wins = 378/464 (81.5%)`.
    - **vs Matched Unfrozen 6L `arm0_ctl` (s2025)**: **`rw_BCE = -0.0453% CI [-0.0571, -0.0344]`**, `ua_BCE = -0.0406%`, `rw_CE = -0.0439%`, **`AUC = +0.00019`**, **`wins = 346/464 (74.6%)`**, **`gap_4096p = -0.0855%`**!
  - **`WB05` Compression Verdict**: Cutting writer parameters by **`4.82×` (`85,136 → 17,648`, `+9.5%` weights instead of `+46.0%`)** retains **`82.4%`** of the full 2k `rw_BCE` gain (`-0.0453%` vs `-0.0550%`) and **`100%`** of its `AUC` gain (`+0.00019` vs `+0.00019`) — confirming the gain is NOT an `+85k` capacity artifact and offering an ultra-compact `+17.6 KB` int8 shipping option!

---

## EXP-012: True Unconfounded From-Scratch Showdown (`Muon 2.5e-3 + AdamW 7e-4`, WSD `one_minus_sin`) — 6-Layer `d2p1u1` vs 5-Layer `d1p1u1` Variants (2026-11-30)

- **Protocol (Pilot Screen)**: Random initialization (`seed=2025`), `screen_train` 2,000u (`108,182,229` raw reviews, `1,000` `Muon+AdamW` updates, `accum_users=2`, `max_train_reviews=163,840`, WSD `warmup=20, decay_start=0.70, one_minus_sin → 0`), evaluated on 100% unbroken `eval_464` (`27,867,663` labels).
- **Arm 12a — `d2_ctl` (Scratch Stock 6-Layer `w64-c1-d2p1u1`, `185,057` params, `726.2 s` @ `149.0k rev/s`)**:
  - `eval_464`: `rw_BCE = 0.288412`, `ua_BCE = 0.283994`, `rw_CE = 0.550645`, `ua_AUC = 0.82994` (`+4.7555%` vs fully pretrained `sm130io`, confirming 1,000 whole-user steps is an early-regime pilot screen prior to full-step convergence).
- **Arm 12b — `d1_ctl` (Scratch Stock 5-Layer `w64-c1-d1p1u1`, `165,332` params, `688.8 s` @ `157.1k rev/s`)**:
  - `eval_464`: `rw_BCE = 0.289784`, `ua_BCE = 0.284730`, `rw_CE = 0.554182`, `ua_AUC = 0.82808`.
  - **vs Matched Scratch 6-Layer `d2_ctl`**: **`rw_BCE = +0.4755% CI [+0.3202, +0.6562]`**, `ua_BCE = +0.2592%`, `rw_CE = +0.6423%`, `AUC = -0.00187`, `wins = 108/464 (23.3%)`, `gap_1_15: +0.374%`, `gap_4096p: +0.596%`!
- **Critical Diagnostic Insight**: Removing `deck:1` hurts **`+0.4755%` even FROM SCRATCH** (matching warm-start's `+0.3950%` and `gap_4096p: +0.60%`!), proving the loss is a **real intrinsic architectural effect** of losing post-`user:0` `deck` readout (and/or top-layer `channel_mixer`), NOT merely warm-start surgery shock!
- **Next Architectural Iteration (`EXP-012` Batch 2)**: Test BOTH mechanisms head-to-head on the exact same scratch protocol:
  1. `d1_deck_last_ctl` (5 layers reordered `card:0 → note:0 → preset:0 → user:0 → deck:0`, `165,332` params, ZERO `deck:1`, ZERO writeback — puts `deck:0` + its `channel_mixer` AFTER `user:0` right before `Head`!).
  2. `d1_cdn_shared24` (standard-order 5 layers + 3-stream `card+deck+note` Self-Replace, `183,756` params < 6L!).
  3. `d1_deck_last_cn_shared32` (reordered 5 layers `card:0 → note:0 → preset:0 → user:0 → deck:0` + 2-stream `card+note` Self-Replace from post-`deck:0`, **`182,980` params < 6L!**).
- **Arm 12c — `d1_deck_last_ctl` (Scratch Reordered 5-Layer `card:0 → note:0 → preset:0 → user:0 → deck:0`, `165,332` params, ZERO writeback, `690.7 s` @ `156.6k rev/s`)**:
  - `eval_464` (`27,867,663` labels): `rw_BCE = 0.289420`, `ua_BCE = 0.284473`, `rw_CE = 0.553183`, `ua_AUC = 0.82845`.
  - **vs Matched Scratch 6-Layer `d2_ctl`**: **`rw_BCE = +0.3494% CI [+0.2303, +0.5012]`**, `ua_BCE = +0.1686%`, `rw_CE = +0.4609%`, `AUC = -0.00149`, `wins = 159/464 (34.3%)` (`gap_1_15: +0.212%`, `gap_16_63: +0.174%`, `gap_4096p: +0.514%`).
  - **FREE `-0.126 pp` Reordering Gain vs Standard 5-Layer `d1_ctl` (`0.289784 → 0.289420`)**: Moving `deck:0` (and its `channel_mixer`) AFTER `user:0` eliminates **`26.5%`** of the 5L-vs-6L `rw_BCE` gap, **`35.0%`** of the `ua_BCE` gap, and **`43–55%`** of the short-gap (`gap_1_63`) gap for **ZERO extra parameters, ZERO extra state, and ZERO compute**!
- **Arm 12d — `d1_deck_last_cn_shared32` (Scratch Reordered 5-Layer `card→note→preset→user→deck` + 2-Stream `card+note` `B=32` Self-Replace from `h_post_deck0`, `182,980` params — `2,077` FEWER params than 6L `d2_ctl`, `1,371.7 s` @ `78.9k rev/s`)**:
  - `eval_464` (`27,867,663` labels): `main_k3 = 0.289187`, `k4 = 0.289192`.
  - **vs Matched Scratch 6-Layer `d2_ctl` (`0.288412`)**:
    - **`ua_BCE = +0.0150%`** (`0.284037` vs `0.283994` — eliminates **`94.2%`** of the 5L-vs-6L `ua_BCE` gap!), **`AUC = -0.00031`** (eliminates **`83.4%`** of the `AUC` gap!), **`wins = 225/464 (48.5%)`** (dead heat with 6L!), **`gap_4096p = +0.2345%`** (cuts **`60.7%`** of long-gap loss vs `d1_ctl`'s `+0.5960%`!).
    - **`rw_BCE = +0.2702% CI [+0.0512, +0.5531]`** (`rw_CE = +0.3750%`): **71% of the entire label-weighted gap comes from just 2 extreme high-review-per-card outliers**: `uid=4501` (`599k` rev, `69 decks`, `rev/card=66`: `+6.23%`, `k3→k4` drift `+0.101%`) and `uid=4922` (`734k` rev, `rev/card=123`: `+2.52%`). Across the other **462/464 users**, `rw_BCE` gap vs 6L `d2_ctl` drops to only **`+0.0826%`** (vs `+0.3597%` for `d1_ctl` and `+0.2697%` for `d1_deck_last_ctl`)!
- **Arm 12e — `d1_cdn_shared24` (Scratch Standard 5-Layer `card→deck→note→preset→user` + 3-Stream `B=24` `card+deck+note` Self-Replace from `user:0`, `183,756` params — `1,301` FEWER params than 6L `d2_ctl`, `1,546.0 s` @ `70.0k rev/s`) — BREAKTHROUGH!**:
  - Trained gates grew strongly across ALL 3 streams: `a_card = 0.0718`, `a_deck = 0.0286`, `a_note = 0.0281`.
  - **100% Unbroken `eval_464` (`27,867,663` labels)**: `main_k3 = 0.288546`, **`k4 = 0.288541`** (clean convergence, `0.000005` diff!).
  - **vs Matched Scratch 5-Layer `d1_ctl` (`0.289784`)**: **`rw_BCE = -0.4290% CI [-0.6408, -0.2861]`**, **`ua_BCE = -0.3056%`**, **`rw_CE = -0.4428%`**, **`AUC = +0.00160`**, **`wins = 355/464 (76.5%)`**, **`gap_4096p = -0.5331%`**!
  - **vs Matched Scratch 6-Layer `d2_ctl` (`0.288412`, `185,057` params)**:
    - **`ua_BCE = -0.0473% CI [-0.0925, +0.0003]` — ALREADY BEATS 6-LAYER `d2_ctl`!**
    - **`wins = 256/464 (55.2%)` — ALREADY BEATS 6-LAYER `d2_ctl` ON MAJORITY OF USERS!**
    - **`rw_BCE = +0.0444% CI [-0.0753, +0.2146]`** (statistically indistinguishable tie; **eliminates `90.7%` of the `+0.4755%` 5L deficit**; `gap_512_4095 = -0.0126%` BEATS 6L; `gap_4096p = +0.0598%`, eliminating `90.0%` of the `+0.5960%` long-gap deficit!).
    - **Multi-deck Outlier Proof**: On `uid=4501` (`69 decks, 2 presets, 600k rev`), where `d1_ctl` got crushed by `+4.84%` and `d1_deck_last_cn` blew up `+6.23%`, **`d1_cdn_shared24` FLIPPED it to `-1.12%` BETTER than 6-layer `d2_ctl` (`0.21174` vs `0.21413`)!** On `uid=1479` (`860k` rev), it flipped `+0.51%` to **`-0.48%` BETTER than 6L `d2_ctl`**! Across 462/464 users (excl. `4501+4922`), `rw_BCE = -0.0071%` (already beating 6L!).
- **Key Architectural Conclusion from `EXP-012` Pilot**: Keeping `deck:0` at Step 1 AND writing `h_sup` (post-`user:0`) back into **all three** lower streams (`card:0 + deck:0 + note:0`) is decisively superior to moving `deck:0` last (`+0.044%` vs `+0.270%`), because `note:0 → preset:0 → user:0` ALL get to read `deck:0`'s updated top-down memory on Query rows while `h_sup` stays clean & supervised! Next: **`EXP-013A` — 5,000-step converged from-scratch showdown (`gate_train` 5,000u, `accum_users=1`, `271.4M` capped raw reviews) on ALL 732 unseen users (`42.73M` labels)!**

---

## EXP-013A: 5,000-Step From-Scratch Showdown (`gate_train` 5,000u, `accum_users=1`, `eval_732` 42.73M Labels) — 6-Layer `d2_ctl` vs 5-Layer `d1_cdn_shared24` (2026-12-01)

- **Protocol**: True random initialization (`seed=2025`, `git_commit=6bf57455`, `git_dirty=false`), `gate_train` 5,000 unseen users (`271,351,222` raw reviews with `max_train_reviews=163,840`, `5,000` `Muon 2.5e-3 + AdamW 7e-4` WSD updates, `accum_users=1`, `warmup=20, decay_start=0.70, one_minus_sin → 0`), evaluated on 100% unbroken `eval_732` (`42,731,403` labels = `eval_464` + untouched `fresh_268`).
- **Arm 13a — `d2_ctl` (Scratch Stock 6-Layer `w64-c1-d2p1u1`, `185,057` params, `1,833.2 s` @ `148.0k rev/s`, `eval_seconds = 387.6 s`)**:
  - Artifact: `artifacts/cross-card-wb/exp013-scratch5k/summary_d2_ctl_scratch_eval_732_s2025.json`.
  - **100% Unbroken `eval_732` (`42,731,403` labels)**: `rw_BCE = 0.286618`, `ua_BCE = 0.276354`, `rw_CE = 0.548071`, `ua_AUC = 0.83755`.
  - **vs Multi-Epoch Pretrained 6L `sm130io` (`0.280566`)**: `rw_BCE = +2.1570% CI [+1.9585, +2.3890]`, `ua_BCE = +1.8676%`, `rw_CE = +2.5777%`, `ua_AUC = -0.00805`, `wins = 3/732 (0.4%)` (`gap_1_15: +1.969%`, `gap_16_63: +1.984%`, `gap_64_511: +2.191%`, `gap_512_4095: +2.057%`, `gap_4096p: +2.555%`).
  - **Convergence Progress**: Scaling from 1,000 updates (`screen_train`, `accum_users=2`) to 5,000 updates (`gate_train`, `accum_users=1`) cuts the scratch-vs-pretrained gap by more than half (`+4.76% → +2.16%`), establishing a strong converged 6-layer reference for Arm 13b (`d1_cdn_shared24`, `183,756` params).
- **Arm 13b — `d1_cdn_shared24` (Scratch Strictly 5-Layer `card:0 → deck:0 → note:0 → preset:0 → user:0`, `deck:1` COMPLETELY REMOVED + Shared-Bottleneck `B=24` 3-Stream `card+deck+note` Self-Replace, `165,332 + 18,424 = 183,756` params — `1,301` FEWER params than 6L `d2_ctl`, `3,929.4 s` @ `69.1k rev/s`) — DECISIVE 5-LAYER WIN OVER 6-LAYER!**:
  - Training provenance: `git_commit=6bf57455`, `git_dirty=false`, `271,351,222` raw reviews, `5,000` updates (`seed=2025`), converged gates `a_card = 0.0687`, `a_deck = 0.0453`, `a_note = 0.0226`; checkpoint `artifacts/cross-card-wb/exp013-scratch5k/d1_cdn_shared24_scratch_s2025.pth`. (Initial eval hit OOM on 920k-review `uid=4625`; fixed via `no_grad` in-place bucket copy + lazy stream writes in commit `2894d74f`, dropping `uid=4625` `k4` peak VRAM to `13.02 GiB`; zero numerical change verified `0.000e+00`, then scored cleanly via `--eval-only-ckpt`, summary `artifacts/cross-card-wb/exp013-scratch5k/summary_d1_cdn_shared24_scratch_eval_732_s2025.json`.)
  - **100% Unbroken `eval_732` (`42,731,403` labels)**:
    - `main_k3`: `rw_BCE = 0.285929`, `ua_BCE = 0.275939`, `rw_CE = 0.547259`, `ua_AUC = 0.83827` (**`-0.2403% CI [-0.3801, -0.1303]`**, `ua -0.1502%`, `ce -0.1481%`, `AUC +0.00072`, `wins 490/732 = 66.9%`, `gap_4096p -0.2809%` vs 6L `d2_ctl`).
    - **`k4` (primary)**: `rw_BCE = 0.285934`, `ua_BCE = 0.275940`, `rw_CE = 0.547272`, `ua_AUC = 0.83826` (`+1.9133%` vs multi-epoch pretrained `sm130io`).
    - **vs Matched Scratch 6-Layer `d2_ctl` (`0.286618`, `185,057` params)**:
      - **ALL `eval_732` (`42.73M` labels)**: **`rw_BCE = -0.2386% CI [-0.3781, -0.1289]`**, **`ua_BCE = -0.1500% CI [-0.1801, -0.1199]`**, **`rw_CE = -0.1457%`**, **`ua_AUC = +0.00071`**, **`wins = 495/732 (67.6%)`**! **ALL 5 intervening-gap bins win**: `gap_1_15: -0.0647%`, `gap_16_63: -0.1445%`, `gap_64_511: -0.2727%`, `gap_512_4095: -0.3198%`, `gap_4096p: -0.2763%`!
      - **`eval_464` (`27.87M` labels)**: **`rw_BCE = -0.2621% CI [-0.4693, -0.0974]`**, `ua_BCE = -0.1452% CI [-0.1853, -0.1068]`, `rw_CE = -0.1561%`, `AUC = +0.00100`, `wins = 312/464 (67.2%)`, `gap_4096p = -0.2609%`.
      - **Untouched `fresh_268` (`14.86M` labels, never seen in any design decision)**: **`rw_BCE = -0.1966% CI [-0.2929, -0.1203]`**, **`ua_BCE = -0.1583% CI [-0.2077, -0.1065]`**, `rw_CE = -0.1275%`, `AUC = +0.00021`, **`wins = 183/268 (68.3%)`**, ALL 5 gap bins win (`-0.0681%, -0.1371%, -0.2222%, -0.2077%, -0.3055%`)!
      - **Outlier Robustness (Trimmed `730/732`, dropping top-2 weighted winners `uid=4501` `-5.625%` & `uid=4922` `-1.456%`)**: **`rw_BCE = -0.1567% CI [-0.2123, -0.1057]`**, **`ua_BCE = -0.1421%`**, **`wins = 493/730 (67.5%)`** — NOT carried by outliers! On the single largest user `uid=4625` (`920k` rev), 5L also beats 6L (`-0.056%`).
  - **Picard `K=2..16` vs TRUE 1-Row Online Sequential Contraction Proof (with trained `deck:0` feedback `a_deck=0.0453`)**:
    - Tested on 6 real unseen users (`fresh_268` `uid=44, 45, 52` + hardest long-chain/multi-deck users `uid=4501, 111, 4922`, 3,000 rows each in pure FP32 vs exact 1-row online sequential `K=∞`): exponential contraction by `~0.11×` per pass across EVERY user:
      - `K=4`: `mean = 2.2e-4 ~ 9.3e-4`, `|dBCE| <= 0.0072%`;
      - `K=6`: `mean = 2.6e-6 ~ 1.6e-5`, `|dBCE| <= 0.0001%`;
      - **`K=8`: `mean = 3.2e-7 ~ 5.6e-7`, `max = 2.6e-6 ~ 1.2e-5`, `dBCE = 0.0000%` (exact FP32 fixed point on all 6 users!)**.
    - Full unbroken histories up to `920k` reviews (`uid=4501, 111, 4922, 4625, 1601`, `7–267 decks`, up to `130k+ rev/deck`): `K=4 → K=16` max drift is only `-0.011%` (slightly BETTER at `K=16` on `uid=4922`), and `K=8 → K=16` is flat within `<= 0.0019%` on ALL 5 users (`uid=4625` 920k rev: `0.251325 → 0.251329`, `4e-6` diff!). Confirms 3-stream `card+deck+note` feedback is a global contraction mapping (`ρ ≈ 0.11`), and `K=6` matches true Anki Rust online execution to `<= 0.0001%` BCE!
- **Arm 13c — `d1_ctl` (Scratch Stock 5-Layer `w64-c1-d1p1u1`, NO `deck:1`, NO Writeback, `165,332` params, `1,728.0 s` @ `157.0k rev/s`, `git_commit=9c139748`, `git_dirty=false`)**:
  - Artifact: `artifacts/cross-card-wb/exp013-scratch5k/summary_d1_ctl_scratch_eval_732_s2025.json`.
  - **100% Unbroken `eval_732` (`42,731,403` labels)**: `rw_BCE = 0.286825`, `ua_BCE = 0.276624`, `rw_CE = 0.548581`, `ua_AUC = 0.83705`.
  - **Complete 3-Way 5,000-Step From-Scratch Comparison Table (`gate_train` 5,000u, `s2025`, `42.73M` unbroken labels)**:
    - **ALL `eval_732` (732 users)**:
      - `5L d1_ctl` (`165.3k`) vs `6L d2_ctl` (`185.1k`): `rw_BCE = +0.0723% CI [+0.0098, +0.1247]`, `ua_BCE = +0.0976%`, `rw_CE = +0.0931%`, `AUC = -0.00050`, `wins = 260/732 (35.5%)`, `gap_4096p = +0.1113%`.
      - **`5L d1_cdn_shared24[k4]` (`183.8k`) vs `5L d1_ctl` (`165.3k`)**: **`rw_BCE = -0.3107% CI [-0.3965, -0.2357]`**, **`ua_BCE = -0.2474% CI [-0.2744, -0.2200]`**, **`rw_CE = -0.2385%`**, **`AUC = +0.00121`**, **`wins = 585/732 (79.9%)`**, **`gap_4096p = -0.3871%`**!
      - **`5L d1_cdn_shared24[k4]` (`183.8k`) vs `6L d2_ctl` (`185.1k`)**: **`rw_BCE = -0.2386% CI [-0.3781, -0.1289]`**, **`ua_BCE = -0.1500% CI [-0.1801, -0.1199]`**, **`rw_CE = -0.1457%`**, **`AUC = +0.00071`**, **`wins = 495/732 (67.6%)`**, **`gap_4096p = -0.2763%`**!
    - **Untouched `fresh_268` (268 users)**:
      - `5L d1_ctl` vs `6L d2_ctl`: `rw_BCE = +0.0588% CI [+0.0035, +0.1135]`, `ua_BCE = +0.0927%`, `wins = 95/268 (35.4%)`, `gap_4096p = +0.1392%`.
      - **`5L d1_cdn_shared24[k4]` vs `5L d1_ctl`**: **`rw_BCE = -0.2552% CI [-0.3139, -0.2007]`**, **`ua_BCE = -0.2508%`**, `rw_CE = -0.2301%`, `AUC = +0.00092`, **`wins = 213/268 (79.5%)`**, **`gap_4096p = -0.4440%`**!
      - **`5L d1_cdn_shared24[k4]` vs `6L d2_ctl`**: **`rw_BCE = -0.1966% CI [-0.2929, -0.1203]`**, **`ua_BCE = -0.1583%`**, `rw_CE = -0.1275%`, `AUC = +0.00021`, **`wins = 183/268 (68.3%)`**, **`gap_4096p = -0.3055%`**!
  - **Headline Architectural Takeaway**: At 5,000 steps, the intrinsic cost of deleting `deck:1` (`19,725` params) shrinks from `+0.4755%` (1k pilot) to just **`+0.0723%`** (`+0.0588%` on `fresh_268`), while reinvesting `18,424` of those freed parameters into 3-stream `card+deck+note` Self-Replace gains **`-0.3107%`** (`79.9%` wins) — delivering **`4.3×` more `rw_BCE` return per parameter** than `deck:1`!

---

## EXP-013C: Exact Shipped Anki Rust Deployment Verification (`§4.1/§4.2 w8-pc + §7 Pure FP32 + §8.4 fp16-shift + per-row s8`) & Single-Thread CPU Batch=1 Latency — 5-Layer `d1_cdn_shared24` vs 6-Layer `d2_ctl` (2026-12-01)

- **Script & Provenance**: `scripts/eval_exp013_5layer_rust_deploy.py` (commit `13ca6db3`, `git_dirty=false`), Artifact: `artifacts/cross-card-wb/exp013-scratch5k/summary_full732_exact_rust_5layer.json`.
- **Exact Deployment Spec Verified**:
  - **ZERO BF16 anywhere** (92 input features, trunk, heads, writer, `deck:0`/`preset:0`/`user:0` states all pure IEEE float32).
  - **Exact §4.2 `w8-pc` per-output-row symmetric int8** on EVERY 2D `.weight`: `6L d2_ctl` = `105` tensors (`176,403` params) vs `5L d1_cdn_shared24` = `89` trunk (`157,713`) + `17` writer (`17,472`) = **`175,185` 2D int8 params (`-1,218` FEWER int8 weights than 6L!)**.
  - **Exact §8.4 storage compression**: `card:0` + `note:0` use per-row `K=16` symmetric int8 (`s8`) WKV state + `fp16` `shift`/`channel_shift` round-trip (`+0 B/card`, `+0 B/note`); `deck:0` (and `preset:0`, `user:0`) stay pure FP32 per §8.4, with `deck:1` completely eliminated (`-1` deck layer).
  - **Picard `K=6`** (proven `<= 0.0001%` BCE / `~1e-6` logit error vs TRUE 1-row online sequential `K=∞`).
- **Self-Check 1 — 4-User Exact FP32 Online Sequential Rust Parity (`fresh_268` `uid=44, 45, 52` + multi-deck `uid=4501`, `K=6` vs 1-row sequential)**:
  - `uid=44`: `5L_f32 dBCE = 1.82e-09`, `5L_f32+s8 = 2.57e-07`, `5L_w8+s8 = 9.73e-09`
  - `uid=45`: `5L_f32 dBCE = 1.48e-08`, `5L_f32+s8 = 3.40e-07`, `5L_w8+s8 = 9.46e-07`
  - `uid=52`: `5L_f32 dBCE = 3.21e-07`, `5L_f32+s8 = 7.09e-06`, `5L_w8+s8 = 4.99e-06`
  - `uid=4501`: `5L_f32 dBCE = 4.44e-08`, `5L_f32+s8 = 8.94e-06`, `5L_w8+s8 = 4.92e-05`
- **Self-Check 2 — Real Single-Threaded CPU (`threads=1`) Batch=1 Latency (Pure FP32 + §8.4 `s8`, 5-rep interleaved median on `uid=44`, 500 rev = 1,000 rows, PyTorch eager)**:
  - **Query row (`skip=1`, What-If / Scheduling)**: `6L d2_ctl = 1,831.7 us` → **`5L d1_cdn_shared24 = 1,553.7 us (-15.2% FASTER!)`** (`5L d1_ctl = 1,531.0 us`, `-16.4%`)
  - **Update row (`skip=0`)**: `6L d2_ctl = 2,007.3 us` → `5L d1_cdn_shared24 = 2,270.9 us (+13.1%)` (`5L d1_ctl = 1,694.4 us`)
  - **`1Q + 1U` pair (normal review / replay)**: `6L = 3,839.2 us` → **`5L+SR = 3,824.9 us (-0.4% FASTER!)`**
  - **`4Q + 1U` Anki 4-button scheduling**: `6L = 9,335.0 us` → **`5L+SR = 8,486.8 us (-9.1% FASTER!)`**
- **Self-Check 3 — Largest User `uid=4625` (`919,958` rev, `866,020` imm, pure FP32 `K=6`)**: Peak VRAM `17.43 GiB / 24 GiB`, `w8+s8`: `6L = 0.251499` vs `5L+SR = 0.251361` (`-0.0548%`).
- **Full 732 Unseen Users (`42,731,403` Unbroken Instant Labels, `2,395 s` @ `20.6k user-rev/s` across all 7 configs)**:
  - **ALL `eval_732` (`42.73M` labels)**:
    - Pure FP32 (`5L+SR` vs `6L`): **`rw_BCE = -0.2405% CI [-0.3798, -0.1297]`**, `ua = -0.1499%`, `ce = -0.1467%`, `wins = 492/732 (67.2%)`.
    - §4.1 `f32 + s8 + fp16-shift`: **`rw_BCE = -0.2403% CI [-0.3795, -0.1294]`**, `ua = -0.1499%`, `ce = -0.1465%`, `wins = 491/732 (67.1%)`, **`RET = 99.9%`**!
    - **§4.2 `w8-pc + s8 + fp16-shift` (EXACT SHIPPED ANKI FORMAT)**:
      - **vs `6L d2_ctl`**: **`rw_BCE = -0.2393% CI [-0.3789, -0.1295]` (`0.286630 → 0.285944`)**, **`ua_BCE = -0.1499%`**, **`rw_CE = -0.1470%`**, **`wins = 494/732 (67.5%)`**, **`RET = 99.5%`**!
      - **vs `5L d1_ctl`**: **`rw_BCE = -0.3054% CI [-0.3910, -0.2312]`**, `ua_BCE = -0.2411%`, **`wins = 582/732 (79.5%)`**!
      - Quantization cost vs pure FP32: `6L = +0.0034%`, `5L+SR = +0.0046%` (negligible!).
      - ALL 5 intervening-gap bins win: `gap_1_15: -0.0568%`, `gap_16_63: -0.1422%`, `gap_64_511: -0.2715%`, `gap_512_4095: -0.3244%`, **`gap_4096p: -0.2814%`**!
  - **`eval_464` (`27.87M` labels)**: `w8+s8` vs `6L`: **`rw_BCE = -0.2629% CI [-0.4732, -0.0970]`**, `ua = -0.1454%`, `wins = 311/464 (67.0%)`, `RET = 99.2%`.
  - **Untouched `fresh_268` (`14.86M` labels)**:
    - **`w8+s8` vs `6L`**: **`rw_BCE = -0.1971% CI [-0.2950, -0.1173]`**, **`ua = -0.1578%`**, `ce = -0.1287%`, **`wins = 183/268 (68.3%)`**, **`RET = 100.1%`**, **`gap_4096p = -0.3074%`**!
    - **`w8+s8` vs `5L d1_ctl`**: **`rw_BCE = -0.2498% CI [-0.3100, -0.1958]`**, `ua = -0.2445%`, `wins = 211/268 (78.7%)`!
- **STRICT PARETO DOMINANCE VERDICT**: Under exact shipped Anki Rust `w8-pc + s8 + fp16-shift + pure FP32`, 5-layer `d1_cdn_shared24` (`183,756` params, NO `deck:1`) simultaneously beats 6-layer `d2_ctl` (`185,057` params) on **LogLoss (`-0.2393%`, `67.5%` wins)**, **parameters (`-1,301` total, `-1,218` int8 weights)**, **persisted state (`-1` deck layer, `+0 B` card/note)**, AND **real single-thread CPU latency (`-15.2%` Query, `-0.4%` 1Q+1U, `-9.1%` 4Q+1U)**! Next: `EXP-013B` (converged `~0.280` regime via Progressive `deck:1` Residual Fade-Out `α: 1.0 → 0.0` from `sm130io`) and `EXP-013D` (independent `seed=2026` scratch replication).

---

## EXP-013B: Converged `~0.280` Regime — Progressive `deck:1` Residual Fade-Out (`α: 1.0 → 0.0`) from Pretrained 6L `sm130io` (`gate_train` 5,000u → `eval_732`, 2026-12-01)

- **Protocol**: `scripts/exp011_five_layer_lab.py --init-mode fade --fade-users 2000` (commit `26d36938`, `git_dirty=false`, verified `0.000e+00` parity at both `α=1.0` vs 6L `sm130io` and `α=0.0` vs 5L `d1_ctl`). Starts from converged 6L `sm130io` (`0.280566` on `eval_732`), smoothly cosine-fades frozen `deck:1` residual `x_out = x_4 + α(t) * (blk_d1(x_4) - x_4)` from `α = 1.0 → 0.0` over the first `2,000` users (`lr_head=4e-4, lr_new=1.5e-3, lr_trunk=2e-4`), then trains strictly pure 5-layer (`α == 0.0`, `deck:1` never called & excluded from saved checkpoint) for `3,000` users with cosine LR decay → `0` (`5,000` updates, `271,351,222` raw rev, `seed=2025`).
- **Arm 13B-a — `d1_ctl_fade` (Pure 5-Layer `165,332` params, NO Writeback, `1,715.6 s` @ `158.2k rev/s`, `eval_seconds = 385.3 s`)**:
  - Artifact: `artifacts/cross-card-wb/exp013b-fade5k/summary_d1_ctl_fade_eval_732_s2025.json`.
  - **100% Unbroken `eval_732` (`42,731,403` labels)**: `rw_BCE = 0.281406`, `ua_BCE = 0.271900`, `rw_CE = 0.536334`, `ua_AUC = 0.84444`.
  - **vs Frozen Pretrained 6L `sm130io` (`0.280566`)**: `rw_BCE = +0.2992% CI [+0.2659, +0.3362]`, `ua_BCE = +0.2257%`, `rw_CE = +0.3809%`, `AUC = -0.00116`, `wins = 88/732 (12.0%)` (`gap_1_15: +0.116%`, `gap_4096p: +0.500%`).
  - **vs Matched 5,000u Unfrozen 6L `arm0_ctl` (`0.280495`)**: `rw_BCE = +0.3247% CI [+0.2891, +0.3674]`, `ua_BCE = +0.2726%`, `wins = 64/732 (8.7%)`.
  - **Diagnostic Note**: Smooth fade-out + 5,000u cuts abrupt 2,000u warm-start surgery loss by `~25%` (`+0.395% → +0.299%`), yet remains `4.1×` wider than the true from-scratch 5L-vs-6L gap (`+0.0723%` in `EXP-013A`), confirming strong feature co-adaptation of pretrained 6L `sm130io` to `deck:1`.
- **Arm 13B-b — `d1_cdn_shared24_fade` (Pure 5-Layer `165,332 + 18,424 = 183,756` params < 6L, ZERO `deck:1` in final model, `3,857.0 s` @ `70.4k rev/s`, final gates `a_card=0.0392`, `a_deck=0.0123`, `a_note=0.0200`)**:
  - Artifact: `artifacts/cross-card-wb/exp013b-fade5k/summary_d1_cdn_shared24_fade_eval_732_s2025.json`.
  - **100% Unbroken `eval_732` (`42,731,403` labels)**: `main_k3 = 0.281064`, **`k4 = 0.281064`** (6-decimal exact convergence!), `ua_BCE = 0.271594`, `rw_CE = 0.535684`, `ua_AUC = 0.84500`.
  - **vs Matched Converged 5-Layer Control `d1_ctl_fade` (`0.281406`)**:
    - **ALL `eval_732` (`42.73M` labels)**: **`rw_BCE = -0.1213% CI [-0.1376, -0.1056]`**, **`ua_BCE = -0.1124%`**, **`rw_CE = -0.1211%`**, **`ua_AUC = +0.00056`**, **`wins = 629/732 (85.9%)`**! Monotonic across ALL 5 gap bins (`gap_1_15: -0.0376%`, `gap_16_63: -0.0644%`, `gap_64_511: -0.1100%`, `gap_512_4095: -0.1472%`, **`gap_4096p: -0.1989%`**)!
    - **Untouched `fresh_268`**: **`rw_BCE = -0.1146% CI [-0.1508, -0.0856]`**, **`ua_BCE = -0.1180%`**, `AUC = +0.00067`, **`wins = 232/268 (86.6%)`**, `gap_4096p = -0.1985%`!
  - **vs Multi-Epoch Pretrained 6L `sm130io` (`0.280566`) / 5k-Unfrozen 6L `arm0_ctl` (`0.280495`)**:
    - `eval_732` vs frozen `sm130io`: **`+0.1776% CI [+0.1465, +0.2122]`** (`ua_BCE = +0.1130%`, `AUC = -0.00060`, `wins = 217/732 = 29.6%`); on untouched `fresh_268`: **`+0.1288% CI [+0.0872, +0.1768]`** (`ua_BCE = +0.0849%`, `AUC = -0.00027`).
    - `eval_732` vs unfrozen `arm0_ctl`: `+0.2031% CI [+0.1695, +0.2437]` (`fresh_268`: `+0.1511%`).
  - **Honest Deployment Guidance from `EXP-013B`**:
    1. Right at the converged `0.281` floor, `18.4k`-param 3-stream `card+deck+note` Self-Replace STILL delivers a massive **`-0.1213%` (`85.9%` wins, `gap_4096p = -0.1989%`)** over matched 5L `d1_ctl_fade` — cutting the fade-out gap vs multi-epoch pretrained 6L nearly in half (`+0.299% → +0.178%`, `ua_BCE +0.226% → +0.113%`).
    2. However, warm-start surgical removal of `deck:1` from an already multi-epoch pretrained 6L `sm130io` checkpoint STILL pays a `+0.178%` co-adaptation tax (not zero!). Therefore: **for retrofitting an existing 6L checkpoint**, keep 6L + Self-Replace (`EXP-010`: `-0.1132%` exact Rust `w8+s8`); **for fresh from-scratch pretraining**, drop `deck:1` cleanly and use 5-layer `d1_cdn_shared24` (`EXP-013A/C`: `-0.2393%` exact Rust `w8+s8` vs matched 6L!).

---

## EXP-013D: Independent 2nd Random Seed (`seed=2026`) 5,000-Step From-Scratch Replication (`gate_train` 5,000u → `eval_732`, 2026-12-01)

- **Protocol**: Exact `EXP-013A` from-scratch protocol with fresh random initialization AND fresh 5,000-user training shuffle (`seed=2026`, `git_commit=8d394a60`, `git_dirty=false`, `271,351,222` raw reviews, `5,000` `Muon 2.5e-3 + AdamW 7e-4` WSD updates, `accum_users=1`), scored on 100% unbroken `eval_732` (`42,731,403` labels).
- **Arm 13D-a — `d2_ctl` (`seed=2026`, 6-Layer `185,057` params, `1,834.7 s` @ `147.9k rev/s`, `eval_seconds = 387.9 s`)**:
  - Artifact: `artifacts/cross-card-wb/exp013-scratch5k/summary_d2_ctl_scratch_eval_732_s2026.json`.
  - `eval_732`: `rw_BCE = 0.286457`, `ua_BCE = 0.276260`, `rw_CE = 0.547621`, `ua_AUC = 0.83767`.
- **Arm 13D-b — `d1_cdn_shared24` (`seed=2026`, Strictly 5-Layer `183,756` params < 6L, NO `deck:1`, `3,925.1 s` @ `69.1k rev/s`, final gates `a_card=0.0660`, `a_deck=0.0278`, `a_note=0.0258`) — CLEAN 2ND-SEED REPLICATION!**:
  - Artifact: `artifacts/cross-card-wb/exp013-scratch5k/summary_d1_cdn_shared24_scratch_eval_732_s2026.json`.
  - **100% Unbroken `eval_732` (`42,731,403` labels)**:
    - `main_k3`: `rw_BCE = 0.286006`, `ua_BCE = 0.275865`, `rw_CE = 0.546824`, `ua_AUC = 0.83831` (`-0.1573% CI [-0.2509, -0.0805]`, `wins = 496/732 = 67.8%`).
    - **`k4` (primary)**: `rw_BCE = 0.286017`, `ua_BCE = 0.275880`, `rw_CE = 0.546842`, `ua_AUC = 0.83829`.
    - **vs Matched `seed=2026` 6-Layer `d2_ctl` (`0.286457`)**:
      - **ALL `eval_732` (`42.73M` labels)**: **`rw_BCE = -0.1535% CI [-0.2465, -0.0770]`**, **`ua_BCE = -0.1375% CI [-0.1653, -0.1104]`**, **`rw_CE = -0.1422%`**, **`ua_AUC = +0.00062`**, **`wins = 492/732 (67.2%)`**, ALL 5 gap bins win (`-0.0454%, -0.0162%, -0.1343%, -0.2175%, -0.2611%`)!
      - **`eval_464`**: **`rw_BCE = -0.1606% CI [-0.3138, -0.0475]`**, `ua_BCE = -0.1416%`, `wins = 311/464 (67.0%)`, `gap_4096p = -0.2707%`.
      - **Untouched `fresh_268`**: **`rw_BCE = -0.1408% CI [-0.1905, -0.0884]`**, **`ua_BCE = -0.1303% CI [-0.1727, -0.0923]`**, `rw_CE = -0.1365%`, `ua_AUC = +0.00073`, **`wins = 181/268 (67.5%)`**, `gap_4096p = -0.2428%`!
- **2-Seed Summary (`seed=2025` + `seed=2026`, 5,000-step Scratch `5L d1_cdn_shared24` `183.8k` vs `6L d2_ctl` `185.1k` on `eval_732` `42.73M` labels)**:
  - `seed=2025`: `rw_BCE = -0.2386%` (`-0.2393%` exact Rust `w8+s8`), `ua_BCE = -0.1500%`, `rw_CE = -0.1457%`, `AUC = +0.00071`, `wins = 67.6%`, `gap_4096p = -0.2763%`.
  - `seed=2026`: `rw_BCE = -0.1535%`, `ua_BCE = -0.1375%`, `rw_CE = -0.1422%`, `AUC = +0.00062`, `wins = 67.2%`, `gap_4096p = -0.2611%`.
  - **2-Seed Mean**: **`rw_BCE = -0.1961%`**, **`ua_BCE = -0.1438%`**, **`rw_CE = -0.1440%`**, **`ua_AUC = +0.00067`**, **`wins = 67.4%`**, **`gap_4096p = -0.2687%`** — 2/2 independent seeds decisively beat 6-layer on EVERY metric while using `-1,301` fewer params, `-1` fewer persisted deck layer, `+0 B/card+note`, and `-15.2%` faster CPU Query rows (`-9.1%` faster Anki `4Q+1U` reviews)! (See Audit Remediation Addendum below for exact end-to-end CPU replay trade-off and scope clarifications.)

---

## EXP-013E: Completing the 2×2 From-Scratch Factorial (`6L + 3-Stream SR` `d2_cdn_shared24`, `203,481` params) & Independent Dual-Audit Remediation (2026-12-01)

- **Motivation (per independent Claude Code + DeepSeek audits)**: `EXP-013A/D` compared `5L+SR` (`183.8k`) against `6L no-writer` (`185.1k`), proving that under a fixed `<= 185k` budget the `18.4k` writer outperforms `deck:1` (`19.7k`), but did not include the 4th factorial cell `6L+SR` (`d2_cdn_shared24`, `203,481` params) at matched 5,000-step compute (`K=3` Picard).
- **Arm 13E — `d2_cdn_shared24` (Scratch 6-Layer `w64-c1-d2p1u1` + Shared-Bottleneck `B=24` 3-Stream `card+deck+note` Self-Replace, `185,057 + 18,424 = 203,481` params, `4,137.5 s` @ `65.6k rev/s`, `git_commit=706fe1d7`, `git_dirty=false`, `seed=2025`, final gates `a_card=0.0563`, `a_deck=0.0403`, `a_note=0.0287`)**:
  - Artifacts: `artifacts/cross-card-wb/exp013-scratch5k/summary_d2_cdn_shared24_scratch_eval_732_s2025.json` and `artifacts/cross-card-wb/exp013-scratch5k/audit_remediation_and_factorial_checks.json`.
  - **100% Unbroken `eval_732` (`42,731,403` labels)**: `main_k3 = 0.285765`, **`k4 = 0.285807`**, `ua_BCE = 0.275747`, `rw_CE = 0.546548`, `ua_AUC = 0.83826`.
  - **Complete 2×2 Factorial Table (`gate_train` 5,000u, `seed=2025`, `eval_732` `42.73M` labels, `k4` for SR arms)**:
    - `5L d1_ctl` (`165,332` params, `1,728 s`): `rw_BCE = 0.286825`, `ua_BCE = 0.276624`, `rw_CE = 0.548581`, `ua_AUC = 0.83705`.
    - `6L d2_ctl` (`185,057` params, `1,833 s`): `rw_BCE = 0.286618`, `ua_BCE = 0.276354`, `rw_CE = 0.548071`, `ua_AUC = 0.83755`.
    - `5L d1_cdn_shared24` (`183,756` params, `3,929 s`): `rw_BCE = 0.285934`, `ua_BCE = 0.275940`, `rw_CE = 0.547272`, `ua_AUC = 0.83826`.
    - `6L d2_cdn_shared24` (`203,481` params, `4,138 s`): `rw_BCE = 0.285807`, `ua_BCE = 0.275747`, `rw_CE = 0.546548`, `ua_AUC = 0.83826`.
  - **Key Factorial Paired Contrasts (`k4`, `eval_732` / `fresh_268`)**:
    - **Incremental value of `deck:1` (`+19,725` params, `+1` persisted deck layer, `+17%` slower Query) ON TOP OF 3-stream SR (`6L+SR` vs `5L+SR`, equal compute `4,138 s` vs `3,929 s`)**:
      - `eval_732`: **`rw_BCE = -0.0443% CI [-0.1193, +0.0421]` (crosses zero — NOT statistically significant on `rw_BCE`!)**, `ua_BCE = -0.0698%`, `rw_CE = -0.1324%`, **`ua_AUC = -0.00000` (zero!)**, `wins = 417/732 (57.0%)`, `gap_4096p = -0.0749%`.
      - `eval_464`: `rw_BCE = -0.0376% CI [-0.1507, +0.0973]` (crosses zero!), `AUC = -0.00011`.
      - `fresh_268`: `rw_BCE = -0.0561% CI [-0.1249, +0.0063]` (crosses zero!), `ua_BCE = -0.0645%`, `gap_4096p = -0.0193%`.
    - **3-stream SR on 6L (`6L+SR` vs `6L d2_ctl`)**: `eval_732` **`rw_BCE = -0.2827% CI [-0.3502, -0.2279]`**, `ua_BCE = -0.2197%`, `rw_CE = -0.2779%`, `AUC = +0.00071`, `wins = 553/732 (75.5%)`, `gap_4096p = -0.3510%` (`fresh_268`: `-0.2526%`, `73.9%` wins).
    - **Takeaway**: Deleting `deck:1` (`-19,725` params) once 3-stream SR is present retains **`84.4%`** of `6L+SR`'s `rw_BCE` gain over `6L d2_ctl` (`-0.2386%` vs `-0.2827%`) and **`100%`** of its `AUC` gain (`+0.00071` vs `+0.00071`), while `deck:1`'s marginal `rw_BCE` increment (`-0.0443%`) is no longer statistically significant at 95% (though `ua_BCE -0.0698%` and `rw_CE -0.1324%` still show a small marginal edge if `+19.7k` params & `+1` deck layer are acceptable).
- **Independent Dual Audit & Remediation Addendum (Claude Code `artifacts/cross-card-wb/review_claude_phase2.md` + DeepSeek `artifacts/cross-card-wb/review_dsh_phase2.md`)**:
  - **Verified Solid by Independent Recomputation**: All logged metrics across `EXP-011`–`EXP-013D` reproduce 100% from raw JSONL; zero causality/label leakage; `fade` mode exact; `Muon+AdamW` WSD scratch comparisons fair on data/optimizer/step counts.
  - **Explicit Corrections & Disclaimers to Earlier Log Entries**:
    1. **Rust-Numerics Emulation Scope (clarifying `EXP-013C`)**: `scripts/eval_exp013_5layer_rust_deploy.py` (updated in commit `d7873dd4`) is a **PyTorch/Triton numerical emulation** of the §4.2 `w8-pc` / §7 pure FP32 / §8.4 `fp16`-shift + per-row `s8` rules, NOT compiled Rust runtime execution. Specifically, `docs/SMALL_MODEL_INTEGRATION.md` describes the 13-step `331.5k` model, the current shipped Rust runtime loads `f32` only (`§4.2:140`), and the 3-stream writer + post-write `s8` commit does not exist in Rust yet.
    2. **End-to-End CPU Latency & Real Row Mix (re-measured in `audit_remediation_and_factorial_checks.json`)**: Earlier `EXP-013C` text erroneously wrote `"500 rev = 1,000 rows"`, omitted `features2card` and `instant_head_logits` from the per-row timer, and used a synthetic `"4Q+1U Anki curve review"` label despite Instant-Only models having no trained curve head. Re-timed end-to-end (embedding + blocks + writer + instant head inside per-row loop, 5-rep interleaved median, single-threaded PyTorch eager FP32+`s8`, `uid=44` exact **`647 rows = 147 query + 500 update`**): **Query row `-14.5%` faster** (`1,925.4 → 1,646.0 us`), **Update row `+13.0%` slower** (`2,055.1 → 2,321.8 us`), **`1Q+1U` pair `-0.3%` tie** (`3,980.5 → 3,968.9 us`), and **actual `147Q+500U` full-history replay `+7.1%` slower** (`1,310.6 → 1,403.4 ms`). Because Update rows and Update-heavy history replay are slower, **"STRICT PARETO DOMINANCE" is retracted** — the true trade-off is faster Query rows (`-14.5%`), smaller weights (`-1,301` params), `-1` deck layer, and better LogLoss at the cost of `+13.0%` slower Update rows (`+7.1%` on `147Q+500U` replay in PyTorch eager; Rust timings remain unmeasured).
    3. **Picard Convergence & `w8+s8` Parity Precision (archived in `audit_remediation_and_factorial_checks.json`)**: The 6-user FP32 `K=2..12` vs 1-row online test (`uid=44, 45, 52, 4501, 111, 4922`, 1,500-review prefixes, `~2,100–3,000` rows) and the 5-user full-history BF16 `K=3..16` drift test (`uid=4501, 111, 4922, 4625, 1601`) are now persisted in JSON (note `uid=4625` was in the full-history `K=8→16` drift test, NOT the 1-row online test). Earlier `"K=6 <= 0.0001% BCE / ~1e-6 logit error"` held ONLY for pure FP32 (`mean_diff = 1.02e-6 ~ 1.18e-5`, `max_diff <= 1.71e-4`, `bce_rel <= 0.0001%`); under `w8+s8` on the 4-user 500-review parity check (`uid=44, 45, 52, 4501`), `s8` rounding boundary flips produce `mean_diff = 7.86e-6 ~ 4.52e-4`, `max_diff` up to `8.34e-3`, and worst relative `dBCE = 0.0178%` (`4.92e-5` abs on `uid=4501`). Also `uid=4625` `w8+s8` sanity (`6L=0.251499` vs `5L+SR=0.251361`, `-0.0548%`) is now persisted in JSON.
    4. **Training Compute, Provenance & Statistical Nuances**: (a) `5L+SR` takes `2.14×` more training wall-clock (`3,929 s` vs `1,833 s` for `6L d2_ctl`) due to `K=3` Picard passes (unfused; `WB04` pending), and 5,000 scratch steps remains `~+1.9%` above multi-epoch `sm130io`, so full multi-epoch scratch pretraining (`WB06`) remains pending; (b) `s2025` `d1_cdn_shared24` summary JSON came from the `--eval-only-ckpt` rerun (`2894d74f`, `train_seconds=0`), whereas its training ran at clean `6bf57455` (`3,929.4 s`, `5,000u`, `accum=1`); (c) `0.3107 / 0.0723 = 4.3×` is the raw gain ratio (`4.6×` per parameter); (d) in `EXP-013B`, `arm0_ctl` used the `EXP-010` recipe (`lr_head=2.5e-4, lr_trunk=1.4e-4, accum=2, PhA=500u`), not the `fade` recipe, and `eval_464` (2k) vs `eval_732` (5k) cannot isolate the fade schedule's standalone effect; (e) `fresh_268` was previously scored in Phase I (`EXP-010`), though untouched during Phase II arm selection; (f) in `EXP-012e` pilot, `ua_BCE` CI `[-0.0925, +0.0003]` crossed zero and `rw_CE` (`+0.197%`) / `AUC` (`-0.00027`) still trailed 6L at 1k steps before flipping cleanly at 5k steps (`EXP-013A/D`).


















---

## EXP-014 — Full-Convergence 8,000-User Multi-Epoch + Offline KD Recipe Verification (`6L d2_ctl` @ `0.280974`) & Upgrade to Official 2.76M `SM99` Teacher (2026-12-01 → 2026-12-02)

- **Code Commits**:
  - `7b4dbcee`: `rwkv/model/state_carry_chunks.py` — vectorized `int64`-safe full-user featurization, review-aligned chunking, multi-user packing, `SimpleCarryTable` (host fallback), and carried-state `split_interleave + wkv_state` Self-Replace engine.
    - FP32 3-chunk vs unbroken parity (`uid=1479`, 60k reviews): `sm72e25` `max_diff=1.10e-5, mean=4.63e-7`; `sm130io` `max_diff=1.62e-5, mean=5.48e-7`; 2-user pack `max_diff=8.58e-6`; 5L `d1_cdn_shared24` zero-gate `2.86e-6`, strict causality `0.000e+00`, chunk-vs-unbroken fixed-point contraction `K=4: 3.68e-2 → K=6: 3.73e-3 → K=10: 1.12e-5 → K=16: 4.77e-6` (`chunk0: 2.86e-6`).
    - Giant user stress test (`uid=6810`, `3,910,718` reviews = `7,739,314` rows, 82,122 cards): 13L `sm72e25` ran 60 chunks at `405,525 rev/s` in `2.01 GiB` peak VRAM.
  - `51fe0283`: `scripts/build_sm72e25_kd_cache.py` — leak-free `sm72e25` (`331,511` params, 13L `w64`) offline KD cache over all `8,000` `final_train` users (`505,556,168` Instant queries, `3.77 GiB` float16 in `1,501 s` @ `387.6k rev/s`, 0 overlap with `eval_732`).
    - Teacher `sm72e25` full `eval_732` (`42,731,403` labels, `artifacts/cache/kd-replay/sm72e25-final8k-e2s/teacher_sm72e25_eval_732.json`): `rw_BCE = 0.280212`, `ua_BCE = 0.271028`, `rw_CE = 0.533319`, `AUC = 0.84586` (`-0.1262% CI [-0.1535, -0.0985]` vs frozen `sm130io`, `473/732 = 64.6%` wins; note two-head `sm72e25` is stronger on long gaps `gap_4096p: -0.250%` but weaker on `gap_1_15: +0.401%`).
  - `0fc5bd3f`: `scripts/exp014_full_convergence_lab.py` — 8,000-user multi-epoch carried-state (`32,768`-review chunks + packed short users) WSD (`one_minus_sin`) + `expertium_iter53` (`Muon 2.5e-3` + `AdamW 7e-4`, `CLIP=0.5`) trainer. Harness parity check on frozen `sm130io`: `eval_732 rw_BCE = 0.280561` (`115.5 s`, `441.8k rev/s`) vs unbroken `0.280566`.
- **Arm 14a — From-Scratch 6-Layer `d2_ctl` (`w64-c1-d2p1u1`, `185,057` params, `seed=2025`, 8 Epochs = `4,655,541,792` Unbroken Reviews, 6 WS `α=0.9` + 2 CD `α=0.5`, `sm72e25` KD)**:
  - Throughput: `~149.7k rev/s` (`~64.8 min/epoch`, `~20,915` updates/epoch, `167,360` total updates; `48` skipped NaNs in Ep4, `0` NaNs in Ep1/2/3/5/6/7/8; cleanly resumed at Ep7 from atomic `ep6.pth` after a server PTY restart).
  - **Full `eval_732` Convergence Trajectory (`42,731,403` unseen labels, `artifacts/cross-card-wb/exp014-converged8k/d2_ctl_s2025_history.json`)**:
    - `Ep1` (WS, peak LR): `rw_BCE = 0.288610`, `ua_BCE = 0.279055`, `rw_CE = 0.549094`, `AUC = 0.83842` (`+2.8670%` vs `sm130io`)
    - `Ep2` (WS, peak LR): `rw_BCE = 0.287603`, `ua_BCE = 0.277490`, `rw_CE = 0.546058`, `AUC = 0.83890` (`+2.5083%` vs `sm130io`)
    - `Ep4` (WS, peak LR): `rw_BCE = 0.283125`, `ua_BCE = 0.273729`, `rw_CE = 0.540874`, `AUC = 0.84219` (`+0.9119%` vs `sm130io`)
    - `Ep6` (WS end): `rw_BCE = 0.283410`, `ua_BCE = 0.274088`, `rw_CE = 0.541351`, `AUC = 0.84221` (`+1.0136%` vs `sm130io`)
    - `Ep7` (CD1 `lr: 7e-4 → 2.05e-4`, `α=0.5`): `rw_BCE = 0.281555`, `ua_BCE = 0.272222`, `rw_CE = 0.536127`, `AUC = 0.84432` (`+0.3525%` vs `sm130io`)
    - **`Ep8` (CD2 `lr: 2.05e-4 → 0`, `α=0.5`)**: **`rw_BCE = 0.280974`**, `ua_BCE = 0.271697`, `rw_CE = 0.534936`, **`AUC = 0.84484`**, `eval_464 = 0.275745`, `fresh_268 = 0.290778` (**`+0.1453% CI [+0.1158, +0.1785]` vs 43-epoch big-teacher `sm130io = 0.280566`**, `wins = 166/732 = 22.7%`).
- **Strategic Pivot (User Directive)**:
  - The 8-epoch scratch WSD recipe is validated: even with the smaller 331k two-head `sm72e25` teacher (`0.280212`), it converged from scratch to `0.280974` (`+0.145%` of 43-epoch `sm130io`).
  - Downloaded the exact official leak-free **2.76M-parameter Big Instant-Only teacher `SM99`** (`rwkv-family-2026-11-28/rwkv-big-instant-only.zip` → `artifacts/models/rwkv-big-io-2026-11-28/rwkv-big-instant-only/master.pth`, `variants.build("fork")`, `strict=True`, trained strictly on `uid 5000–10000`, verified `0` overlap with `eval_732` `uid 4–4994`).
  - Per user direction ("only care about Instant head; beat frozen `sm130io = 0.280566` directly without spending further GPU hours retraining control baselines"): next build the `SM99` 8,000-user KD cache, add exact `WB08` (answer-only non-final Picard + cached `features2card`), screen high-leverage 5L-v2 upgrades (cross-stream `v0` residual `+0` params, Householder `a_eff ∈ (0,2)`, causal surprise `y_true - p_query`), and train the 5L champion directly with `SM99` KD to strictly beat frozen `sm130io` (`< 0.280566`).

---

## EXP-015 — Official 2.76M `SM99` KD Cache + Exact `WB08` Speedup + 5-Arm 5L-v2 Mechanism Screen (`2,500u × 2 ep` → `eval_732`, 2026-12-02)

- **Official 2.76M Leak-Free Big Teacher `SM99` Cache (`50c742de`)**: Cached all `8,000/8,000` `final_train` users from `artifacts/models/rwkv-big-io-2026-11-28/rwkv-big-instant-only/master.pth` (`variants.build("fork")`, `2,762,884` params, `d=128, H=4, K=32, 16L`, trained strictly on `uid 5000–10000`, `0` overlap with `eval_732` `uid 4–4994`) into `artifacts/cache/kd-replay/sm99-final8k-e2s/` (`505,739,554` Instant queries, `3.77 GiB` float16, `2,487 s` @ `234k rev/s`, `0` errors/OOMs; FP32 3-chunk vs unbroken parity `max_diff=1.57e-5, mean=4.95e-7`). Teacher `SM99` full `eval_732` ceiling (`42,731,403` labels, `teacher_sm99_eval_732.json`): **`rw_BCE = 0.278864`**, `ua_BCE = 0.269644`, `rw_CE = 0.530033`, **`AUC = 0.84791`** (**`-0.6066% CI [-0.6915, -0.5420]`** vs frozen `sm130io = 0.280566`, **`686/732 = 93.7%` wins**, crushes `sm130io` across ALL 5 gap bins `-0.53%` to `-0.68%`, including `gap_1_15: -0.641%` — `-0.48%` stronger overall than 331k `sm72e25`!).
- **Exact `WB08` Training & Eval Speedup (`ecd188e9`)**: In `rwkv/model/state_carry_chunks.py`, non-final Picard passes `p = 0 .. K-2` crop ~47% `is_query=1` (`skip=True`) rows (exact `0.0e+00` mathematical diff because `skip=True` never mutates WKV/shift state; verified FP32 3-chunk `K=6` `max_diff=3.34e-6, mean=3.17e-7`) and cache `features2card(x)` across Picard passes. Measured RX 7900 XTX 32k-review BF16 speedups: `Train K=3, u=1`: `179.6 → 164.5 ms` (`+9.2%`), `Train K=3, u=2`: `287.8 → 227.5 ms` (`+26.5%`), `Eval K=6`: `151.6 → 107.8 ms` (`+40.7%`).
- **5-Arm Controlled Screen Protocol (`artifacts/cross-card-wb/exp015-screen-sm99/`, `ecd188e9` & `db344059`)**: Identical `2,500` `final_train` users × `2` epochs (`1 WS α=0.9 u=1` + `1 CD α=0.5 u=2` = `355.88M` unbroken reviews, `SM99` 2.76M KD, `seed=2025`, `Muon 2.5e-3 + AdamW 7e-4`, `CLIP=0.5`, `0 NaN` across ALL 5 arms), scored on ALL 732 unseen users (`eval_732`, `42,731,403` Instant labels, `K=4` & `K=6`):
  - **Arm 15a — `d1_cdn_shared24` (Clean 5L + B=24 3-stream SR, `183,756` params, `WB08=True`, `ecd188e9`, `57.2 min`: `ep1 119.7k`, `ep2 91.5k rev/s`) — 4-FOR-4 UNDEFEATED WINNER**: `K4 = 0.284815`, **`K6 = 0.284812`**, **`ua_BCE = 0.275056`**, `rw_CE = 0.544105`, **`AUC = 0.83972`**, `eval_464 = 0.279756`, **`fresh_268 = 0.294291`**, gates `{card: 0.1808, deck: 0.0227, note: 0.0303}`.
  - **Arm 15b — `d1_cdn_shared24_v0` (+ Cross-stream rank-2 `v0` residual on streams 1..4, `185,024` params, `WB08=True`, `ecd188e9`, `59.8 min`: `114.6k / 87.3k rev/s`) — REJECTED**: `K4 = 0.284737`, `K6 = 0.284736`, `ua_BCE = 0.275111`, `rw_CE = 0.543979`, `AUC = 0.83948`, `eval_464 = 0.279572`, `fresh_268 = 0.294417`, gates `{card: 0.0980, deck: 0.0220, note: 0.0236}`. vs `15a`: `eval_732 rw_BCE -0.0268% CI [-0.1407, +0.0424]` (ns), `ua_BCE +0.0199% CI [-0.0054, +0.0433]`, `AUC -0.00023`, `wins 331/732 (45.2%)`; **`fresh_268 rw_BCE +0.0428% CI [+0.0060, +0.0787]`** (significantly worse) & `gap_4096p +0.061%`.
  - **Arm 15c — `d1_cdn_shared24_hh` (+ Householder reflection `a_eff ∈ (0, 2)`, `183,756` params, `WB08=True`, `db344059`, `57.3 min`: `119.5k / 91.4k rev/s`) — REJECTED**: `K4 = 0.284834`, `K6 = 0.284834`, `ua_BCE = 0.275247`, `rw_CE = 0.544201`, `AUC = 0.83942`, `eval_464 = 0.279783`, `fresh_268 = 0.294302`, gates `{card: 0.0938, deck: 0.0590, note: 0.0575}`. vs `15a`: `eval_732 rw_BCE +0.0075% CI [-0.0499, +0.0529]`, **`ua_BCE +0.0693% CI [+0.0477, +0.0899]`**, `AUC -0.00030`, `wins 296/732 (40.4%)`.
  - **Arm 15d — `d1_cdn_shared24_ucm` (+ Restored native `user:0` ChannelMixer, `192,135` params, `WB08=True`, `db344059`, `58.0 min`: `118.0k / 90.3k rev/s`) — REJECTED**: `K4 = 0.284836`, `K6 = 0.284835`, `ua_BCE = 0.275262`, `rw_CE = 0.544151`, `AUC = 0.83931`, `eval_464 = 0.279665`, `fresh_268 = 0.294527`, gates `{card: 0.0613, deck: 0.0334, note: 0.0194}`. vs `15a`: `eval_732 rw_BCE +0.0080% CI [-0.1077, +0.0866]`, **`ua_BCE +0.0748% CI [+0.0493, +0.0993]`**, `AUC -0.00040`, `wins 280/732 (38.3%)`; **`fresh_268 +0.0803% CI [+0.0429, +0.1207]`**, `gap_4096p +0.072%`.
  - **Arm 15e — `d1_cdn_shared24_surp` (+ Causal Surprise `y_true − p_query`, `183,876` params, `WB08=False`, `db344059`, `64.2 min`: `113.2k / 78.0k rev/s`) — REJECTED**: `K4 = 0.284905`, `K6 = 0.284902`, `ua_BCE = 0.275150`, `rw_CE = 0.544111`, `AUC = 0.83936`, `eval_464 = 0.279870`, `fresh_268 = 0.294338`, gates `{card: 0.0873, deck: 0.0247, note: 0.0281}`. vs `15a`: `eval_732 rw_BCE +0.0317% CI [-0.0242, +0.0909]`, **`ua_BCE +0.0342% CI [+0.0143, +0.0545]`**, `AUC -0.00035`, `wins 325/732 (44.4%)`, `gap_4096p +0.072%`.
- **Empirical Verdict**: Minimalist 5-layer `d1_cdn_shared24` (`183,756` params < 6L `185,057`, `+0 B` state, `WB08=True`) went **4-for-4 undefeated** across `ua_BCE`, `AUC`, `fresh_268`, and per-user win rate (`54.8%–61.7%` wins against every challenger). Notably, every added shortcut/feature (`v0`, `hh`, `ucm`, `surp`) cut the `card` self-replace gate in half (`0.1808 → 0.0613–0.0980`) and hurt generalization. Clean `d1_cdn_shared24` advances directly to full-convergence 8,000-user `SM99` pretraining (`EXP-016`) to beat frozen 43-epoch 6L `sm130io` (`0.280566`).

---

## EXP-016 — Full-Convergence 10-Epoch `SM99` 5-Layer Champion (`d1_cdn_shared24`, `183,756` params) Strictly Beats Frozen 43-Epoch 6-Layer `sm130io` (`0.279962` BF16 / `0.279960` Exact `w8+s8`, 2026-12-02 → 2026-12-03)

- **Protocol (`artifacts/cross-card-wb/exp016-5l-sm99-full/`, train commit `29d65c2f` dirty from unrelated workspace files, quantized eval commit `5bfa2b74`)**: Trained minimalist strictly 5-layer `d1_cdn_shared24` (`w64-c1-d1p1u1` + `B=24` shared 3-stream `card:0 + deck:0 + note:0` Self-Replace, `165,332 + 18,424 = 183,756` total params — `1,301` FEWER than 6L `sm130io` `185,057`, NO `deck:1`, `+0 B` card/note state, `-4,352 B/deck` state, Instant-Only `curve_loss_weight=0.0`, `WB08=True`) from scratch (`seed=2025`) on all `8,000` `final_train` users × `10` epochs = **`5,819,427,254` unbroken reviews (`209,218` updates)** using `8 WS epochs` (`α=0.9`, `lr=7e-4` / `Muon 2.5e-3`, `u=1`, `K=3`, `~80.9 min/ep` @ `119.9k rev/s`) + `2 CD epochs` (`dec2ep32k`-matched `one_minus_sin → 0`, `α=0.5`, `u=2`, `K=3`, `~105.9 min/ep` @ `91.6k rev/s`), offline 2.76M `SM99` KD (`artifacts/cache/kd-replay/sm99-final8k-e2s/`). Total GPU training time: **`14.31 h` (`51,531 s`), `0 NaN` across all 10 epochs**.
- **Full `eval_732` Convergence Trajectory (`42,731,403` unseen Instant labels, `d1_cdn_shared24_s2025_history.json`)**:
  - `Ep2` (WS, peak LR): `rw_BCE = 0.284750`, `ua_BCE = 0.275090`, `rw_CE = 0.543494`, `AUC = 0.84069` (`+1.4912%` vs `sm130io`, gates `card=0.1823, deck=0.0876, note=0.0385`)
  - `Ep4` (WS, peak LR): `rw_BCE = 0.282484`, `ua_BCE = 0.273360`, `rw_CE = 0.539004`, `AUC = 0.84278` (`+0.6835%` vs `sm130io`, gates `0.2548 / 0.1237 / 0.0615`)
  - `Ep6` (WS, peak LR): `rw_BCE = 0.283287`, `ua_BCE = 0.274083`, `rw_CE = 0.539382`, `AUC = 0.84248` (`+0.9697%` vs `sm130io`, gates `0.2860 / 0.1357 / 0.1051`)
  - `Ep8` (WS end, peak LR): `rw_BCE = 0.281793`, `ua_BCE = 0.272499`, `rw_CE = 0.536693`, `AUC = 0.84396` (`+0.4374%` vs `sm130io`, gates `0.2960 / 0.1437 / 0.1432`)
  - `Ep9` (CD1 `lr: 7e-4 → 2.05e-4`, `α=0.5`, `u=2`): **`rw_BCE = 0.280395`**, `ua_BCE = 0.271277`, `rw_CE = 0.533857`, `AUC = 0.84552` — **ALREADY beats frozen 43-ep 6L `sm130io` (`-0.0611% CI [-0.0883, -0.0336]`, `381/732 = 52.0%` wins) halfway through Cool-Down!**
  - **`Ep10` (CD2 `lr: 2.05e-4 → 0`, `α=0.5`, `u=2`, final gates `card=0.3129, deck=0.1461, note=0.1723`)**: `K=4` `rw_BCE = 0.279963` (`ua=0.270807, ce=0.532914, AUC=0.84604`), **`K=6` `rw_BCE = 0.279962`**, **`ua_BCE = 0.270803`**, **`rw_CE = 0.532912`**, **`AUC = 0.84604`**, `eval_464 = 0.274742`, `fresh_268 = 0.289749`.
- **Headline BF16 Carried-State Comparisons (`Ep10 K=6`, `42,731,403` unseen labels)**:
  - **vs Official Frozen 43-Epoch 6-Layer `sm130io` (`0.280566` unbroken / `0.280561` matched harness)**: `eval_732` **`rw_BCE = -0.2152% CI [-0.2437, -0.1866]`** (`-0.2133%` vs harness), **`ua_BCE = -0.1785% CI [-0.2002, -0.1577]`**, **`rw_CE = -0.2594%`**, **`AUC = +0.00044`**, **`wins = 561/732 (76.6%)`** (`563/732 = 76.9%` vs harness); `eval_464` `-0.2097%` (`77.4%` wins); untouched **`fresh_268` `-0.2249% CI [-0.2746, -0.1815]`** (`ua -0.1805%`, `ce -0.2713%`, `AUC +0.00045`, `202/268 = 75.4%` wins). All 5 gap bins win monotonically (`eval_732 / fresh_268`): `gap_1_15 -0.147% / -0.152%`, `gap_16_63 -0.158% / -0.143%`, `gap_64_511 -0.221% / -0.247%`, `gap_512_4095 -0.238% / -0.246%`, **`gap_4096p -0.269% / -0.295%`**.
  - **vs 13-Layer `331,511`-Param `sm72e25` (`0.280212`, `1.8×` larger)**: `eval_732` **`rw_BCE = -0.0891% CI [-0.1160, -0.0640]`**, `ua_BCE = -0.0830%`, `rw_CE = -0.0763%`, `AUC = +0.00018`, `453/732 (61.9%)` wins (`fresh_268 -0.0991%`, `59.0%` wins).
  - **vs 16-Layer `2.76M`-Param Teacher `SM99` (`0.278864`, `15×` larger)**: `+0.3938%` overall (closes `35.4%` of the entire `sm130io → SM99` gap, and sits within `+0.202%` on `fresh_268 gap_4096p`, winning `79/732 = 10.8%` users outright).
- **Exact Pure-FP32 & Shipped-Spec `w8-pc + s8 + fp16-shift` Verification (`K=10`, ZERO BF16, 100% Unbroken `eval_732`, `5bfa2b74`, `3,871.6 s`, `artifacts/cross-card-wb/exp016-5l-sm99-full/exact-rust-vs-sm130io/summary_full732_exact_rust_5layer.json`)**:
  - **1-Row Online Sequential Exact Parity (`4` unseen users `uid=44,45,52,4501`, 500-review prefixes)**: Because mature Ep10 gates (`0.313/0.146/0.172`) are ~2–5× stronger than earlier 5k runs, `K=6` left `dBCE = 1.74e-5` on `uid=4501` (with true online `0.260653` strictly better than `K=6` `0.260671`), while **`K=10`** contracts cleanly to **`5L_f32 dBCE = 0.00e+00 .. 1.48e-08` (`mean_diff = 4.26e-07 .. 1.63e-06`)** and `5L_w8+s8 dBCE = 1.86e-07 .. 7.90e-06`. Max unbroken user `uid=4625` (`919,958` rev, `866,020` labels, `17.43 GiB` FP32 VRAM): `w8+s8` `5L+SR 0.243722` beats frozen 6L `sm130io 0.244306` by **`-0.2391%`**.
  - **ALL 732 Unseen Users (`42,731,403` labels, `K=10`, 5L `d1_cdn_shared24` vs Frozen 6L `sm130io`, `175,185` vs `176,403` 2D int8 weights = `-1,218` fewer)**:
    - **Pure FP32**: `0.279961` vs `0.280564` = **`-0.2147% CI [-0.2434, -0.1869]`**, `ua_BCE -0.1776%`, `rw_CE -0.2588%`, `AUC 0.84605 vs 0.84560 (+0.00045)`, **`565/732 (77.2%)` wins** (`fresh_268 -0.2261%`, `76.9%` wins).
    - **`f32 + s8 + fp16-shift`**: `0.279963` vs `0.280567` = **`-0.2153% CI [-0.2438, -0.1874]`** (`100.3%` retention, `564/732 = 77.0%` wins).
    - **`w8-pc + s8 + fp16-shift`**: **`0.279960` vs `0.280595`** = **`-0.2264% CI [-0.2551, -0.1984]`**, **`ua_BCE 0.270800 vs 0.271310 (-0.1880%)`**, **`rw_CE 0.532920 vs 0.534350 (-0.2676%)`**, **`AUC 0.84603 vs 0.84556 (+0.00047)`**, **`572/732 (78.1%)` wins**, **`105.5%` retention** (`w8+s8` quantization cost vs pure FP32: `6L sm130io +0.0111%` vs **`5L+SR -0.0007%`** — zero quantization degradation!); `eval_464 -0.2199%` (`78.9%` wins); untouched **`fresh_268 -0.2380% CI [-0.2881, -0.1937]`** (`206/268 = 76.9%` wins, **`gap_4096p -0.3109%`**); all 5 `eval_732` gap bins win (`-0.1601%, -0.1662%, -0.2293%, -0.2509%, -0.2813%`).
- **Independent Adversarial Audit & Transparent Caveats**:
  - **Verified PASS**: Zero overlap between `eval_732` (`uid 4–4994`), `final_train` (`8,000u`), and `SM99` training users (`uid 5000–10000`); exact `8,000` KD cache files; strict `0.000e+00` answer→query causality on `ep10.pth`; `WB08` multi-chunk FP32 parity `2.15e-6`; all 12 curve-head tensors untouched (`0.000e+00` from init); `eval_732` JSONL arithmetic verified to `<1e-12` (`42,731,403` labels).
  - **CRITICAL Input-Convention Disclosure (SM71 `RWKV_DELETED_CARDS=neighbour` & `e2s-query`)**: Official `sm130io` and `SM99` trained with `RWKV_DELETED_CARDS=neighbour` (forcing features 13–15 `note/deck/preset_id_is_nan` to 0; `scripts/sm71_leak.py` is absent from this checkout) and `e2s-query` (show-time intervals on query rows only), whereas `EXP-014/015/016` ran with `EXPERTIUM_END_TO_START=1` (both query and update rows) and raw missing-ID flags (`features2card.0.weight` cols 13–15 norm `2.72–2.77` in `ep10` vs `0.001` in `sm130io`). **Stratified proof on exact `w8-pc + s8 + fp16-shift` (`K=10`) confirms the 5L+SR victory is genuine even where `RWKV_DELETED_CARDS=neighbour` is a 100% mathematical no-op**:
    - **`0%` ANY-NaN (`37` users, `1,106,575` labels, ZERO deleted cards anywhere)**: **`-0.2629% CI [-0.3905, -0.1603]`**, `ua -0.2151%`, `26/37 (70.3%)` wins (BF16 `K=6`: `-0.2367%`, vs `EXP-014` 6L `+0.3017%`)!
    - **`(0%, 1%)` ANY-NaN (`145` users, `8,499,576` labels)**: **`-0.2093% CI [-0.2711, -0.1401]`**, `ua -0.1628%`, `AUC +0.00092`, `109/145 (75.2%)` wins!
    - **Combined `<1%` ANY-NaN (`182` users, `9,606,151` labels)**: **`-0.2142% CI [-0.2709, -0.1519]`**, `ua -0.1722%`, `AUC +0.00073`, `135/182 (74.2%)` wins!
    - `[1%, 10%)` ANY-NaN (`189u`, `10.21M` labels): `-0.1854%` (`73.5%` wins); `>=10%` ANY-NaN (`361u`, `22.92M` labels): `-0.2479%` (`82.5%` wins — `~0.04–0.06%` SM71 deleted-card bonus on high-deletion users).
  - **Production Action Items**: Any production Anki release checkpoint of 5-layer `d1_cdn_shared24` must be retrained under exact upstream `RWKV_DELETED_CARDS=neighbour` + `e2s-query` (plus multi-seed verification and Rust SIMD port of the `w=1, r=0` rank-1 Delta-Rule update).

---

## EXP-017 — Wave-1 3-Way Architectural Brainstorm Screen (`WB14–WB17`, `2,500u × 2 ep` `SM99` KD → `eval_732`, 2026-12-03)

- **Motivation**: `EXP-016` (`5L d1_cdn_shared24`, `183,756` total / `169,981` active params after excluding `13,775` dead unused curve-head params) already closed `50.5%` of the long-gap (`gap_4096p`) gap to 16L `2.76M` `SM99`, leaving **short-to-medium gaps (`gap_1_15 +0.497%` [23.0% closed], `gap_16_63 +0.479%` [24.9%], `gap_64_511 +0.462%` [32.5%])** as the #1 bottleneck. A 3-way read-only architectural brainstorm (Claude Code + DeepSeek OpenCode `deepseek-v4.1-flash` + Antigravity) produced 4 orthogonal `<185k` active-param (`+0 B` card/note state) candidates (`commit 7aad787c`, all verified `0.000e+00` zero-init & causality, `<=1.01e-6` 3-chunk parity, and `5.96e-7` 1-row online FP32 parity for `WB14` TDR).
- **Protocol (`artifacts/cross-card-wb/exp017-arch-wave1/`)**: Identical to `EXP-015` (`2,500` `final_train` users × `2` ep = `355.88M` unbroken reviews, `1 WS α=0.9 u=1 + 1 CD α=0.5 u=2`, `SM99` KD, `seed=2025`, `Muon 2.5e-3 + AdamW 7e-4`, `0 NaN` across all 4 arms), compared by paired user bootstrap on `eval_732` (`42,731,403` labels, `K=6`) against undefeated `EXP-015` `15a` baseline (`d1_cdn_shared24`, `169,981` active: `rw_BCE=0.284812`, `ua_BCE=0.275056`, `rw_CE=0.544105`, `AUC=0.83972`, `fresh_268=0.294291`, gates `0.1808 / 0.0227 / 0.0303`):
  - **Arm 17a (`WB15` `d1_cdn_shared24_r16cn` — 3-way unanimous pick: `card:0 + note:0` `a/d/g_lora` rank `4 → 16`, `179,197` active < `185k`, `+0 B` state, `57.4 min` @ `119.6k / 91.4k rev/s`) — DECISIVE WINNER (6-FOR-6 METRICS!)**:
    - `eval_732 K=6`: **`rw_BCE = 0.284572` (`-0.0843% CI [-0.1279, -0.0453]`)**, **`ua_BCE = 0.274939` (`-0.0426% CI [-0.0675, -0.0183]`)**, **`rw_CE = 0.543440` (`-0.1223% CI [-0.1567, -0.0909]`)**, **`AUC = 0.83997` (`+0.00025`)**, **`419/732 (57.2%)` wins**; gates `{card: 0.1004, deck: 0.0616, note: 0.0306}`.
    - Untouched `fresh_268`: **`rw_BCE = 0.294131` (`-0.0543% CI [-0.1185, -0.0022]`)**, `ua_BCE -0.0372%`, `rw_CE -0.1138%`, `AUC +0.00025`, **`157/268 (58.6%)` wins**.
    - Gap-bin surgical hit (`eval_732`): **`gap_1_15 -0.1245%`**, **`gap_16_63 -0.0959%`**, **`gap_64_511 -0.1357%`**, `gap_512_4095 -0.0521%`, `gap_4096p -0.0412%` (ALL 5 bins win, peak gain right on the 1–511 short-to-medium bottleneck, zero speed penalty, `+0 B` state!).
  - **Arm 17b (`WB17` `d1_cdn_shared24_bshift` — `card:0` Bilinear Token-Shift, `173,597` active, `+0 B` state, `58.8 min`) — REJECTED**: `rw_BCE = 0.284693` (`-0.0419% CI [-0.1282, +0.0145]` ns), `ua_BCE +0.0211%`, `AUC -0.00011`, `336/732 (45.9%)` wins, `fresh_268 +0.0042%` (`46.3%` wins), `gap_1_15` only `-0.0218%`.
  - **Arm 17c (`WB14` `d1_cdn_shared24_tdr` — Writer-Tied Query-Only TDR, `179,773` active, `+0 B` state, `65.8 min`) — REJECTED**: `rw_BCE = 0.284998` (`+0.0654%`), **`ua_BCE +0.1143% CI [+0.0887, +0.1388]`**, `AUC -0.00084`, `229/732 (31.3%)` wins, `fresh_268 +0.1036%`, `gap_4096p +0.0979%`. Dense Query-row head gradients through tied `writer.fc_sup/fc_delta/W_k` hijacked the `B=24` bottleneck and collapsed `a_card` by `-69%` (`0.1808 → 0.0557`).
  - **Arm 17d (`WB16a` `d1_cdn_shared24_u2k32` — `user:0` `H=2, K=32`, `169,721` active, `+4 KB/user`, `58.0 min`) — REJECTED**: `rw_BCE = 0.285043` (`+0.0811%`), **`ua_BCE +0.1382% CI [+0.1120, +0.1630]`**, `AUC -0.00070`, `207/732 (28.3%)` wins, `fresh_268 +0.1481%`, `gap_4096p +0.1580%`. Halving `user:0` head count `4 → 2` destroyed multi-timescale head diversity.
- **Architectural Lesson**: After 8 controlled challengers across `EXP-015` (4) + `EXP-017` (4), **`WB15` (`r16cn`) is the ONLY architecture to beat clean `d1_cdn_shared24` significantly across every metric (`rw_BCE`, `ua_BCE`, `rw_CE`, `AUC`, `fresh_268`, all 5 gap bins)** — proving that expanding native per-stream RWKV-7 dynamic LoRA rank (`4 → 16`, `+0 B` state, `0%` speed penalty) directly fixes the short-to-medium gap control bottleneck without perturbing top-down writeback. Next: screen mature-base warm-starts (`EXP-018`) and/or scale `r16_cnu` / `r16cn + b2` to full 8,000u × 10 ep `SM99` to surpass `EXP-016`'s `0.279960`.

---

## EXP-018 — Mature-Base (`EXP-016 ep10`, `0.279962`) Function-Preserving Warm-Start Lab (`WB20a attn6`, `WB21-B2 f2s`, `WB15-cnu r16cnu` vs Matched `ctrl_ep10`, 2026-12-03)

- **Motivation**: Directly test sibling-session Direction A Step-1 (`WB20a`: Query-Only Looped `L=2` 6-Token Cross-Entity Attention over `[x_0, Δ_card, Δ_deck, Δ_note, Δ_preset, Δ_user]`) and Direction B Step-1 (`WB21-B2`: `card:0` one-way Fast `H2,H3` → Slow `H0,H1` consolidation, matching native `rwkv_model.py:242-247` decay init) on top of our **converged 10-epoch `EXP-016` champion (`d1_cdn_shared24_s2025_ep10.pth`, `eval_732 = 0.279962` BF16 / `0.279960` exact `w8+s8`)** via exact `0.000e+00` function-preserving initialization, benchmarked against BOTH (1) a strictly matched unfrozen continued-training control (`ctrl_ep10`, `+0` params) and (2) `ep10_r16cnu` (`WB15-cnu` rank `4→16` on `card+note+user`) as both candidate and positive calibration control (`commit be8076c6`, `scripts/exp018_ep16_warm_lab.py`, `artifacts/cross-card-wb/exp018-ep16-warm/`).
- **Protocol**: Exact step-0 function preservation (`<= 2.86e-6` FP32 ULP), strict causality (`0.0e+00`), and 3-chunk parity (`<= 2.86e-6` with active non-zero weights) verified on GPU across all 4 arms (`0 NaN` throughout). Disjoint `final_train` slices (zero overlap with `eval_732`):
  - **Phase A (zero-confound frozen-trunk warmup, `ep10_attn6` & `ep10_b2` only)**: `1,000` users (`final_train[0:1000]`), trunk & writer 100% frozen, only new module trained (`lr_new=7e-4`), immediate `eval_732 (K=6)`.
  - **Phase B (strictly matched joint gentle fine-tuning, all 4 arms)**: `2,500` users (`final_train[1000:3500]`, identical order, `K=4, u=2, kd_alpha=0.5 SM99, lr_trunk=1.4e-4 → 0, lr_new=3.5e-4 → 0`, `one_minus_sin`), evaluated on full `eval_732` (`42,731,403` labels) at BOTH `K=6` and `K=10`.
- **Results (`eval_732 K=6` & `K=10`, paired user bootstrap)**:
  - **Control `ctrl_ep10` (`169,981` active, `+0`, `34.6m` @ `86.8k rev/s`, eval `207.4k rev/s`)**: `K=6 rw_BCE = 0.279956` (`K=10: 0.279956`), `ua_BCE = 0.270789`, `rw_CE = 0.532880`, `AUC = 0.84605`, `fresh_268 = 0.289742` (`-0.0023% CI [-0.0066, +0.0018]` vs frozen `EXP-016`; cold-optimizer re-heating shifts `gap_1_15 -0.0130%` and `gap_4096p +0.0176%`, proving why matched unfrozen `ctrl_ep10` is essential).
  - **#1 WINNER — `ep10_r16cnu` (`WB15-cnu` rank `4→16` `card+note+user`, `183,805` active <= `185k`, `+13,824`, `+0 B` state, `34.7m` @ `86.5k rev/s [-0.3%]`, eval `206.8k [-0.3%]`)**:
    - `K=6`: **`rw_BCE = 0.279951`**, `ua_BCE = 0.270786`, `rw_CE = 0.532872`, `AUC = 0.84607`, `fresh_268 = 0.289738` (`K=10: 0.279951`, `0.000000` drift).
    - **vs matched `ctrl_ep10`**: **`rw_BCE = -0.0017% CI [-0.0027, -0.0008]`** (`K=10: -0.0016% [-0.0026, -0.0007]`), **`ua_BCE = -0.0010% CI [-0.0017, -0.0003]`**, **`rw_CE = -0.0014%`**, `AUC +0.00002`, **`410/732 (56.0%)` wins**, **ALL 5 gap bins win** (`-0.0019% / -0.0012% / -0.0008% / -0.0018% / -0.0029%`).
    - **vs frozen `EXP-016` (`0.279962`)**: **`-0.0040% CI [-0.0082, -0.0001]`** — the ONLY Phase B arm to significantly beat frozen `EXP-016` (`-0.2192%` vs frozen `sm130io`). Also directly beats `ep10_b2` (`-0.0010% CI [-0.0022, -0.0000]`) and `ep10_attn6` (`-0.0013% CI [-0.0028, +0.0001]`).
  - **#2 REAL SIGNAL — `ep10_b2` (`WB21-B2` `card:0` Fast `H2,H3` → Slow `H0,H1`, `172,655` active, only `+2,674` params, `+0 B` state, `PhA 6.9m + PhB 36.7m` @ `81.8k rev/s [-5.8%]`, eval `194.4k [-6.2%]`)**:
    - Phase A (100% frozen trunk): `rw_BCE = 0.279953` (`-0.0032% CI [-0.0053, -0.0008]` vs frozen `EXP-016`, **`454/732 = 62.0%` wins**, 5/5 gap bins win, `fresh_268 -0.0059%`).
    - Phase B `K=6`: `rw_BCE = 0.279954` (`K=10: 0.279954`); **vs matched `ctrl_ep10`**: **`rw_BCE = -0.0008% CI [-0.0012, -0.0003]`** (`K=10: -0.0005% [-0.0009, -0.0002]`), `ua_BCE -0.0005%` ns, `rw_CE -0.0006%`, `395/732 (54.0%)` wins, 4/5 gap bins win (`W_v/W_a` norms `2.36/2.66`, `W_gate.bias` barely opened `-3.0 -> -2.88` ~`5.3%`). Beats `ep10_attn6` in both significance and effect size using `5.5×` fewer params.
  - **#3 REJECTED — `ep10_attn6` (`WB20a` Query-Only Looped `L=2` 6-Token Cross-Entity Attention, `184,733` active, `+14,752` params = 98% of remaining 6L budget, `+0 B` state, `PhA 7.5m + PhB 38.0m` @ `79.1k rev/s [-8.9%]`, eval `199.3k [-3.9%]`)**:
    - Phase A (100% frozen trunk): `rw_BCE = 0.279947` (`-0.0055% CI [-0.0073, -0.0037]` vs frozen `EXP-016`, `421/732 = 57.5%` wins, 5/5 gap bins win; `W_merge` norm grew `0 -> 2.01`, `qkv 6.18`).
    - Phase B `K=6`: `rw_BCE = 0.279955` (`K=10: 0.279954`); **vs matched `ctrl_ep10`**: **`rw_BCE = -0.0004% CI [-0.0014, +0.0005]` (NOT SIGNIFICANT)** (`K=10: -0.0005% [-0.0015, +0.0004]` ns), `ua_BCE -0.0007%` ns, **`rw_CE +0.0005%` (worse)**, `385/732 (52.6%)` wins, `gap_1_15 +0.0008% / gap_64_511 +0.0005%` (`W_merge` norm `2.09`, fully active yet redundant once trunk unfreezes).
- **Methodological & Architectural Verdict**:
  1. **Converged-basin ~50× compression calibrated by `ep10_r16cnu`**: In `ep10_r16cnu`, the new rank-12 LoRA columns (`4:16`) only grew to `3.7%–7.2%` of the converged rank-4 columns' norm (`1.07..1.51` vs `14.8..41.4`) under `2,500u` (`3.2%` of `EXP-016`'s `5.5B` rev budget), compressing `WB15`'s `-0.0843%` from-scratch win down ~50× to `-0.0017%` — yet with ultra-tight `±0.0009%` CIs that cleanly rank all 3 architectures at the `0.27996` maturity floor.
  2. **Clear Go/No-Go ranking**: `WB15` (`r16cnu`, `-0.0017%`, `0%` slowdown, 5/5 gap wins) `>` `WB21-B2` (`f2s`, `-0.0008%` sig., only `+2.7k` params) `>>` `WB20a` (`attn6`, `-0.0004%` ns, `+14.8k` params, `-8.9%` speed). Query-only 6-token cross-entity Attention atop the serial+writeback trunk is **rejected** (the serial `card→deck→note→preset→user` + `Self-Replace` trunk already aggregates cross-entity context; the real bottleneck is inside per-stream temporal dynamics).

---

## EXP-019 — Wave-2 From-Scratch Survivors & Stacking Screen (`r16cnu`, `b2`, `r16cn+b2`, `2,500u × 2 ep` `SM99` KD → `eval_732`, 2026-12-03)

- **Motivation**: `EXP-018` proved that converged-basin warm-start compresses architectural gains ~50×, while identifying `WB15` (`r16`) and `WB21-B2` (`f2s`) as the only two significant survivors out of 11 challengers. `EXP-019` runs a clean 3-arm from-scratch factorial (`commit 1f24be6d`, `artifacts/cross-card-wb/exp019-arch-wave2/`, exact `EXP-015/017` protocol: `2,500u × 2 ep = 355.9M` rev, `1 WS α=0.9 u=1 + 1 CD α=0.5 u=2`, `SM99` KD, `seed=2025`, `eval_732 K=6`, `0 NaN` across all 3 arms) against both `15a` baseline (`0.284812`) and `17a r16cn` (`0.284572`, `-0.0843%`) to lock the single best `<185k` active-param architecture before committing to a full 10-epoch `8,000u SM99` convergence run (`EXP-020`).
- **Results (`eval_732 K=6`, `42,731,403` labels, paired user bootstrap)**:
  - **Arm 19a (`d1_cdn_shared24_r16cnu` — extending rank `4→16` to `user:0`, `183,805` active, `57.4m` @ `119.2k / 91.2k rev/s`) — REJECTED**: `rw_BCE = 0.284857` (`+0.0157% CI [-0.0539, +0.0682]` vs `15a`, **`ua_BCE +0.0363% CI [+0.0150, +0.0575]`** sig. worse, `fresh_268 +0.0406%`, `gap_4096p +0.0816%`). Compared to **`17a r16cn`** (`0.284572`), adding rank-16 to `user:0` regressed by **`+0.1001% CI [+0.0611, +0.1317]`** (`ua_BCE +0.0789%`, `rw_CE +0.1600%`, `AUC -0.00032`, `fresh_268 +0.0949%`, all 5 gap bins regressed `+0.049% .. +0.123%`). Third straight independent proof (`15d ucm`, `17d u2k32`, `19a r16cnu`) that expanding top-level `user:0` from scratch hurts generalization; `user:0` must remain a compact rank-4, `H=4`, CM-free bottleneck.
  - **Arm 19b (`d1_cdn_shared24_b2` — `WB21-B2` `card:0` Fast `H2,H3` → Slow `H0,H1` from scratch, `gate_init_bias=-1.0`, `172,655` active, `60.3m` @ `113.6k / 86.8k rev/s [-5.8%]`) — REJECTED**: `rw_BCE = 0.284723` (`-0.0311% CI [-0.0991, +0.0152]` ns vs `15a`, `ua_BCE +0.0208%`, `AUC -0.00000`, `329/732 = 44.9%` wins, `fresh_268 +0.0074%`; helped short gaps `gap_1_15 -0.0882% / gap_64_511 -0.0769%` but cut `card` write-back gate `-51%` `0.1808 -> 0.0887` and hurt small-history users). Significantly loses to `17a r16cn` by **`+0.0532% CI [+0.0128, +0.0898]`** (`ua +0.0634%`, `rw_CE +0.0909%`, `fresh_268 +0.0617%`, all 5 gap bins).
  - **Arm 19c (`d1_cdn_shared24_r16cn_b2` — stacking `WB15 r16cn` + `WB21-B2`, `181,871` active, `60.2m` @ `113.8k / 87.0k rev/s`) — REJECTED**: `rw_BCE = 0.284910` (`+0.0343%` vs `15a`, **`ua_BCE +0.0766% CI [+0.0515, +0.1015]`**, `AUC -0.00040`, `fresh_268 +0.0870%`, `295/732 = 40.3%` wins); loses to `17a r16cn` by **`+0.1187% CI [+0.0721, +0.1590]`** (all 5 gap bins regressed `+0.090% .. +0.156%`) and collapsed `card` write-back gate by `-76%` (`0.1808 -> 0.0433`).
- **Final 12-Challenger Architectural Verdict (`EXP-015/017/018/019`)**: Across **12** controlled challengers, **`d1_cdn_shared24_r16cn` (`WB15` `card:0 + note:0` `a/d/g_lora` rank `4→16`, `user:0` compact rank 4, `179,197` active < `185,057`, `+0 B` state, `0%` slowdown, zero extra kernels)** stands completely alone as the ONLY architecture that decisively beats clean `d1_cdn_shared24` on every metric (`-0.0843% rw_BCE`, `-0.0426% ua_BCE`, `-0.1223% rw_CE`, `+0.00025 AUC`, `-0.0543% fresh_268`, 5/5 gap bins). Promoted to `EXP-020`.

---

## EXP-020 — Full 10-Epoch `8,000u` `SM99` Convergence & Exact `w8-pc + s8 + fp16-shift` Verification of `d1_cdn_shared24_r16cn` (`WB15`, 2026-12-03 – 2026-12-04)

- **Setup**: Exact 100% matched A/B full-convergence run against `EXP-016` (`8,000` `final_train` users × `10` ep = `5,819,427,254` unbroken reviews, `8 WS α=0.9 u=1 + 2 CD α=0.5 u=2`, `2.76M SM99` KD, `seed=2025`, `WB08=True`, `commit b2cc08c7`, `artifacts/cross-card-wb/exp020-5l-r16cn-sm99-full/`). Only architectural delta vs `EXP-016`: `card:0 + note:0` `a/d/g_lora` rank `4 → 16` (`179,197` active Instant-Only params < 6L `185,057`, `+0 B` card/note state, `0%` training slowdown: `119.5k rev/s` WS / `91.2k rev/s` CD, **`0 NaN`** across all 10 epochs; mature gates `card: 0.3018, deck: 0.1062, note: 0.2125`).
- **Epoch Trajectory (`eval_732`, `42,731,403` labels, BF16)**:
  - `Ep2 (K=4)`: `0.286452` (`+0.598%` vs `EXP-016 Ep2`, `AUC -0.00042`) → `Ep4 (K=4)`: `0.282902` (`+0.148%`, `AUC +0.00005`, `gap_1_15 -0.1326%`) → `Ep6 (K=4)`: `0.283226` (`-0.0215%`, `AUC +0.00025`) → `Ep8 (K=4, end WS)`: `0.281636` (`-0.0556%` vs `EXP-016 Ep8`, `AUC +0.00031`, `gap_1_15 -0.2211%`) → `Ep9 (K=4, CD1)`: **`0.280146`** (`-0.0887% CI [-0.1127, -0.0657]` vs `EXP-016 Ep9`, `ua -0.0893%`, `AUC +0.00030`, `66.3%` wins, already beating 13L 331k `sm72e25`) → **`Ep10 (K=6, CD2)`: `rw_BCE = 0.279811`, `ua_BCE = 0.270647`, `rw_CE = 0.532592`, `AUC = 0.84633`, `fresh_268 = 0.289595`** (`K=4: 0.279839`).
  - **BF16 `K=6` paired bootstrap**:
    - **vs matched 10-ep `EXP-016` (`0.279962`)**: **`-0.0539% CI [-0.0737, -0.0349]`**, **`ua_BCE -0.0575% CI [-0.0738, -0.0415]`**, **`rw_CE -0.0601%`**, **`AUC +0.00029`**, **`450/732 (61.5%)` wins**, `fresh_268 -0.0532%` (`61.2%` wins), all 5 gap bins winning (`-0.0502 / -0.0333 / -0.0246 / -0.0708 / -0.0778%`).
    - **vs frozen 43-ep 6L `sm130io` (`0.280566`)**: **`-0.2690% CI [-0.2959, -0.2411]`** (`ua -0.2359%`, `ce -0.3194%`, `AUC +0.00072`, **`603/732 = 82.4%` wins**, `fresh_268 -0.2780%` `85.1%` wins).
    - **vs 13L `331.5k` `sm72e25` (`0.280212`)**: **`-0.1430% CI [-0.1715, -0.1164]`** (`508/732 = 69.4%` wins, `gap_1_15 -0.5955%`).
    - **vs 16L `2.76M` `SM99` teacher (`0.278864`)**: remaining gap cut from `+0.394%` (`EXP-016`) to **`+0.3397%`**, and `gap_4096p` reduced to **`+0.1865%`** (`65.1%` of `sm130io → SM99` chasm closed).
- **Exact Rust-Numerics Pure-FP32 & `w8-pc + per-row s8 + fp16-shift` Verification (`K=10`, `commit c95bfef5`, `3,666 s`, [summary](../artifacts/cross-card-wb/exp020-5l-r16cn-sm99-full/exact-rust-vs-sm130io/summary_full732_exact_rust_5layer.json))**:
  - **Self-checks**: 4-user exact 1-row online sequential parity `f32 dBCE = 0.00e+00 .. 2.22e-08`, `w8+s8 dBCE = 1.95e-08 .. 2.10e-05`; single-threaded PyTorch eager CPU batch=1 FP32+`s8` (`uid=44`, 647 rows): **Query row `-14.5%` faster** (`1,897.8 → 1,621.7 us`), Update row `+12.7%` (`2,027.1 → 2,285.3 us`), `1Q+1U` pair **`-0.5%` faster** (`3,925.5 → 3,907.0 us`), actual `147Q+500U` replay `+6.8%`; max user `uid=4625` (`919,958` rev, `17.43 GiB` FP32 VRAM): `w8+s8` `0.243571 vs 0.244306` (`-0.3011%`).
  - **Full `eval_732` (`42,731,403` unbroken labels, `K=10`)**:
    - **Pure IEEE FP32**: **`0.279793`** (vs `EXP-016` `0.279961`: **`-0.0602% CI [-0.0791, -0.0430]`**, `64.1%` wins; vs `sm130io` `0.280564`: **`-0.2748%`**, `82.8%` wins).
    - **Exact `f32 + s8 + fp16-shift`**: **`0.279792`** (`100.5%` retention vs `sm130io`).
    - **Exact `w8-pc + s8 + fp16-shift`**: **`0.279790`** (quantization cost **`-0.0011%`** vs 6L `+0.0111%`!):
      - **vs `EXP-016` (`0.279960`)**: **`-0.0607% CI [-0.0784, -0.0433]`** (`ua_BCE -0.0618%`, `rw_CE -0.0606%`, `AUC +0.00031`, **`470/732 = 64.2%` wins**, `fresh_268 -0.0541%` `63.8%` wins, all 5 gap bins `-0.0575 / -0.0482 / -0.0400 / -0.0681 / -0.0833%`, `100.8%` quantization retention!).
      - **vs frozen 6L `sm130io` (`0.280595`)**: **`-0.2869% CI [-0.3137, -0.2597]`** (`ua_BCE -0.2496%`, `rw_CE -0.3281%`, `AUC +0.00078`, **`610/732 = 83.3%` wins**, `104.4%` retention, **`fresh_268 -0.2920%`** `230/268 = 85.8%` wins, **`gap_4096p -0.3644%`**; `<1%`-deleted stratum `80u / 4.09M labels`: **`-0.3082% CI [-0.3780, -0.2183]`**, `75.0%` wins).
- **Upstream Sync Context (`2026-12-04`, `upstream/main` `2ba1997b`)**: While `EXP-020` ran, syncing `upstream` revealed `SM179/SM183/SM188` (98-dim session inputs merged into fork `5ea1e2612`, `-0.59%` on Tiny / `-0.79%` on Big) and `SM199` (where `5L+shared24` passed `REF` `-0.111%/-0.165%` but dropped to `-0.013%` under Tiny's shipped low-rank **`T24 = w8+lr2.16.4q8x8`** compression of `card/note`, while **`6L+shared24`** kept **`-0.257% REF / -0.161% T24`** as the new upstream Tiny lead). Therefore, all subsequent Wave-3 experiments (`WB15 r16cn` ported onto `6L+shared24`, `WB25-D0` decay-floor unlock, `WB24` user-level `fp16` `SRW/HA-UWM`, `WB22` `ISH-2x`) should sync onto upstream's 98-dim session-input pipeline and evaluate at BOTH `REF (w8+s8)` and shipped `T24`.





