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
