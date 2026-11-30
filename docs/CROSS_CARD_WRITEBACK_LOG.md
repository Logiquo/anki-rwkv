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
