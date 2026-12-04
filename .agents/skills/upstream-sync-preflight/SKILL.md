---
name: upstream-sync-preflight
description: >-
  Always run before designing, implementing, or launching any new experiment in
  anki-rwkv. Syncs git remotes (`upstream` and `origin`), inspects the latest
  upstream RWKV Family champions (Big, Small, Tiny — both Two-Head and
  Instant-Only), shipped state-compression formats (REF w8+s8 and T24 / T24-q6),
  and recent SMnnn decisions so experiments build on current baselines and never
  duplicate finished upstream work.
---

# Upstream Sync & RWKV Family Preflight

Run this preflight **before starting any new experiment, architecture design, or evaluation**.

## 1. Sync Git Remotes (Safe While GPU Jobs Run)

Check remotes and fetch the latest refs without disturbing an active training branch:

```bash
git remote -v
git fetch --all --prune
```

- If **no training/eval job is running** on the working tree and you are starting a fresh experiment branch, rebase or fast-forward `main` from `upstream/main` (and pull `origin`) before branching, or start a clean git worktree from `upstream/main`.
- If a GPU job **is currently running** in the working tree, stay on `git fetch --all --prune` and inspect `upstream/main` read-only via `git log` / `git show` so running Python processes never see mutated source files mid-run.

## 2. Inspect Latest Upstream Decisions & RWKV Family Champions

Read the newest upstream commits, decision log, and curated Big / Small / Tiny leaderboard:

```bash
git log --oneline --no-merges -n 20 upstream/main -- ':!pages/data/*'
git show upstream/main:docs/decisions/DECISIONS.md | head -n 60
git show upstream/main:pages/data/factory-curated.json | head -n 60
```

Verify and record the **current best models across all three RWKV Family sizes** before designing an experiment:

1. **Big (`2.76M` params)**: latest Two-Head and Instant-Only champions (used as KD teachers and upper-bound references).
2. **Small (`331k` params)**: latest Two-Head and Instant-Only champions (check whether the proposed idea belongs on Tiny, Small, or both).
3. **Tiny (`185k` 6L params)**: latest Two-Head and Instant-Only champions, active input features (e.g. 98-dim session inputs, show-time query intervals, `RWKV_DELETED_CARDS=neighbour`), and latest training recipe.

## 3. Check Shipped State Formats & Go/No-Go Constraints

Before committing GPU hours to an architectural idea:

- Verify the **shipped deployment format** for the target size (e.g. `REF w8+s8hx8` **and** low-rank `T24 = w8+lr2.16.4q8x8` for Tiny; `T24-q6` for Big/Small). An improvement that passes `w8+s8` but collapses under low-rank `T24` compression on `card`/`note` states is a **no-go** for shipped Tiny.
- Check recent `upstream/smNNN` branches (`git branch -r | grep upstream/sm | tail -n 20`) to verify upstream has not already screened or ruled out the exact same mechanism.
- Evaluate every new candidate against the **current** best baseline of its size tier (not an obsolete release checkpoint), and report both `REF (w8+s8)` and shipped `T24` when targeting Tiny.
