# Repository instructions

1. Read and follow [AGENT.md](AGENT.md), including its requirement to keep measured
   and untested optimization ideas in [docs/GPU_OPTIMIZATIONS.md](docs/GPU_OPTIMIZATIONS.md).
2. **Always sync upstream & check the latest RWKV Family before starting any new experiment**:
   follow [.agents/skills/upstream-sync-preflight/SKILL.md](.agents/skills/upstream-sync-preflight/SKILL.md)
   (`git fetch --all --prune`, pull/sync when idle, and check the current upstream best Big / Small / Tiny
   models, input features, and shipped `REF`/`T24` formats in `upstream/main:docs/decisions/DECISIONS.md`
   and `upstream/main:pages/data/factory-curated.json`).

