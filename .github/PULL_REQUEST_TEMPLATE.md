## Summary

<!-- Briefly describe what changed and why. -->

## Type of change

- [ ] Bug fix
- [ ] Evaluation / protocol change (note impact on frozen `v2.1` metrics)
- [ ] Documentation / metadata
- [ ] CI / packaging / tests

## Verification

- [ ] `python3 -m pytest tests/ -q`
- [ ] `ruff check src/ tests/ scripts/`
- [ ] `ruff format --check src/ tests/ scripts/`
- [ ] `python3 scripts/validate_results.py results/unified_results_4engines_100obj.csv`

## Checklist

- [ ] Does not modify frozen `results/mesh_manifest.csv` (`v35`) or `results/unified_results_4engines*.csv` unless explicitly intended
- [ ] Deliberate engine-vs-paper deviations remain aligned with `AGENTS.md` §4
