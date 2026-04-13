# V11 Baseline Benchmark Report

## Overview

This report compares the current `v11` CrystalDiff-Q baseline against the benchmark ranges documented in `BENCHMARK_COMPARISON.md`.

Baseline generation result used here:

- Target formation energy: `-1.50 eV/atom`
- Total candidates: `50`
- Predicted FE range: `-1.982` to `0.265 eV/atom`
- Mean predicted FE: `-0.546 eV/atom`
- Mean absolute error: `0.995 eV/atom`
- Best error: `0.003 eV/atom`
- Worst error: `1.765 eV/atom`
- Candidates with negative FE: `40/50` (`80%`)
- Distinct elements per structure: `2-5` (mean `3.1`)
- Atoms per structure: `4-19`

Top candidates:

1. `Al4 O1` -> FE `-1.503`, error `0.003`
2. `Ba4 Cu4 O1` -> FE `-1.419`, error `0.081`
3. `As2 N2 O4 F8` -> FE `-1.587`, error `0.087`
4. `Ag3 P2 O5` -> FE `-1.330`, error `0.170`
5. `Al3 Cd3 In3 S8` -> FE `-1.209`, error `0.291`

## Benchmark Sources

The comparison values below come from the audited benchmark reference document and current public benchmark sources:

- official Matbench leaderboard values for `matbench_mp_e_form` and `matbench_mp_gap`
- MP-20 typical metrics
- recent 2023-2024 SOTA materials models
- recent crystal generation systems including `deCIFer`, `XtalNet`, and `PXRDGen`

## 1. Property Prediction Context

These predictor metrics are not the `v11` generation result itself, but they are the relevant baseline context for the full CrystalDiff-Q system.

| Task | CrystalDiff-Q | Current public reference | Assessment |
|------|---------------|-----------------|------------|
| Formation energy MAE | `0.131 eV/atom` | Matbench leaders: `0.0170-0.0337` | Well above official leaders |
| Formation energy R^2 | `0.945` | not consistently reported on current leaderboard pages | Good internal fit, not official ranking evidence |
| Bandgap MAE | `0.051 eV` | Matbench leaders: `0.1559-0.2972` | Numerically strong, but not directly comparable |
| Bandgap R^2 | `0.665` | not consistently reported on current leaderboard pages | Reasonable internal metric |
| Inference speed | `0.98 ms/structure` | `5-20 ms` | Strong advantage |

### Interpretation

- The predictor backbone is useful and fast, but its formation-energy result is **not competitive with current official Matbench leaders**.
- The main gap is **generation quality and conditional control**, not the predictor itself.

## 2. V11 Baseline Generation vs Established References

The literature references in `BENCHMARK_COMPARISON.md` mainly report generation-style metrics such as match rate or accuracy, while the current `v11` baseline is evaluated primarily with property-targeting quality on valid candidates. This means the comparison is informative, but not yet fully apples-to-apples.

| Metric | V11 Baseline | Strong Benchmark Target | Assessment |
|--------|--------------|-------------------------|------------|
| Mean target error | `0.995 eV/atom` | `<0.3-0.5 eV/atom` | Not yet competitive |
| Best target error | `0.003 eV/atom` | Near-zero best hits expected | Excellent |
| Top-5 quality | `3/5 within 0.1 eV` | Strong top-k control desired | Strong |
| Negative-FE rate | `80%` | High stable fraction desirable | Good |
| Composition realism | `2-5` elements, `4-19` atoms | Chemically plausible compositions | Good |
| Broad conditional control | Single target shown | Multiple targets expected | Not yet demonstrated |
| Validity/novelty/uniqueness reporting | Not fully benchmarked in one result | Standard for publication | Missing |

## 3. Comparison to Crystal Generation Benchmarks

Benchmarks listed in the repo:

| Model | Reported Benchmark Result | Comparison to V11 |
|-------|----------------------------|-------------------|
| `deCIFer` | `94%` match rate | V11 does not yet report equivalent match-rate evidence |
| `XtalNet` | `90.2%` top-10 match | V11 top hits are good, but full benchmark protocol not yet matched |
| `PXRDGen` | `82%` one-sample, `96%` 20-sample match rate | V11 not yet evaluated on the same task/metric |

### Interpretation

`v11` cannot yet be claimed benchmark-competitive against these generation systems because:

- it currently reports **single-target property control**
- it does **not yet report standardized generation metrics** like novelty, uniqueness, validity, or match rate
- it has excellent best-case hits, but the average targeting error remains too high

## 4. Strengths of the V11 Baseline

### A. Excellent best-hit targeting

The strongest result is the best candidate:

- target: `-1.50 eV/atom`
- prediction: `-1.503 eV/atom`
- error: `0.003 eV/atom`

That is a very strong proof-of-concept result and should absolutely be highlighted.

### B. Good stable-material bias

`80%` of generated candidates have negative formation energy, which is a strong sign that the conditioning pipeline is not random and is biased toward thermodynamically favorable outputs.

### C. Better chemistry than early runs

The current composition statistics are much more realistic than the earlier broken generations:

- no extreme 8-14 element mixtures on average
- moderate unit-cell sizes
- plausible oxide/chalcogenide/pnictide-like compositions appear among top hits

## 5. Main Weaknesses of the V11 Baseline

### A. Average property control is still weak

The central weakness is:

- mean absolute error = `0.995 eV/atom`

This is too high for a research-paper headline result in conditional crystal generation.

### B. Systematic under-targeting

The target was `-1.50`, but the mean prediction is only `-0.546`.

This indicates that while the model can occasionally hit the target very accurately, it still lacks reliable global control over the whole candidate set.

### C. Missing benchmark-standard reporting

For publication-quality comparison, the following must still be reported for the same run:

- validity
- uniqueness
- novelty
- success rates at thresholds (`<0.1`, `<0.3`, `<0.5`, `<1.0 eV`)
- multi-target control across several target values

## 6. Publication Positioning

The correct way to position `v11` is:

- **not** as the final benchmark result
- **yes** as a strong and credible baseline
- **yes** as proof that conditional generation works
- **yes** as evidence that the model can produce excellent best-case candidates

Recommended wording:

> The `v11` baseline demonstrates effective conditional crystal generation with strong best-case targeting accuracy (best error `0.003 eV/atom`) and a high fraction of negative-formation-energy candidates (`80%`). However, the average targeting error (`0.995 eV/atom`) shows that conditional control remains inconsistent across the full candidate set, motivating the improved model and broader benchmark evaluation.

## 7. Overall Assessment

### Verdict

`v11` is a strong baseline, but not yet research-paper-worthy as the final result.

### Best interpretation

- **Predictor side**: competitive and strong
- **Generation side**: promising, with excellent top hits
- **Average generation quality**: still below benchmark-level publication standards

### What would make the next model publishable

The improved model should aim to show:

1. lower aggregate MAE, ideally `<0.5 eV/atom`
2. stronger success rates across multiple targets
3. benchmark-standard reporting for validity, uniqueness, novelty
4. direct side-by-side comparison against `v11`

## 8. Summary Table

| Category | V11 Status |
|----------|------------|
| Predictor benchmark position | Mixed: fast and useful, but not Matbench-competitive on formation energy |
| Best-hit property targeting | Excellent |
| Average property targeting | Weak-to-moderate |
| Stable-candidate fraction | Good |
| Composition realism | Good |
| Broad benchmark competitiveness | Not yet established |
| Publication readiness | Baseline only |

