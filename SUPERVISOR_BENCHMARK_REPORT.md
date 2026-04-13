# CrystalDiff-Q Benchmark Comparison Report

## Date

2026-03-18

## Summary

This report compares the original `v11` baseline, the new improved model, and current public benchmark references.

### Main result

The improved model is a major step forward over the original baseline:

- aggregate `MAE = 0.127 eV/atom`
- aggregate `RMSE = 0.154 eV/atom`
- `94%` of candidates within `0.3 eV`
- `100%` within `0.5 eV`
- `100%` negative formation energy
- `99%` unique reduced formulas across `500` candidates and `5` targets

### Important note

These generation results are strong on the internal property-guided generation task, but they are not directly comparable to:

- official Matbench leaderboard submissions
- PXRD-conditioned crystal structure prediction methods such as `deCIFer`, `XtalNet`, and `PXRDGen`

This is because CrystalDiff-Q uses an internal dataset (`4,777` structures) and a different generation task.

---

## 1. Baseline vs Improved Model

| Metric | V11 Baseline | Improved Model |
|--------|--------------|----------------|
| Targets evaluated | `1` | `5` |
| Total candidates | `50` | `500` |
| Mean absolute error | `0.995` | `0.127` |
| Best error | `0.003` | `0.001` |
| Negative FE rate | `80%` | `100%` |
| Success `<0.3 eV` | not established globally | `94%` |
| Success `<0.5 eV` | not established globally | `100%` |
| Uniqueness | not fully benchmarked | `99%` |
| Elements per structure | `2-5` (mean `3.1`) | `2-5` (mean `3.4`) |
| Atoms per structure | `4-19` | `4-20` (mean `13.5`) |

### Interpretation

The improved model substantially outperforms the original baseline in:

- average targeting accuracy
- multi-target control
- stability bias
- uniqueness
- overall consistency

---

## 2. Improved Model: Per-Target Accuracy

| Target FE | MAE | RMSE | Best Error | Negative FE | `<0.1 eV` | `<0.3 eV` | `<0.5 eV` |
|-----------|-----|------|------------|-------------|------------|------------|------------|
| `-3.0` | `0.105` | `0.122` | `0.004` | `100%` | `50%` | `100%` | `100%` |
| `-2.0` | `0.192` | `0.223` | `0.005` | `100%` | `28%` | `79%` | `100%` |
| `-1.5` | `0.164` | `0.187` | `0.002` | `100%` | `27%` | `93%` | `100%` |
| `-1.0` | `0.099` | `0.113` | `0.002` | `100%` | `49%` | `100%` | `100%` |
| `-0.5` | `0.073` | `0.084` | `0.001` | `100%` | `71%` | `100%` | `100%` |

---

## 3. Public Benchmark Context

### Property prediction context

These are current public Matbench leaderboard values for context only.

| Model | Formation Energy MAE | Band Gap MAE | Context |
|-------|----------------------|--------------|---------|
| coGN | `0.0170` | `0.1559` | official Matbench |
| coNGN | `0.0178` | `0.1697` | official Matbench |
| ALIGNN | `0.0215` | `0.1861` | official Matbench |
| MEGNet | `0.0252` | `0.1934` | official Matbench |
| CGCNN | `0.0337` | `0.2972` | official Matbench |
| CrystalDiff-Q predictor | `0.131` | `0.051` | internal dataset |

### Generation references

| Model | Reported result | Task type | Directly comparable? |
|-------|------------------|-----------|----------------------|
| deCIFer | `94%` match rate | PXRD-conditioned CSP | No |
| XtalNet | `90.2%` top-10 match on `hMOF-100` | PXRD-conditioned CSP on MOFs | No |
| PXRDGen | `82%` one-sample, `96%` 20-sample match rate | PXRD-based crystal determination | No |
| CrystalDiff-Q improved model | `0.127 MAE`, `94%` within `0.3 eV`, `99%` unique | property-guided generation | Internal task |

### Interpretation

- CrystalDiff-Q is not benchmark-leading on official formation-energy prediction.
- CrystalDiff-Q has a strong internal band-gap predictor, but it is not directly comparable to official Matbench values.
- The improved generator is strong on its internal task, but public generation references use different datasets and conditioning signals.

---

## 4. Notes

- Strengths:
  - major improvement over baseline
  - broad target control across five formation-energy values
  - low aggregate targeting error
  - perfect negative-FE rate
  - very high uniqueness

- Caveats:
  - no official external shared-task benchmark yet for the generator
  - some candidate chemistries still look unusual and may need filtering or discussion
  - novelty and full geometric validity should still be added in the final paper package

---

## 5. Short Takeaway

The original `v11` baseline showed that conditional crystal generation was feasible, but its average control quality was not yet strong enough for a final result. The improved model now delivers strong multi-target conditional generation with `0.127 eV/atom` aggregate MAE, `94%` of candidates within `0.3 eV` of target, `100%` negative formation energy, and `99%` uniqueness across `500` candidates. This is a substantial improvement and a strong internal benchmark result, though it should still be presented as internal property-guided generation rather than a direct external leaderboard result.

