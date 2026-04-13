# Benchmark Comparison: CrystalDiff-Q vs Current Public Benchmarks

## Overview

This document was audited against current public sources, with emphasis on:

- official Matbench task leaderboards
- recent crystal structure generation papers
- explicit notes on when a comparison is **not** apples-to-apples

Important rule for reading this document:

- **CrystalDiff-Q internal results are not official Matbench submissions**
- your current predictor was trained on a much smaller internal dataset (`4,777` structures) than the canonical Matbench tasks (`106k-133k` structures)
- therefore, numerical comparisons are useful for context, but should not be described as direct leaderboard standings unless the model is evaluated on the official benchmark datasets and protocol

---

## 1. Property Prediction Benchmarks

### Matbench Structure-to-Property Benchmarks

Audited against the live Matbench per-task leaderboards.

#### Formation Energy Prediction (`matbench_mp_e_form`)

Official task size: `132,752` structures.

| Model/Method | Mean MAE (eV/atom) | Mean RMSE (eV/atom) | Dataset |
|--------------|--------------------|----------------------|---------|
| coGN | `0.0170` | `0.0483` | official Matbench |
| coNGN | `0.0178` | `0.0502` | official Matbench |
| ALIGNN | `0.0215` | `0.0544` | official Matbench |
| SchNet (kgcnn v2.1.0) | `0.0218` | `0.0529` | official Matbench |
| DimeNet++ (kgcnn v2.1.0) | `0.0235` | `0.0695` | official Matbench |
| MEGNet (kgcnn v2.1.0) | `0.0252` | `0.0701` | official Matbench |
| CGCNN v2019 | `0.0337` | `0.0682` | official Matbench |
| **CrystalDiff-Q (internal)** | **0.131** | **0.237** | internal dataset (`4,777`) |

### Assessment

- The previous benchmark ranges in this file were **too loose and outdated**.
- Current official Matbench formation-energy baselines are substantially better than the old approximate ranges suggested.
- `0.131 eV/atom` is **not close to current Matbench SOTA** on the official task.
- It is still a respectable internal result given the much smaller dataset size, but it should be described as an **internal predictor baseline**, not as Matbench-competitive performance.

#### Band Gap Prediction (`matbench_mp_gap`)

Official task size: `106,113` structures.

| Model/Method | Mean MAE (eV) | Mean RMSE (eV) | Dataset |
|--------------|---------------|----------------|---------|
| coGN | `0.1559` | `0.3956` | official Matbench |
| DeeperGATGNN | `0.1694` | `0.4175` | official Matbench |
| coNGN | `0.1697` | `0.4271` | official Matbench |
| ALIGNN | `0.1861` | `0.4635` | official Matbench |
| MEGNet (kgcnn v2.1.0) | `0.1934` | `0.4715` | official Matbench |
| DimeNet++ (kgcnn v2.1.0) | `0.1993` | `0.4720` | official Matbench |
| CGCNN v2019 | `0.2972` | `0.6771` | official Matbench |
| **CrystalDiff-Q (internal)** | **0.051** | **0.103** | internal dataset (`4,777`) |

### Assessment

- Numerically, `0.051 eV` looks excellent.
- However, because this is **not the same dataset, split, or evaluation protocol** as official Matbench, it should **not** be claimed as outperforming Matbench leaderboard methods.
- The safe wording is:
  - **strong internal band-gap predictor result**
  - **not directly comparable to official Matbench standings**

---

## 2. Current Public Benchmark Context

### What the earlier version got wrong

The previous version of this file implied:

- CGCNN formation-energy MAE around `0.05-0.08`
- MEGNet around `0.04-0.06`
- ALIGNN around `0.03-0.05`

Those values are now stale relative to the current public Matbench leaderboard.

Current official values are closer to:

- CGCNN: `0.0337`
- MEGNet: `0.0252`
- ALIGNN: `0.0215`

Likewise for `matbench_mp_gap`, the old broad ranges should be replaced by exact leaderboard values whenever possible.

---

## 3. State-of-the-Art Context

### Formation Energy

There are two distinct comparison classes:

1. **official Matbench leaderboard models**
2. **large-scale foundation/equivariant models from other benchmark settings**

These should not be mixed without a caveat.

#### Official Matbench leaders

- coGN: `0.0170` MAE
- coNGN: `0.0178` MAE
- ALIGNN: `0.0215` MAE

#### Related large-scale modern models

Models such as:

- EquiformerV2
- MACE
- SevenNet

are important state-of-the-art references, but many reported numbers come from:

- Matbench Discovery
- large-scale MP trajectory training
- force-field or universal potential evaluations
- other non-identical datasets/protocols

Example:

- an EquiformerV2 medium model appears on Matbench Discovery around `0.0198 eV/atom` MAE for formation energy, but this is **not the same thing** as a direct official Matbench `matbench_mp_e_form` leaderboard submission.

### Safe interpretation

- CrystalDiff-Q is **not currently competitive with the best public structure-based materials predictors on official large-scale benchmarks**
- CrystalDiff-Q may still be scientifically interesting due to:
  - fast inference
  - smaller-data regime behavior
  - the integrated predictor-plus-generator pipeline

---

## 4. Crystal Structure Generation Benchmarks

### Current public references

| Model | Task | Publicly reported metric | Notes |
|-------|------|--------------------------|-------|
| deCIFer | PXRD-conditioned crystal structure prediction | `94%` match rate on test data | autoregressive; conditioned on diffraction |
| XtalNet | PXRD-conditioned CSP on MOFs | `90.2%` top-10 match on `hMOF-100`; `79%` on `hMOF-400` | different domain and conditioning |
| PXRDGen | PXRD-based crystal structure determination | `82%` one-sample match rate, `96%` with 20 samples on MP-20 valid compounds | Nature Communications 2025 |
| **CrystalDiff-Q** | property-guided generation | internal validity/targeting metrics | not the same task as above |

### Assessment

These generation systems are useful references, but they are **not direct benchmarks** for CrystalDiff-Q because:

- they are often conditioned on **PXRD patterns**
- some are tested on **MOF datasets**
- they report **match rate / CSP accuracy**, not just property-targeting error

So the current CrystalDiff-Q generation model should be compared to them **qualitatively**, not as an equal-task leaderboard entry.

---

## 5. Fair Comparison Considerations

### Dataset size mismatch

- **CrystalDiff-Q internal dataset**: `4,777` structures
- **Matbench e_form**: `132,752`
- **Matbench gap**: `106,113`

This is the single biggest reason your internal metrics should not be over-claimed against official benchmark methods.

### Task mismatch

- CrystalDiff-Q predictor results are on an internal split
- deCIFer / XtalNet / PXRDGen are mainly **crystal structure determination** or **PXRD-conditioned generation**
- CrystalDiff-Q generation is currently **property-guided crystal generation**

These are neighboring but distinct tasks.

### What is still a real strength

- inference speed around `0.98 ms/structure` remains a strong practical advantage versus many heavier GNN or equivariant models

---

## 6. Recommended Benchmark Language for Publication

Use wording like:

> CrystalDiff-Q was evaluated on an internal dataset of 4,777 materials and therefore should not be interpreted as an official Matbench leaderboard submission. Against current public Matbench structure-based leaderboards, the predictor remains below state-of-the-art in formation-energy MAE, while showing strong internal band-gap accuracy and very fast inference. The main research contribution is the integrated conditional crystal generation pipeline rather than a new state-of-the-art predictor leaderboard result.

For the generation side:

> Recent methods such as deCIFer, XtalNet, and PXRDGen report high match rates on PXRD-conditioned crystal structure prediction tasks. These results provide useful external context, but they are not directly comparable to CrystalDiff-Q's property-guided generation setting.

---

## 7. Corrected Summary

| Metric | CrystalDiff-Q | Current public reference | Verdict |
|--------|---------------|--------------------------|---------|
| Formation energy MAE | `0.131 eV/atom` | Matbench leaders: `0.0170-0.0337` | well above current benchmark leaders |
| Formation energy R^2 | `0.945` | official R^2 often not reported in the leaderboard table | good internal fit, not official benchmark standing |
| Band gap MAE | `0.051 eV` | Matbench leaders: `0.1559-0.2972` | numerically strong, but not directly comparable |
| Inference speed | `0.98 ms` | many GNNs/equivariant models are slower | practical strength |
| Generation benchmark position | internal only | deCIFer `94%`, XtalNet `90.2%`, PXRDGen `82%/96%` | not same task; contextual only |

## 8. Sources Checked

- official Matbench leaderboard for `matbench_mp_e_form`
- official Matbench leaderboard for `matbench_mp_gap`
- `deCIFer` arXiv `2502.02189`
- `XtalNet` arXiv `2401.03862`
- `PXRDGen` Nature Communications 2025

---

*Last audited against public sources: 2026-03-18*
