# Research: Better Training Strategies for Property-Guided Crystal Diffusion

Summary of relevant papers and recommended changes to fix sign/property conditioning.

---

## 1. Classifier-Free Guidance and Condition Dropout

**Sources:** FreeGress (arXiv:2312.17397), Classifier-Free Diffusion Guidance (Ho & Salimans).

- **FreeGress** replaces classifier-based guidance with **classifier-free guidance** for molecular property targeting: conditioning is **injected during training** and the model is trained with **random dropout of the condition** (null condition). At inference: `noise = noise_uncond + w * (noise_cond - noise_uncond)`.
- They report **up to 79% MAE improvement** on property targeting (QM9, ZINC) by this training setup.
- **Takeaway:** The model must see **both** conditional and unconditional examples during training. If dropout is too high, the model rarely learns a strong cond→noise mapping; if too low, the unconditional branch is weak and guidance at inference is noisy.

**Current setup:** We use **25% property dropout** (condition dropped 25% of the time). Some analyses suggest **10–15% dropout** when the main goal is strong property alignment (model sees condition more often). Alternatively, **higher dropout (e.g. 0.5)** is used in some text-to-image models for strong guidance at inference; the right value is task-dependent.

**Recommendation:**  
- Try **lower property dropout (0.10–0.15)** so the denoiser sees the property more often and may learn a stronger cond→noise mapping.  
- Optionally try a **two-phase schedule**: higher dropout early (e.g. 0.5), then lower (e.g. 0.15) in a second phase so the model first learns good structure distribution, then learns to shift by property.

---

## 2. Direct Reward Fine-Tuning (DRaFT)

**Source:** Directly Fine-Tuning Diffusion Models on Differentiable Rewards (Clark et al., ICLR 2024; arXiv:2309.17400).

- **Idea:** Instead of only adding an auxiliary property loss during **noise-prediction training**, **backpropagate a differentiable reward through the sampling process** and update the diffusion model to maximize that reward.
- **Reward:** e.g. `R(x0) = -|f(x0) - y_target|` where `f` is the property predictor and `y_target` is the target value. So the model is explicitly trained to generate structures that score well under the predictor.
- **DRaFT-K:** Backprop only through the **last K denoising steps** to reduce memory and cost while still improving alignment.
- **Takeaway:** This directly optimizes “generate structures that match the target property” rather than “predict noise well + hope property loss helps.” It is a strong candidate when inference-time guidance alone is insufficient.

**Recommendation:**  
- Add a **DRaFT-style fine-tuning phase** after the current diffusion training:  
  - Load the best diffusion checkpoint and the (frozen) predictor.  
  - For each batch: sample a target property (e.g. formation energy), run **short sampling** (e.g. last K=20–50 steps from a noisy state, or full chain with gradient checkpointing).  
  - Compute reward = `-|predictor(x0) - target|` (or `-MSE`).  
  - Backprop through the sampling trajectory into the diffusion model and update it.  
- Start with **DRaFT-K** (small K) for stability and memory; optionally increase K or use full-chain with checkpointing later.

---

## 3. GaUDI – Guided Diffusion for Inverse Molecular Design

**Source:** Guided diffusion for inverse molecular design (Nature Machine Intelligence; GaUDI).

- **Setup:** An **equivariant GNN predictor** and a **diffusion generator** are **decoupled**. No property loss during diffusion training; at **sampling time**, the predictor’s gradients **guide** each denoising step.
- **Result:** They report nearly 100% validity and molecules beyond the training distribution, with flexible point-wise or open-ended (min/max) targets.
- **Takeaway:** Strong guidance at inference can work **if** the generator is already good and the predictor’s gradients are reliable. In our case, inference-time gradient guidance did not fix the sign issue, which suggests either: (1) the diffusion model does not move enough in the direction of the gradient, or (2) the predictor’s gradients on our structures are not informative. DRaFT addresses (1) by training the model to move in reward-improving directions.

---

## 4. Con-CDVAE – Two-Step Conditional Crystal Generation

**Source:** Con-CDVAE (arXiv:2403.12478); conditional crystal generation extending CDVAE.

- **Idea:** A **two-step training** procedure for conditional generation: first train a strong base (unconditional or weakly conditional), then add or fine-tune conditioning so the model learns to satisfy the target property.
- **Takeaway:** Staged training can help: first learn a good structure distribution, then learn to shift it by property without destroying structure quality.

**Recommendation:**  
- **Phase 1:** Train diffusion with **high property dropout (e.g. 0.5–0.7)** or even unconditional, so the model learns a good crystal structure distribution.  
- **Phase 2:** Fine-tune with **low dropout (e.g. 0.1)** and **property loss** (and optionally robust predictor) so the model learns to align with the target property.  
- This can be combined with DRaFT: Phase 2 could be DRaFT fine-tuning instead of (or in addition to) property-prediction loss.

---

## 5. Explicit Sign / Regime Conditioning

**Observation:** Our target is **formation energy**, and we care about **sign** (negative vs positive). The condition is a single scalar (normalized); the network may not get a strong explicit signal for “negative vs positive” if the embedding is smooth and small.

**Recommendation:**  
- Add an **explicit sign (or regime) input** alongside the scalar property: e.g. a one-hot or binary “negative” vs “positive” (or “stable” vs “unstable”) derived from the target value.  
- Concatenate this with the normalized scalar and feed both into the property projection so the model has a clear discrete signal for sign/regime, while the scalar carries magnitude.  
- This is a small architectural change and can be tried together with any of the above.

**Implementation:** `use_sign_condition: true`, `property_dim: 2` in config; condition is `[normalized_value, is_negative]`. Training, validation, generation, and DRaFT build `(batch, 2)` when model has `property_dim: 2`.

---

## 6. Summary of Recommended Changes (in order of impact)

| Priority | Change | Status |
|----------|--------|-----------|
| 1 | **DRaFT-style fine-tuning** | Directly optimizes “generate structures that match target property”; addresses the fact that noise-prediction + property loss has not fixed sign. |
| 2 | **Lower property dropout (0.10–0.15)** | Config: `property_dropout`, `phase_2_property_dropout: 0.1`. |
| 3 | **Two-phase training** | Implemented: set `phase_1_epochs: 80`; phase 1 high dropout, phase 2 low dropout + full property loss. |
| 4 | **Explicit sign/regime embedding** | Implemented: `use_sign_condition: true`, `property_dim: 2`. |

---

## 7. Implementation Outline for DRaFT-Style Phase

1. **Inputs:** Pretrained diffusion checkpoint, frozen predictor, training data (or sampled targets).
2. **Loop:**  
   - Sample batch of target formation energies (e.g. mix of negative and positive).  
   - For each sample: start from noise or from a noisy state at a fixed timestep; run **K denoising steps** (e.g. K=20–50) to get `x0`.  
   - Run predictor on `x0`, compute reward = `-|pred(x0) - target|` or `-MSE(pred(x0), target)`.  
   - Backprop reward through the K-step sampling into the diffusion model parameters (gradient checkpointing if needed).  
   - Update diffusion model (e.g. Adam, small LR).  
3. **Output:** Fine-tuned diffusion checkpoint that can be used with the same inference pipeline (e.g. classifier-free guidance + optional gradient guidance).

This gives a clear path from the literature to concrete next steps in our codebase.
