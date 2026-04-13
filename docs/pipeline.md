# CrystalDiff-Q Pipeline Documentation

## Overview

The CrystalDiff-Q pipeline consists of several interconnected stages for accelerating quantum materials discovery.

## Pipeline Flow

```
Data Collection → Preprocessing → Model Training → Generation → Validation → Analysis
```

## Stage 1: Data Collection

### Materials Project API
- **Script**: `scripts/data_collection/materials_project.py`
- **Purpose**: Fetch crystal structures with formation energies
- **Filters**: ≤20 atoms/unit cell, complete structural data
- **Output**: CIF files + JSON metadata

### MatBench Integration
- **Script**: `scripts/data_collection/matbench.py`
- **Purpose**: Download standardized benchmarks
- **Datasets**: Formation energy, bandgap
- **Output**: Aligned with Materials Project format

## Stage 2: Preprocessing

### Data Cleaning
- **Script**: `scripts/preprocessing/clean_data.py`
- **Steps**:
  1. Remove duplicates (structural similarity matching)
  2. Validate structural completeness
  3. Filter by atom count constraint
  4. Normalize properties (min-max for bandgap, standardization for formation energy)
  5. Split into train/val/test (80/10/10)

### Feature Extraction
- **Script**: `scripts/preprocessing/feature_extraction.py`
- **Features Extracted**:
  - Atomic types (one-hot encoding)
  - Fractional coordinates
  - Lattice parameters (9D vector)
  - Chemical composition vectors
- **Output Format**: PyTorch tensors (.pt) or HDF5 (.h5)

## Stage 3: Model Training

### Transformer Property Predictor
- **Script**: `scripts/train_predictor.py`
- **Model**: `models/predictor/transformer_predictor.py`
- **Architecture**:
  - Atomic type embeddings
  - Coordinate projections
  - Multi-head self-attention
  - Property regression heads
- **Training**:
  - Loss: MAE or RMSE
  - Optimizer: AdamW
  - Learning rate scheduling
  - Early stopping

### E(3)-Equivariant Diffusion Model
- **Script**: `scripts/train_diffusion.py`
- **Model**: `models/diffusion/e3_network.py`
- **Framework**: `models/diffusion/diffusion_model.py`
- **Architecture**:
  - E(3)-equivariant layers
  - Property conditioning
  - Denoising network
- **Training**:
  - Loss: MSE on predicted noise
  - Property-guided conditioning
  - Chemical space constraints

## Stage 4: Generation

### Property-Guided Generation
- **Script**: `scripts/generate_candidates.py`
- **Process**:
  1. Sample initial noisy structure
  2. Run diffusion denoising steps
  3. Apply property-guided adjustment
  4. Filter by predicted property thresholds
  5. Rank by property values

### Constraints
- **Script**: `scripts/constraints.py`
- **Checks**:
  - Atom count limits
  - Allowed elements
  - Bond distances
  - Lattice parameters

## Stage 5: Validation

### Geometric Validation
- **Script**: `scripts/validation/geometric_checks.py`
- **Checks**:
  - Bond distances
  - Coordination numbers
  - Lattice stability
  - Minimum interatomic distances

### DFT Validation (Optional)
- **Script**: `scripts/validation/dft_validation.py`
- **Purpose**: Validate top candidates with quantum simulations
- **Calculators**: VASP, Quantum ESPRESSO (via ASE)

### Novelty Detection
- **Script**: `scripts/validation/novelty_check.py`
- **Method**: Structural similarity matching against training data
- **Metrics**: Novelty rate, composition novelty rate

## Stage 6: Analysis

### Visualization
- **Script**: `scripts/analysis/visualize_structures.py`
- **Features**:
  - 2D structure plots
  - Property distributions
  - Predicted vs target plots

### Correlation Analysis
- **Script**: `scripts/analysis/analyze_correlations.py`
- **Features**:
  - Structure-property correlations
  - Clustering analysis
  - Feature importance

### Performance Evaluation
- **Script**: `scripts/analysis/evaluate_discovery.py`
- **Metrics**:
  - Novelty rate
  - Property prediction accuracy
  - Discovery acceleration

## Usage Example

```bash
# 1. Collect data
python scripts/data_collection/materials_project.py --max-atoms 20
python scripts/data_collection/matbench.py

# 2. Preprocess
python scripts/preprocessing/clean_data.py \
    --metadata-files data/raw/materials_project_metadata.json data/raw/matbench_metadata.json \
    --output-dir data/processed

python scripts/preprocessing/feature_extraction.py \
    --metadata-dir data/processed \
    --output-dir data/processed

# 3. Train predictor
python scripts/train_predictor.py --config configs/predictor_config.yaml

# 4. Train diffusion model
python scripts/train_diffusion.py --config configs/diffusion_config.yaml

# 5. Generate candidates
python scripts/generate_candidates.py \
    --predictor-checkpoint results/predictor/best_checkpoint.pt \
    --diffusion-checkpoint results/diffusion/best_checkpoint.pt \
    --target-property formation_energy \
    --target-value -0.5 \
    --num-candidates 1000

# 6. Validate
python scripts/validation/novelty_check.py \
    --candidates-metadata results/generated_v11_feneg1p0/candidates_metadata.json \
    --training-metadata data/processed/train_metadata.json \
    --output results/structural_novelty_v11.json

# Or pass every target folder at once:
# python scripts/validation/novelty_check.py \
#   --candidates-metadata results/generated_v11_*/candidates_metadata.json \
#   ...   (shell expands glob; on Windows list paths explicitly)

# 7. Analyze
python scripts/analysis/evaluate_discovery.py \
    --candidates-metadata results/generated/candidates_metadata.json \
    --training-metadata data/processed/train_metadata.json \
    --novelty-results results/novelty_analysis.json
```
