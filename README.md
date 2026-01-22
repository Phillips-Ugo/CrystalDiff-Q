# CrystalDiff-Q: Accelerating Quantum Materials Discovery

CrystalDiff-Q is a research project that accelerates the discovery of stable quantum materials by combining transformer-based property prediction with E(3)-equivariant diffusion models for crystal structure generation.

## Overview

This project implements a two-stage approach:

1. **Transformer Property Predictor**: Fast, accurate prediction of material properties (formation energy, bandgap) from crystal structures
2. **E(3)-Equivariant Diffusion Model**: Generates novel 3D crystal structures with property-guided conditioning

## Project Structure

```
CrystalDiff-Q/
├── data/                    # Raw and processed datasets
│   ├── raw/                 # Original data from APIs
│   └── processed/           # Cleaned and preprocessed data
├── models/                  # Model implementations
│   ├── predictor/          # Transformer property predictor
│   └── diffusion/          # E(3)-equivariant diffusion model
├── scripts/                 # Training and utility scripts
│   ├── data_collection/    # Data fetching scripts
│   ├── preprocessing/      # Data cleaning and feature extraction
│   ├── validation/         # Validation and novelty checks
│   └── analysis/           # Analysis and visualization
├── notebooks/              # Jupyter notebooks for exploration
├── configs/                # Configuration files
├── results/                # Generated candidates and outputs
├── tests/                  # Unit and integration tests
└── docs/                   # Documentation

```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd CrystalDiff-Q
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up Materials Project API key (optional, for data collection):
```bash
export MP_API_KEY="your_api_key_here"  # On Windows: $env:MP_API_KEY="your_api_key_here"
```

## Quick Start

### 1. Data Collection

```bash
python scripts/data_collection/materials_project.py
python scripts/data_collection/matbench.py
```

### 2. Preprocessing

```bash
python scripts/preprocessing/clean_data.py
python scripts/preprocessing/feature_extraction.py
```

### 3. Train Property Predictor

```bash
python scripts/train_predictor.py --config configs/predictor_config.yaml
```

### 4. Train Diffusion Model

```bash
python scripts/train_diffusion.py --config configs/diffusion_config.yaml
```

### 5. Generate Candidates

```bash
python scripts/generate_candidates.py --target_property formation_energy --target_value -0.5
```

## Configuration

Configuration files are stored in `configs/`:
- `predictor_config.yaml`: Transformer predictor hyperparameters
- `diffusion_config.yaml`: Diffusion model hyperparameters

## Data Sources

- **Materials Project**: Crystal structures with formation energies
- **MatBench**: Standardized benchmarks for material properties

## Success Criteria

- Transformer predictor: MAE < 0.1 eV (formation energy), < 0.2 eV (bandgap)
- Prediction speed: <10ms per structure
- Novelty rate: >10% of generated structures are novel
- Property guidance: Generated structures match target property ranges

## Citation

If you use this code in your research, please cite:

```bibtex
@software{crystaldiffq2024,
  title={CrystalDiff-Q: Accelerating Quantum Materials Discovery},
  author={Your Name},
  year={2024}
}
```

## License

[Specify your license]

## Contact

[Your contact information]
