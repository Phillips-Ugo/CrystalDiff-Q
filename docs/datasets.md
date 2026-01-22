# Dataset Documentation

## Data Sources

### Materials Project

- **Source**: Materials Project API (https://materialsproject.org)
- **Data Type**: Crystal structures with formation energies
- **Access**: Requires API key (free registration)
- **Filters Applied**:
  - ≤20 atoms per unit cell
  - Complete structural data (lattice vectors, atomic positions, species)
  - Formation energy available

### MatBench

- **Source**: MatBench benchmark suite
- **Datasets Used**:
  - `matbench_mp_e_form`: Formation energy per atom
  - `matbench_mp_gap`: Bandgap
- **Format**: Standardized benchmark format
- **Filters Applied**: ≤20 atoms per unit cell

## Data Collection

### Materials Project Collection

**Script**: `scripts/data_collection/materials_project.py`

**Usage**:
```bash
python scripts/data_collection/materials_project.py \
    --max-atoms 20 \
    --limit 10000 \
    --output-dir data/raw
```

**Output**:
- `data/raw/cif_files/*.cif`: Crystal structure files
- `data/raw/materials_project_metadata.json`: Metadata with properties

**Metadata Format**:
```json
{
  "material_id": "mp-12345",
  "formula": "Al2O3",
  "formation_energy_per_atom": -2.5,
  "band_gap": 3.2,
  "num_atoms": 5,
  "cif_file": "cif_files/mp-12345.cif"
}
```

### MatBench Collection

**Script**: `scripts/data_collection/matbench.py`

**Usage**:
```bash
python scripts/data_collection/matbench.py \
    --datasets matbench_mp_e_form matbench_mp_gap \
    --max-atoms 20 \
    --output-dir data/raw
```

**Output**:
- `data/raw/matbench_cif_files/*.cif`: Crystal structure files
- `data/raw/matbench_metadata.json`: Metadata with properties

## Data Preprocessing

### Cleaning Pipeline

**Script**: `scripts/preprocessing/clean_data.py`

**Steps**:
1. **Duplicate Removal**: Structural similarity matching using StructureMatcher
2. **Validation**: Check structural completeness
3. **Filtering**: Apply atom count constraint
4. **Normalization**:
   - Formation energy: Standardization (mean=0, std=1)
   - Bandgap: Min-max scaling (0-1)
5. **Splitting**: Train/Val/Test (80/10/10)

**Usage**:
```bash
python scripts/preprocessing/clean_data.py \
    --metadata-files data/raw/materials_project_metadata.json data/raw/matbench_metadata.json \
    --base-dir data/raw \
    --output-dir data/processed \
    --max-atoms 20
```

**Output**:
- `data/processed/train_metadata.json`
- `data/processed/val_metadata.json`
- `data/processed/test_metadata.json`
- `data/processed/train_cif/`, `val_cif/`, `test_cif/`: CIF files
- `data/processed/scaler_info.json`: Normalization parameters

### Feature Extraction

**Script**: `scripts/preprocessing/feature_extraction.py`

**Features Extracted**:
- **Atomic Types**: One-hot encoding (118 elements)
- **Coordinates**: Fractional coordinates (max_atoms × 3)
- **Lattice Parameters**: Lattice matrix flattened (9D)
- **Composition Vector**: Normalized element counts (118D)
- **Mask**: Validity mask (max_atoms)

**Usage**:
```bash
python scripts/preprocessing/feature_extraction.py \
    --metadata-dir data/processed \
    --output-dir data/processed \
    --format pytorch \
    --max-atoms 20
```

**Output**:
- `data/processed/train_features.pt`
- `data/processed/val_features.pt`
- `data/processed/test_features.pt`

**Feature Format** (PyTorch):
```python
{
    "atomic_types": torch.Tensor,  # (N, max_atoms, 118)
    "coordinates": torch.Tensor,   # (N, max_atoms, 3)
    "lattice_parameters": torch.Tensor,  # (N, 9)
    "composition_vector": torch.Tensor,  # (N, 118)
    "mask": torch.Tensor,  # (N, max_atoms)
    "formation_energy": torch.Tensor,  # (N, 1)
    "band_gap": torch.Tensor,  # (N, 1)
    "formation_energy_normalized": torch.Tensor,  # (N, 1)
    "band_gap_normalized": torch.Tensor  # (N, 1)
}
```

## Dataset Statistics

### Typical Dataset Sizes

- **Materials Project**: ~10,000-50,000 structures (after filtering)
- **MatBench**: ~100,000+ structures (combined datasets)
- **After Cleaning**: ~80,000-120,000 unique structures
- **Train/Val/Test**: ~64,000 / 8,000 / 8,000 structures

### Property Distributions

**Formation Energy**:
- Range: Typically -5 to +2 eV/atom
- Mean: ~-1.5 eV/atom (depends on dataset)
- Distribution: Skewed toward negative values (stable materials)

**Bandgap**:
- Range: 0 to ~10 eV
- Mean: ~2-3 eV (depends on dataset)
- Distribution: Bimodal (metals near 0, insulators >0)

## Data Quality

### Validation Checks

1. **Structural Completeness**: All required fields present
2. **Physical Reasonableness**: Bond distances, lattice parameters
3. **Property Validity**: Non-NaN, within expected ranges
4. **Uniqueness**: No duplicate structures

### Known Issues

1. **Missing Properties**: Some structures may lack bandgap data
2. **Computational Artifacts**: DFT calculations may have errors
3. **Symmetry**: Some structures may have equivalent representations

## Reproducibility

### Random Seeds

- Data splitting: seed=42
- Model training: seed=42 (if applicable)

### Version Information

- **PyMatGen**: Version 2023.x.x
- **MatBench**: Latest version
- **Materials Project API**: Current version

## Data Usage

### Training

- Use `train_features.pt` for model training
- Normalized properties recommended for training

### Validation

- Use `val_features.pt` for validation during training
- Monitor validation metrics

### Testing

- Use `test_features.pt` for final evaluation
- Report test set metrics

## Data Updates

### Adding New Data Sources

1. Create new collection script in `scripts/data_collection/`
2. Follow existing metadata format
3. Update preprocessing pipeline if needed
4. Re-run cleaning and feature extraction

### Updating Existing Data

1. Re-run collection scripts
2. Re-run preprocessing pipeline
3. Retrain models with updated data
