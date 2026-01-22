# CrystalDiff-Q Architecture Documentation

## System Architecture

CrystalDiff-Q consists of two main components:

1. **Transformer Property Predictor**: Fast property evaluation
2. **E(3)-Equivariant Diffusion Model**: Structure generation with property guidance

## Component 1: Transformer Property Predictor

### Architecture Overview

```
Input (Crystal Structure)
    ↓
[Atomic Type Embedding] + [Coordinate Projection] + [Lattice Encoding]
    ↓
[Positional Encoding]
    ↓
[Transformer Encoder Layers]
    ├── Multi-Head Self-Attention
    ├── Feed-Forward Networks
    └── Layer Normalization
    ↓
[Global Pooling (Masked Mean)]
    ↓
[Property Regression Heads]
    ↓
Output (Formation Energy, Bandgap)
```

### Key Components

#### Input Encoding
- **Atomic Types**: One-hot encoding → Learned embeddings (118 elements)
- **Coordinates**: Fractional coordinates → Linear projection to d_model
- **Lattice Parameters**: 9D vector (lattice matrix) → Linear projection

#### Transformer Backbone
- **Layers**: 2-4 transformer encoder layers
- **Attention Heads**: 4-8 heads
- **Hidden Dimension**: 256-512
- **Feedforward Dimension**: 1024-2048

#### Output Heads
- Separate regression heads for each property
- Mean pooling over atoms (weighted by mask)
- Direct property prediction

### Design Decisions

1. **Masked Pooling**: Only consider valid atom positions
2. **Property-Specific Heads**: Separate heads allow multi-task learning
3. **Lattice Integration**: Lattice parameters provide global structure information

## Component 2: E(3)-Equivariant Diffusion Model

### Architecture Overview

```
Noise (Random Coordinates)
    ↓
[Diffusion Forward Process]
    ├── Add Gaussian noise
    └── Preserve E(3) equivariance
    ↓
[E(3)-Equivariant Denoising Network]
    ├── Timestep Embedding
    ├── Atomic Type Embedding
    ├── Coordinate Projection
    ├── Property Condition (from Predictor)
    ├── E(3)-Equivariant Layers
    │   ├── Self-Attention
    │   └── Equivariant Transformations
    └── Noise Prediction Head
    ↓
[Diffusion Reverse Process]
    ├── Denoise step by step
    └── Property-guided sampling
    ↓
Output (Crystal Structure)
```

### Key Components

#### Diffusion Framework
- **Noise Schedule**: Cosine schedule (Improved DDPM)
- **Steps**: 1000 diffusion steps
- **Forward Process**: Add Gaussian noise to coordinates
- **Reverse Process**: Denoise with learned model

#### E(3)-Equivariant Network
- **Input**: Noisy coordinates, atomic types, timestep, property condition
- **Equivariant Layers**: 
  - Self-attention for inter-atomic interactions
  - E(3)-equivariant transformations
  - Layer normalization
- **Output**: Predicted noise (3D vector per atom)

#### Property Conditioning
- Property value injected at each diffusion step
- Guides generation toward target property range
- Uses predictions from transformer predictor

### Design Decisions

1. **E(3) Equivariance**: Ensures rotational, translational, and reflectional symmetry
2. **Property Guidance**: Conditions generation on target properties
3. **Coordinate-Based**: Directly generates atomic positions

## Integration: Property-Guided Generation

### Generation Loop

```
1. Sample initial noisy structure (within chemical constraints)
   ↓
2. For each diffusion step:
   a. Predict noise using E(3) network
   b. Evaluate property using transformer predictor
   c. Adjust sampling based on property guidance
   ↓
3. Generate candidate structure
   ↓
4. Validate geometric constraints
   ↓
5. Predict properties and filter by thresholds
   ↓
6. Rank by property values
```

### Chemical Space Constraints

- **Atom Count**: ≤20 atoms per unit cell
- **Elements**: Configurable allowed elements
- **Bond Distances**: Reasonable interatomic distances
- **Lattice Parameters**: Stable lattice configurations

## Data Flow

### Training Phase

```
Raw Data (CIF files)
    ↓
Preprocessing (cleaning, feature extraction)
    ↓
Train/Val/Test Split
    ↓
Model Training (Predictor + Diffusion)
    ↓
Checkpoints Saved
```

### Inference Phase

```
Trained Models (Checkpoints)
    ↓
Property-Guided Generation
    ↓
Generated Candidates
    ↓
Validation (Geometric + Novelty)
    ↓
Analysis & Discovery
```

## Model Specifications

### Transformer Predictor

- **Parameters**: ~2-5M (depending on configuration)
- **Input Size**: Variable (up to 20 atoms)
- **Output**: Formation energy (eV/atom), Bandgap (eV)
- **Inference Time**: <10ms per structure (target)

### Diffusion Model

- **Parameters**: ~5-10M (depending on configuration)
- **Input Size**: Variable (up to 20 atoms)
- **Output**: Crystal structure coordinates
- **Generation Time**: ~1-5 seconds per structure (1000 steps)

## Scalability Considerations

### Current Limitations

1. **Atom Count**: Limited to ≤20 atoms per unit cell
2. **Chemical Space**: Configurable but finite
3. **Property Range**: Limited to training data distribution

### Future Extensions

1. **Larger Structures**: Extend to 50+ atoms
2. **More Properties**: Add magnetic, electronic properties
3. **Multi-Objective**: Optimize multiple properties simultaneously
4. **Active Learning**: Iterative improvement with new data

## Performance Targets

- **Property Prediction**: MAE < 0.1 eV (formation energy), < 0.2 eV (bandgap)
- **Prediction Speed**: <10ms per structure
- **Novelty Rate**: >10% novel structures
- **Success Rate**: >50% valid structures meeting property targets
