"""Summarize training data analysis."""
import json

stats = json.load(open('results/training_data_analysis/distribution_stats.json'))

print('='*70)
print('TRAINING DATA SUMMARY')
print('='*70)
print(f'\nTotal samples: {stats["raw_formation_energy"]["count"]}')
print(f'Negative: {stats["raw_formation_energy"]["negative_percentage"]:.1f}%')
print(f'Positive: {stats["raw_formation_energy"]["positive_percentage"]:.1f}%')
print(f'Mean: {stats["raw_formation_energy"]["mean"]:.3f} eV/atom')
print(f'\nCONCLUSION: Data has {stats["raw_formation_energy"]["negative_percentage"]:.1f}% negative values!')
print('The problem is NOT the data - it must be model learning or loss weighting.')
print('='*70)
