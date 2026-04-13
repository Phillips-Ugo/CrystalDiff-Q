import json

with open('results/test_generation_2/candidates_metadata.json') as f:
    data = json.load(f)

target = 0.5
errors = [abs(c['predictions']['formation_energy'] - target) for c in data]
values = [c['predictions']['formation_energy'] for c in data]

print(f"Target: {target} eV/atom")
print(f"Average error: {sum(errors)/len(errors):.4f}")
print(f"Min error: {min(errors):.4f}")
print(f"Max error: {max(errors):.4f}")
print(f"\nPredicted values: {[f'{v:.4f}' for v in values[:10]]}")
