# Run after DRaFT fine-tuning completes. Generates with DRaFT checkpoint then evaluates.
# Usage: .\scripts\run_after_draft.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

$draftCkpt = "results/diffusion_draft/best_checkpoint.pt"
if (-not (Test-Path $draftCkpt)) {
    Write-Host "DRaFT checkpoint not found: $draftCkpt. Run finetune_diffusion_draft.py first." -ForegroundColor Red
    exit 1
}

$outDir = "results/test_draft_neg15"
Write-Host "=== Generating 5 candidates (target -1.5) with DRaFT checkpoint ===" -ForegroundColor Cyan
python scripts/generate_candidates.py `
    --predictor-checkpoint results/predictor/best_checkpoint.pt `
    --diffusion-checkpoint $draftCkpt `
    --target-value -1.5 `
    --num-candidates 5 `
    --output-dir $outDir `
    --max-refinement-steps 5
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== Evaluating ===" -ForegroundColor Cyan
python scripts/evaluate_candidates.py $outDir
Write-Host "`n=== Baseline (pre-DRaFT) ===" -ForegroundColor Cyan
python scripts/evaluate_candidates.py results/test_post_training
