# Run diffusion training then generation (target -1.5). Use until both succeed.
# Usage: .\scripts\run_train_then_generate.ps1
# Or: pwsh -File scripts/run_train_then_generate.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

$config = "configs/diffusion_config.yaml"
$trainDir = "results/diffusion_rerun"
$genDir = "results/test_rerun_neg15"

Write-Host "=== 1. Training diffusion ===" -ForegroundColor Cyan
python scripts/train_diffusion.py --config $config --output-dir $trainDir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$ckpt = Join-Path $trainDir "best_checkpoint.pt"
if (-not (Test-Path $ckpt)) {
    Write-Host "ERROR: No best checkpoint at $ckpt" -ForegroundColor Red
    exit 1
}

Write-Host "`n=== 2. Generating candidates (target -1.5) ===" -ForegroundColor Cyan
python scripts/generate_candidates.py `
    --predictor-checkpoint results/predictor/best_checkpoint.pt `
    --diffusion-checkpoint $ckpt `
    --target-value -1.5 `
    --num-candidates 10 `
    --output-dir $genDir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== Done ===" -ForegroundColor Green
Write-Host "Results: $genDir/candidates_metadata.json"
