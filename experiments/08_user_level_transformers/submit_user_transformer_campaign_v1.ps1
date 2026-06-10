# submit_user_transformer_campaign_v1.ps1
# À lancer depuis la racine du projet après entraînement.
#
# Dry-run :
#   powershell -ExecutionPolicy Bypass -File .\submit_user_transformer_campaign_v1.ps1 -DryRun
#
# Submit réel :
#   powershell -ExecutionPolicy Bypass -File .\submit_user_transformer_campaign_v1.ps1

param(
    [switch]$DryRun,
    [string]$RunRoot = "user_transformer_campaign_v1/runs"
)

$ErrorActionPreference = "Stop"

$runs = @(
    "CAM_USER_Y11BAL_l256",
    "TXLMR_USER_Y26_l256",
    "TXLMR_USER_Y11BAL_l256",
    "CAM_USER_TWEETONLY_l256"
)

Write-Host "Run root: $RunRoot"
Write-Host "Mode DryRun: $DryRun"
Write-Host ""

foreach ($run in $runs) {
    $dir = Join-Path $RunRoot $run
    $sub = Join-Path $dir "submission.csv"

    if (-not (Test-Path $sub)) {
        Write-Host "[skip] submission introuvable pour $run : $sub"
        continue
    }

    $details = "10_$run"

    Write-Host "============================================================"
    Write-Host "Run:        $run"
    Write-Host "Folder:     $dir"
    Write-Host "Submission: $sub"
    Write-Host "Details:    $details"
    Write-Host "============================================================"

    if ($DryRun) {
        Write-Host "[DRY RUN] kaggle_speit `"$dir`" `"$details`""
    } else {
        kaggle_speit "$dir" "$details"
        Start-Sleep -Seconds 2
    }
    Write-Host ""
}

Write-Host "Terminé."
