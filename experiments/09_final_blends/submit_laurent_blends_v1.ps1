# submit_laurent_blends_v1.ps1
# À mettre/lancer à la racine du projet, après :
#   python make_laurent_blends_v1.py
#
# Dry-run :
#   powershell -ExecutionPolicy Bypass -File .\submit_laurent_blends_v1.ps1 -DryRun
#
# Submit réel :
#   powershell -ExecutionPolicy Bypass -File .\submit_laurent_blends_v1.ps1

param(
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RUN_ROOT = "laurent_blends_v1/runs"

$runs = @(
    "L96_best04_tLaurent",
    "L94_best06_tLaurent",
    "L92_best08_tLaurent",
    "L90_best10_tLaurent",
    "L88_best12_tLaurent",
    "L92_deep08_tLaurent",
    "L90_deep10_tLaurent",
    "L92_cam08_tLaurent",
    "L90_cam10_tLaurent",
    "L86_deep08_cam06_tLaurent"
)

Write-Host "Submissions prévues : $($runs.Count)"
if ($DryRun) {
    Write-Host "Mode DRY RUN : aucune submission ne sera envoyée."
}
Write-Host ""

foreach ($run in $runs) {
    $dir = Join-Path $RUN_ROOT $run
    $submission = Join-Path $dir "submission.csv"
    $details = "9_$run"

    if (-not (Test-Path $dir)) {
        throw "Dossier introuvable : $dir"
    }

    if (-not (Test-Path $submission)) {
        throw "submission.csv introuvable : $submission"
    }

    Write-Host "============================================================"
    Write-Host "Run:        $run"
    Write-Host "Details:    $details"
    Write-Host "Folder:     $dir"
    Write-Host "Submission: $submission"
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
