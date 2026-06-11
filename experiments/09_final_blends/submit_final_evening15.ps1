# submit_final_evening15.ps1
# À lancer depuis la racine du projet APRÈS :
#   python make_final_evening15_blends.py
#
# Dry-run :
#   powershell -ExecutionPolicy Bypass -File .\submit_final_evening15.ps1 -DryRun
#
# Submit réel :
#   powershell -ExecutionPolicy Bypass -File .\submit_final_evening15.ps1
#
# Limiter, par exemple aux 8 premiers :
#   powershell -ExecutionPolicy Bypass -File .\submit_final_evening15.ps1 -TopN 8

param(
    [switch]$DryRun,
    [string]$PlanPath = "final_evening15/submission_plan.csv",
    [int]$TopN = 15
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $PlanPath)) {
    throw "Plan introuvable : $PlanPath. Lance d'abord python make_final_evening15_blends.py"
}

$plan = Import-Csv $PlanPath | Sort-Object {[int]$_.order} | Select-Object -First $TopN

Write-Host "Plan: $PlanPath"
Write-Host "Submissions prévues: $($plan.Count)"
Write-Host "DryRun: $DryRun"
Write-Host ""

foreach ($row in $plan) {
    $order = "{0:D2}" -f [int]$row.order
    $runName = $row.run_name
    $dir = $row.run_dir
    $sub = Join-Path $dir "submission.csv"
    $details = "final15_${order}_${runName}"

    if (-not (Test-Path $sub)) {
        throw "submission.csv introuvable : $sub"
    }

    Write-Host "============================================================"
    Write-Host "$order - $runName"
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
