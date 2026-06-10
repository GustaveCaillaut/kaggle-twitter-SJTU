# submit_campaign_top15.ps1
# À lancer à la racine après la campagne :
#   python campaign_user_level_v1.py --data-dir data --out-dir campaign_user_level_v1
#
# Dry-run :
#   powershell -ExecutionPolicy Bypass -File .\submit_campaign_top15.ps1 -DryRun
#
# Submit réel :
#   powershell -ExecutionPolicy Bypass -File .\submit_campaign_top15.ps1

param(
    [switch]$DryRun,
    [int]$TopModels = 10,
    [int]$TopBlends = 5,
    [string]$OutDir = "campaign_user_level_v1"
)

$ErrorActionPreference = "Stop"

$items = @()

$global = Join-Path $OutDir "global_results.csv"
if (Test-Path $global) {
    $models = Import-Csv $global |
        Where-Object { $_.status -eq "OK" } |
        Sort-Object {[double]$_.oof_acc_smooth_cal} -Descending |
        Select-Object -First $TopModels

    foreach ($m in $models) {
        $run = $m.run_id
        $dir = Join-Path (Join-Path $OutDir "runs") $run
        $sub = Join-Path $dir "submission.csv"
        if (Test-Path $sub) {
            $items += [PSCustomObject]@{
                kind = "model"
                run = $run
                dir = $dir
                details = "10_${run}"
                score = $m.oof_acc_smooth_cal
            }
        }
    }
} else {
    Write-Host "global_results.csv introuvable : $global"
}

$blendCsv = Join-Path $OutDir "blend_results.csv"
if (Test-Path $blendCsv) {
    $blends = Import-Csv $blendCsv | Select-Object -First $TopBlends
    foreach ($b in $blends) {
        $run = $b.run_id
        $dir = Join-Path (Join-Path $OutDir "blends") $run
        $sub = Join-Path $dir "submission.csv"
        if (Test-Path $sub) {
            $items += [PSCustomObject]@{
                kind = "blend"
                run = $run
                dir = $dir
                details = "10_${run}"
                score = "blend"
            }
        }
    }
} else {
    Write-Host "blend_results.csv introuvable : $blendCsv"
}

Write-Host "Submissions prévues : $($items.Count)"
Write-Host "TopModels=$TopModels TopBlends=$TopBlends OutDir=$OutDir"
if ($DryRun) { Write-Host "Mode DRY RUN : aucune submission ne sera envoyée." }
Write-Host ""

foreach ($it in $items) {
    $sub = Join-Path $it.dir "submission.csv"
    if (-not (Test-Path $sub)) {
        throw "submission.csv introuvable : $sub"
    }

    Write-Host "============================================================"
    Write-Host "Kind:       $($it.kind)"
    Write-Host "Run:        $($it.run)"
    Write-Host "Score/ref:  $($it.score)"
    Write-Host "Details:    $($it.details)"
    Write-Host "Folder:     $($it.dir)"
    Write-Host "Submission: $sub"
    Write-Host "============================================================"

    if ($DryRun) {
        Write-Host "[DRY RUN] kaggle_speit `"$($it.dir)`" `"$($it.details)`""
    } else {
        kaggle_speit "$($it.dir)" "$($it.details)"
        Start-Sleep -Seconds 2
    }
    Write-Host ""
}

Write-Host "Terminé."
