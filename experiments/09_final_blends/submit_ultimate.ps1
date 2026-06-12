# submit_ultimate.ps1

param(
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$dir = "ultimate_submit/runs/23_AVG_TOP3_866"
$sub = Join-Path $dir "submission.csv"
$details = "ultimate_23_AVG_TOP3_866"

if (-not (Test-Path $sub)) {
    throw "submission.csv introuvable : $sub. Lance d'abord python make_ultimate_submit.py"
}

Write-Host "Folder:     $dir"
Write-Host "Submission: $sub"
Write-Host "Details:    $details"

if ($DryRun) {
    Write-Host "[DRY RUN] kaggle_speit `"$dir`" `"$details`""
} else {
    kaggle_speit "$dir" "$details"
}
