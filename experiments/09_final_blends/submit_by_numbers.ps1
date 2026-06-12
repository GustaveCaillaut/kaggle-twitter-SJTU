# submit_by_numbers.ps1
# Submit une liste de runs depuis un submission_plan.csv.
# Exemples :
#   powershell -ExecutionPolicy Bypass -File .\submit_by_numbers.ps1 -PlanPath final_extra7/submission_plan.csv -Numbers "16,17,18" -DryRun
#   powershell -ExecutionPolicy Bypass -File .\submit_by_numbers.ps1 -PlanPath final_extra7/submission_plan.csv -Numbers "16,17,18"
# Ranges acceptés : -Numbers "16-18,20,22"
# Si Numbers est vide, ça submit tout le plan.

param(
    [string]$PlanPath = "final_extra7/submission_plan.csv",
    [string]$Numbers = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

function Parse-Numbers {
    param([string]$S)
    $items = New-Object System.Collections.Generic.List[int]
    if ([string]::IsNullOrWhiteSpace($S)) { return $items }
    foreach ($partRaw in $S.Split(",")) {
        $part = $partRaw.Trim()
        if ($part -eq "") { continue }
        if ($part -match "^(\d+)-(\d+)$") {
            $a = [int]$Matches[1]; $b = [int]$Matches[2]
            if ($a -le $b) { for ($i=$a; $i -le $b; $i++) { $items.Add($i) } }
            else { for ($i=$a; $i -ge $b; $i--) { $items.Add($i) } }
        } elseif ($part -match "^\d+$") {
            $items.Add([int]$part)
        } else {
            throw "Numéro invalide dans -Numbers : '$part'"
        }
    }
    return $items
}

if (-not (Test-Path $PlanPath)) { throw "Plan introuvable : $PlanPath" }

$plan = Import-Csv $PlanPath | Sort-Object {[int]$_.order}
$numList = Parse-Numbers $Numbers
if ($numList.Count -gt 0) {
    $want = @{}
    foreach ($n in $numList) { $want[$n] = $true }
    $plan = $plan | Where-Object { $want.ContainsKey([int]$_.order) }
}
if ($plan.Count -eq 0) { throw "Aucun run à submit. Plan=$PlanPath Numbers='$Numbers'" }

Write-Host "Plan: $PlanPath"
if ([string]::IsNullOrWhiteSpace($Numbers)) { Write-Host "Numbers: all" } else { Write-Host "Numbers: $Numbers" }
Write-Host "Submissions prévues: $($plan.Count)"
Write-Host "DryRun: $DryRun"
Write-Host ""

foreach ($row in $plan) {
    $order = "{0:D2}" -f [int]$row.order
    $runName = $row.run_name
    $dir = $row.run_dir
    $sub = Join-Path $dir "submission.csv"
    $details = "extra_${order}_${runName}"
    if (-not (Test-Path $sub)) { throw "submission.csv introuvable : $sub" }
    Write-Host "============================================================"
    Write-Host "$order - $runName"
    Write-Host "Folder:     $dir"
    Write-Host "Submission: $sub"
    Write-Host "Details:    $details"
    Write-Host "============================================================"
    if ($DryRun) { Write-Host "[DRY RUN] kaggle_speit `"$dir`" `"$details`"" }
    else { kaggle_speit "$dir" "$details"; Start-Sleep -Seconds 2 }
    Write-Host ""
}
Write-Host "Terminé."
