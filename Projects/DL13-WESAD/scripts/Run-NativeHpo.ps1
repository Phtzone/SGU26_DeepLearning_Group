[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidatePattern('^[a-zA-Z0-9_-]{1,64}$')]
    [string]$GroupId
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$python = Join-Path $project '.venv-cuda\Scripts\python.exe'
$group = Join-Path $HOME "WESAD-HPO\groups\$GroupId"
Set-Location -LiteralPath $project
foreach ($stage in @('pilot', 'search', 'evaluate', 'report')) {
    $done = $false
    if (Test-Path -LiteralPath $group) {
        foreach ($file in Get-ChildItem -LiteralPath $group -Filter 'stage_*.snapshot.json') {
            $receipt = Get-Content -LiteralPath $file.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
            $manifest = Join-Path $receipt.path 'snapshot.json'
            if (Test-Path -LiteralPath $manifest) {
                $note = (Get-Content -LiteralPath $manifest -Raw -Encoding UTF8 | ConvertFrom-Json).note
                if ($note -eq "HPO-01 $GroupId $stage completed") { $done = $true }
            }
        }
    }
    if ($done) { continue }
    $arguments = @('-u', '-m', 'scripts.run_native_hpo', '--group-id', $GroupId, '--stage', $stage)
    if (Test-Path -LiteralPath $group) { $arguments += '--resume' }
    & $python @arguments
    if ($LASTEXITCODE -ne 0) { throw "HPO stage failed: $stage ($LASTEXITCODE)" }
}
