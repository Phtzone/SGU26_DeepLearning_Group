[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateNotNullOrEmpty()]
    [string]$Note,
    [string]$HistoryRoot
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$projects = Split-Path -Parent $project
$repository = Split-Path -Parent $projects
if (-not $HistoryRoot) {
    $HistoryRoot = "$repository-history"
}
$HistoryRoot = [IO.Path]::GetFullPath($HistoryRoot).TrimEnd('\')
if ($HistoryRoot.Equals($repository, 'OrdinalIgnoreCase') -or
    $HistoryRoot.StartsWith("$repository\", 'OrdinalIgnoreCase')) {
    throw 'Choose a history folder outside the working repository.'
}

$head = git -C $repository rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw 'Cannot read the source commit.' }
$status = @(git --no-optional-locks -C $repository status --short --branch --untracked-files=all -- Projects)
if ($LASTEXITCODE -ne 0) { throw 'Cannot read the source checkout status.' }

$now = [DateTimeOffset]::UtcNow.ToOffset([TimeSpan]::FromHours(7))
$label = $now.ToString("yyyyMMdd'T'HHmmssfff'+0700'") + '_' + $head.Substring(0, 8)
$snapshot = Join-Path $HistoryRoot $label
$pending = "$snapshot.partial"
if ((Test-Path -LiteralPath $snapshot) -or (Test-Path -LiteralPath $pending)) {
    throw "Snapshot already exists: $label"
}
$copyProjects = Join-Path $pending 'Projects'
$copyProject = Join-Path $copyProjects 'DL13-WESAD'
New-Item -ItemType Directory -Path $copyProject -Force | Out-Null

$localData = @('data\raw', 'data\interim', 'data\processed')
$excludedDirs = @('.git', '.venv*', 'venv', '__pycache__', '.pytest_cache', '.mypy_cache',
    '.ruff_cache', '.deepeval', 'node_modules', 'wandb', '*.egg-info',
    (Join-Path $project 'results\tensorboard_upgrade\smoke_events'))
$excludedDirs += @($localData | ForEach-Object { Join-Path $project $_ })
$excludedFiles = @('.env', '.env.*', '.netrc', '_netrc', 'wandb_api_key',
    'credentials.json', 'secrets.json', 'id_rsa', 'id_ed25519', '*.pem', '*.p12', '*.pfx',
    '*.pkl', '*.pickle', '*.npy', '*.npz', '*.h5', '*.hdf5', '*.mat', '*.edf', '*.bdf',
    '*.pyc', '*.pyo', '*.tmp', '*.temp', '*.swp', '*.swo', '.DS_Store', 'Thumbs.db')
$options = @('/E', '/XJ', '/COPY:DAT', '/DCOPY:DAT', '/R:1', '/W:1',
    '/NP', '/NFL', '/NDL', '/NJH', '/XD') + $excludedDirs + @('/XF') + $excludedFiles
& robocopy $project $copyProject @options
if ($LASTEXITCODE -ge 8) { throw "Copy failed. See $pending." }

& robocopy $project $copyProject @options /L
if ($LASTEXITCODE -ne 0) { throw "Snapshot differs from the source. See $pending." }

function Copy-VerifiedFile($Source, $Destination) {
    if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) { return }
    Copy-Item -LiteralPath $Source -Destination $Destination
    if ((Get-FileHash -LiteralPath $Source).Hash -ne (Get-FileHash -LiteralPath $Destination).Hash) {
        throw "File verification failed: $Destination"
    }
}

$envExample = Join-Path $project '.env.example'
Copy-VerifiedFile $envExample (Join-Path ($copyProject) '.env.example')
foreach ($folder in $localData) {
    $placeholder = Join-Path (Join-Path $project $folder) '.gitkeep'
    $targetFolder = Join-Path $copyProject $folder
    New-Item -ItemType Directory -Path $targetFolder -Force | Out-Null
    Copy-VerifiedFile $placeholder (Join-Path $targetFolder '.gitkeep')
}
foreach ($file in @('README.md', 'Research_journal.xlsx')) {
    Copy-VerifiedFile (Join-Path $projects $file) (Join-Path $copyProjects $file)
}

$metadata = [ordered]@{
    documented_at = $now.ToString('o')
    note = $Note
    source = $project
    git_head = $head
    git_status = $status
    copy_check = 'Robocopy comparison by path, size and timestamp. Separate supporting files were checked by SHA-256.'
    excluded_directories = $excludedDirs
    excluded_files = $excludedFiles
    restored_placeholders = $localData
}
$metadata | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $pending 'snapshot.json') -Encoding UTF8
Rename-Item -LiteralPath $pending -NewName $label
Write-Output "Snapshot: $snapshot"