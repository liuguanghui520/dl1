# Capture the command, stdout, stderr, elapsed time and exit code of one run.
param(
    [Parameter(Mandatory=$true)][string]$Name,
    [Parameter(Mandatory=$true)][string[]]$Arguments,
    [string]$InputFile = ''
)
$ErrorActionPreference = 'Stop'
$env:PYTHONHASHSEED = '42'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$OutputEncoding = [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$root = (Resolve-Path "$PSScriptRoot/../../..").Path
Set-Location -LiteralPath $root
$ev = Join-Path $PSScriptRoot "../evidence"
[void][System.IO.Directory]::CreateDirectory($ev)
$log = Join-Path $ev "$Name.log"
if (Test-Path -LiteralPath $log) { throw "Evidence already exists: $Name" }
$python = '.\.venv\Scripts\python.exe'
$argv = @('-B','-X','utf8','-u') + $Arguments
$cmdline = "$python " + (($argv | ForEach-Object { if ($_ -match '\s') { '"'+$_+'"' } else { $_ } }) -join ' ')
if ($InputFile) { $cmdline = "Get-Content -Encoding utf8 $InputFile | $cmdline" }
$started = Get-Date
$cmdline | Set-Content -LiteralPath $log -Encoding utf8NoBOM
if ($InputFile) {
    Get-Content -Encoding utf8 -LiteralPath $InputFile | & $python @argv 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
} else {
    & $python @argv 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
}
$result = $LASTEXITCODE
$elapsed = ((Get-Date) - $started).TotalSeconds
("{0:yyyy-MM-dd HH:mm:ss zzz}    {1:F2} s    exit={2}" -f $started,$elapsed,$result) | Add-Content -LiteralPath $log -Encoding utf8NoBOM
& "$PSScriptRoot/screen.ps1" -Name $Name
if ($result) { throw "Exit $result" }
