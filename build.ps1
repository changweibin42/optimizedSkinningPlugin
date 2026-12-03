param(
    [ValidateSet("Debug", "Release")]
    [string]$Config = "Release"
)

$ErrorActionPreference = "Stop"
if (-not $env:DEVKIT_LOCATION) {
    throw "Set DEVKIT_LOCATION to the Maya 2024 DevKit root."
}
$entry = Join-Path $env:DEVKIT_LOCATION "cmake\pluginEntry.cmake"
if (-not (Test-Path -LiteralPath $entry)) {
    throw "Maya DevKit pluginEntry.cmake was not found at $entry"
}
$buildDir = Join-Path $PSScriptRoot "build"
cmake -S $PSScriptRoot -B $buildDir -G "Visual Studio 17 2022" -A x64
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build $buildDir --config $Config
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$plugin = Join-Path $buildDir "$Config\ocdCorrective.mll"
if (-not (Test-Path -LiteralPath $plugin)) {
    throw "Build exited successfully but the plugin was not found at $plugin"
}
Write-Host "Built $plugin"
