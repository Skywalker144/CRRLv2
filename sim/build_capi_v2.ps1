# Build script for C++17 CRSim V2 C-ABI shared library (`sim/build/libcrsim_v2.dll`) on Windows.
# Objects go to `sim/build/obj_v2/`.
# Strict flags: g++ -std=c++17 -O3 -march=x86-64-v3 -Wall -Wextra -Werror -ffp-contract=off
param(
    [switch]$RebuildAll,
    [switch]$Candidate
)

$ErrorActionPreference = "Stop"

$SimRoot  = Split-Path -Parent $MyInvocation.MyCommand.Path
$IncDir   = Join-Path $SimRoot "include"
$SrcDir   = Join-Path $SimRoot "src"
$BuildDir = Join-Path $SimRoot "build"
$ObjDir   = Join-Path $BuildDir "obj_v2"

if (-not (Test-Path $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir | Out-Null
}
if (-not (Test-Path $ObjDir)) {
    New-Item -ItemType Directory -Path $ObjDir | Out-Null
}

$CoreModules = @(
    "expr_filter",
    "data_tables",
    "pathfinding_grid",
    "pathfinding_move",
    "combat_target",
    "match_deploy",
    "projectile_area",
    "actions_batch_a",
    "actions_batch_b",
    "parity_trace",
    "official_replay",
    "battle_world"
)

$CommonFlags = @(
    "-std=c++17",
    "-O3",
    "-march=x86-64-v3",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-ffp-contract=off",
    "-I$IncDir"
)

$NewestHeader = (Get-ChildItem -LiteralPath (Join-Path $IncDir "crsim") -File |
    Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1).LastWriteTimeUtc
$NewestHeader = (Get-Item -LiteralPath $PSCommandPath | Select-Object -ExpandProperty LastWriteTimeUtc), $NewestHeader |
    Sort-Object -Descending | Select-Object -First 1
$CoreObjs = @()
foreach ($mod in $CoreModules) {
    $src = Join-Path $SrcDir "$mod.cpp"
    $obj = Join-Path $ObjDir "$mod.o"
    $CoreObjs += $obj
    $needsBuild = $RebuildAll -or (-not (Test-Path $obj)) -or
        ($NewestHeader -gt (Get-Item $obj).LastWriteTimeUtc) -or
        ((Get-Item $src).LastWriteTimeUtc -gt (Get-Item $obj).LastWriteTimeUtc)
    if ($needsBuild) {
        Write-Host "[CC-V2] $mod.cpp -> obj_v2/$mod.o"
        & g++ @CommonFlags -c $src -o $obj
        if ($LASTEXITCODE -ne 0) {
            throw "Failed compiling $mod.cpp (exit=$LASTEXITCODE)"
        }
    }
}

$CapiSrc = Join-Path $SrcDir "sim_capi_v2.cpp"
$CapiObj = Join-Path $ObjDir "sim_capi_v2.o"
Write-Host "[CC-V2] sim_capi_v2.cpp -> obj_v2/sim_capi_v2.o"
& g++ @CommonFlags -DCRSIM_V2_BUILD_DLL=1 -c $CapiSrc -o $CapiObj
if ($LASTEXITCODE -ne 0) {
    throw "Failed compiling sim_capi_v2.cpp (exit=$LASTEXITCODE)"
}

$DllOut = Join-Path $BuildDir $(if ($Candidate) { "libcrsim_v2_candidate.dll" } else { "libcrsim_v2.dll" })
Write-Host "[LD-V2] -> $DllOut"
$AllDllObjs = $CoreObjs + @($CapiObj)
& g++ @CommonFlags -shared -pthread @AllDllObjs -static-libgcc -static-libstdc++ "-Wl,-Bstatic" -lwinpthread "-Wl,-Bdynamic" -o $DllOut
if ($LASTEXITCODE -ne 0) {
    throw "Failed linking $DllOut (exit=$LASTEXITCODE)"
}
Write-Host "[OK] Built $DllOut ($((Get-Item $DllOut).Length) bytes)"
