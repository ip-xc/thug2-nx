# Builds switch_sd\switch\thug2\ beside the repo: thug2.nro, the default settings, the licenses and an empty game\
# folder for the player's own files. Nothing of the game goes in: the player copies those.
# package_switch.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$out = Join-Path $root 'switch_sd\switch\thug2'
$nro = Join-Path $root 'build-switch\thug2.nro'
if (-not (Test-Path $nro)) { throw "No ${nro}: build it first (switch/build.sh)" }
Remove-Item -Recurse -Force (Join-Path $root 'switch_sd') -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force (Join-Path $out 'game') | Out-Null
Copy-Item $nro $out
Copy-Item (Join-Path $root 'switch\thug2-settings.toml') $out
Set-Content (Join-Path $out 'game\PUT-THE-GAME-HERE.txt') -Encoding utf8 -Value @'
Copy the files of your own Tony Hawk's Underground 2 disc (original Xbox, title ID 4156003C) here:
default.xbe with all its folders (data\...), or an .iso image of the disc.
'@
foreach ($f in 'LICENSE', 'THIRD_PARTY.txt') {
    $p = Join-Path $root $f
    if (Test-Path $p) { Copy-Item $p $out }
}
Get-ChildItem -Recurse $out | Select-Object FullName, Length
