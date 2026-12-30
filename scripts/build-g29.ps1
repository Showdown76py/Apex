$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$output = Join-Path $root '.artifacts'
New-Item -ItemType Directory -Force -Path $output | Out-Null
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'MSVC x64 introuvable' }
$vc = (Get-ChildItem "$vs\VC\Tools\MSVC" -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
$sdk = "${env:ProgramFiles(x86)}\Windows Kits\10"
$ver = (Get-ChildItem "$sdk\Include" -Directory | Where-Object { Test-Path "$($_.FullName)\um\dinput.h" } | Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1).Name
if (-not $ver) { throw 'Windows SDK introuvable' }
& "$vc\bin\Hostx64\x64\cl.exe" /nologo /std:c++17 /Zs /W4 /utf-8 `
    "/I$vc\include" "/I$sdk\Include\$ver\ucrt" "/I$sdk\Include\$ver\shared" "$root\tests\g29_l3.cpp"
if ($LASTEXITCODE) { throw "Échec test natif d’armement L3 ($LASTEXITCODE)" }
& "$vc\bin\Hostx64\x64\cl.exe" /nologo /std:c++17 /EHsc /O2 /W4 /LD /MT /utf-8 /guard:cf `
    "/I$vc\include" "/I$sdk\Include\$ver\um" "/I$sdk\Include\$ver\shared" "/I$sdk\Include\$ver\ucrt" `
    "/Fo$output\g29.obj" "/Fe$output\g29.dll" "$root\apex\g29.cpp" /link /guard:cf /DYNAMICBASE /NXCOMPAT `
    "/LIBPATH:$vc\lib\x64" "/LIBPATH:$sdk\Lib\$ver\um\x64" "/LIBPATH:$sdk\Lib\$ver\ucrt\x64" `
    user32.lib dinput8.lib dxguid.lib
if ($LASTEXITCODE) { throw "Échec compilation G29 ($LASTEXITCODE)" }
