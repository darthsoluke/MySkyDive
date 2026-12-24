$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $locator = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    $install = & $locator -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $dev = Join-Path $install 'Common7/Tools/VsDevCmd.bat'
    $out = New-Item -ItemType Directory -Force -Path '..\..\target\dxr'
    $dxc=Join-Path ${env:ProgramFiles(x86)} 'Windows Kits/10/bin/10.0.26100.0/x64/dxc.exe'
    foreach ($shader in @('trace','finish')) {
        & $dxc -T cs_6_5 -E main -O3 -Fo "$shader.dxil" "$shader.hlsl"
        if ($LASTEXITCODE) {throw "Shader compilation failed ($shader)"}
    }
    foreach ($step in @(1,3)) {
        & $dxc -T cs_6_5 -E main -O3 -D "STRIDE=$step" -Fo "denoise$step.dxil" denoise.hlsl
        if ($LASTEXITCODE) {throw "Denoise shader compilation failed"}
    }
    $compile = 'cl.exe /nologo /std:c++17 /EHsc /W4 /O2 /MT /utf-8 /LD /Fo"{0}\native.obj" native.cpp /link /INCREMENTAL:NO /OUT:msd_rt.dll /IMPLIB:"{0}\msd_rt.lib" d3d12.lib dxgi.lib' -f $out.FullName
    & cmd.exe /d /s /c ('"{0}" -no_logo -host_arch=x64 -arch=x64 -winsdk=10.0.26100.0 && {1}' -f $dev, $compile)
    if ($LASTEXITCODE) { throw "DXR DLL build failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
