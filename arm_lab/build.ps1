param([switch]$WetLab, [string]$Distribution='dist')
$ErrorActionPreference='Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    cargo build --release --workspace --locked
    if ($LASTEXITCODE) {throw 'Rust build failed'}
    python -m venv target\arm-env
    if ($LASTEXITCODE) {throw 'venv creation failed'}
    $py=(Resolve-Path target/arm-env/Scripts/python.exe).Path
    $env:PIP_CACHE_DIR=Join-Path $PWD 'target\pip-cache'
    $env:PYINSTALLER_CONFIG_DIR=Join-Path $PWD 'target\bundler-cache'
    & $py -m pip install --only-binary=:all: -r arm_lab/requirements.txt
    if ($LASTEXITCODE) {throw 'install failed'}
    & $py arm_lab/test_plant.py
    if ($LASTEXITCODE) {throw 'physics tests failed'}
    if ($WetLab) {
        $name='MSD-WetLab'
        $entry='arm_lab/g1_app.py'
        $docs=@('arm_lab/WetLab.md','arm_lab/HARNESS.md','arm_lab/PHYSICS.md','arm_lab/LIVE_PROTOCOL.md','arm_lab/ROBOT_IO.md','arm_lab/LICENSE-GenieSimAssets.txt')
        $assets=@('g1.xml','wet.xml','dry_station.xml','wet_physics.xml','physical_catalog.json','evaluation_scenarios.json','sharpa_pair.xml','sharpa_left_body.xml','sharpa_right_body.xml','grasp_profiles.json','g1_links.json','sensor_rig.json','simulation_limits.json','geometry.npz','lab_style.qss')
        $dxr=New-Item -ItemType Directory -Path 'target/package-dxr' -Force
        Get-ChildItem -LiteralPath "$PSScriptRoot/dxr" -File | Where-Object Extension -in '.cpp','.hlsl','.hlsli','.ps1' | Copy-Item -Destination $dxr.FullName
        & "$($dxr.FullName)/build.ps1"
        $control=Resolve-Path 'target/release/skydive_control_fast.dll'
        $extra=@('--add-binary',"$control;.",'--hidden-import','robot_runtime','--hidden-import','sensor_runtime','--collect-all','moderngl','--collect-all','glcontext','--hidden-import','_moderngl','--collect-all','cv2','--add-data',"$(Resolve-Path arm_lab/sharpa);sharpa",'--add-binary',"$($dxr.FullName)/msd_rt.dll;dxr",'--add-data',"$($dxr.FullName)/*.dxil;dxr")
    } else {
        $name='MSD-ArmLab'
        $entry='arm_lab/app.py'
        $docs=@('arm_lab/README.md')
        $assets=@('workcell.xml','sample.json')
        $extra=@()
    }
    $outExe=[IO.Path]::GetFullPath((Join-Path $PWD "$Distribution/$name/$name.exe"))
    if (Get-Process -Name $name -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $outExe }) {
        throw "Close $outExe before rebuilding"
    }
    foreach ($f in $assets) {
        $extra+=@('--add-data',"$(Resolve-Path arm_lab/$f);.")
    }
    & $py -m PyInstaller --noconfirm --windowed --onedir --name $name --specpath target --distpath $Distribution --workpath target\py-build @extra --collect-binaries mujoco --collect-binaries glfw --exclude-module PySide6 --exclude-module PyQt5 --exclude-module tkinter --exclude-module matplotlib $entry
    if ($LASTEXITCODE) {throw 'PyInstaller build failed'}
    $bundle=Resolve-Path "$Distribution/$name/_internal"
    # Keep a single copy of each shared MSVC library, choosing the newer runtime over Qt's private one.
    foreach ($n in @('MSVCP140','MSVCP140_2','VCRUNTIME140','VCRUNTIME140_1')) {
        $shared=Join-Path $bundle "$n.dll"
        $qt=Join-Path $bundle "PyQt6/Qt6/bin/$n.dll"
        if ((Test-Path $shared) -and (Test-Path $qt)) {
            if ((Get-Item $shared).VersionInfo.FileMinorPart -gt (Get-Item $qt).VersionInfo.FileMinorPart){
                Remove-Item -LiteralPath $qt
            }
        }
    }
    Copy-Item -LiteralPath (@('target/release/myskydive.exe','target/release/myskydive-gui.exe') + $docs) -Destination "$Distribution/$name"
} finally {
    Pop-Location
}
