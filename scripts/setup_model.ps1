$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        py -3.12 -m venv .venv
        if ($LASTEXITCODE) { throw 'Python 3.12 required' }
    }
    $source = '.artifacts/alpamayo2-edge'
    $revision = '02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e'
    if (-not (Test-Path -LiteralPath $source)) {
        git clone --no-checkout https://github.com/NVlabs/alpamayo2-edge.git $source
        if ($LASTEXITCODE) { throw 'Git clone failed' }
        git -C $source checkout --detach $revision
        if ($LASTEXITCODE) { throw 'Git checkout failed' }
    }
    if ((git -C $source rev-parse HEAD) -ne $revision) {
        throw "Expected NVlabs/alpamayo2-edge $revision in $source"
    }
    & $python -m pip install --no-deps --no-compile --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0+cu128 torchvision==0.23.0+cu128
    if ($LASTEXITCODE) { throw 'PyTorch installation failed' }
    & $python -m pip install --no-compile --no-cache-dir $source 'pytest>=8.0'
    if ($LASTEXITCODE) { throw 'Edge installation failed' }
    & $python scripts/download_edge.py
    if ($LASTEXITCODE) { throw 'Checkpoint download failed' }
} finally {
    Pop-Location
}
