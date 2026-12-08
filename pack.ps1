$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (-not (Test-Path 'model/config.json')) { throw 'Run scripts/download_model.py first' }
    foreach ($path in @('dist', 'deps')) {
        if (Test-Path $path) { Remove-Item -Recurse -Force $path }
    }
    New-Item -ItemType Directory dist | Out-Null
    python -m pip install --target deps -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    python scripts/build_package.py
    if ($LASTEXITCODE -ne 0) { throw 'Packaging failed' }
    python scripts/verify_package.py dist/cohere-transcribe-stt.zip
    if ($LASTEXITCODE -ne 0) { throw 'Package verification failed' }
} finally { Pop-Location }
