$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (-not (Test-Path 'model/config.json')) { throw 'Run scripts/download_model.py first' }
    if (Test-Path dist) { Remove-Item -Recurse -Force dist }
    New-Item -ItemType Directory dist | Out-Null
    python -m pip install --target deps -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    python scripts/bundle_stdlib.py
    if ($LASTEXITCODE -ne 0) { throw 'Standard library bundling failed' }
    $artifacts = 'cohere_stt.py', 'runtime.py', 'vendor', 'requirements.txt', 'manifest.json', '__init__.py', 'model'
    if (Test-Path deps) { $artifacts += 'deps' }
    Compress-Archive -LiteralPath $artifacts -CompressionLevel Fastest -DestinationPath 'dist/cohere-transcribe-sttPlugin.zip'
    python scripts/verify_package.py dist/cohere-transcribe-sttPlugin.zip
    if ($LASTEXITCODE -ne 0) { throw 'Package verification failed' }
} finally { Pop-Location }
