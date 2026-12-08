"""Build the same compressed, inference-only archive on Unix and Windows."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ('cohere_stt.py', 'runtime.py', 'vendor', 'model', 'manifest.json',
             'requirements.txt', '__init__.py', 'deps')
# These are development/test files or assets for optional speech engines, not
# used by the bundled ONNX inference path. Keep licenses and package metadata.
EXCLUDE_PREFIXES = ('deps/torch/include/', 'deps/torch/share/cmake/',
                    'deps/speech_recognition/pocketsphinx-data/')

def include(path):
    relative = path.relative_to(ROOT)
    name = relative.as_posix()
    return (path.is_file() and not any(part in ('__pycache__', '.pytest_cache') for part in relative.parts)
            and path.suffix not in ('.pyc', '.pyo')
            and not name.startswith(EXCLUDE_PREFIXES)
            and not (relative.parts[0] == 'deps' and 'tests' in relative.parts))

if __name__ == '__main__':
    archive_path = ROOT / 'dist/cohere-transcribe-stt.zip'
    archive_path.parent.mkdir(exist_ok=True)
    temporary = archive_path.with_suffix('.tmp')
    try:
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=9, allowZip64=True) as archive:
            for name in ARTIFACTS:
                root = ROOT / name
                if not root.exists():
                    raise FileNotFoundError(root)
                for path in ([root] if root.is_file() else sorted(root.rglob('*'))):
                    if include(path):
                        archive.write(path, path.relative_to(ROOT).as_posix())
        temporary.replace(archive_path)
        print(f'{archive_path}: {archive_path.stat().st_size:,} bytes')
    finally:
        temporary.unlink(missing_ok=True)
