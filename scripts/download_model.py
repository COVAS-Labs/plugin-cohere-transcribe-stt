"""Download a pinned text-only bundle, then verify and unpack its weights."""
from pathlib import Path
import subprocess
import sys
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'whisperian/cohere-transcribe-2.0-nano-onnx'
REVISION = '0f160e8363f4febc59b4d8524a12239995f25b5f'
if __name__ == '__main__':
    if (ROOT / 'model').exists():
        raise SystemExit('model/ already exists; move it aside before downloading a replacement')
    source = snapshot_download(REPOSITORY, revision=REVISION,
        ignore_patterns=['alignment/*', 'alignment_tokenizer/*', 'encoder/model_with_timestamps.onnx'])
    subprocess.run([sys.executable, str(ROOT / 'vendor/unpack.py'), '--source', source,
                    '--output', str(ROOT / 'model')], check=True)
    for name in ('LICENSE', 'NOTICE.md'):
        (ROOT / 'vendor' / name).write_bytes((Path(source) / name).read_bytes())
    (ROOT / 'model/source.json').write_text(__import__('json').dumps(
        {'repository': REPOSITORY, 'revision': REVISION}, indent=2) + '\n')
