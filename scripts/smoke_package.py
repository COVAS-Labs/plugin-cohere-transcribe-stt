"""Extract the ZIP and transcribe fixtures without the development environment's packages."""
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile
ROOT = Path(__file__).resolve().parents[1]
code = """import sys
sys.path.insert(0, 'deps')
from runtime import Transcriber
import soundfile as sf
model = Transcriber('model')
for path in sys.argv[1:]:
    audio, rate = sf.read(path, dtype='float32')
    assert rate == 16000
    text = model.transcribe(audio)
    assert 'docking permission' in text.lower(), text
    print(text)
"""
if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='cohere-package-') as folder:
        with ZipFile(ROOT / 'dist/cohere-transcribe-stt.zip') as archive:
            archive.extractall(folder)
        subprocess.run([sys.executable, '-S', '-c', code,
                        str(ROOT / 'benchmarks/short.wav'), str(ROOT / 'benchmarks/commands.wav')],
                       cwd=folder, check=True)
