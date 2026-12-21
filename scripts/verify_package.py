"""Verify archive contents and every model file checksum without extracting."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile
with ZipFile(sys.argv[1]) as archive:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError('Duplicate archive entries')
    for name in ('cohere_stt.py','runtime.py','vendor/transcribe.py','vendor/LICENSE',
                 'vendor/NOTICE.md','manifest.json','model/config.json','model/source.json',
                 'deps/onnxruntime/__init__.py','deps/numpy/__init__.py','deps/speech_recognition/__init__.py'):
        if name not in names:
            raise ValueError(f'Missing runtime artifact: {name}')
    for name in names:
        if name.startswith(('deps/torch/', 'deps/tokenizers/', 'deps/soundfile.py', 'deps/_soundfile_data/')):
            raise ValueError(f'Unexpected runtime dependency: {name}')
    config = json.loads(archive.read('model/config.json'))['onnx_bundle']
    for name, entry in config['files'].items():
        with archive.open('model/'+name) as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest() != entry['sha256']:
                raise ValueError(f'Checksum mismatch: {name}')
    print('Verified runtime artifacts and',len(config['files']),'model file checksums')
