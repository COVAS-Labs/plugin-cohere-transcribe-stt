"""CPU-only Cohere Nano runtime; inference is serialized per model instance."""
import json
from pathlib import Path
from threading import Lock
import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer
if __package__:
    from .vendor.transcribe import chunks, transcribe_chunk
else:
    from vendor.transcribe import chunks, transcribe_chunk

DEFAULT_THREADS = 3  # Apple M5 CPU benchmark; see benchmarks/README.md.
LANGUAGES = ('auto', 'ar', 'de', 'el', 'en', 'es', 'fr', 'it', 'ja', 'ko', 'nl', 'pl', 'pt', 'vi', 'zh')

class Transcriber:
    def __init__(self, model_dir, threads=DEFAULT_THREADS, language='auto', mode='verbatim'):
        if int(threads) < 1:
            raise ValueError('CPU thread count must be positive')
        if language not in LANGUAGES or mode not in ('verbatim', 'clean'):
            raise ValueError('Unsupported language or transcription mode')
        root = Path(model_dir)
        self.config = json.loads((root / 'config.json').read_text())['onnx_bundle']
        self.language, self.mode = language, mode
        self.lock = Lock()
        self.sessions = []
        ort.disable_telemetry_events()
        for graph in ('encoder/model.onnx', 'cache_init/model.onnx', 'decoder/model.onnx'):
            options = ort.SessionOptions()
            options.intra_op_num_threads = int(threads)
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.enable_cpu_mem_arena = graph == 'decoder/model.onnx'
            # Avoid three idle session pools competing with the host application's audio processing.
            options.add_session_config_entry('session.intra_op.allow_spinning', '0')
            self.sessions.append(ort.InferenceSession(str(root / graph), options,
                                                     providers=['CPUExecutionProvider']))
        self.tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
        self.tables = np.fromfile(root / 'frontend.f32', dtype='<f4')

    def transcribe(self, audio):
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError('Expected finite mono 16 kHz samples')
        if len(audio) < 2 * self.config['hop_size']:
            return ''
        with self.lock, torch.inference_mode():
            texts = []
            for chunk in chunks(audio, self.config):
                if len(chunk) < 2 * self.config['hop_size']:
                    continue
                text, _, _ = transcribe_chunk(chunk, self.config, self.tables, self.sessions,
                                              self.tokenizer, self.language, self.mode)
                if text:
                    texts.append(text)
            return ' '.join(texts)
