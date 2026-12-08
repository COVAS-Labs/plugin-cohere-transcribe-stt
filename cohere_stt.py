"""COVAS:NEXT provider for Cohere Transcribe 2 Nano ONNX."""
import os
from pathlib import Path
from threading import Lock
import numpy as np
from lib.Models import STTModel
from lib.PluginBase import PluginBase
from lib.PluginSettingDefinitions import ModelProviderDefinition, SettingsGrid

if __package__:
    from .runtime import Transcriber, DEFAULT_THREADS, LANGUAGES
else:
    from runtime import Transcriber, DEFAULT_THREADS, LANGUAGES

class CohereSTTModel(STTModel):
    def __init__(self, settings):
        super().__init__('cohere-transcribe-stt')
        self.settings = dict(settings)
        self._runtime = None
        self._lock = Lock()

    def transcribe(self, audio):
        raw = audio.get_raw_data(convert_rate=16000, convert_width=2)
        samples = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
        with self._lock:
            if self._runtime is None:
                self._runtime = Transcriber(Path(__file__).parent / 'model',
                    threads=int(self.settings.get('onnx_threads', DEFAULT_THREADS)),
                    language=self.settings.get('language', 'auto'),
                    mode=self.settings.get('mode', 'verbatim'))
            return self._runtime.transcribe(samples)

def select(key, label, default, values):
    return dict(key=key, label=label, type='select', readonly=False, placeholder=None,
                default_value=default, multi_select=False,
                select_options=[dict(key=v, label=v, value=v, disabled=False) for v in values])

class CohereSTTPlugin(PluginBase):
    def __init__(self, plugin_manifest):
        super().__init__(plugin_manifest)
        self.model_providers = [ModelProviderDefinition(
            kind='stt', id='cohere-transcribe-stt', label='Cohere Transcribe 2 Nano (Local ONNX)',
            settings_config=[SettingsGrid(key='general', label='Transcription', fields=[
                select('language', 'Language', 'auto', LANGUAGES),
                select('mode', 'Mode', 'verbatim', ('verbatim', 'clean')),
                dict(key='onnx_threads', label='CPU Threads', type='number', readonly=False,
                     placeholder=str(DEFAULT_THREADS), default_value=DEFAULT_THREADS,
                     min_value=1, max_value=os.cpu_count() or 1, step=1),
            ])])]

    def create_model(self, provider_id, settings):
        if provider_id != 'cohere-transcribe-stt':
            raise ValueError(f'Unknown provider: {provider_id}')
        return CohereSTTModel(settings)
