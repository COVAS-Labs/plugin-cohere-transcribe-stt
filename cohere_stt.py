"""COVAS:NEXT provider for Cohere Transcribe 2 Nano ONNX."""
import os
from pathlib import Path
from threading import Lock, Thread
import numpy as np
import speech_recognition as sr
from lib.Models import STTModel
from lib.PluginBase import PluginBase
from lib.Logger import log
from lib.PluginSettingDefinitions import (
    ModelProviderDefinition, SettingsGrid, PluginSettings, ParagraphSetting,
)

if __package__:
    from .runtime import Transcriber, DEFAULT_THREADS, LANGUAGES
else:
    from runtime import Transcriber, DEFAULT_THREADS, LANGUAGES

class CohereSTTModel(STTModel):
    def __init__(self, settings):
        super().__init__('cohere-transcribe-stt')
        self.settings = dict(settings)
        self.model_dir = Path(__file__).parent / 'model'
        self.onnx_threads = max(1, int(self.settings.get('onnx_threads', DEFAULT_THREADS)))
        self._runtime = None
        self._lock = Lock()
        self._warmup_thread = Thread(target=self._warmup, name='cohere-stt-warmup', daemon=True)
        self._warmup_thread.start()

    def _warmup(self) -> None:
        try:
            # Share the lock with transcription so loading and warmup cannot race
            # an incoming request or construct a second runtime.
            with self._lock:
                runtime = self._get_runtime()
                runtime.transcribe(np.zeros(1600, dtype=np.float32))
            log('info', 'Cohere STT warmup complete')
        except Exception as exc:
            log('warning', f'Cohere STT warmup failed: {exc}')

    def _get_runtime(self):
        """Initialize once, while the caller holds the model lock."""
        if self._runtime is None:
            if not self.model_dir.is_dir():
                raise ValueError(f'Model directory not found: {self.model_dir}')
            log('info', f'Loading Cohere STT model from {self.model_dir}')
            self._runtime = Transcriber(self.model_dir, threads=self.onnx_threads,
                language=self.settings.get('language', 'auto'),
                mode=self.settings.get('mode', 'verbatim'))
        return self._runtime

    def transcribe(self, audio: sr.AudioData) -> str:
        try:
            raw = audio.get_raw_data(convert_rate=16000, convert_width=2)
            samples = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
            with self._lock:
                return self._get_runtime().transcribe(samples).strip()
        except Exception as exc:
            log('error', f'Cohere STT transcription failed: {exc}')
            raise

def select(key, label, default, values):
    return dict(key=key, label=label, type='select', readonly=False, placeholder=None,
                default_value=default, multi_select=False,
                select_options=[dict(key=v, label=v, value=v, disabled=False) for v in values])

class CohereSTTPlugin(PluginBase):
    def __init__(self, plugin_manifest):
        super().__init__(plugin_manifest)
        self.settings_config = PluginSettings(
            key='Cohere STT', label='Cohere STT', icon='mic', grids=[
                SettingsGrid(key='general', label='General', fields=[
                    ParagraphSetting(key='info_text', label=None, type='paragraph',
                        readonly=False, placeholder=None,
                        content='To use Cohere STT, select it as your "STT provider" in "Advanced" → "STT Settings".'),
                ]),
            ])
        self.model_providers = [ModelProviderDefinition(
            kind='stt', id='cohere-transcribe-stt', label='Cohere Transcribe 2 Nano (Local)',
            settings_config=[SettingsGrid(key='general', label='Transcription', fields=[
                select('language', 'Language', 'auto', LANGUAGES),
                select('mode', 'Mode', 'verbatim', ('verbatim', 'clean')),
            ]), SettingsGrid(key='performance', label='Performance', fields=[
                dict(key='onnx_threads', label='CPU Threads', type='number', readonly=False,
                     placeholder=str(DEFAULT_THREADS), default_value=DEFAULT_THREADS,
                     min_value=1, max_value=os.cpu_count() or 1, step=1),
            ])])]

    def create_model(self, provider_id, settings):
        if provider_id != 'cohere-transcribe-stt':
            raise ValueError(f'Unknown provider: {provider_id}')
        return CohereSTTModel(settings)
