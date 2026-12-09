"""COVAS:NEXT provider for Cohere Transcribe 2 Nano ONNX."""
from typing import Any
import os
from pathlib import Path
from threading import Lock, Thread
import numpy as np
import speech_recognition as sr
from lib.PluginHelper import STTModel
from lib.PluginBase import PluginBase
from lib.Logger import log
from lib.PluginSettingDefinitions import (
    ModelProviderDefinition, SettingsGrid, PluginSettings, ParagraphSetting, NumericalSetting,
)

if __package__:
    from .runtime import Transcriber, DEFAULT_THREADS, LANGUAGES
else:
    from runtime import Transcriber, DEFAULT_THREADS, LANGUAGES

DEFAULT_ONNX_THREADS = DEFAULT_THREADS
SETTINGS_SCHEMA_VERSION = 1


def _migrate_settings(settings: dict[str, Any], from_version: int) -> None:
    if from_version == 0:
        try:
            if int(settings.get("onnx_threads", DEFAULT_ONNX_THREADS)) > 4:
                settings["onnx_threads"] = 4
        except (TypeError, ValueError):
            pass


def _apply_pending_migrations(settings: dict[str, Any]) -> None:
    try:
        version = int(settings.get("settings_version", 0))
    except (TypeError, ValueError):
        version = 0

    while version < SETTINGS_SCHEMA_VERSION:
        _migrate_settings(settings, version)
        version += 1
        settings["settings_version"] = version

class CohereSTTModel(STTModel):
    def __init__(self, model_dir: str, onnx_threads: int = DEFAULT_ONNX_THREADS,
                 language: str = 'auto', mode: str = 'verbatim'):
        super().__init__('cohere-transcribe-stt')
        self.model_dir = Path(model_dir)
        self.onnx_threads = max(1, int(onnx_threads))
        self.language = language
        self.mode = mode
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
                language=self.language, mode=self.mode)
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
    settings_schema_version = SETTINGS_SCHEMA_VERSION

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
                NumericalSetting(key='onnx_threads', label='CPU Threads', type='number', readonly=False,
                     placeholder=str(DEFAULT_THREADS), default_value=DEFAULT_THREADS,
                     min_value=1, max_value=os.cpu_count() or 1, step=1),
            ])])]

    def migrate_settings(self, settings, from_version):
        _migrate_settings(settings, from_version)

    def create_model(self, provider_id, settings):
        if provider_id != 'cohere-transcribe-stt':
            raise ValueError(f'Unknown provider: {provider_id}')
        _apply_pending_migrations(settings)
        model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')
        return CohereSTTModel(model_dir=model_dir,
            onnx_threads=int(settings.get('onnx_threads', DEFAULT_ONNX_THREADS)),
            language=settings.get('language', 'auto'), mode=settings.get('mode', 'verbatim'))
