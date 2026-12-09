import json
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import Transcriber

@pytest.fixture(scope='module')
def model():
    return Transcriber(Path(__file__).resolve().parents[1] / 'model', 3)

def test_invalid_options():
    with pytest.raises(ValueError):
        Transcriber('missing', 0)
    with pytest.raises(ValueError):
        Transcriber('missing', language='invalid')

def test_audio_validation(model):
    assert model.transcribe(np.zeros(100)) == ''
    with pytest.raises(ValueError):
        model.transcribe(np.zeros((100, 2)))
    with pytest.raises(ValueError):
        model.transcribe(np.array([np.nan]*500))

def test_real_command(model):
    import soundfile as sf
    audio, rate = sf.read(Path(__file__).resolve().parents[1] / 'benchmarks/short.wav', dtype='float32')
    assert rate == 16000
    assert 'docking permission' in model.transcribe(audio).lower()
    assert model.sessions[0].get_providers() == ['CPUExecutionProvider']

@pytest.fixture
def entrypoint(monkeypatch):
    import importlib.util
    from types import ModuleType
    from unittest.mock import Mock
    lib = ModuleType('lib'); models = ModuleType('lib.Models'); base = ModuleType('lib.PluginBase')
    definitions = ModuleType('lib.PluginSettingDefinitions'); logger = ModuleType('lib.Logger')
    class STT:
        def __init__(self, name): self.name = name
    models.STTModel = STT
    base.PluginBase = STT
    for name in ('ModelProviderDefinition', 'SettingsGrid', 'PluginSettings', 'ParagraphSetting', 'NumericalSetting'):
        setattr(definitions, name, dict)
    logger.log = Mock()
    for name, module in [('lib',lib),('lib.Models',models),('lib.PluginHelper',models),('lib.PluginBase',base),
                         ('lib.PluginSettingDefinitions',definitions),('lib.Logger',logger)]:
        monkeypatch.setitem(sys.modules,name,module)
    spec = importlib.util.spec_from_file_location('cohere_stt_test', Path(__file__).resolve().parents[1] / 'cohere_stt.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

class Audio:
    def get_raw_data(self, **kw):
        assert kw == {'convert_rate':16000, 'convert_width':2}
        return np.array([-32768,0,16384],dtype='<i2').tobytes()

def test_plugin_adapter(entrypoint, monkeypatch):
    from unittest.mock import Mock
    fake = Mock()
    fake.transcribe.return_value = '  command  '
    factory = Mock(return_value=fake)
    monkeypatch.setattr(entrypoint, 'Transcriber', factory)
    model = entrypoint.CohereSTTModel(Path(__file__).resolve().parents[1] / 'model', language='de', mode='clean')
    model._warmup_thread.join(timeout=5)
    assert not model._warmup_thread.is_alive()
    assert model.transcribe(Audio()) == 'command'
    samples = fake.transcribe.call_args.args[0]
    assert samples.tolist() == [-1.,0.,.5] and samples.dtype == np.float32
    factory.assert_called_once_with(model.model_dir, threads=entrypoint.DEFAULT_ONNX_THREADS, language='de', mode='clean')
    assert fake.transcribe.call_count == 2  # Warmup, then user audio.
    warmup = fake.transcribe.call_args_list[0].args[0]
    assert warmup.shape == (1600,) and warmup.dtype == np.float32
    assert not warmup.any()
    plugin = entrypoint.CohereSTTPlugin('manifest')
    provider = plugin.model_providers[0]
    assert provider['kind'] == 'stt'
    assert provider['label'] == 'Cohere Transcribe 2 Nano (Local)'
    fields = {f['key']:f for grid in provider['settings_config'] for f in grid['fields']}
    assert fields['onnx_threads']['default_value'] == entrypoint.DEFAULT_ONNX_THREADS
    assert fields['language']['default_value'] == 'auto'
    assert [o['value'] for o in fields['mode']['select_options']] == ['verbatim','clean']
    with pytest.raises(ValueError): plugin.create_model('unknown', {})

def test_warmup_is_background_and_serializes_first_request(entrypoint, monkeypatch):
    from threading import Event, Thread
    from unittest.mock import Mock
    entered, finish, transcribed = Event(), Event(), Event()
    calls = []
    def infer(samples):
        calls.append(samples.copy())
        if len(calls) == 1:
            entered.set()
            assert finish.wait(timeout=5)
        return 'command'
    backend = Mock(); backend.transcribe.side_effect = infer
    factory = Mock(return_value=backend)
    monkeypatch.setattr(entrypoint, 'Transcriber', factory)
    model = entrypoint.CohereSTTModel(Path(__file__).resolve().parents[1] / 'model')
    assert model._warmup_thread.daemon
    assert entered.wait(timeout=5)
    def request():
        assert model.transcribe(Audio()) == 'command'
        transcribed.set()
    request_thread = Thread(target=request)
    request_thread.start()
    try:
        assert not transcribed.wait(timeout=0.05)
    finally:
        finish.set()
        model._warmup_thread.join(timeout=5)
        request_thread.join(timeout=5)
    assert transcribed.is_set()
    assert len(calls) == 2
    factory.assert_called_once()

def test_failed_warmup_logs_warning_and_allows_retry(entrypoint, monkeypatch):
    from unittest.mock import Mock
    backend = Mock(); backend.transcribe.return_value = 'command'
    factory = Mock(side_effect=[RuntimeError('load failed'), backend])
    monkeypatch.setattr(entrypoint, 'Transcriber', factory)
    model = entrypoint.CohereSTTModel(Path(__file__).resolve().parents[1] / 'model')
    model._warmup_thread.join(timeout=5)
    entrypoint.log.assert_any_call('warning', 'Cohere STT warmup failed: load failed')
    assert model.transcribe(Audio()) == 'command'
    assert factory.call_count == 2


def test_real_background_warmup(entrypoint):
    model = entrypoint.CohereSTTModel(Path(__file__).resolve().parents[1] / 'model')
    model._warmup_thread.join(timeout=30)
    assert not model._warmup_thread.is_alive()
    entrypoint.log.assert_any_call('info', 'Cohere STT warmup complete')
    assert model._runtime is not None
    assert model._runtime.sessions[0].get_session_options().intra_op_num_threads == entrypoint.DEFAULT_ONNX_THREADS


def test_settings_migration_matches_parakeet(entrypoint):
    settings = {'onnx_threads': 12, 'language': 'de', 'mode': 'clean'}
    entrypoint._apply_pending_migrations(settings)
    assert settings == {'onnx_threads': 4, 'language': 'de', 'mode': 'clean', 'settings_version': 1}
    settings['onnx_threads'] = 8
    entrypoint._apply_pending_migrations(settings)
    assert settings['onnx_threads'] == 8  # Explicit choice after migration is preserved.


def test_create_model_passes_explicit_arguments(entrypoint, monkeypatch):
    from unittest.mock import Mock
    factory = Mock()
    monkeypatch.setattr(entrypoint, 'CohereSTTModel', factory)
    plugin = entrypoint.CohereSTTPlugin('manifest')
    settings = {'onnx_threads': 3, 'language': 'fr', 'mode': 'verbatim'}
    plugin.create_model('cohere-transcribe-stt', settings)
    factory.assert_called_once_with(model_dir=str(Path(__file__).resolve().parents[1] / 'model'),
                                    onnx_threads=3, language='fr', mode='verbatim')
    assert settings['settings_version'] == plugin.settings_schema_version == 1


@pytest.mark.parametrize('cpus,expected', [(None,1),(1,1),(2,1),(4,2),(8,4),(24,4)])
def test_adaptive_default_matches_parakeet(monkeypatch, cpus, expected):
    import runpy
    import os
    monkeypatch.setattr(os, 'cpu_count', lambda:cpus)
    values = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'runtime.py'))
    assert values['DEFAULT_THREADS'] == expected
