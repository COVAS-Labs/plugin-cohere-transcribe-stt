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

def test_plugin_adapter(monkeypatch):
    import importlib.util
    from types import ModuleType
    lib = ModuleType('lib'); models = ModuleType('lib.Models'); base = ModuleType('lib.PluginBase')
    definitions = ModuleType('lib.PluginSettingDefinitions')
    class STT:
        def __init__(self, name): self.name = name
    models.STTModel = STT
    base.PluginBase = STT
    definitions.ModelProviderDefinition = dict
    definitions.SettingsGrid = dict
    for name, module in [('lib',lib),('lib.Models',models),('lib.PluginBase',base),('lib.PluginSettingDefinitions',definitions)]:
        monkeypatch.setitem(sys.modules,name,module)
    import cohere_stt
    fake = type('Runtime', (), {'transcribe': lambda self, samples: (samples.tolist(), samples.dtype)})()
    monkeypatch.setattr(cohere_stt,'Transcriber',lambda *a,**kw: fake)
    model = cohere_stt.CohereSTTModel({})
    class Audio:
        def get_raw_data(self, **kw):
            assert kw == {'convert_rate':16000, 'convert_width':2}
            return np.array([-32768,0,16384],dtype='<i2').tobytes()
    samples,dtype = model.transcribe(Audio())
    assert samples == [-1.,0.,.5] and dtype == np.float32
    plugin = cohere_stt.CohereSTTPlugin('manifest')
    assert plugin.model_providers[0]['kind'] == 'stt'
    with pytest.raises(ValueError): plugin.create_model('unknown', {})
