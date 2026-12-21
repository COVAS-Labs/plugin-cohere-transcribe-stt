"""Extract the ZIP and transcribe fixtures without the development environment's packages."""
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile
ROOT = Path(__file__).resolve().parents[1]
code = """import sys
import importlib
from types import ModuleType
sys.path.insert(0, 'deps')
# Supply the host interfaces, then import exactly as PluginManager does.
lib = ModuleType('lib'); models = ModuleType('lib.Models'); base = ModuleType('lib.PluginBase')
settings = ModuleType('lib.PluginSettingDefinitions'); logger = ModuleType('lib.Logger')
class STT:
    def __init__(self, value): pass
models.STTModel = STT; base.PluginBase = STT
for name in ('ModelProviderDefinition', 'SettingsGrid', 'PluginSettings', 'ParagraphSetting', 'NumericalSetting'):
    setattr(settings, name, dict)
logger.log = lambda *args: None
for name, module in [('lib',lib),('lib.Models',models),('lib.PluginHelper',models),('lib.PluginBase',base),
                     ('lib.PluginSettingDefinitions',settings),('lib.Logger',logger)]:
    sys.modules[name] = module
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
plugin_module = importlib.import_module(Path.cwd().name + '.cohere_stt')
plugin = plugin_module.CohereSTTPlugin('manifest')
model = plugin.create_model('cohere-transcribe-stt', {})
model._warmup_thread.join(timeout=60)
assert not model._warmup_thread.is_alive() and model._runtime is not None
import speech_recognition as sr
for path in sys.argv[1:]:
    with sr.AudioFile(path) as source:
        audio = sr.Recognizer().record(source)
    text = model.transcribe(audio)
    assert 'docking permission' in text.lower(), text
    print(text)
"""
if __name__ == '__main__':
    archives = list((ROOT / 'dist').glob('*.zip'))
    if len(archives) != 1:
        raise ValueError('Expected exactly one release ZIP in dist/')
    with tempfile.TemporaryDirectory(prefix='cohere-package-') as temporary:
        folder = Path(temporary) / archives[0].stem
        folder.mkdir()
        with ZipFile(archives[0]) as archive:
            archive.extractall(folder)
        subprocess.run([sys.executable, '-I', '-S', '-c', code,
                        str(ROOT / 'benchmarks/short.wav'), str(ROOT / 'benchmarks/commands.wav')],
                       cwd=folder, check=True)
