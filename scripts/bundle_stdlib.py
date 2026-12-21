"""Bundle timeit for PyTorch's profiler when the frozen host omits it."""
from pathlib import Path
from shutil import copyfile
import sys
import sysconfig

stdlib = Path(sysconfig.get_path('stdlib'))
copyfile(stdlib / 'timeit.py', 'deps/timeit.py')
license_dir = Path(sys.base_prefix) if sys.platform == 'win32' else stdlib
copyfile(license_dir / 'LICENSE.txt', 'deps/LICENSE-python.txt')
