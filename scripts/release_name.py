"""Name release ZIPs so their extracted folders are importable by COVAS:NEXT."""
import platform
import re
import sys

def release_name(tag, target, machine):
    if not re.fullmatch(r'v\d+\.\d+\.\d+', tag):
        raise ValueError(f'Unsupported release tag: {tag}')
    arch = {'AMD64':'x64', 'x86_64':'x64', 'aarch64':'arm64', 'arm64':'arm64'}[machine]
    if target not in ('windows', 'linux', 'macos'):
        raise ValueError(f'Unsupported platform: {target}')
    # PluginManager imports the extraction folder as a Python package. Dots
    # would be interpreted as nested modules, rather than part of its name.
    return f'cohere-transcribe-stt-{tag.replace(".", "-")}-{target}-{arch}.zip'

if __name__ == '__main__':
    print(release_name(sys.argv[1], sys.argv[2], platform.machine()))
