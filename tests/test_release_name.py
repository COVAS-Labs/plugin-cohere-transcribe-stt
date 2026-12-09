from scripts.release_name import release_name
import pytest

@pytest.mark.parametrize('target,machine,arch', [('windows','AMD64','x64'),('linux','x86_64','x64'),('macos','arm64','arm64')])
def test_extracted_release_folder_has_no_package_separators(target, machine, arch):
    name = release_name('v0.1.1', target, machine)
    assert name == f'cohere-transcribe-stt-v0-1-1-{target}-{arch}.zip'
    assert '.' not in name.removesuffix('.zip')
