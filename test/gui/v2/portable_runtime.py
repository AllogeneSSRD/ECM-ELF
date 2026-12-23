"""Copy the mandatory GUI libraries into an isolated test directory."""
import shutil


def copy_tls_runtime(source_dir, destination):
    for name in ('libssl-3-x64.dll', 'libcrypto-3-x64.dll'):
        shutil.copy2(source_dir / name, destination / name)
