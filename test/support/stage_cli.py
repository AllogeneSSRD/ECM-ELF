"""Small, dependency-free helpers for Stage1 and Stage2 command-line tests."""
import hashlib
import json
import os
from pathlib import Path
import subprocess


def fresh_dir(path, *, allow_empty=False):
    """Create the output directory. Never reuse a directory containing evidence."""
    out = Path(path).resolve()
    out.mkdir(parents=True, exist_ok=allow_empty)
    if allow_empty and any(out.iterdir()):
        raise ValueError(f'Use a fresh evidence directory: {out}')
    return out


def clean_env(*prefixes, drop=()):
    """Return a child environment without the selected prefixes or exact keys."""
    return {k: v for k, v in os.environ.items() if k not in drop and not k.startswith(prefixes)}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_log(path, *, errors='replace'):
    return Path(path).read_text(encoding='utf-8', errors=errors)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def _write_streams(path, stdout, stderr):
    # Windows can return decoded text on timeout. Other platforms can give
    # partial bytes even when the process was launched in text mode.
    if isinstance(stdout, str) or isinstance(stderr, str):
        path.write_text((stdout or '') + (stderr or ''), encoding='utf-8')
    else:
        path.write_bytes((stdout or b'') + (stderr or b''))


def run_logged(command, log, *, timeout, cwd=None, env=None, input=None, text=False,
               encoding=None, errors=None, merge=False):
    """Save stdout then stderr, or the interleaved stream with merge=True.

    Return the process unchanged so each test can check its own expected exit code.
    A timeout still leaves the partial log at the case's usual path.
    """
    path = Path(log)
    try:
        proc = subprocess.run(
            [str(arg) for arg in command], cwd=cwd, env=env, input=input, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT if merge else subprocess.PIPE,
            text=text, encoding=encoding, errors=errors,
        )
    except subprocess.TimeoutExpired as exc:
        _write_streams(path, exc.stdout, exc.stderr)
        exc.add_note(f'Partial log: {path}')
        raise
    _write_streams(path, proc.stdout, proc.stderr)
    return proc
