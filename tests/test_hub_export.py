"""Ensure the checked-in MLX packages reproduce from the source tree."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def files(path):
    return {p.relative_to(path): p.read_bytes() for p in path.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}


def test_packages(tmp_path):
    subprocess.run([sys.executable, ROOT / 'scripts/build_hub.py', tmp_path], check=True)
    names = {d.name for d in tmp_path.iterdir()}
    assert names == {'mlx-fused-adamw-ema', 'mlx-lora-merge', 'mlx-moss-image', 'mlx-qk-norm-rope'}
    for name in names:
        local = ROOT / 'hf' / name
        assert files(tmp_path / name) == files(local)
        assert (local / 'LICENSE').read_bytes() == (ROOT / 'LICENSE').read_bytes()
        variant = local / 'build/mlx-metal'
        meta = json.loads((variant / 'metadata.json').read_text())
        assert meta['name'] == name and meta['version'] == 1
        assert meta['license'] == 'LicenseRef-MITNC-1.0'
        hashes = {str(k): base64.b64encode(hashlib.sha256(v).digest()).decode()
                  for k, v in files(variant).items() if str(k) != 'metadata.json'}
        assert meta['digest'] == {'algorithm': 'sha256', 'files': hashes}
