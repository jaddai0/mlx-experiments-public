"""Export four JIT packages for kernels 0.19.3. No models or network access."""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src/mlx_experiments'
GIT = 'https://github.com/jaddai0/mlx-experiments-public'
MODULES = {
    'mlx-fused-adamw-ema': (
        ['adamw_ema', 'bf16_adamw', 'lora_plus_optimizer'],
        'from .adamw_ema import prepare, try_update, prepare_adapter, Update\n'
        'from .bf16_adamw import BFloat16AdamW\nfrom .lora_plus_optimizer import LoRAPlusOptimizer\n'),
    'mlx-lora-merge': (
        ['attention', 'lora_merge'],
        'from .lora_merge import try_merge, try_measured_bake\n'),
    'mlx-qk-norm-rope': (
        ['qk_norm_rope'],
        'from .qk_norm_rope import qk_norm_rope, inference_qk, probe, default_backend\n'),
    'mlx-moss-image': (
        ['moss_inference', 'native_rounding', 'qk_norm_rope', 'attention', 'frozen_gemm',
         'spatial_group_norm', 'upsample_conv', 'downsample_conv', 'moss_ops'],
        'from .moss_ops import situ, project\nfrom .native_rounding import rms_modulate, supports_rms\n'
        'from .qk_norm_rope import inference_qk\nfrom .spatial_group_norm import norm_silu\n'
        'from . import upsample_conv, downsample_conv, spatial_group_norm\n'),
}


def section(text, names):
    lines = text.splitlines(keepends=True)
    pieces = []
    for node in ast.parse(text).body:
        targets = [t.id for t in getattr(node, 'targets', []) if isinstance(t, ast.Name)]
        if getattr(node, 'name', '') in names or set(targets).intersection(names):
            start = min([node.lineno] + [x.lineno for x in getattr(node, 'decorator_list', [])])
            pieces.append(''.join(lines[start-1:node.end_lineno]))
    return '\n'.join(pieces)


def code(module):
    text = (SRC / (module + '.py')).read_text()
    if module == 'attention':
        return ('import re\nfrom pathlib import Path\nimport mlx.core as mx\n\n'
                + section(text, {'MLX_INC', 'COMMON', '_paste', 'backward_header'}))
    if module == 'frozen_gemm':
        return ('from functools import lru_cache\nimport mlx.core as mx\nfrom .attention import backward_header\n\n'
                + section(text, {'_GEMM','_BODY_TEMPLATE','BODY','_kernel','steel_mm'}))
    if module == 'moss_inference':
        return ('from functools import lru_cache\nimport mlx.core as mx\n\n' + section(text, {'_situ_kernel'}))
    if module == 'qk_norm_rope':
        # Drop the optional training-only M3 path with trainer-owned runtime state.
        text = text.replace('from . import mixed_backward', '')
        start = text.index('        elif (\n            mixed_backward.use_m3_extended()')
        end = text.index('        else:', start)
        text = text[:start] + text[end:]
        tree = ast.parse(text)
        lines = text.splitlines(keepends=True)
        for node in reversed(tree.body):
            if getattr(node,'name','') in ('_train_vjp','_train_kernel'):
                start = min([node.lineno]+[d.lineno for d in node.decorator_list])
                del lines[start-1:node.end_lineno]
        text = ''.join(lines)
        assert 'mixed_backward' not in text
    return text


def symbols(entry, sources, identity):
    """Read public function signatures without importing or executing kernels."""
    functions = []
    for stmt in ast.parse(entry).body:
        if not stmt.module:
            continue
        exports = {alias.name for alias in stmt.names}
        for node in ast.parse(sources[stmt.module+'.py']).body:
            if not isinstance(node, ast.FunctionDef) or node.name not in exports:
                continue
            a = node.args
            assert not (a.posonlyargs or a.vararg or a.kwarg)
            args = []
            defaults = [None]*(len(a.args)-len(a.defaults))+a.defaults
            for group, values, kind in [(a.args, defaults, 'POSITIONAL_OR_KEYWORD'),
                                         (a.kwonlyargs, a.kw_defaults, 'KEYWORD_ONLY')]:
                for arg, default in zip(group, values, strict=True):
                    args.append(dict(name=arg.arg, kind=kind, default=ast.unparse(default) if default else None,
                                     annotation=ast.unparse(arg.annotation) if arg.annotation else None))
            signature = dict(parameters=args, return_annotation=ast.unparse(node.returns) if node.returns else None)
            functions.append(dict(name=node.name, qualname=node.name, module=identity+'.'+stmt.module,
                                  kind='function', doc=ast.get_docstring(node), signature=signature))
    return dict(schema_version=1, module=identity, functions=functions, layers=[])


def export(base):
    for name, (files, entry) in MODULES.items():
        root = base / name
        variant = root / 'build/mlx-metal'
        variant.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(ROOT / 'LICENSE', root / 'LICENSE')
        shutil.copyfile(ROOT/'hf'/name/'README.md', root/'README.md')
        if name == 'mlx-moss-image':
            images = ROOT / 'research/moss'
            evidence = root / 'evidence'
            evidence.mkdir()
            for pair in ('raw', 'ema', 'stack'):
                for view in ('before', 'after', 'difference'):
                    shutil.copy(images / f'{pair}-{view}.png', evidence)
            shutil.copy(images / 'measurements.json', evidence)
        sources = {m + '.py':code(m) for m in files}
        sources['__init__.py'] = entry
        digests = {}
        for file, text in sources.items():
            compile(text, file, 'exec')
            data = text.encode()
            (variant/file).write_bytes(data)
            digests[file] = base64.b64encode(hashlib.sha256(data).digest()).decode()
        identity = hashlib.sha256(json.dumps(digests,sort_keys=True).encode()).hexdigest()[:12]
        meta = dict(name=name, version=1, id='_' + name.replace('-','_') + '_metal_' + identity,
                    source=GIT, license='LicenseRef-MITNC-1.0', backend={'type':'metal'},
                    digest={'algorithm':'sha256','files':digests})
        index = (json.dumps(symbols(entry, sources, meta['id']), indent=2)+'\n').encode()
        (variant/'symbols.json').write_bytes(index)
        digests['symbols.json'] = base64.b64encode(hashlib.sha256(index).digest()).decode()
        meta.update({'build-layout':'files','kernels-minver':'0.19.0','python-depends':[],'kernel-depends':[]})
        (variant/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    export(Path(sys.argv[1]))
