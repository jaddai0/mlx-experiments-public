"""Request-local module copies for reduced-precision inference."""

from copy import deepcopy
from typing import TypeVar

import mlx.nn as nn
from mlx.utils import tree_flatten

Module = TypeVar("Module", bound=nn.Module)


def module_view(module: Module) -> Module:
    """Copy the module hierarchy and share the current immutable parameter arrays."""
    return deepcopy(module, {id(x): x for _, x in tree_flatten(module.parameters())})
