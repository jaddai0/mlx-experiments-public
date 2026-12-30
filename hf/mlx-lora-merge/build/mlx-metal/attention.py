import re
from pathlib import Path
import mlx.core as mx

MLX_INC = Path(mx.__file__).parent / "include/mlx/backend/metal/kernels"

def _paste(paths):
    parts = []
    for rel in paths:
        text = (MLX_INC / rel).read_text()
        text = re.sub(r'^\s*#include\s+"mlx/[^"]+"\s*$', "", text, flags=re.M)
        text = re.sub(r"^\s*#pragma once\s*$", "", text, flags=re.M)
        parts.append(f"// ---- {rel}\n{text}")
    return "\n".join(parts)

COMMON = ["steel/defines.h", "steel/utils/type_traits.h", "steel/utils/integral_constant.h", "steel/utils.h"]

def backward_header():
    return (
        _paste(
            COMMON
            + [
                "steel/gemm/params.h",
                "steel/gemm/transforms.h",
                "steel/gemm/loader.h",
                "steel/gemm/mma.h",
                "steel/gemm/gemm.h",
            ]
        )
        + "\nusing namespace mlx::steel;\n"
    )
