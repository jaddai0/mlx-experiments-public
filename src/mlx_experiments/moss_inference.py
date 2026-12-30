"""Inference state owned by a single MOSS denoising request."""

from functools import lru_cache

import mlx.core as mx

from . import native_rounding, norm_act, qk_norm_rope


@lru_cache(maxsize=1)
def _situ_kernel():
    # Packed order is [hidden, gate]. Use the same stable sigmoid as the
    # compiled MLX expression, including the BF16 rounding of hidden / 25.
    return mx.fast.metal_kernel(
        name="moss_situ_rounded",
        input_names=["u"],
        output_names=["out"],
        ensure_row_contiguous=True,
        source="""
            uint i = thread_position_in_grid.x;
            uint hi = i + (i / F) * F;
            T h = u[hi], g = u[hi + F];
            T a = T(4) * T(metal::precise::tanh(T(g / T(4))));
            auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
            T s = T((g < 0) ? y : 1 - y);
            T b = T(25) * T(metal::precise::tanh(T(h / T(25))));
            out[i] = T(T(a * s) * b);
        """,
    )


class MOSSImageInference:
    """Reuse exact text and CFG inputs. Optionally fuse BF16 image operations.

    Never attach this object to the model. Its two text slots and last modulation
    assume immutable model weights and prompt tensors during generate_image.
    """

    MODES = ("off", "cached", "rounded", "qn")

    @classmethod
    def for_request(cls, mode: str):
        if mode not in cls.MODES:
            raise ValueError(f"inference_mode must be one of {cls.MODES}, got {mode!r}")
        return None if mode == "off" else cls(mode)

    def __init__(self, mode: str):
        self.mode = mode
        self.metal = mode != "cached" and qk_norm_rope.default_backend() == "metal"
        self.text_hits = self.modulation_hits = self.qk = self.norm = self.situ = 0
        self._text = []
        self._last = None

    def conditioning(self, owner, text, height, width, dtype):
        shape = (height, width, dtype)
        for model, prompt, geometry, value in self._text:
            if model is owner and prompt is text and geometry == shape:
                self.text_hits += 1
                return value
        value = owner._conditioning(text, height, width, dtype)
        self._text = [*self._text[-1:], (owner, text, shape, value)]
        return value

    def modulation(self, owner, timestep, batch):
        if self._last is not None:
            model, t, b, value = self._last
            if model is owner and t == timestep and b == batch:
                self.modulation_hits += 1
                return value
        value = owner._modulation(timestep, batch)
        self._last = owner, timestep, batch, value
        return value

    def modulate(self, norm, x, shift, scale):
        if not native_rounding.supports_rms(x, norm.weight, shift, scale):
            return norm(x) * (1 + scale) + shift
        if self.mode == "qn":
            if not norm_act.lnm_supported(x, shift, scale):
                return norm(x) * (1 + scale) + shift
            op = norm_act.rms_norm_modulate
        else:
            op = native_rounding.rms_modulate
        self.norm += 1
        return op(x, norm.weight, shift, scale, eps=norm.eps)

    def rotate(self, block, q, k, rope):
        if block.q_norm.eps != block.k_norm.eps:
            return None
        pair = qk_norm_rope.inference_qk(
            q, k, block.q_norm.weight, block.k_norm.weight, rope,
            heads=block.heads, eps=block.q_norm.eps, round_products=self.mode == "rounded",
        )
        if pair is not None:
            self.qk += 1
        return pair

    def activate(self, u):
        if self.mode != "rounded" or u.dtype != mx.bfloat16 or not 0 < u.size < 2**32 or u.shape[-1] % 2:
            return None
        width = u.shape[-1] // 2
        self.situ += 1
        return _situ_kernel()(
            inputs=[u],
            template=[("T", u.dtype), ("F", width)],
            grid=(u.size // 2, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*u.shape[:-1], width)],
            output_dtypes=[u.dtype],
        )[0]

    def metadata(self):
        active = self.mode if self.qk or self.norm or self.situ else "cached"
        return {
            "inference_mode": active,
            **({"inference_requested": self.mode} if self.mode != active else {}),
            "moss_inference": {
                "text_hits": self.text_hits,
                "modulation_hits": self.modulation_hits,
                "qk": self.qk,
                "norm": self.norm,
                "situ": self.situ,
            },
        }
