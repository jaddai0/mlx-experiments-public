"""Full-frame inference for FLUX-family autoencoders with request-local precision.

The caller handles latent patch packing and scaling. Keep training state and the
process-wide precision untouched. Reload the current parameters on every call.
"""

import mlx.core as mx
import mlx.nn as nn

from mflux.models.common.kernels import spatial_group_norm, upsample_conv
from mflux.models.common.kernels.downsample_conv import downsample
from mflux.models.common.kernels.spatial_group_norm import norm_silu
from mflux.models.common.vae.attention_projection import PreparedAttention, bounded_attention
from mflux.models.common.vae.block_decoder import VAEBlockDecoder
from mflux.models.common.vae.module_view import module_view


def _snapshot(module: nn.Module, dtype: mx.Dtype) -> nn.Module:
    # Copy only the module hierarchy. MLX casts create new arrays, while norms
    # continue to read the checkpoint's original affine parameters.
    view = module_view(module)
    for _, layer in view.named_modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            layer.weight = layer.weight.astype(dtype)
            if "bias" in layer:
                layer.bias = layer.bias.astype(dtype)
    return view


def _conv(module: nn.Module, x: mx.array) -> mx.array:
    # FLUX 3 subclasses Conv2d to handle NCHW, FLUX.2 wraps it in .conv2d.
    return nn.Conv2d.__call__(getattr(module, "conv2d", module), x)


def _residual(block, x: mx.array) -> mx.array:
    h = block.conv1(norm_silu(block.norm1, x, x.dtype))
    h = block.conv2(norm_silu(block.norm2, h, h.dtype))
    return h + (x if block.conv_shortcut is None else block.conv_shortcut(x))


def _attention(block, x: mx.array) -> mx.array:
    batch, height, width, channels = x.shape
    y = block.group_norm(x.astype(mx.float32)).astype(x.dtype)
    q, k, v = (proj(y).reshape(batch, 1, height * width, channels) for proj in (block.to_q, block.to_k, block.to_v))
    attended = bounded_attention(q, k, v, channels**-0.5, max_rows=VAEBlockDecoder.ATTENTION_CHUNK)
    projection = block.to_out[0] if isinstance(block.to_out, list) else block.to_out
    return x + projection(attended.reshape(x.shape))


def _mid(block, x: mx.array, projection=None) -> mx.array:
    first, last = block.resnets
    x = _residual(first, x)
    for attention in block.attentions:
        if projection is None:
            x = _attention(attention, x)
        else:
            x = x + projection(attention.group_norm(x.astype(mx.float32)).astype(x.dtype))
    return _residual(last, x)


def _view(vae, *, encoding: bool, dtype: mx.Dtype) -> nn.Module:
    if getattr(vae, "decode_mode", None) == VAEBlockDecoder.LOW_MEMORY or getattr(
        getattr(vae, "decoder", None), "enable_tiling", False
    ):
        raise ValueError("Preserving the requested memory policy")
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        raise ValueError("Metal GPU required")

    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
    from mflux.models.flux3.model.flux3_vae.vae import Flux2VAE as Flux3VAE

    if type(vae) not in (Flux2VAE, Flux3VAE):
        raise ValueError("Unsupported VAE")
    if vae.scaling_factor != 1 or vae.shift_factor != 0:
        raise ValueError("Unsupported latent scaling")
    d = _snapshot(vae.encoder if encoding else vae.decoder, dtype)
    if type(vae) is Flux3VAE:
        # Its final norm subclass transposes to NHWC. The whole view is already NHWC.
        d.conv_norm_out.__class__ = nn.GroupNorm
    _, reason = spatial_group_norm.configure(d, True, fuse_silu=True, activation_dtype=dtype)
    if reason:
        raise ValueError(reason)
    return d


def encode_images(
    vae, pixels: mx.array, *, dtype: mx.Dtype = mx.float16, attention: PreparedAttention | None = None
) -> mx.array:
    """Frozen full-frame encoder. Return posterior means in NCHW before packing.

    Fail before returning an invalid target. Cache owners must record both
    the encoder version, compute dtype and any attention.cache_id.
    """
    if (
        pixels.ndim != 4
        or pixels.shape[1] != 3
        or not pixels.size
        or pixels.shape[2] % 8
        or pixels.shape[3] % 8
        or pixels.size > 3 * 2**22
        or pixels.dtype not in (mx.float32, mx.bfloat16, mx.float16)
    ):
        raise ValueError("Expected NCHW RGB on an 8 pixel grid, at most 4 Mi pixels total")
    if dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError("Unsupported encoder precision")
    if attention is not None:
        attention.validate(vae.encoder.mid_block)
    d = _view(vae, encoding=True, dtype=dtype)
    projection = vae.quant_conv
    if (
        type(projection) is not nn.Conv2d
        or projection.weight.shape != (64, 1, 1, 64)
        or "bias" not in projection
        or projection.bias.shape != (64,)
    ):
        raise ValueError("Unsupported posterior projection")
    x = _conv(d.conv_in, pixels.transpose(0, 2, 3, 1).astype(dtype))
    for stage in d.down_blocks:
        for block in stage.resnets:
            x = _residual(block, x)
        for down in getattr(stage, "downsamplers", None) or []:
            x = downsample(x, down.conv)
    x = _mid(d.mid_block, x, attention)
    norm = getattr(d.conv_norm_out, "norm", d.conv_norm_out)
    x = _conv(d.conv_out, norm_silu(norm, x, x.dtype))
    # Training caches and image references use the deterministic posterior mean.
    quant = _snapshot(projection, dtype)
    quant.weight = quant.weight[:32]
    quant.bias = quant.bias[:32]
    y = quant(x).transpose(0, 3, 1, 2).astype(mx.float32)
    if y.shape != (pixels.shape[0], 32, pixels.shape[2] // 8, pixels.shape[3] // 8):
        raise ValueError("Unexpected encoded shape")
    if not mx.all(mx.isfinite(y)).item():
        raise FloatingPointError("Nonfinite encoder output")
    return y


ENCODER_PROJECTIONS = {"linear128": "linear", "adaptive128": "adaptive"}
FROZEN_ENCODERS = ("fp16", "bf16", *ENCODER_PROJECTIONS)
REFERENCE_PRECISIONS = ("native", *FROZEN_ENCODERS)


class FrozenEncoder:
    """Reuse the same projection across a frozen cache build. Never silently switch modes."""

    def __init__(self, vae, mode: str):
        if mode not in FROZEN_ENCODERS:
            raise ValueError(f"Expected one of {FROZEN_ENCODERS}")
        self.vae = vae
        self.dtype = mx.bfloat16 if mode == "bf16" else mx.float16
        self.plan = None
        if mode in ENCODER_PROJECTIONS:
            self.plan = PreparedAttention(vae.encoder.mid_block, 128, restoration=ENCODER_PROJECTIONS[mode])
        self.projection_id = self.plan.cache_id if self.plan is not None else None

    def encode(self, pixels: mx.array) -> mx.array:
        if self.plan is None:
            return encode_images(self.vae, pixels, dtype=self.dtype)
        return encode_images(self.vae, pixels, dtype=self.dtype, attention=self.plan)



def check_reference_precision(mode: str) -> str:
    if mode not in REFERENCE_PRECISIONS:
        raise ValueError(f"reference_precision must be one of {REFERENCE_PRECISIONS}")
    return mode


def encode_reference(vae, pixels: mx.array, mode: str, *, stats: dict) -> mx.array:
    """Inference only. Keep training cache creation on a strict, explicit path."""
    check_reference_precision(mode)
    if mode != "native":
        try:
            encoder = FrozenEncoder(vae, mode)
            z = encoder.encode(pixels)
        except (RuntimeError, ValueError, TypeError, AttributeError, OSError, ArithmeticError) as exc:
            stats.setdefault("fallbacks", []).append(str(exc))
        else:
            if encoder.projection_id is not None:
                stats.setdefault("projections", []).append(encoder.projection_id)
            stats[mode] = stats.get(mode, 0) + 1
            return z
    z = vae.encode(pixels)
    stats["native"] = stats.get("native", 0) + 1
    return z[:, :, 0] if z.ndim == 5 else z


def _features(vae, latent: mx.array, attention=None, observe=None):
    if attention is not None:
        attention.validate(vae.decoder.mid_block)
    d = _view(vae, encoding=False, dtype=mx.float16)
    count, reason = upsample_conv.configure(d, True)
    if count != 3:
        raise ValueError(reason or "Unsupported upsamplers")
    x = _snapshot(vae.post_quant_conv, mx.float16)(latent.transpose(0, 2, 3, 1).astype(mx.float16))
    x = _conv(d.conv_in, x)
    x = _mid(d.mid_block, x, attention)
    for i, stage in enumerate(d.up_blocks):
        if observe is not None:
            observe(i, x.transpose(0, 3, 1, 2))
        for block in stage.resnets:
            x = _residual(block, x)
        for up in getattr(stage, "upsamplers", None) or []:
            x = upsample_conv.try_upsample(up.conv, x)
            if x is None:
                raise ValueError("Unsupported nearest-neighbor convolution")
    norm = getattr(d.conv_norm_out, "norm", d.conv_norm_out)
    return d.conv_out, norm_silu(norm, x, x.dtype)


def _rgb(head, x):
    return _conv(head, x).transpose(0, 3, 1, 2).astype(mx.float32)


def _decode(vae, latent: mx.array, attention=None) -> mx.array:
    return _rgb(*_features(vae, latent, attention))


def _validate_input(latent):
    if latent.ndim != 4 or latent.shape[:2] != (1, 32) or not latent.size:
        raise ValueError("Expected a single unpacked image latent")


def _validate_output(y, latent):
    if y.shape != (1, 3, latent.shape[2] * 8, latent.shape[3] * 8) or y.dtype != mx.float32:
        raise ValueError("Unexpected decoded shape or dtype")
    if not mx.all(mx.isfinite(y)).item():
        raise ValueError("Nonfinite decoder output")


def decode_observed(vae, latent: mx.array, *, observe=None, intervene=None) -> tuple[mx.array, mx.array]:
    """Replay fast full-frame decoding, returning the original and resulting RGB.

    Call observe(index, NCHW) before each up block. The final intervention
    receives the NCHW features before the RGB projection. Return None to abstain
    or replacement features with identical shape and dtype. Never retry a
    callback or substitute a different decoder when replaying a recorded image.
    """
    _validate_input(latent)
    head, hidden = _features(vae, latent, observe=observe)
    original = _rgb(head, hidden)
    _validate_output(original, latent)
    if intervene is None:
        return original, original
    features = hidden.transpose(0, 3, 1, 2)
    replacement = intervene(features)
    if replacement is None:
        return original, original
    if (
        not isinstance(replacement, mx.array)
        or replacement.shape != features.shape
        or replacement.dtype != features.dtype
    ):
        raise ValueError("Invalid final decoder features")
    edited = _rgb(head, replacement.transpose(0, 2, 3, 1))
    _validate_output(edited, latent)
    return original, edited


def try_decode(vae, latent: mx.array, *, stats: dict, attention: PreparedAttention | None = None) -> mx.array | None:
    """Return unclipped NCHW RGB, or None to run the caller's original decode."""
    stats["vae_active"] = False
    stats.pop("vae_fallback", None)
    stats.pop("vae_projection", None)
    try:
        _validate_input(latent)
        y = _decode(vae, latent) if attention is None else _decode(vae, latent, attention)
        _validate_output(y, latent)
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        stats["vae_fallback"] = str(exc)
        return None
    if attention is not None:
        stats["vae_projection"] = attention.cache_id
    stats["vae_active"] = True
    return y


def decode_packed(
    vae, packed: mx.array, *, stats: dict, tiling_config=None, attention: PreparedAttention | None = None
) -> mx.array:
    """Unpack once for full-frame MOSS images. Keep explicit tiling and memory policy."""
    from mflux.models.common.vae.vae_util import VAEUtil

    tiles = getattr(tiling_config, "vae_decode_tiles_per_dim", None)
    if tiles and tiles > 1:
        stats.pop("vae_projection", None)
        stats.update(vae_active=False, vae_fallback="Preserving requested tiling")
        return vae.decode_packed_latents(packed, tiling_config=tiling_config)
    latent = vae.unpack_packed_latents(packed)
    result = try_decode(vae, latent, stats=stats, attention=attention)
    return result if result is not None else VAEUtil.decode(vae, latent, tiling_config)
