"""Optional, frozen single-head image VAE attention with response restoration.

Prepare once after loading. Keep this object outside the module and optimizer
trees. The approximation changes pixels. Cache producers must include cache_id
in addition to their source model, image processing and precision identities.
"""

import hashlib

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _parameters(mid):
    from mflux.models.flux.model.flux_vae.common.attention import Attention
    from mflux.models.flux2.model.flux2_vae.common.attention import Flux2AttentionBlock
    from mflux.models.flux2.model.flux2_vae.decoder.decoder import Flux2VAEAttention
    from mflux.models.flux3.model.flux3_vae.common.attention import Flux2AttentionBlock as Flux3AttentionBlock
    from mflux.models.qwen.model.qwen_vae.qwen_image_attention_block_3d import QwenImageAttentionBlock3D

    (block,) = mid.attentions
    if type(block) is QwenImageAttentionBlock3D:
        c = block.dim
        layers = (block.to_qkv, block.proj)
        for layer, width in zip(layers, (3 * c, c), strict=True):
            if (
                type(layer) is not nn.Conv2d
                or layer.weight.shape != (width, 1, 1, c)
                or layer.stride != (1, 1)
                or layer.padding != (0, 0)
                or layer.dilation not in (1, (1, 1))
                or layer.groups != 1
            ):
                raise ValueError("Expected packed pointwise Qwen attention")
    elif type(block) in (Attention, Flux2AttentionBlock, Flux3AttentionBlock, Flux2VAEAttention):
        output = block.to_out
        if isinstance(output, list):
            (output,) = output
        layers = (block.to_q, block.to_k, block.to_v, output)
        if any(type(layer) is not nn.Linear for layer in layers):
            raise ValueError("Expected plain FLUX projections")
        c = block.to_q.weight.shape[0]
        if any(layer.weight.shape != (c, c) for layer in layers):
            raise ValueError("Expected square FLUX attention projections")
    else:
        raise ValueError("Unsupported single-head attention block")
    for layer in layers:
        if "bias" not in layer or layer.bias.shape != (layer.weight.shape[0],):
            raise ValueError("Expected projection biases")
    values = tuple(x for layer in layers for x in (layer.weight, layer.bias))
    if any(x.dtype not in (mx.bfloat16, mx.float16, mx.float32) for x in values):
        raise ValueError("Expected floating point weights")
    return c, values


def _factor(a: np.ndarray, rank: int):
    # Two power iterations on a deterministic Gaussian range finder. Balance
    # column scales before the half-precision dot products.
    g = np.random.default_rng(281).standard_normal((a.shape[1], rank), dtype=np.float32)
    span = a @ g
    for _ in range(2):
        basis, _r = np.linalg.qr(span, mode="reduced")
        span = a @ (a.T @ basis)
    basis, _r = np.linalg.qr(span, mode="reduced")
    rest = basis.T @ a
    scale = np.sqrt(np.maximum(np.linalg.norm(rest, axis=1), 1e-12))
    return basis * scale, rest / scale[:, None]


def _project(weights, c, rank, restoration):
    # Packed 1x1 convolutions and three Linear layers yield the same matrices.
    parts = [np.asarray(x.astype(mx.float32)) for x in weights]
    if not all(np.isfinite(a).all() for a in parts):
        raise ValueError("Nonfinite attention weights")
    w = np.concatenate([a.reshape(-1, c) for a in parts[:-2:2]], axis=0).T
    b = np.concatenate(parts[1:-2:2])
    q, k, v = np.split(np.vstack([w, b]), 3, axis=1)
    output = parts[-2].reshape(c, c).T

    # Key bias adds a constant to each softmax row. Value bias passes through
    # since each row sums to one. Query bias is part of the score map.
    scores = q @ k[:-1].T
    query, key = _factor(scores, rank)
    value_map = v[:-1] @ output
    value, out = _factor(value_map, rank)
    packed = np.concatenate([query[:-1], key.T, value], axis=1)
    bias = np.concatenate([query[-1], np.zeros(2 * rank, np.float32)])
    offset = parts[-1] + v[-1] @ output
    if restoration == "mean":
        return packed, bias, out, offset, value_map - value @ out
    return packed, bias, out, offset, scores, value_map


def bounded_attention(q, k, v, scale, *, max_scores=2**28, max_rows=None):
    # Keep the full softmax denominator even for a non-fused SDPA backend.
    rows = max_scores // (k.shape[0] * k.shape[1] * k.shape[-2])
    if max_rows is not None:
        rows = min(rows, max_rows)
    if rows < 1:
        raise ValueError("A single query exceeds the attention budget")
    if q.shape[-2] <= rows:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    parts = []
    for i in range(0, q.shape[-2], rows):
        result = mx.fast.scaled_dot_product_attention(q[:, :, i : i + rows], k, v, scale=scale)
        if q.shape[-2] > 4 * rows:
            mx.eval(result)
        parts.append(result)
    return mx.concatenate(parts, axis=-2)


def _whiten(weights, activations):
    """Orthonormalize projected columns in the metric of this frame.

    Build the Gram matrix from the projected samples to avoid squaring
    cancellation in the covariance of a nearly constant frame. Normalize
    columns before applying a small diagonal shift for redundant directions.
    """
    gram = (activations.T @ activations) / activations.shape[0]
    scale = mx.rsqrt(mx.maximum(mx.diagonal(gram), 1e-12))
    gram = (gram * scale[:, None]) * scale[None, :]
    factor = mx.linalg.cholesky(gram + mx.eye(gram.shape[0]) * 3e-5, stream=mx.cpu)
    return mx.linalg.solve_triangular(factor, (weights * scale).T, stream=mx.cpu).T


def _adapt(rows, centered, scores, values, key, output):
    # One iteration in query and centered-key coordinates. The last row
    # of the score map represents query bias. No spatial N x N matrix.
    covariance = (centered.T @ centered) / rows.shape[0]
    query = scores @ (covariance @ key)
    query = _whiten(query, mx.addmm(query[-1], rows, query[:-1]))
    samples = mx.addmm(query[-1], rows, query[:-1])
    positions = mx.concatenate([rows.T @ samples, samples.sum(axis=0, keepdims=True)], axis=0)
    key = scores.T @ (positions / rows.shape[0])
    key = _whiten(key, centered @ key)
    query = scores @ (covariance @ key)

    # Improve the output subspace using the actual value covariance.
    span = values.T @ (covariance @ (values @ output.T))
    basis, _ = mx.linalg.qr(span, stream=mx.cpu)
    return mx.concatenate([query[:-1], key, values @ basis], axis=1), query[-1:], basis.T


def _response(query, keys, values, scale):
    # Value and Jacobian of softmax attention at one query. Each spatial
    # row contributes to the weighted cross-covariance exactly once.
    probabilities = mx.softmax((query @ keys.T) * scale, axis=-1)
    mean = probabilities @ values
    slope = keys.T @ ((values - mean) * probabilities.T)
    return mean, slope * scale


def _corrected(rows, factors, adaptive):
    """Replace the low-rank response at the mean query through first order."""
    packed, bias, output, offset, scores, values = factors
    width = rows.shape[1]
    scale = width**-0.5
    mean = rows.mean(axis=0, keepdims=True)
    centered = rows - mean
    rank = output.shape[0]
    query_bias = bias[None, :rank]
    if adaptive:
        packed, query_bias, output = _adapt(rows, centered, scores, values, packed[:, rank : 2 * rank], output)

    # Center K and V before the FP16 cast. The constant part cancels
    # between the projected response and its local approximation.
    dq, k, v = mx.split(centered @ packed, 3, axis=-1)
    origin = mx.addmm(query_bias, mean, packed[:, :rank])
    qkv = [t[None, None].astype(mx.float16) for t in (dq + origin, k, v)]
    z = bounded_attention(*qkv, scale)[0, 0].astype(mx.float32)
    projected, slope = _response(origin, k, v, scale)
    nonlinear = z - mx.addmm(projected, dq, slope)

    direction = mx.addmm(scores[-1], mean, scores[:-1])
    shift, covariance = _response(direction, centered, centered, scale)
    full_slope = (scores[:-1] @ covariance) @ values
    full_mean = mx.addmm(offset, mean + shift, values)
    return mx.addmm(mx.addmm(full_mean, centered, full_slope), nonlinear, output)


class PreparedAttention:
    """Build from a frozen encoder or decoder mid_block, never a trainable layer.

    The default mean restoration keeps the original frame mean correction.
    Linear restores the response and slope near the mean query. Adaptive
    also adjusts the score and value subspaces independently per frame.
    """

    def __init__(self, mid, rank: int = 128, *, restoration: str = "mean"):
        if restoration not in ("mean", "linear", "adaptive"):
            raise ValueError("Expected mean, linear or adaptive restoration")
        self._restoration = restoration
        c, source = _parameters(mid)
        if type(rank) is not int or rank not in (64, 96, 128) or rank > c:
            raise ValueError("Expected a supported rank no wider than the original head")
        self._source = source
        self._snapshot = tuple(mx.array(x) for x in source)
        self._width = c
        factors = _project(self._snapshot, c, rank, restoration)
        fingerprint = hashlib.sha256()
        for a in factors:
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite attention projection")
            fingerprint.update(a.tobytes())
        self.cache_id = f"vae-qr2-{restoration}-v1-r{rank}-{fingerprint.hexdigest()}"
        self._factors = tuple(mx.array(np.ascontiguousarray(a)) for a in factors)
        mx.eval(self._factors, self._snapshot)

    def validate(self, mid):
        c, current = _parameters(mid)
        # Reject adapter swaps, reloads and indexed writes to an existing MLX array.
        if (
            c != self._width
            or len(current) != len(self._source)
            or any(a is not b for a, b in zip(current, self._source, strict=True))
            or not mx.all(mx.stack([mx.array_equal(a, b) for a, b in zip(current, self._snapshot, strict=True)])).item()
        ):
            raise ValueError("Stale attention projection. Prepare again after changing weights")

    def __call__(self, x: mx.array) -> mx.array:
        """Project already normalized NHWC frames after validation on the source."""
        if (
            x.ndim != 4
            or not x.size
            or x.shape[-1] != self._width
            or x.dtype not in (mx.float16, mx.float32, mx.bfloat16)
        ):
            raise ValueError("Unexpected image attention input")
        b, h, w, c = x.shape
        if self._restoration != "mean":
            rows = x.reshape(b, h * w, c).astype(mx.float32)
            result = [_corrected(rows[i], self._factors, self._restoration == "adaptive") for i in range(b)]
            return mx.stack(result).reshape(x.shape).astype(x.dtype)
        packed, bias, output, offset, residual = self._factors
        rows = x.reshape(b, 1, h * w, c).astype(mx.float32)
        mean = rows.mean(axis=-2, keepdims=True)
        q, k, v = mx.split(mx.addmm(bias, rows, packed).astype(mx.float16), 3, axis=-1)
        # Scale by the original width, not the rank. Restore the missing value
        # response to the mean of each frame separately to reduce color drift.
        z = bounded_attention(q, k, v, c**-0.5)
        correction = mx.addmm(offset, mean, residual)
        return mx.addmm(correction, z.astype(mx.float32), output).reshape(x.shape).astype(x.dtype)
