"""Opt-in mixed-precision derivatives for a trainer's own differentiated graph.

By default only the large gradient GEMMs use BF16 operands. The separate
M3 attention option rounds Q, K and V during attention, keeping FP32 outputs,
normalization, incoming gradients and accumulators.
An enabled trace must have its own compile cache, as in CompiledAnimaTrainStep.
"""

from __future__ import annotations

from contextvars import ContextVar
from functools import lru_cache

import mlx.core as mx

# Each gradient schedule has its own forward and backward trace and checkpoint recipe.
_M3_FP16_ATTENTION = ContextVar("mflux_m3_fp16_attention", default=False)
_M3_TILES = ContextVar("mflux_m3_training_tiles", default=0)
_SPATIAL_GRID: ContextVar[tuple[int, int] | None] = ContextVar("mflux_spatial_grid", default=None)
_PAIRED_BLOCKS: ContextVar[int | None] = ContextVar("mflux_paired_blocks", default=None)
_ACTIVE: ContextVar[dict[str, int] | None] = ContextVar("mflux_mixed_backward", default=None)


@lru_cache(maxsize=1)
def _m3_device() -> bool:
    # Shapes below were measured on the non-NAX M3 Ultra with MLX 0.32.5.
    return mx.__version__ == "0.32.5" and mx.device_info().get("architecture") == "applegpu_g15d"


def m3_tiles_available() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available() and _m3_device()


def use_m3_tiles() -> bool:
    return _M3_TILES.get() > 0 and m3_tiles_available()


def use_m3_extended() -> bool:
    return _M3_TILES.get() >= 2 and m3_tiles_available()


def use_m3_fp16_attention() -> bool:
    return _M3_FP16_ATTENTION.get() and use_m3_extended()


def use_m3_principal() -> bool:
    return _M3_TILES.get() >= 3 and m3_tiles_available()


def use_m3_compressed(block_index: int | None = None) -> bool:
    """Input-gradient pairing is scoped to a prefix by block identity, including during replay."""
    if _M3_TILES.get() != 4 or not m3_tiles_available():
        return False
    limit = _PAIRED_BLOCKS.get()
    return block_index is None or limit is None or block_index < limit


def spatial_grid() -> tuple[int, int] | None:
    """Image rows and columns for the current spatial VJP, before flattening."""
    return _SPATIAL_GRID.get()


def aligned_m3_length(length: int) -> bool:
    return 1024 <= length <= 4096 and length % 64 == 0


def active() -> bool:
    return _ACTIVE.get() is not None


def record(route: str) -> None:
    """Count eager and traced calls. A cached graph does not run Python dispatch again."""
    routes = _ACTIVE.get()
    if routes is not None:
        routes[route] = routes.get(route, 0) + 1


def gradient_step(
    step, *args, routes: dict[str, int] | None = None, m3_tiles: bool = False, m3_extended: bool = False,
    m3_principal: bool = False, image_grid: tuple[int, int] | None = None, m3_compressed: bool = False,
    paired_blocks: int | None = None, m3_fp16_attention: bool = False,
):
    if type(m3_fp16_attention) is not bool or (m3_fp16_attention and not m3_extended):
        raise ValueError("m3_fp16_attention requires extended M3 tiles and a boolean setting")
    if paired_blocks is not None and (not m3_compressed or type(paired_blocks) is not int or paired_blocks < 1):
        raise ValueError("paired_blocks requires compressed gradients and a positive integer")
    if m3_compressed and image_grid is None:
        raise ValueError("compressed gradients require a spatial image grid")
    if image_grid is not None:
        if not m3_principal:
            raise ValueError("spatial gradients require principal projection kernels")
        if len(image_grid) != 2 or any(type(n) is not int or n <= 0 for n in image_grid):
            raise ValueError("expected a positive height and width for image_grid")
    if m3_principal and not m3_extended:
        raise ValueError("principal gradients require extended M3 kernels")
    if m3_extended and not m3_tiles:
        raise ValueError("extended kernels require M3 tiles")
    level = 3 if m3_principal else 2 if m3_extended else int(m3_tiles)
    tiles = _M3_TILES.set(4 if m3_compressed else level)
    grid = _SPATIAL_GRID.set(image_grid)
    fp16 = _M3_FP16_ATTENTION.set(m3_fp16_attention)
    prefix = _PAIRED_BLOCKS.set(paired_blocks)
    token = _ACTIVE.set({} if routes is None else routes)
    try:
        return step(*args)
    finally:
        _ACTIVE.reset(token)
        _PAIRED_BLOCKS.reset(prefix)
        _M3_FP16_ATTENTION.reset(fp16)
        _SPATIAL_GRID.reset(grid)
        _M3_TILES.reset(tiles)


def attention_group(q, k, v, mask) -> int | None:
    """Limit padded BF16 score storage as for other fitted training kernels."""
    if mask is not None or q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        return None
    batch, heads, queries, dim = q.shape
    if dim != 128 or k.shape[:2] != (batch, heads) or k.shape[-1] != dim or min(queries, k.shape[2]) <= 8:
        return None
    if q.dtype != mx.float32 or k.dtype != mx.float32 or v.dtype != mx.float32:
        return None
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    from .training_attention import backward_group

    return backward_group(q.shape, k.shape)


def verify() -> None:
    """Fail an explicit request at setup if this build cannot run the new VJPs."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        raise RuntimeError("mixed backward requires a Metal GPU")
    _probe()


@lru_cache(maxsize=1)
def _probe() -> None:
    from . import attention, frozen_gemm

    def check(label, ref, got, tolerance):
        if got.shape != ref.shape or got.dtype != ref.dtype:
            raise RuntimeError(f"mixed backward {label} changed shape or dtype")
        error = got.astype(mx.float32) - ref.astype(mx.float32)
        # Check each attention head independently, including the worst element.
        axes = (-2, -1)
        target = ref.astype(mx.float32)
        rel = mx.sqrt(mx.sum(error * error, axis=axes) / mx.sum(target * target, axis=axes))
        peak = mx.max(mx.abs(error), axis=axes) / mx.max(mx.abs(target), axis=axes)
        if not mx.all((rel < tolerance) & (peak < 4 * tolerance)).item():
            raise RuntimeError(f"mixed backward {label} probe failed (relative {mx.max(rel).item():.5g}, "
                               f"peak {mx.max(peak).item():.5g})")

    keys = iter(mx.random.split(mx.random.key(707), 11))

    def sample(shape):
        return mx.random.normal(shape, key=next(keys))

    x = sample((2, 129, 256))
    w = sample((512, 256)).astype(mx.bfloat16)
    g = sample((2, 129, 512))
    for flag in (False, True):
        out, (dx, dw) = mx.vjp(frozen_gemm._linear_fn(mixed=flag), [x, w], [g])
        if not flag:
            ref = out[0], dx, dw
        else:
            check("linear", ref[0], out[0], 1e-6)
            check("dx", ref[1], dx, 0.01)
            check("dw", ref[2], dw, 0.01)

    for n, m in ((129, 67), (1025, 1031)):
        q, k, v, g = [sample((1, 2, length, 128)) for length in (n, m, m, n)]
        scale = 128**-0.5

        def native(a, b, c):
            return mx.fast.scaled_dot_product_attention(a, b, c, scale=scale)

        @mx.compile
        def run(q, k, v, g):
            def fitted(a, b, c):
                return attention.fit_sdpa(a, b, c, scale, backward_heads=1, mixed=True)

            out, grads = mx.vjp(fitted, [q, k, v], [g])
            return [*out, *grads]

        out, grads = mx.vjp(native, [q, k, v], [g])
        actual = run(q, k, v, g)
        for label, expected, got in zip(("out", "dq", "dk", "dv"), [*out, *grads], actual, strict=True):
            check(label, expected, got, 1e-5 if label == "out" else 0.012)


def _check_m3_attention(sample, shapes, *, extended=False):
    from . import attention

    def run(q, k, v, dy):
        scale = 128**-0.5
        out, lse = attention.attention_forward_seq(q, k, v, scale, mixed=True)
        return out, lse, *attention.attention_backward_seq(q, k, v, out, lse, dy, scale)

    # Exercise the actual register allocation, aligned and partial key tiles,
    # and both 16 x 64 gradient orientations. Release each case before the next.
    for length, width in shapes:
        args = (sample((4, 16, length, 128)), sample((4, 16, width, 128)),
                sample((4, width, 16, 128)), sample((4, length, 16, 128)))
        ref = gradient_step(run, *args)
        routes = {}
        got = gradient_step(run, *args, m3_tiles=True, m3_extended=extended, routes=routes)
        if routes != {"attention_register_q": 1, "attention_wide_vjp": 1} or not all(
            mx.array_equal(a, b).item() for a, b in zip(ref, got, strict=True)
        ):
            raise RuntimeError(f"attention mismatch at {length} x {width}")
        del ref, got, args


def verify_m3_tiles() -> None:
    """Check the explicit training recipe before the first optimizer update."""
    if not m3_tiles_available():
        raise RuntimeError("--full-ft-m3-tiles requires an M3 Ultra Metal GPU with MLX 0.32.5")
    try:
        _probe_m3_tiles()
    except Exception as exc:
        raise RuntimeError(f"--full-ft-m3-tiles failed its startup check ({exc})") from exc


@lru_cache(maxsize=1)
def _probe_m3_tiles() -> None:
    from . import attention, frozen_gemm

    if attention._register_sources() is None:
        raise RuntimeError("incompatible Steel attention header or wrapper")
    keys = iter(mx.random.split(mx.random.key(812), 16))

    def sample(shape):
        return mx.random.normal(shape, key=next(keys))

    _check_m3_attention(sample, ((3264, 3264), (3264, 589), (2304, 2304)))
    for k, n in ((8192, 2048), (2048, 8192)):
        x, dy = sample((13056, k)), sample((13056, n))
        w = mx.zeros((n, k), dtype=mx.bfloat16)
        routes = {}
        _, (_, dw) = gradient_step(mx.vjp, frozen_gemm._linear_fn(mixed=True), [x, w], [dy], routes=routes, m3_tiles=True)
        ref = dy.astype(mx.bfloat16).T @ x.astype(mx.bfloat16)
        if routes != {"projection_tiled_dw": 1} or not mx.array_equal(dw, ref).item():
            raise RuntimeError(f"projection gradient mismatch at {k} x {n}")
        del ref, dw, x, dy, w, _


def verify_m3_extended() -> None:
    """Fail before any updates if the full-training paths cannot run on this Metal build."""
    if not m3_tiles_available():
        raise RuntimeError("full-ft-m3-extended requires an M3 Ultra Metal GPU with MLX 0.32.5")
    try:
        _probe_m3_extended()
    except Exception as exc:
        raise RuntimeError(f"full-ft-m3-extended failed its startup check ({exc})") from exc


@lru_cache(maxsize=1)
def _probe_m3_extended() -> None:
    from . import norm_act
    from .qk_norm_rope import qk_norm_rope

    keys = iter(mx.random.split(mx.random.key(458), 40))

    def sample(shape):
        return mx.random.normal(shape, key=next(keys))

    def check(op, inputs, grads, expected, *, norm_weights=False):
        def run():
            outputs, derivatives = mx.vjp(op, inputs, grads)
            return [*outputs, *derivatives]

        routes = {}
        ref = gradient_step(run, m3_tiles=True)
        got = gradient_step(run, m3_tiles=True, m3_extended=True, routes=routes)
        if any(routes.get(k) != n for k, n in expected.items()):
            raise RuntimeError(f"unexpected projection or reduction dispatch {routes}")
        for i, (a, b) in enumerate(zip(ref, got, strict=True)):
            if norm_weights and i >= 4:
                # Only the two learned RMS scales have a different reduction tree.
                error = mx.sum((a - b) ** 2)
                ok = (error <= 4e-8 * mx.sum(a ** 2)).item()
            else:
                ok = mx.array_equal(a, b).item()
            if not ok:
                raise RuntimeError(f"result {i} mismatch in {op.__name__}")

    def mlp(x, shift, scale, up, down):
        out = norm_act.replay_mlp(x, shift, scale, 1e-6, up, down)
        if out is not None:
            return out
        hidden = norm_act.checkpointed_prenorm_linear(x, shift, scale, up)
        return norm_act.checkpointed_gelu_linear(hidden, down)

    shape = (4, 1024, 2048)
    x, dy = sample(shape), sample(shape) * 1e-6
    up, down = [(sample(s) * s[1] ** -0.5).astype(mx.bfloat16) for s in ((8192, 2048), (2048, 8192))]
    check(mlp, [x, sample((4, 1, 2048)), sample((4, 1, 2048)), up, down], [dy],
          {"block_replay": 1, "projection_tw": 2, "projection_direct_dw": 2})
    del up, down
    for width in (2048, 6144, 8192):
        weight = (sample((width, 2048)) * 2048**-0.5).astype(mx.bfloat16)
        check(norm_act.checkpointed_prenorm_linear, [x, sample((4, 1, 2048)), sample((4, 1, 2048)), weight],
              [sample((4, 1024, width)) * 1e-6], {"norm_replay": 1, "projection_tw": 1})
        del weight
    table = sample((1024, 64, 2, 2))

    def norm(q, k, wq, wk):
        return qk_norm_rope(q, k, wq, wk, table, heads=16, eps=1e-6, rope_layout="anima")

    check(norm, [x, sample(shape), sample((128,)), sample((128,))],
          [sample((4, 16, 1024, 128)), sample((4, 16, 1024, 128))],
          {"qk_joint_anima": 1}, norm_weights=True)

    def cross(q, k, wq, wk):
        return qk_norm_rope(q, k, wq, wk, None, heads=16, eps=1e-6, rope_layout="none")

    check(cross, [x, sample((4, 589, 2048)), sample((128,)), sample((128,))],
          [sample((4, 16, 1024, 128)), sample((4, 16, 589, 128))],
          {"qk_joint_none": 1}, norm_weights=True)
    _check_m3_attention(sample, ((3072, 3072), (4096, 703)), extended=True)


def verify_m3_principal(*, spatial: bool = False) -> None:
    if not m3_tiles_available():
        raise RuntimeError("full-ft-m3-principal requires an M3 Ultra Metal GPU with MLX 0.32.5")
    try:
        _probe_m3_principal()
        if spatial:
            _probe_spatial()
    except Exception as exc:
        raise RuntimeError(f"full-ft-m3-principal failed its startup check ({exc})") from exc


@lru_cache(maxsize=1)
def _probe_m3_principal() -> None:
    from . import norm_act, ordered_embedding, principal_pair

    keys = iter(mx.random.split(mx.random.key(8921), 8))

    def sample(shape):
        return mx.random.normal(shape, key=next(keys))

    # A stronger first row on orthogonal coordinates must survive a rank-one projection.
    for k, n in ((2048, 2048), (2048, 6144), (2048, 8192), (8192, 2048)):
        def basis(width):
            pair = mx.eye(2, width, dtype=mx.bfloat16)
            return mx.stack([pair[0] * 2, pair[1], mx.zeros_like(pair[0]), pair[1]])[None]

        a, b = principal_pair.operands(basis(k), basis(n))
        if not mx.array_equal(b[:, :2].T @ a[:, :2], mx.diag(mx.array([4, 1], dtype=mx.bfloat16))).item():
            raise RuntimeError(f"incorrect paired projection at {k} x {n}")

    ids = mx.array([1, 3, 1, 1, 3], dtype=mx.int32)
    embedding = ordered_embedding._reduce(ids, mx.ones((5, 1024)), (32128, 1024))
    if not mx.array_equal(embedding[:4, 0], mx.array([0., 3., 0., 2.])).item():
        raise RuntimeError("ordered embedding reduction failed")

    shape = (4, 1024, 2048)
    dy = sample(shape) * 1e-6
    args = [sample(shape), sample((4, 1, 2048)), sample((4, 1, 2048))]
    args += [(sample(s) * s[1] ** -0.5).astype(mx.bfloat16) for s in ((8192, 2048), (2048, 8192))]

    def run():
        y, grads = mx.vjp(lambda x, s, b, u, d: norm_act.replay_mlp(x, s, b, 1e-6, u, d), args, [dy])
        return [*y, *grads]

    routes = {}
    dense = gradient_step(run, m3_tiles=True, m3_extended=True)
    paired = gradient_step(run, routes=routes, m3_tiles=True, m3_extended=True, m3_principal=True)
    if routes.get("principal_mlp") != 2 or routes.get("joint_mlp") != 1:
        raise RuntimeError(f"unexpected principal projection dispatch {routes}")
    for a, b in zip(dense[:4], paired[:4], strict=True):
        if not mx.array_equal(a, b).item():
            raise RuntimeError("paired derivative changed the forward or input gradient")
    for dw in paired[4:]:
        if not (mx.all(mx.isfinite(dw)) & mx.any(dw != 0)).item():
            raise RuntimeError("invalid weight gradient")


@lru_cache(maxsize=1)
def _probe_spatial() -> None:
    """Compare the fused VJP operands to two separate reductions on each patch orientation."""
    from . import principal_pair, spatial_projection

    for i, (height, width, k, n) in enumerate(
        ((4, 6, 2048, 2048), (3, 8, 2048, 6144), (8, 3, 2048, 8192), (4, 4, 8192, 2048))
    ):
        def sample(size, seed):
            return mx.random.normal((4, height, width, size), key=mx.random.key(seed)).astype(mx.bfloat16)

        x, h = sample(k, 5752 + i), sample(n, 5952 + i)

        def groups(v):
            if height % 2:
                return v.reshape(-1, 4, v.shape[-1])
            if width % 2:
                return v.reshape(4, height // 4, 4, width, -1).swapaxes(2, 3).reshape(-1, 4, v.shape[-1])
            return v.reshape(4, height // 2, 2, width // 2, 2, -1).swapaxes(2, 3).reshape(-1, 4, v.shape[-1])

        a, b = principal_pair.operands(groups(x), groups(h))
        expected = principal_pair.operands(a.reshape(-1, 2, k), b.reshape(-1, 2, n))
        got = spatial_projection.operands(x, h, (height, width))
        if not all(mx.array_equal(u, v).item() for u, v in zip(got, expected, strict=True)):
            raise RuntimeError(f"full-ft-m3-spatial projection failed at {height} x {width}, {k} x {n}")


def verify_m3_compressed() -> None:
    if not m3_tiles_available():
        raise RuntimeError("full-ft-m3-compressed requires an M3 Ultra Metal GPU with MLX 0.32.5")
    try:
        _probe_compressed()
    except Exception as exc:
        raise RuntimeError(f"full-ft-m3-compressed failed its startup check ({exc})") from exc


@lru_cache(maxsize=1)
def _probe_compressed() -> None:
    from . import attention, gelu_projection, paired_gradient, query_gradient

    # Identical neighboring derivatives lie in the rank-one subspace. The
    # projected matmuls should reproduce the original result exactly here.
    dy = mx.ones((1, 64, 2048), dtype=mx.bfloat16)
    down = mx.full((2048, 8192), 1.0 / 2048, dtype=mx.bfloat16)
    hidden = mx.zeros((1, 64, 8192))
    dh, act = gelu_projection.project(dy, down, hidden, pair_grid=(64, 1))
    dx = paired_gradient.input_gradient(dh, down.T, (64, 1))
    if not (mx.all(dh == 0.5) & mx.all(act == 0) & mx.all(dx == 2)).item():
        raise RuntimeError("incorrect paired MLP gradient")

    # Uniform attention with a zero incoming row in every other position
    # makes the paired derivative exact despite removing half the rows.
    q = mx.zeros((4, 16, 1024, 128))
    values = mx.ones_like(q)
    grad = mx.broadcast_to(2.0 * (mx.arange(1024) % 2)[None, None, :, None], q.shape)

    def run(spec):
        def fitted(x, y, v):
            return attention.fit_sdpa(x, y, v, 128**-0.5, mixed=True, query_reduction=spec)

        return mx.vjp(fitted, [q, q, values], [grad])

    spec = query_gradient.Reduction((32, 32), paired=True)
    routes = {}
    (y,), (dq, dk, dv) = gradient_step(
        run, spec, routes=routes, m3_tiles=True, m3_extended=True, m3_principal=True,
        image_grid=spec.grid, m3_compressed=True,
    )
    if routes.get("query_pairs") != 1 or not (
        mx.all(y == 1) & mx.all(dq == 0) & mx.all(dk == 0) & mx.all(mx.abs(dv - 1) < 0.005)
    ).item():
        raise RuntimeError("incorrect reduced attention gradient")

def verify_m3_fp16_attention() -> None:
    """Check the two mixed-dtype Metal kernels before creating a train step."""
    if not m3_tiles_available():
        raise RuntimeError("full-ft-m3-fp16-attention requires an M3 Ultra Metal GPU with MLX 0.32.5")
    try:
        _probe_fp16_attention()
    except Exception as exc:
        raise RuntimeError(f"full-ft-m3-fp16-attention failed its startup check ({exc})") from exc


@lru_cache(maxsize=1)
def _probe_fp16_attention() -> None:
    from . import attention

    # Exercise the partial key tile and gradients too small for a half input.
    # Fixed keys leave the training RNG untouched.
    keys = mx.random.split(mx.random.key(343), 4)
    q, k, v, grad = [
        mx.random.normal((4, 16, n, 128), key=key)
        for n, key in zip((1024, 589, 589, 1024), keys, strict=True)
    ]
    grad = grad * 2.0**-29

    def run():
        def fitted(x, y, z):
            return attention.fit_sdpa(x, y, z, 128**-0.5, mixed=True)

        (out,), grads = mx.vjp(fitted, [q, k, v], [grad])
        return (out, *grads)

    routes = {}
    args = {"m3_tiles": True, "m3_extended": True}
    ref = gradient_step(run, **args)
    test = gradient_step(run, routes=routes, m3_fp16_attention=True, **args)
    if routes.get("attention_fp16_qkv") != 1 or routes.get("attention_fp16_scores") != 1:
        raise RuntimeError("missing FP16 attention dispatch")
    for name, a, b, limit in zip(("output", "dQ", "dK", "dV"), ref, test, (0.002, 0.015, 0.015, 0.015), strict=True):
        if a.shape != b.shape or b.dtype != mx.float32:
            raise RuntimeError(f"incorrect {name} shape or dtype")
        err = mx.sum((a - b) ** 2, axis=(-2, -1))
        base = mx.sum(a**2, axis=(-2, -1))
        if not mx.all(err < (limit * limit) * base).item():
            raise RuntimeError(f"incorrect FP16 attention {name}")
