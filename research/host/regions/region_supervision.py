"""Regional supervision for the native MLX trainers (MOSS-Image, Anima).

Reviewed datasets and adjacent regions.jsonl files are discovered automatically.

1. **Positive spatial loss.** A per-pixel weight map scales the flow-matching squared error: 1 neutral, 0 ignore,
   above 1 emphasize. The loss stays the mean over every latent element, so an all-ones map is the plain loss and a
   zeroed area simply is not supervised (the rest keeps its per-pixel strength). Every ``reject`` mask is also
   removed from this term (``weight * prod(1 - reject)``), whatever the map says.

2. **Localized unpaired preference ("Method C").** Each ``prefer`` / ``reject`` mask of an image is one unpaired
   preference over a region of that image. Inside region ``k`` with fractional coverage ``m``::

       E_model = sum(m * (pred - target)^2) / sum(m)        E_ref = same with the frozen base's prediction
       delta   = log(E_model + eps) - log(E_ref + eps)

   Under a Gaussian whose variance is fitted to the region's own error, ``-delta / 2`` is the model's per-element
   log-likelihood ratio against the reference, so ``delta`` is scale-free across timesteps and resolutions. The term
   is the logistic (Diffusion-DPO / KTO style, one-sided because unpaired) loss::

       prefer: softplus( beta * delta) - log 2     (pull the model's error in the region below the reference's)
       reject: softplus(-beta * delta) - log 2     (push it above the reference's)

   It is zero when the model equals the reference (an untrained LoRA with zero-initialised B), its gradient with
   respect to ``delta`` is bounded by ``beta``, and the reject side saturates: once the model is clearly worse than
   the base at reproducing the rejected content (``delta`` a few multiples of ``1 / beta``) the gradient vanishes,
   so it cannot run away the way a negated MSE does (that grows without bound by scaling the prediction up). Each
   region's term is weighted by its area fraction, so a pixel of preference counts about as much as a pixel of
   supervision, and the whole term by ``preference_weight``.

   The reference is the frozen base model: the same forward with every LoRA up-projection (``lora_B``) swapped for
   constant zeros, under ``mx.stop_gradient``, inside the same loss function (so the compiled step traces both, and
   resume needs no reference state). Runs whose trainable parameters are anything but LoRA A/B refuse it.

Sidecar contract (agreed with the dataset owner, 2026-12-19): JSONL rows
``{"image": "images/x.png", "sha256": "<prepared image bytes>", "weights": "maps/x.weights.npy" | null,
"preferences": [{"mask": "maps/x.0.npy", "label": "prefer" | "reject", "concept": "signature"}], ...}``.
``image`` resolves against the JSONL's directory (or ``image_root``), map paths against the JSONL's directory and may
not escape it. Arrays are float32 C-order 2-D ``(H, W)`` at the prepared image's own size; weights finite and >= 0,
masks fractional coverage in [0, 1] with nonzero support. Anything malformed is a hard error, never a skip; an image
the sidecar names that the run does not train on is an error unless ``allow_unmatched``. Unlisted images train as
before. Extra row keys (``source_sha256``, ``provenance``, ...) are carried, not interpreted.

Geometry: each trainer's resize/crop/pad is replayed exactly as a source rectangle mapped onto a destination
rectangle, and the map is area-integrated onto the 8-pixel latent grid (exact box integration with fractional pixel
coverage; the images themselves use Lanczos, so map edges are an area average, not a Lanczos kernel). Padding is
neutral weight 1 (the plain loss trains it) and no preference. MOSS packs each 2x2 block of 8-pixel latents into
one 16-pixel token (channel ``c * 4 + dy * 2 + dx``), so its maps keep the 2x2 sub-positions as their own axis.

Field rules (``variant_id`` starting ``rf1:``, see ``parse_field_rule``): a caption variant names which part of the
reviewed map it supervises. Every rf1 map has weight 0 on padding and is gated by its ``exclude`` boxes. ``base``
keeps the row's map and preferences, minus the positives (and their >1 boost) of disabled SUBJECT/ACTION fields.
The field-only modes supervise ``min(1, effective_weights)`` inside their support with no preference term:
subject/action = union of the reviewed positive masks of that field, context = the complement of the subject union,
global = everywhere allowed, boxes = union of normalized rectangles. A malformed rule, a missing row or a missing
support mask is a hard error; a support the crop removes is an all-zero map, never the plain loss.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn

VAE_SCALE = 8  # both trainers' VAEs downsample by 8
LABELS = {"prefer": 1.0, "reject": -1.0}
MAX_REGIONS = 8
REGION_SLOTS = (1, 2, 4, 8)  # regions are padded to one of these so the compiled step sees few shapes
LOG2 = math.log(2.0)
DEFAULT_BETA = 2.0
DEFAULT_PREFERENCE_WEIGHT = 0.1
DEFAULT_EPS = 1e-6
NORMALIZE_MODES = ("canvas", "coverage")
DEFAULT_MAX_BOOST = 16.0
SCHEMA = "region-supervision-v1"


class RegionSidecarError(ValueError):
    pass


# -- sidecar ------------------------------------------------------------------------------------------------------
def _sha256_bytes(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_join(root: Path, relative: Any, *, what: str, line: int) -> Path:
    if not isinstance(relative, str) or not relative:
        raise RegionSidecarError(f"line {line}: {what} must be a non-empty relative path string, got {relative!r}")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise RegionSidecarError(f"line {line}: {what} {relative!r} must be relative and stay inside {root}")
    resolved = (root / candidate).resolve()
    if resolved != root and root not in resolved.parents:
        raise RegionSidecarError(f"line {line}: {what} {relative!r} escapes {root} (symlink?)")
    return resolved


def read_verified_array(
    path: Path, *, what: str, line: int, expected_sha256: str | None = None
) -> tuple[np.ndarray, str]:
    """(array, sha256 of the file bytes), read once from one byte string so the hash and the array cannot disagree.

    With ``expected_sha256`` (every read after admission) a file that changed since the sidecar was admitted is a hard
    error, so a rerun or an edited map can never silently change a run in flight."""
    if not path.is_file():
        raise RegionSidecarError(f"line {line}: {what} {path} does not exist")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise RegionSidecarError(
            f"line {line}: {what} {path} changed after the sidecar was admitted (sha256 {digest} != {expected_sha256}); "
            "restart the run so the change becomes part of its identity"
        )
    try:
        array = np.load(io.BytesIO(data), allow_pickle=False)
    except Exception as exc:  # noqa: BLE001 - any unreadable/pickled array is a hard sidecar error
        raise RegionSidecarError(f"line {line}: {what} {path} is not a plain .npy array: {exc}") from exc
    if not isinstance(array, np.ndarray) or array.dtype != np.float32 or array.ndim != 2:
        raise RegionSidecarError(
            f"line {line}: {what} {path} must be a float32 2-D (H, W) array, got "
            f"{getattr(array, 'dtype', type(array))} {getattr(array, 'shape', '')}"
        )
    if not np.all(np.isfinite(array)):
        raise RegionSidecarError(f"line {line}: {what} {path} has non-finite values")
    return np.ascontiguousarray(array), digest


def pixel_sha256(path: Path) -> str:
    """The dataset owner's encoder-independent image digest: sha256 of ``str(shape)`` + the decoded RGB bytes."""
    from PIL import Image

    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
    return hashlib.sha256(f"{pixels.shape}".encode() + pixels.tobytes()).hexdigest()


def _image_size(path: Path) -> tuple[int, int]:
    """(width, height) of the stored pixels; an EXIF orientation flag is refused (MOSS applies it, Anima does not)."""
    from PIL import Image

    with Image.open(path) as image:
        orientation = image.getexif().get(0x0112, 1)
        if orientation not in (None, 1):
            raise RegionSidecarError(
                f"{path}: EXIF orientation {orientation}; prepared images must be stored upright (bake the rotation)"
            )
        return int(image.width), int(image.height)


@dataclass(frozen=True)
class RegionPreference:
    """A prefer/reject mask, by reference: the path and the digest admitted, never the array (read on use)."""

    mask_path: Path
    mask_sha256: str
    sign: float  # +1 prefer, -1 reject
    concept: str

    def load(self, line: int) -> np.ndarray:
        return read_verified_array(self.mask_path, what="mask", line=line, expected_sha256=self.mask_sha256)[0]


@dataclass(frozen=True)
class RegionEntry:
    """One admitted row: paths, digests and sizes only, so a sidecar of any length costs a few hundred bytes a row."""

    image_path: Path
    image_key: str
    sha256: str
    size: tuple[int, int]  # (width, height) of the prepared image
    weights_path: Path | None  # None = neutral
    weights_sha256: str | None
    preferences: tuple[RegionPreference, ...]
    line: int
    matched_by: str = "sha256"  # or "pixel_sha256" (a re-encoded copy with the same pixels)

    def load_weights(self) -> np.ndarray:
        width, height = self.size
        if self.weights_path is None:
            return np.ones((height, width), dtype=np.float32)
        return read_verified_array(self.weights_path, what="weights", line=self.line, expected_sha256=self.weights_sha256)[0]  # fmt: off

    def load_masks(self) -> list[np.ndarray]:
        return [preference.load(self.line) for preference in self.preferences]

    def effective_weights(self, masks: list[np.ndarray] | None = None) -> np.ndarray:
        """The supervised map: the row's weights (or ones) capped at ``1 - union(reject coverage)``.

        A ceiling, not a product, so it is idempotent: weights an exporter already reduced (or zeroed) over a reject mask
        are not reduced a second time, a fully rejected pixel is always 0, and a partly rejected one is never emphasized."""
        weights = self.load_weights()
        masks = self.load_masks() if masks is None else masks
        keep = None
        for preference, mask in zip(self.preferences, masks):
            if preference.sign < 0:
                if keep is None:
                    keep = 1.0 - mask
                else:
                    keep *= 1.0 - mask
        if keep is not None:
            # load_weights returns a fresh array. Preserve boosts outside the reject union.
            np.minimum(weights, keep, out=weights, where=keep < 1.0)
        return weights

    @property
    def has_preferences(self) -> bool:
        return bool(self.preferences)


@dataclass
class RegionSidecar:
    path: Path
    image_root: Path
    entries: dict[Path, RegionEntry]
    sha256: str  # of the JSONL and every referenced array, in order
    file_digests: dict[str, str] = field(default_factory=dict)
    require_coverage: bool = False

    @classmethod
    def load(
        cls, path: str | Path, *, image_root: str | Path | None = None, verify_images: bool = True
    ) -> RegionSidecar:
        """Admit every row: each array is read, validated and hashed once, then dropped; only paths, digests and sizes
        stay resident. At most eight rows decode at once. The resume digest always follows file order."""
        sidecar = Path(path).expanduser().resolve()
        if not sidecar.is_file():
            raise RegionSidecarError(f"region sidecar {sidecar} does not exist")
        base = sidecar.parent
        root = Path(image_root).expanduser().resolve() if image_root else base
        overall = hashlib.sha256()
        overall.update(SCHEMA.encode())
        raw_bytes = sidecar.read_bytes()
        overall.update(hashlib.sha256(raw_bytes).hexdigest().encode())
        file_digests: dict[str, str] = {sidecar.name: hashlib.sha256(raw_bytes).hexdigest()}
        entries: dict[Path, RegionEntry] = {}

        def read_entry(item: tuple[int, str]) -> RegionEntry:
            line_number, text = item
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise RegionSidecarError(f"line {line_number}: not JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise RegionSidecarError(f"line {line_number}: a row must be a JSON object")
            image_path = _safe_join(root, row.get("image"), what="image", line=line_number)
            if not image_path.is_file():
                raise RegionSidecarError(f"line {line_number}: image {image_path} does not exist")
            expected = row.get("sha256")
            if not isinstance(expected, str) or len(expected) != 64:
                raise RegionSidecarError(f"line {line_number}: sha256 must be a 64-character hex digest")
            matched_by = "sha256"
            if verify_images:
                actual = _sha256_bytes(image_path)
                if actual != expected.lower():
                    pixels = row.get("pixel_sha256")
                    if isinstance(pixels, str) and pixel_sha256(image_path) == pixels.lower():
                        matched_by = "pixel_sha256"  # the same pixels re-encoded (another PNG encoder, the pod copy)
                    else:
                        raise RegionSidecarError(
                            f"line {line_number}: {image_path} hashes to {actual}, the sidecar says {expected}"
                            + (" and its pixels do not match pixel_sha256" if pixels else "")
                            + ": the image changed after its maps were made"
                        )
            width, height = _image_size(image_path)
            weights_path = weights_sha = None
            if row.get("weights") is not None:
                weights_path = _safe_join(base, row["weights"], what="weights", line=line_number)
                weights, weights_sha = read_verified_array(weights_path, what="weights", line=line_number)
                if np.any(weights < 0):
                    raise RegionSidecarError(f"line {line_number}: weights {weights_path} has negative values")
                if weights.shape != (height, width):
                    raise RegionSidecarError(
                        f"line {line_number}: weights {weights.shape} != image (H, W) {(height, width)} for {image_path}"
                    )
                del weights
            preferences_raw = row.get("preferences", [])
            if not isinstance(preferences_raw, list):
                raise RegionSidecarError(f"line {line_number}: preferences must be a list")
            if len(preferences_raw) > MAX_REGIONS:
                raise RegionSidecarError(f"line {line_number}: {len(preferences_raw)} preferences; at most {MAX_REGIONS}")  # fmt: off
            preferences = []
            for index, preference in enumerate(preferences_raw):
                if not isinstance(preference, dict):
                    raise RegionSidecarError(f"line {line_number}: preference {index} must be an object")
                label = preference.get("label")
                if label not in LABELS:
                    raise RegionSidecarError(
                        f"line {line_number}: preference {index} label {label!r}; must be 'prefer' or 'reject' "
                        "(unlabelled regions are never treated as either)"
                    )
                mask_path = _safe_join(base, preference.get("mask"), what=f"preference {index} mask", line=line_number)
                mask, mask_sha = read_verified_array(mask_path, what=f"preference {index} mask", line=line_number)
                if mask.shape != (height, width):
                    raise RegionSidecarError(f"line {line_number}: mask {mask.shape} != image (H, W) {(height, width)}")
                if np.any(mask < 0) or np.any(mask > 1):
                    raise RegionSidecarError(f"line {line_number}: mask {mask_path} must be coverage in [0, 1]")
                if not np.any(mask > 0):
                    raise RegionSidecarError(f"line {line_number}: mask {mask_path} is empty (no support)")
                del mask
                preferences.append(
                    RegionPreference(
                        mask_path=mask_path,
                        mask_sha256=mask_sha,
                        sign=LABELS[label],
                        concept=str(preference.get("concept", "")),
                    )  # fmt: off
                )
            if weights_path is None and not preferences:
                raise RegionSidecarError(f"line {line_number}: row has neither weights nor preferences")
            return RegionEntry(
                image_path=image_path,
                image_key=str(row["image"]),
                sha256=expected.lower(),
                size=(width, height),
                weights_path=weights_path,
                weights_sha256=weights_sha,
                preferences=tuple(preferences),
                line=line_number,
                matched_by=matched_by,
            )

        def record(entry: RegionEntry) -> None:
            image_path = entry.image_path
            if image_path in entries:
                raise RegionSidecarError(f"line {entry.line}: image {entry.image_key!r} already listed on line {entries[image_path].line}")  # fmt: off
            entries[image_path] = entry
            digests = [(p.mask_path, p.mask_sha256) for p in entry.preferences]
            if entry.weights_path is not None:
                digests.insert(0, (entry.weights_path, entry.weights_sha256))
            for array_path, digest in digests:
                rel = str(array_path.relative_to(base))
                if file_digests.setdefault(rel, digest) != digest:
                    raise RegionSidecarError(f"{array_path} changed during regional admission")
                overall.update(digest.encode())

        # PNG EXIF checks can decode the entire image. Bound both the concurrent
        # decodes and the number of queued rows, including on Python before 3.14.
        lines = raw_bytes.decode("utf-8").splitlines()
        if len(lines) < 32:
            for row in enumerate(lines, start=1):
                if row[1].strip():
                    record(read_entry(row))
        else:
            with ThreadPoolExecutor(max_workers=8) as readers:
                for start in range(0, len(lines), 256):
                    rows = enumerate(lines[start : start + 256], start=start + 1)
                    for entry in readers.map(read_entry, (item for item in rows if item[1].strip())):
                        record(entry)
        if not entries:
            raise RegionSidecarError(f"region sidecar {sidecar} has no rows")
        return cls(
            path=sidecar, image_root=root, entries=entries, sha256=overall.hexdigest(), file_digests=file_digests
        )

    def lookup(self, image_path: str | Path) -> RegionEntry | None:
        return self.entries.get(Path(image_path).expanduser().resolve())

    def match(self, train_paths: list[str], validation_paths: list[str], *, allow_unmatched: bool) -> dict[str, Any]:
        """Which sidecar rows the run trains on. An unmatched row is an error unless ``allow_unmatched``."""
        train = {Path(p).expanduser().resolve() for p in set(train_paths)}
        validation = {Path(p).expanduser().resolve() for p in set(validation_paths)}
        if self.require_coverage:
            missing = (train | validation) - self.entries.keys()
            if missing:
                raise RegionSidecarError(f"{len(missing)} image(s) without reviewed regional supervision")
        in_train = [entry for path, entry in self.entries.items() if path in train]
        in_validation = [entry for path, entry in self.entries.items() if path in validation and path not in train]
        unmatched = [entry for path, entry in self.entries.items() if path not in train and path not in validation]
        if unmatched and not allow_unmatched:
            names = ", ".join(entry.image_key for entry in unmatched[:5])
            raise RegionSidecarError(
                f"{len(unmatched)} sidecar row(s) name images this run does not train on ({names}...); fix the "
                "dataset/sidecar pairing or pass --region-allow-unmatched to accept losing them"
            )
        return {
            "rows": len(self.entries),
            "train_rows": len(in_train),
            "validation_rows_unused": len(in_validation),
            "unmatched_rows": len(unmatched),
            "unmatched_images": [entry.image_key for entry in unmatched],
            "train_rows_with_preferences": sum(entry.has_preferences for entry in in_train),
            "train_prefer_regions": sum(p.sign > 0 for entry in in_train for p in entry.preferences),
            "train_reject_regions": sum(p.sign < 0 for entry in in_train for p in entry.preferences),
            "matched_by_pixel_sha256": sum(entry.matched_by == "pixel_sha256" for entry in self.entries.values()),
        }


# -- geometry -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Placement:
    """Source rectangle (x0, y0, x1, y1) in source pixels drawn onto destination rectangle (u0, v0, u1, v1) of an
    output of ``out_size`` (width, height); output outside the destination rectangle is padding."""

    src: tuple[float, float, float, float]
    dst: tuple[float, float, float, float]
    out_size: tuple[int, int]


def placement_crop_resize(
    src_size: tuple[int, int], box: tuple[int, int, int, int], out_size: tuple[int, int]
) -> Placement:
    """Crop ``box`` (PIL left, top, right, bottom) then resize to ``out_size``."""
    return Placement(src=tuple(float(v) for v in box), dst=(0.0, 0.0, float(out_size[0]), float(out_size[1])), out_size=out_size)  # fmt: off


def placement_resize_crop(
    src_size: tuple[int, int], resized: tuple[int, int], box: tuple[int, int, int, int]
) -> Placement:
    """Resize the whole image to ``resized`` then crop ``box`` (in resized pixels); the output is the box."""
    sx, sy = src_size[0] / resized[0], src_size[1] / resized[1]
    left, top, right, bottom = box
    return Placement(
        src=(left * sx, top * sy, right * sx, bottom * sy),
        dst=(0.0, 0.0, float(right - left), float(bottom - top)),
        out_size=(right - left, bottom - top),
    )


def placement_pad(src_size: tuple[int, int], resized: tuple[int, int], out_size: tuple[int, int]) -> Placement:
    """Resize the whole image to ``resized`` and paste it centred (floor offsets) on an ``out_size`` canvas."""
    left = (out_size[0] - resized[0]) // 2
    top = (out_size[1] - resized[1]) // 2
    return Placement(
        src=(0.0, 0.0, float(src_size[0]), float(src_size[1])),
        dst=(float(left), float(top), float(left + resized[0]), float(top + resized[1])),
        out_size=out_size,
    )


def _axis_matrix(n_src: int, src: tuple[float, float], dst: tuple[float, float], n_out: int, cell: float) -> tuple[np.ndarray, np.ndarray]:  # fmt: off
    """(A, inside): A[c, j] = the fraction of output cell c covered by source pixel j; inside[c] = the fraction of
    cell c inside the destination interval. Exact box integration, float64."""
    matrix = np.zeros((n_out, n_src), dtype=np.float64)
    inside = np.zeros(n_out, dtype=np.float64)
    s0, s1 = src
    d0, d1 = dst
    scale = (s1 - s0) / (d1 - d0)
    for c in range(n_out):
        a, b = max(c * cell, d0), min((c + 1) * cell, d1)
        if b <= a:
            continue
        inside[c] = (b - a) / cell
        x0, x1 = s0 + (a - d0) * scale, s0 + (b - d0) * scale
        j0, j1 = max(int(math.floor(x0)), 0), min(int(math.ceil(x1)), n_src)
        for j in range(j0, j1):
            overlap = min(j + 1, x1) - max(j, x0)
            if overlap > 0:
                matrix[c, j] = overlap / (x1 - x0) * inside[c]
    return matrix, inside


def to_latent_grid(values: np.ndarray, placement: Placement, *, pad_value: float, cell: int = VAE_SCALE) -> np.ndarray:
    """Area-integrate a source-resolution (H, W) map onto the (out_h / cell, out_w / cell) latent grid."""
    height, width = values.shape
    out_w, out_h = placement.out_size
    if out_w % cell or out_h % cell:
        raise ValueError(f"output {out_w}x{out_h} is not a multiple of the {cell}px latent cell")
    if (
        cell == VAE_SCALE
        and (width, height) == placement.out_size
        and placement.src == placement.dst == (0, 0, width, height)
    ):
        # Each native cell covers exactly 8×8 pixels. Reduce vertically first, as in the area matrices below.
        columns = values.reshape(height // cell, cell, width).sum(axis=1, dtype=np.float64)
        totals = columns.reshape(height // cell, width // cell, cell).sum(axis=2)
        return (totals / (cell * cell)).astype(np.float32)
    ay, fy = _axis_matrix(height, (placement.src[1], placement.src[3]), (placement.dst[1], placement.dst[3]), out_h // cell, cell)  # fmt: off
    ax, fx = _axis_matrix(width, (placement.src[0], placement.src[2]), (placement.dst[0], placement.dst[2]), out_w // cell, cell)  # fmt: off
    grid = ay @ values.astype(np.float64) @ ax.T + pad_value * (1.0 - np.outer(fy, fx))
    return grid.astype(np.float32)


def pack_2x2(grid: np.ndarray) -> np.ndarray:
    """(..., H8, W8) -> (..., 4, H8/2, W8/2), sub-position dy * 2 + dx: MOSS's patchify order per channel."""
    *lead, h, w = grid.shape
    x = grid.reshape(*lead, h // 2, 2, w // 2, 2)
    x = np.moveaxis(x, (-3, -1), (-4, -3))  # (..., 2(dy), 2(dx), h/2, w/2)
    return x.reshape(*lead, 4, h // 2, w // 2)


# -- per-sample tensors -------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RegionTensors:
    """One sample's maps on the trainer's loss layout ``(P, h, w)`` (P = 4 packed sub-positions for MOSS, 1 for Anima).

    ``weight``: (P, h, w) supervised weight. ``masks``: (K, P, h, w) padded to a slot size. ``signs``: (K,) with 0 for
    padding. ``masks`` is None when the image has no preferences (no reference forward is run)."""

    weight: np.ndarray
    masks: np.ndarray | None
    signs: np.ndarray | None
    regions: int
    boost: float = 1.0  # the coverage normalization applied to ``weight`` (1 under "canvas")


def region_tensors(
    entry: RegionEntry,
    placement: Placement,
    *,
    packed: bool,
    normalize: str = "canvas",
    max_boost: float = DEFAULT_MAX_BOOST,
    preferences: bool = True,
) -> RegionTensors:
    """``normalize``: "canvas" keeps the loss a mean over the whole latent (an all-ones map is the plain loss, padding is
    neutral 1). "coverage" divides by the supervised fraction instead (latent cells with weight > 0, padding 0), capped
    at ``max_boost``: a thin subject (a sword at 5.6% of the canvas) keeps the per-image strength of a full image instead
    of losing 94% of it, and the padding of a contain-fit image is not trained."""
    masks_full = entry.load_masks()  # read on use, re-verified against the admitted digests; dropped on return
    weight = to_latent_grid(
        entry.effective_weights(masks_full), placement, pad_value=1.0 if normalize == "canvas" else 0.0
    )
    weight = pack_2x2(weight) if packed else weight[None]
    boost = 1.0
    if normalize == "coverage":
        coverage = float(np.mean(weight > 0))
        boost = 1.0 / max(coverage, 1.0 / max_boost) if coverage > 0 else 1.0
        weight = (weight * np.float32(boost)).astype(np.float32)
    if not preferences or not entry.preferences:
        return RegionTensors(weight=weight, masks=None, signs=None, regions=0, boost=boost)
    grids = np.stack([to_latent_grid(mask, placement, pad_value=0.0) for mask in masks_full])
    grids = pack_2x2(grids) if packed else grids[:, None]
    # a region this bucket's crop removed entirely has nothing left to prefer or reject
    kept = [(grid, p.sign) for grid, p in zip(grids, entry.preferences) if float(grid.sum()) > 0.0]
    if not kept:
        return RegionTensors(weight=weight, masks=None, signs=None, regions=0, boost=boost)
    slots = next(slot for slot in REGION_SLOTS if slot >= len(kept))
    masks = np.zeros((slots, *grids.shape[1:]), dtype=np.float32)
    signs = np.zeros((slots,), dtype=np.float32)
    for index, (grid, sign) in enumerate(kept):
        masks[index] = grid
        signs[index] = sign
    return RegionTensors(weight=weight, masks=masks, signs=signs, regions=len(kept), boost=boost)


# -- field rules (rf1) --------------------------------------------------------------------------------------------
FIELD_RULE_PREFIX = "rf1:"
FIELD_NAMES = ("SUBJECT", "ACTION", "SETTING", "MOOD", "STYLE", "LIGHTING", "COLOR", "COMPOSITION")
BASE_FIELD = "BASE"
FIELD_MODES = ("base", "subject", "action", "context", "global", "boxes")
_MODE_FIELD = {"base": BASE_FIELD, "subject": "SUBJECT", "action": "ACTION", "context": "SETTING"}
_RULE_KEYS = frozenset({"field", "mode", "boxes", "exclude", "disabled"})
SUBJECT_CONCEPTS = frozenset({"subject", "subject_arms", "subject_armor"})
ACTION_CONCEPTS = frozenset({"hands", "contact"})
FIELD_CONCEPTS = {"SUBJECT": SUBJECT_CONCEPTS, "ACTION": ACTION_CONCEPTS}

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class FieldRule:
    """A parsed ``rf1:`` variant: ``target`` field, ``mode``, normalized ``boxes`` / ``exclude`` rectangles
    (x0, y0, x1, y1) in the prepared image, and the ``disabled`` field names of a BASE caption."""

    target: str
    mode: str
    boxes: tuple[Box, ...] = ()
    exclude: tuple[Box, ...] = ()
    disabled: frozenset[str] = frozenset()


def _parse_boxes(value: Any, *, what: str, fail) -> tuple[Box, ...]:
    if not isinstance(value, list):
        fail(f"{what} must be a list of [x0, y0, x1, y1] rectangles")
    boxes = []
    for index, box in enumerate(value):
        if not isinstance(box, list) or len(box) != 4:
            fail(f"{what}[{index}] must be [x0, y0, x1, y1]")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box):
            fail(f"{what}[{index}] must hold four finite numbers")
        x0, y0, x1, y1 = (float(v) for v in box)
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            fail(f"{what}[{index}] {box} must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
        boxes.append((x0, y0, x1, y1))
    return tuple(boxes)


def parse_field_rule(variant_id: Any) -> FieldRule | None:
    if not isinstance(variant_id, str) or not variant_id.startswith(FIELD_RULE_PREFIX):
        return None
    return _parse_variant(variant_id)


def is_field_focus(variant_id: str) -> bool:
    rule = parse_field_rule(variant_id)
    return rule is not None and rule.mode != "base"


@lru_cache(maxsize=512)
def _parse_variant(variant_id: str) -> FieldRule:
    """Validate and cache a field variant shared by multiple exposures.

    Anything malformed raises ``RegionSidecarError``: unknown or duplicate keys, non-finite numbers, a mode/field
    pairing outside base<->BASE, subject<->SUBJECT, action<->ACTION, context<->SETTING, global/boxes<->any non-BASE
    field, ``boxes`` absent for mode boxes (or present otherwise), bad rectangles, unknown or disabled target fields."""

    def fail(message: str):
        raise RegionSidecarError(f"field rule {variant_id!r}: {message}")

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [key for key, _ in pairs]
        if len(set(keys)) != len(keys):
            fail(f"duplicate keys {sorted(k for k in set(keys) if keys.count(k) > 1)}")
        return dict(pairs)

    def constant(name: str):
        fail(f"non-finite number {name}")

    try:
        raw = json.loads(variant_id[len(FIELD_RULE_PREFIX) :], object_pairs_hook=unique, parse_constant=constant)
    except RegionSidecarError:
        raise
    except ValueError as exc:
        raise RegionSidecarError(f"field rule {variant_id!r}: not JSON: {exc}") from exc
    if not isinstance(raw, dict):
        fail("must be a JSON object")
    unknown = set(raw) - _RULE_KEYS
    if unknown:
        fail(f"unknown keys {sorted(unknown)}")
    target, mode = raw.get("field"), raw.get("mode")
    if target in ("DOMAIN_TERMS", "USER_PROMPT", "MINIMAL", "BINDING"):
        if mode != "global" or raw.get("disabled"):
            fail("supplemental views require global supervision and unrestricted fields")
    elif target not in (*FIELD_NAMES, BASE_FIELD):
        fail(f"field {target!r} must be one of {(*FIELD_NAMES, BASE_FIELD)}")
    if mode not in FIELD_MODES:
        fail(f"mode {mode!r} must be one of {FIELD_MODES}")
    paired = _MODE_FIELD.get(mode)
    if (paired is not None and target != paired) or (paired is None and target == BASE_FIELD):
        fail(f"mode {mode!r} does not pair with field {target!r}")
    if (mode == "boxes") != ("boxes" in raw):
        fail("'boxes' is required for mode 'boxes' and allowed only there")
    boxes = _parse_boxes(raw["boxes"], what="boxes", fail=fail) if mode == "boxes" else ()
    if mode == "boxes" and not boxes:
        fail("mode 'boxes' needs at least one rectangle")
    exclude = _parse_boxes(raw.get("exclude", []), what="exclude", fail=fail)
    disabled_raw = raw.get("disabled", [])
    if not isinstance(disabled_raw, list) or not all(isinstance(name, str) for name in disabled_raw):
        fail("disabled must be a list of field names")
    if len(set(disabled_raw)) != len(disabled_raw):
        fail("disabled lists a field twice")
    bad = [name for name in disabled_raw if name not in FIELD_NAMES]
    if bad:
        fail(f"disabled fields {bad} must be among {FIELD_NAMES}")
    if target in disabled_raw:
        fail(f"target field {target} is disabled")
    return FieldRule(target=target, mode=mode, boxes=boxes, exclude=exclude, disabled=frozenset(disabled_raw))


def _interval_coverage(start: float, stop: float, n: int) -> np.ndarray:
    pixels = np.arange(n, dtype=np.float64)
    return np.clip(np.minimum(pixels + 1.0, stop) - np.maximum(pixels, start), 0.0, 1.0)


def box_union(boxes: tuple[Box, ...], size: tuple[int, int]) -> np.ndarray:
    """(H, W) fractional pixel coverage of the union (max) of normalized rectangles on a ``size`` (W, H) image."""
    width, height = size
    union = np.zeros((height, width), dtype=np.float64)
    for x0, y0, x1, y1 in boxes:
        cover = np.outer(_interval_coverage(y0 * height, y1 * height, height), _interval_coverage(x0 * width, x1 * width, width))  # fmt: off
        np.maximum(union, cover, out=union)
    return union


def _concept(preference: RegionPreference) -> str:
    return preference.concept.strip().lower()


def _normalized(weight: np.ndarray, normalize: str, max_boost: float) -> tuple[np.ndarray, float]:
    """``region_tensors``' coverage normalization (weight > 0 cells, capped at ``max_boost``); identity for canvas."""
    if normalize != "coverage":
        return weight.astype(np.float32), 1.0
    coverage = float(np.mean(weight > 0))
    boost = 1.0 / max(coverage, 1.0 / max_boost) if coverage > 0 else 1.0
    return (weight * np.float32(boost)).astype(np.float32), boost


def field_region_tensors(
    entry: RegionEntry,
    placement: Placement,
    rule: FieldRule,
    *,
    packed: bool,
    normalize: str = "canvas",
    max_boost: float = DEFAULT_MAX_BOOST,
    preferences: bool = True,
) -> RegionTensors:
    """``region_tensors`` for one ``rf1`` rule. Padding is weight 0 under either normalization; ``exclude`` caps the
    weight (``min(w, 1 - coverage)``, as rejects do) and scales every kept preference mask by ``1 - coverage``."""
    masks_full = entry.load_masks()
    effective = entry.effective_weights(masks_full).astype(np.float64)
    keep = 1.0 - box_union(rule.exclude, entry.size) if rule.exclude else None

    def positive_union(concepts: frozenset[str], field_name: str) -> np.ndarray:
        found = [m for p, m in zip(entry.preferences, masks_full) if p.sign > 0 and _concept(p) in concepts]
        if not found:
            raise RegionSidecarError(
                f"line {entry.line}: {entry.image_key} has no reviewed positive {field_name} mask "
                f"({sorted(concepts)}) for field rule mode {rule.mode!r}"
            )
        return np.maximum.reduce([m.astype(np.float64) for m in found])

    kept: list[tuple[np.ndarray, float]] = []
    if rule.mode == "base":
        weight = effective
        dropped_concepts = frozenset().union(*(FIELD_CONCEPTS.get(name, frozenset()) for name in rule.disabled))
        dropped = [p.sign > 0 and _concept(p) in dropped_concepts for p in entry.preferences]
        if any(dropped):
            cover = np.maximum.reduce([m.astype(np.float64) for m, d in zip(masks_full, dropped) if d])
            weight = weight * (1.0 - cover) + np.minimum(weight, 1.0) * cover  # no boost left where they were
        if preferences:
            kept = [
                (m * keep if keep is not None else m, p.sign)
                for p, m, d in zip(entry.preferences, masks_full, dropped) if not d
            ]
    else:
        weight = np.minimum(effective, 1.0)  # every zero and fractional ignore, no boost from any field
        if rule.mode == "subject":
            weight = np.minimum(weight, positive_union(SUBJECT_CONCEPTS, "SUBJECT"))
        elif rule.mode == "action":
            weight = np.minimum(weight, positive_union(ACTION_CONCEPTS, "ACTION"))
        elif rule.mode == "context":
            weight = np.minimum(weight, 1.0 - positive_union(SUBJECT_CONCEPTS, "SUBJECT"))
        elif rule.mode == "boxes":
            weight = np.minimum(weight, box_union(rule.boxes, entry.size))
    if keep is not None:
        weight = np.where(keep < 1.0, np.minimum(weight, keep), weight)
    grid = to_latent_grid(weight, placement, pad_value=0.0)
    grid = pack_2x2(grid) if packed else grid[None]
    grid, boost = _normalized(grid, normalize, max_boost)
    if not kept:
        return RegionTensors(weight=grid, masks=None, signs=None, regions=0, boost=boost)
    grids = np.stack([to_latent_grid(mask, placement, pad_value=0.0) for mask, _ in kept])
    grids = pack_2x2(grids) if packed else grids[:, None]
    survivors = [(g, sign) for g, (_, sign) in zip(grids, kept) if float(g.sum()) > 0.0]
    if not survivors:
        return RegionTensors(weight=grid, masks=None, signs=None, regions=0, boost=boost)
    slots = next(slot for slot in REGION_SLOTS if slot >= len(survivors))
    masks = np.zeros((slots, *grids.shape[1:]), dtype=np.float32)
    signs = np.zeros((slots,), dtype=np.float32)
    for index, (g, sign) in enumerate(survivors):
        masks[index] = g
        signs[index] = sign
    return RegionTensors(weight=grid, masks=masks, signs=signs, regions=len(survivors), boost=boost)


class RegionTensorCache:
    """LRU of ``region_tensors`` per (image, placement). Latent-grid maps only (a 1024 px image with two regions is about
    200 KB, so 512 entries are about 100 MB and at most about 300 MB at 8 regions each); a miss re-reads and
    re-verifies the source maps."""

    def __init__(
        self, sidecar: RegionSidecar, *, packed: bool, settings: RegionLossSettings | None = None, capacity: int = 512
    ):
        self.sidecar = sidecar
        self.packed = packed
        self.settings = settings or RegionLossSettings()
        self.boosts: list[float] = []
        self.capacity = capacity
        self._cache: OrderedDict[tuple, RegionTensors | None] = OrderedDict()
        self.samples_with_weights = 0
        self.samples_with_preferences = 0

    def get(self, image_path: str | Path, placement_fn, *, variant_id: str = "") -> RegionTensors | None:
        """Tensors for one sample. A ``variant_id`` starting ``rf1:`` selects a field rule (``field_region_tensors``)
        and is part of the cache key; it fails closed (malformed rule, image without a reviewed row, missing support
        mask). Any other ``variant_id`` is ignored, exactly as before it existed."""
        rule = parse_field_rule(variant_id)
        entry = self.sidecar.lookup(image_path)
        if entry is None:
            if rule is not None:
                raise RegionSidecarError(
                    f"{image_path}: field rule {rule.target}/{rule.mode} needs a reviewed regional row; none found"
                )
            return None
        placement = placement_fn(entry.size)
        key = (entry.image_path, placement) if rule is None else (entry.image_path, placement, variant_id)
        if key in self._cache:
            self._cache.move_to_end(key)
            tensors = self._cache[key]
        else:
            common = {
                "packed": self.packed,
                "normalize": self.settings.normalize,
                "max_boost": self.settings.max_boost,
                "preferences": self.settings.preference_weight > 0,
            }
            if rule is None:
                tensors = region_tensors(entry, placement, **common)
            else:
                tensors = field_region_tensors(entry, placement, rule, **common)
            self.boosts.append(tensors.boost)
            self._cache[key] = tensors
            while len(self._cache) > self.capacity:
                self._cache.popitem(last=False)
        self.samples_with_weights += 1
        self.samples_with_preferences += int(tensors.masks is not None)
        return tensors


# -- the loss -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RegionLossSettings:
    beta: float = DEFAULT_BETA
    preference_weight: float = DEFAULT_PREFERENCE_WEIGHT
    eps: float = DEFAULT_EPS
    normalize: str = "canvas"
    max_boost: float = DEFAULT_MAX_BOOST

    def validate(self) -> None:
        if self.normalize not in NORMALIZE_MODES:
            raise ValueError(f"region normalize must be one of {NORMALIZE_MODES}, got {self.normalize!r}")
        if not (self.max_boost >= 1 and math.isfinite(self.max_boost)):
            raise ValueError(f"region max boost must be >= 1, got {self.max_boost}")
        if not (self.beta > 0 and math.isfinite(self.beta)):
            raise ValueError(f"region preference beta must be positive, got {self.beta}")
        if not (self.preference_weight >= 0 and math.isfinite(self.preference_weight)):
            raise ValueError(f"region preference weight must be >= 0, got {self.preference_weight}")
        if not self.eps > 0:
            raise ValueError("region eps must be positive")


def _grouped(x: mx.array, packing: int) -> mx.array:
    """(B, C, h, w) -> (B, C / P, P, h, w): MOSS channel c * 4 + s keeps sub-position s on the new axis."""
    b, c, h, w = x.shape
    return x.reshape(b, c // packing, packing, h, w)


def weighted_squared_error(sq: mx.array, weight: mx.array, packing: int) -> mx.array:
    """Per-sample mean of ``weight * sq``; ``sq`` (B, C, h, w), ``weight`` (B, P, h, w). Shape (B,)."""
    grouped = _grouped(sq, packing) * weight[:, None]
    return mx.mean(grouped.reshape(grouped.shape[0], -1), axis=1)


def preference_terms(
    sq_model: mx.array, sq_ref: mx.array, masks: mx.array, signs: mx.array, packing: int, settings: RegionLossSettings
) -> tuple[mx.array, mx.array]:
    """(per-sample area-weighted preference loss (B,), per-region delta (B, K)).

    ``masks`` (B, K, P, h, w), ``signs`` (B, K) with 0 for padding slots; ``sq_ref`` carries no gradient."""
    model = _grouped(sq_model, packing)[:, None]  # (B, 1, G, P, h, w)
    ref = mx.stop_gradient(_grouped(sq_ref, packing))[:, None]
    m = masks[:, :, None]  # (B, K, 1, P, h, w)
    groups = model.shape[2]
    coverage = mx.sum(masks.reshape(*masks.shape[:2], -1), axis=-1)  # (B, K)
    denom = mx.maximum(coverage * groups, 1e-12)
    e_model = mx.sum((m * model).reshape(*masks.shape[:2], -1), axis=-1) / denom
    e_ref = mx.sum((m * ref).reshape(*masks.shape[:2], -1), axis=-1) / denom
    delta = mx.log(e_model + settings.eps) - mx.log(e_ref + settings.eps)
    term = mx.logaddexp(settings.beta * signs * delta, mx.zeros_like(delta)) - LOG2
    active = (signs != 0).astype(mx.float32)
    area = coverage / float(masks.shape[2] * masks.shape[3] * masks.shape[4])
    return mx.sum(active * area * term, axis=1), delta


def region_sample_loss(
    sq_model: mx.array,
    weight: mx.array,
    packing: int,
    settings: RegionLossSettings,
    *,
    sq_ref: mx.array | None = None,
    masks: mx.array | None = None,
    signs: mx.array | None = None,
    preference_area_scale: mx.array | float = 1.0,
) -> mx.array:
    """Per-sample regional loss. If sampling preserves each whole preference, scale its area by kept / total."""
    loss = weighted_squared_error(sq_model, weight, packing)
    if masks is not None:
        if sq_ref is None or signs is None:
            raise ValueError("preference masks need the reference squared error and signs")
        pref, _ = preference_terms(sq_model, sq_ref, masks, signs, packing, settings)
        loss = loss + (settings.preference_weight * preference_area_scale) * pref
    return loss


# -- the frozen reference -----------------------------------------------------------------------------------------
def _lora_modules(model: nn.Module) -> list[nn.Module]:
    from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear

    return [module for _, module in model.named_modules() if isinstance(module, LoRALinear)]


def check_reference_supported(model: nn.Module) -> int:
    """The reference is "LoRA off"; that is the frozen base only if LoRA A/B are the only trainable arrays."""
    from mlx.utils import tree_flatten

    trainable = [name for name, _ in tree_flatten(model.trainable_parameters())]
    other = [name for name in trainable if not (name.endswith(".lora_A") or name.endswith(".lora_B"))]
    if other:
        raise ValueError(
            f"region preferences need a LoRA-only run (reference = the frozen base); trainable non-LoRA arrays: {other[:5]}"
        )
    loras = _lora_modules(model)
    if not loras:
        raise ValueError("region preferences need LoRA layers (none found)")
    return len(loras)


@contextmanager
def adapters_off(model: nn.Module) -> Iterator[None]:
    """Run the base model: every ``lora_B`` is a constant zero array inside the block and restored after it.

    Works for every LoRA code path (fused adds, shared-input GEMMs, folds) because they all read ``lora_B``; the zeros
    are fresh constants, so nothing inside the block reaches the trainable arrays. Restores on error."""
    from mflux.models.common.lora.fold_window import without_cached_folds

    loras = _lora_modules(model)
    saved = [module["lora_B"] for module in loras]
    try:
        for module, value in zip(loras, saved):
            module["lora_B"] = mx.zeros(value.shape, dtype=value.dtype)
        with without_cached_folds():
            yield
    finally:
        for module, value in zip(loras, saved):
            module["lora_B"] = value


# -- run plumbing -------------------------------------------------------------------------------------------------
@dataclass
class RegionRun:
    """What a trainer holds for one run: the sidecar, the tensor cache and the loss settings."""

    sidecar: RegionSidecar
    settings: RegionLossSettings
    cache: RegionTensorCache
    allow_unmatched: bool = False
    match_report: dict[str, Any] = field(default_factory=dict)
    program: dict | None = None

    @classmethod
    def from_config(cls, *, sidecar_path: str | None, image_root: str | None, beta: float, preference_weight: float,
                    allow_unmatched: bool, packed: bool, normalize: str = "canvas",
                    max_boost: float = DEFAULT_MAX_BOOST) -> RegionRun | None:  # fmt: off
        if not sidecar_path:
            return None
        settings = RegionLossSettings(
            beta=float(beta),
            preference_weight=float(preference_weight),
            normalize=normalize,
            max_boost=float(max_boost),
        )
        settings.validate()
        sidecar = RegionSidecar.load(sidecar_path, image_root=image_root)
        cache = RegionTensorCache(sidecar, packed=packed, settings=settings)
        return cls(sidecar=sidecar, settings=settings, cache=cache, allow_unmatched=allow_unmatched)

    @classmethod
    def from_trainer_config(cls, config, *, packed: bool) -> RegionRun | None:
        """Both trainers' configs carry the same ``region_*`` fields."""
        from mflux.models.common.training.region_defaults import verify_package

        # Full fine-tuning normally has no frozen adapter-off reference. Anima
        # can opt in to a separate frozen base without changing legacy runs.
        weights_only = getattr(config, "training_mode", "lora") == "full" and not getattr(
            config, "full_ft_region_reference", False
        )
        run = cls.from_config(
            sidecar_path=config.region_sidecar_path,
            image_root=config.region_image_root,
            beta=config.region_preference_beta,
            preference_weight=0.0 if weights_only else config.region_preference_weight,
            allow_unmatched=config.region_allow_unmatched,
            packed=packed,
            normalize=config.region_normalize or "canvas",
            max_boost=config.region_max_boost,
        )
        if run is not None:
            verify_package(run.sidecar)
            run.program = getattr(config, "_field_program", None)
            if run.program is not None:
                from mflux.models.common.training.field_supervision import recheck

                recheck(config.dataset_dir, run.program)
        return run

    def identity(self) -> dict[str, Any]:
        """Part of a resume's identity: a resume with other maps or settings is a different run."""
        curriculum = (self.program or {}).get("curriculum")
        return {
            "schema": SCHEMA,
            "sidecar_sha256": self.sidecar.sha256,
            **({"curriculum": {k: v for k, v in curriculum.items() if k != "path"}} if curriculum else {}),
            **({"field_program_sha256": self.program["identity"]} if self.program else {}),
            "beta": self.settings.beta,
            "preference_weight": self.settings.preference_weight,
            "eps": self.settings.eps,
            "normalize": self.settings.normalize,
            "max_boost": self.settings.max_boost,
        }

    def summary(self) -> dict[str, Any]:
        return {
            **self.identity(),
            "sidecar": str(self.sidecar.path),
            "image_root": str(self.sidecar.image_root),
            "allow_unmatched": self.allow_unmatched,
            "match": self.match_report,
            **({"fields": self.program} if self.program else {}),
            "objective": "weighted_loss_and_preferences" if self.settings.preference_weight else "weighted_loss_only",
            "samples_with_weights": self.cache.samples_with_weights,
            "samples_with_preferences": self.cache.samples_with_preferences,
            "coverage_boost": None
            if not self.cache.boosts
            else {
                "maps": len(self.cache.boosts),
                "min": min(self.cache.boosts),
                "max": max(self.cache.boosts),
                "capped": sum(b >= self.settings.max_boost - 1e-6 for b in self.cache.boosts),
            },
            "validation": "plain loss (regions not applied), comparable with runs without regions",
        }


def add_cli_arguments(parser) -> None:
    group = parser.add_argument_group("regional supervision (automatic for reviewed packages or adjacent regions.jsonl)")
    group.add_argument(
        "--v31-16", metavar="PROGRAM", help="Run one full 16-pass image-gen-verified schedule with a pinned "
        "regional-v31 supplement directory. Requires whole captions, all training images and native ordering.",
    )
    group.add_argument("--region-sidecar", default=None, help="regions.jsonl: per-image weight maps and prefer/reject masks.")  # fmt: off
    group.add_argument("--region-image-root", default=None, help="Resolve sidecar 'image' keys here (default: the sidecar's folder).")  # fmt: off
    group.add_argument("--region-preference-beta", type=float, default=DEFAULT_BETA, help="Logistic sharpness of the reference-relative preference term (saturates near delta ~ 3/beta).")  # fmt: off
    group.add_argument("--region-preference-weight", type=float, default=DEFAULT_PREFERENCE_WEIGHT, help="Weight of the preference term against the supervised loss (0 = masks only gate the supervised loss).")  # fmt: off
    group.add_argument("--region-normalize", choices=NORMALIZE_MODES, default=None, help="Automatic packages use coverage. canvas: mean over the whole latent (all-ones map = the plain loss). coverage: divide by the supervised fraction (weight > 0, padding untrained), so a thin subject keeps full per-image strength.")  # fmt: off
    group.add_argument("--region-max-boost", type=float, default=DEFAULT_MAX_BOOST, help="Cap on the coverage normalization's per-image multiplier.")  # fmt: off
    group.add_argument("--region-allow-unmatched", action="store_true", help="Accept sidecar rows whose image this run does not train on (counted in the summary).")  # fmt: off


def config_kwargs(args) -> dict[str, Any]:
    return {
        "v31_16": getattr(args, "v31_16", None),
        "region_sidecar_path": str(Path(args.region_sidecar).expanduser().resolve()) if args.region_sidecar else None,
        "region_image_root": str(Path(args.region_image_root).expanduser().resolve())
        if args.region_image_root
        else None,
        "region_preference_beta": float(args.region_preference_beta),
        "region_preference_weight": float(args.region_preference_weight),
        "region_allow_unmatched": bool(args.region_allow_unmatched),
        "region_normalize": args.region_normalize,
        "region_max_boost": float(args.region_max_boost),
    }
