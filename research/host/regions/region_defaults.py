"""Discover regional inputs before loading captions, caches or model weights.

The verified registry includes reserved images and original captions. Training
always opens its reviewed package, never the raw registry as a caption folder.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

CORE = "image-gen-verified"
SIDECAR = "regions.jsonl"
MANIFEST = "regions.manifest.json"
ROTATION = "train_rotation.jsonl"


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"Missing regional input {path}. Finish regional review and activate the reviewed selection.")
    return json.loads(path.read_bytes())


def _core_for(path: Path) -> Path | None:
    if path.name == CORE or (path / "registry.json").is_file() and _json(path / "registry.json").get("name") == CORE:
        return path
    if path.parent.name == CORE and path.name == "data":
        return path.parent
    if path.name == "images" and (path.parent / "rotation.json").is_file():
        path = path.parent
    if path.name.startswith((CORE + "-moss-rotation-", CORE + "-anima-rotation-", CORE + "-regional-")):
        core = path.parent.parent / "datasets" / CORE
        if core.is_dir() or not path.name.startswith(CORE + "-regional-"):
            return core
    return None


def _active(core: Path) -> tuple[Path, dict]:
    registry = _json(core / "registry.json")
    directory = (core / "regions/current").resolve()
    selected = _json(directory / "selection.json")
    if (
        registry["name"] != CORE
        or selected["base_selection_sha256"] != registry["selection_sha256"]
        or selected["base_registries_sha256"][CORE] != registry["files"]["registry.jsonl"]
        or selected["reviewed"] != registry["images"]
        or _digest(core / "registry.jsonl") != registry["files"]["registry.jsonl"]
        or _digest(directory / "decisions.jsonl") != selected["files"]["decisions.jsonl"]
    ):
        raise ValueError(
            "Stale verified selection. Finish regional review of pending images and activate the new package."
        )
    package = Path(selected["training_package"]).resolve()
    if _digest(package / MANIFEST) != selected["sidecar_manifest_sha256"]:
        raise ValueError("Regional manifest changed after review")
    return package, selected


def apply_defaults(config) -> None:
    """Resolve the dataset on both Python and CLI paths. No implicit unmasked fallback for managed inputs."""
    path = config.dataset_dir
    core = _core_for(path)
    selected = None
    if core is not None:
        package, selected = _active(core)
        if path.name == "images":
            path = path.parent
        if path.name.startswith(CORE + "-regional-") and path != package:
            raise ValueError("This regional package is not the current verified selection")
        path = package
    elif path.name == "images" and (path.parent / MANIFEST).is_file():
        path = path.parent

    rotation = _json(path / "rotation.json") if (path / "rotation.json").is_file() else {}
    managed = selected is not None or rotation.get("regional_only") or (path / MANIFEST).is_file()
    auto = config.region_sidecar_path is None
    sidecar = path / SIDECAR
    if managed:
        manifest = _json(path / MANIFEST)
        if selected and (
            selected["sidecar_selection_sha256"] != manifest["selection_sha256"]
            or selected["train_with_regions"] != manifest["rows"]
            or selected["base_selection_sha256"] != rotation.get("base_selection_sha256")
        ):
            raise ValueError("Regional selection does not match the verified training package")
        if not auto and Path(config.region_sidecar_path).expanduser().resolve() != sidecar:
            raise ValueError("A reviewed package requires its own regional sidecar")
        if config.region_image_root and Path(config.region_image_root).expanduser().resolve() != path:
            raise ValueError("A reviewed package requires its own regional image root")
        if config.region_allow_unmatched:
            raise ValueError("Reviewed regional packages require exact image coverage")
        if ROTATION in manifest["files"] and not rotation.get("regional_only"):
            raise ValueError("Missing regional-only rotation for a verified training package")
        if rotation.get("regional_only") or selected:
            if not rotation.get("regional_only") or rotation["selection_sha256"] != manifest["selection_sha256"]:
                raise ValueError("Regional rotation and mask selections disagree")
            for name in ("rotation.json", ROTATION):
                if _digest(path / name) != manifest["files"][name]:
                    raise ValueError(f"Regional training file changed after review: {name}")
        config.dataset_path = str(path)
    from mflux.models.common.training.field_supervision import active

    config._field_program = active(path) if selected or rotation.get("regional_only") else None
    if getattr(config, "v31_16", None) is not None:
        from mflux.models.common.training.v31_curriculum import configure

        config._field_program = configure(config, config._field_program)
    if auto and (sidecar.is_file() or managed):
        config.region_sidecar_path = str(sidecar)
    if config.region_normalize is None:
        config.region_normalize = "coverage" if managed or (auto and config.region_sidecar_path) else "canvas"


def metadata_path(dataset_dir: Path) -> Path:
    """A reviewed rotation owns all four renderings of each approved training image."""
    rotation = dataset_dir / "rotation.json"
    if rotation.is_file() and _json(rotation).get("regional_only"):
        if not (dataset_dir / ROTATION).is_file() or not (dataset_dir / SIDECAR).is_file():
            raise ValueError("Incomplete regional rotation package")
        return dataset_dir / ROTATION
    return dataset_dir / "metadata.jsonl"


def verify_package(sidecar) -> None:
    """Reuse the per-array digests computed during sidecar admission, without an extra pass over the maps."""
    path = sidecar.path.parent
    if not (path / MANIFEST).is_file():
        return
    manifest = _json(path / MANIFEST)
    files = manifest["files"]
    if len(sidecar.entries) != manifest["rows"]:
        raise ValueError("Regional row count changed after review")
    for name, digest in sidecar.file_digests.items():
        if files.get(name) != digest:
            raise ValueError(f"Regional map or sidecar changed after review: {name}")
    for entry in sidecar.entries.values():
        if files.get(entry.image_key) != entry.sha256:
            raise ValueError(f"Regional image changed after review: {entry.image_key}")
    sidecar.require_coverage = True
