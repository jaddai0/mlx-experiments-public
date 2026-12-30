"""Attach a verified field program to the existing native caption rotations."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

from mflux.models.common.training.region_defaults import MANIFEST, SIDECAR, _core_for, _digest, _json

FIELDS = ("SUBJECT", "ACTION", "SETTING", "MOOD", "STYLE", "LIGHTING", "COLOR", "COMPOSITION")
HEADER = re.compile(r"\*\*([A-Z_]+):\*\*")


def _require(ok, message):
    if not ok:
        raise ValueError(f"Regional field supervision: {message}")


def active(dataset_dir: Path) -> dict | None:
    core = _core_for(dataset_dir)
    if core is None:
        rotation = dataset_dir / "rotation.json"
        if rotation.is_file() and _json(rotation).get("regional_only"):
            raise ValueError("Regional-only rotations require the verified registry and its active field program.")
        return None
    version = (core / "regions/current").resolve()
    selection = version / "selection.json"
    selected = _json(selection)
    _require(Path(selected["training_package"]).resolve() == dataset_dir, "inactive field training package")
    path = (version / "fields").resolve()
    manifest = path / "manifest.json"
    if not manifest.is_file():
        raise ValueError("Missing regional field program. Activate the reviewed version before training.")
    summary = _json(manifest)
    _require(summary["schema"] == "regional-fields/v1" and _digest(manifest) == path.name, "invalid field manifest")
    _require(_digest(path / "images.jsonl") == summary["plan_sha256"], "changed field decisions")
    override = version / "field-overrides.jsonl"
    _require(summary["overrides_sha256"] == (_digest(override) if override.exists() else None), "unapplied field edits")
    _require(
        summary["selection_sha256"] == _digest(selection)
        and summary["sidecar_manifest_sha256"] == _digest(dataset_dir / MANIFEST)
        and summary["counts"]["decisions"] == selected["reviewed"]
        and summary["counts"]["eligible_images"] == selected["train_with_regions"],
        "stale field manifest",
    )
    return {**summary, "path": str(path), "identity": path.name}


def recheck(dataset_dir, expected):
    program = active(dataset_dir)
    if expected is not None and "curriculum" in expected:
        from mflux.models.common.training.v31_curriculum import attach

        _require(program is not None, "v3.1 requires the active regional package")
        program = attach(program, expected["curriculum"]["path"])
    if expected is not None and expected != program:
        raise ValueError("Regional field selection changed while loading captions")
    return program


def _plans(dataset_dir, program):
    raw = (Path(program["path"]) / "images.jsonl").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == program["plan_sha256"], "field plan changed")
    plans, hashes = {}, set()
    for line in raw.splitlines():
        plan = json.loads(line)
        source = plan["source_sha256"]
        _require(source not in hashes and set(plan["modes"]) == set(FIELDS), "duplicate image or missing fields")
        hashes.add(source)
        if "hold" in plan:
            _require(set(plan["modes"].values()) == {"off"}, "holdout marked eligible")
            continue
        key = plan["image"]
        _require(key not in plans, "duplicate prepared image")
        plans[key] = plan
    _require(len(hashes) == program["counts"]["decisions"], "missing decisions")
    with (dataset_dir / SIDECAR).open() as f:
        for item in map(json.loads, f):
            plan = plans.get(item["image"])
            _require(
                plan and plan["source_sha256"] == item["source_sha256"] and plan["prepared_sha256"] == item["sha256"],
                "stale image or mask pairing",
            )
    return plans


def _rule(plan, target="BASE", *, mode=None):
    disabled = [f for f in FIELDS if plan["modes"][f] == "off"]
    obj = {"field": target, "mode": mode or ("base" if target == "BASE" else plan["modes"][target])}
    if disabled:
        obj["disabled"] = disabled
    if plan.get("exclude"):
        obj["exclude"] = plan["exclude"]
    if obj["mode"] == "boxes":
        obj["boxes"] = plan["boxes"][target]
    return "rf1:" + json.dumps(obj, sort_keys=True, separators=(",", ":"))


def expand(dataset_dir, examples, program):
    """One extra training draw per supported target. Never add the preference term on those draws.

    Keep ordinary four-form captions untouched unless an entire field is disallowed.
    With restrictions, a free-text summary could reintroduce that field, so each view
    is assembled from intact eligible sections of the cleaned structured caption.
    """
    from mflux.models.common.training.region_supervision import parse_field_rule

    plans = _plans(dataset_dir, program)
    texts = {}
    keys = {}
    for row in examples:
        if row.image_path not in keys:
            keys[row.image_path] = row.image_path.relative_to(dataset_dir).as_posix()
        if "**SUBJECT:**" in row.caption:
            key = keys[row.image_path]
            _require(key not in texts and key in plans, "structured caption does not match field plan")
            plan = plans[key]
            _require(hashlib.sha256(row.caption.encode()).hexdigest() == plan["structured_sha256"], "changed caption")
            parts = HEADER.split(row.caption)
            _require(tuple(parts[1::2]) == FIELDS and all(x.strip() for x in parts[2::2]), "invalid structured caption")
            texts[key] = (row, dict(zip(FIELDS, (x.strip() for x in parts[2::2]))))
    _require(texts.keys() == plans.keys() == set(keys.values()), "image without field decisions or structured text")
    result = []
    for row in examples:
        key = keys[row.image_path]
        plan = plans[key]
        if "groups" in plan:
            if row.rotation_block >= len(plan["groups"]):
                continue
            allowed = plan["groups"][row.rotation_block]
            _require(allowed and all(plan["modes"][f] != "off" for f in allowed), "ineligible conditioning")
            sections = texts[key][1]
            caption = "\n\n".join(f"**{name}:** {sections[name]}" for name in allowed)
            row = replace(row, caption=caption)
        elif "off" in plan["modes"].values():
            raise ValueError("Unrestricted caption on a restricted training image")
        if "groups" in plan or plan.get("exclude"):
            rule = _rule(plan)
            parse_field_rule(rule)
            row = replace(row, variant_id=rule)
        result.append(row)
    _require(len(result) == program["counts"]["main_draws"], "base exposure mismatch")
    if "curriculum" in program:
        from mflux.models.common.training import v31_curriculum

        return v31_curriculum.expand(result, plans, texts, program["curriculum"])
    targeted = Counter()
    for key, (row, fields) in texts.items():
        plan = plans[key]
        for offset, field in enumerate(plan["focus"]):
            variant_id = _rule(plan, field)
            parse_field_rule(variant_id)
            # Distribute extras across the original four passes deterministically.
            block = (int(plan["source_sha256"][:8], 16) + offset) % 4
            result.append(replace(row, caption=fields[field], variant_id=variant_id, rotation_block=block))
            targeted[field] += 1
    _require(
        targeted == program["targeted"] and len(result) == program["counts"]["training_draws"],
        "field exposure mismatch",
    )
    return result
