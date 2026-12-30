"""Opt-in 16-pass program over a pinned regional rotation, shared by Anima and MOSS.

Retain the four reviewed draws in each round. Focused draws are additive, use
their own conditioning and loss maps, and never repeat the preference term.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from mflux.models.common.training.field_supervision import HEADER, _require, _rule
from mflux.models.common.training.region_defaults import _digest

SCHEDULE = "regional-v31-16/v1"
ROUNDS = ("whole", "subject", "relationships", "appearance")
SCENE = ("ACTION", "SETTING", "COMPOSITION")
APPEARANCE = ("LIGHTING", "COLOR", "STYLE", "MOOD")
SUPPLEMENTS = ("domain_terms", "user_prompt", "minimal", "binding")


def configure(config, program):
    _require(program is not None, "--v31-16 needs the active image-gen-verified selection")
    _require(config.epochs in (None, 1), "--v31-16 already contains all 16 passes, use one schedule")
    _require(
        config.steps == type(config).__dataclass_fields__["steps"].default, "--steps cannot limit the 16-pass schedule"
    )
    _require(config.max_train_examples is None, "--v31-16 requires the entire training split")
    for key in (
        "shared_order_path",
        "sampler_block_files",
        "active_curriculum_path",
        "truncate_long_captions",
        "disable_dataset_cache",
        "require_cache_hit_only",
    ):
        _require(not getattr(config, key, None), f"{key} is incompatible with --v31-16")
    config.v31_16 = str(Path(config.v31_16).expanduser().resolve())
    config.epochs = 1
    config.halt_on_nonfinite = True
    config.caption_dropout_rate = 0.0
    config.validation_split = 0.0  # explicit split already excludes reserved images
    return attach(program, config.v31_16)


def attach(program, directory):
    path = Path(directory)
    raw = (path / "manifest.json").read_bytes()
    meta = json.loads(raw)
    _require(
        meta["schema"] == "regional-v31/v1"
        and meta["selection_sha256"] == program["selection_sha256"]
        and meta["field_program_sha256"] == program["identity"]
        and meta["images"] == program["counts"]["eligible_images"]
        and _digest(path / "images.jsonl") == meta["rows_sha256"],
        "stale or changed v3.1 supplement",
    )
    return {
        **program,
        "curriculum": dict(
            schedule=SCHEDULE,
            path=str(path),
            manifest_sha256=hashlib.sha256(raw).hexdigest(),
            rows_sha256=meta["rows_sha256"],
            images=meta["images"],
        ),
    }


def _views(spec, plans):
    by_source = {p["source_sha256"]: p for p in plans.values()}
    raw = (Path(spec["path"]) / "images.jsonl").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == spec["rows_sha256"], "v3.1 views changed while loading")
    result = {}
    for line in raw.splitlines():
        item = json.loads(line)
        source = item["source_sha256"]
        plan = by_source.get(source)
        _require(
            plan
            and source not in result
            and item["prepared_sha256"] == plan["prepared_sha256"]
            and item["structured_sha256"] == plan["structured_sha256"],
            "duplicate, unknown or mispaired v3.1 source",
        )
        views = item["views"]
        _require(isinstance(views, dict) and views.keys() <= set(SUPPLEMENTS), "unknown v3.1 view")
        _require(
            not views or ("groups" not in plan and "off" not in plan["modes"].values()),
            "supplement on a restricted image",
        )
        for kind, value in views.items():
            _require(isinstance(value, str) and value.strip() and not HEADER.search(value), "invalid v3.1 body")
            if kind == "domain_terms":
                names = set()
                for pair in value.splitlines():
                    name, _, description = pair.partition(":")
                    name = name.strip().casefold()
                    _require(name and description.strip() and name not in names, "invalid domain term")
                    names.add(name)
        result[source] = views
    _require(result.keys() == by_source.keys(), "missing v3.1 image")
    return result


def _targets(plan, seed):
    """Cover all explicit mask/box decisions, including less common manual overrides.

    One balanced choice per field family keeps global extras bounded. On images
    with local targets prefer those over global alternatives in that family.
    """
    mandatory = set(plan["focus"])
    for family in (("SUBJECT",), SCENE, APPEARANCE):
        allowed = [f for f in family if plan["modes"][f] != "off"]
        required = [f for f in allowed if f in mandatory]
        if not allowed:
            continue
        for field in required or [allowed[seed % len(allowed)]]:
            if field == "SUBJECT":
                block = 4 + (seed % 4)
            elif field in SCENE:
                block = {"ACTION": 8 + (seed % 2), "SETTING": 10, "COMPOSITION": 11}[field]
            else:
                block = 12 + APPEARANCE.index(field)
            yield field, block


def expand(main, plans, texts, spec):
    from mflux.models.common.training.region_supervision import parse_field_rule

    views = _views(spec, plans)
    _require(len(main) == 4 * len(plans), "16 passes require four eligible base views per image")
    blocks = [[] for _ in range(16)]
    for row in main:
        _require(row.rotation_block in range(4), "invalid base block")
        for start in (0, 4, 8, 12):
            block = start + row.rotation_block
            blocks[block].append(row if not start else replace(row, rotation_block=block))
    _require(all(len(b) == len(plans) for b in blocks), "incomplete main pass")
    for key, (row, fields) in texts.items():
        plan = plans[key]
        source = plan["source_sha256"]
        seed = int(source[:16], 16)
        for field, block in _targets(plan, seed):
            variant = _rule(plan, field)
            parse_field_rule(variant)
            blocks[block].append(replace(row, caption=fields[field], variant_id=variant, rotation_block=block))
        for kind in SUPPLEMENTS:
            if kind not in views[source]:
                continue
            # The text can describe several parts of the image. Never assign a
            # subject box to a whole prompt or a glossary without a term mask.
            block = (4 if kind == "domain_terms" else 12) + (int(source[16:24], 16) % 4)
            variant = _rule(plan, kind.upper(), mode="global")
            parse_field_rule(variant)
            blocks[block].append(replace(row, caption=views[source][kind], variant_id=variant, rotation_block=block))
    return [row for block in blocks for row in block]


def summarize(train, config):
    from mflux.models.common.training.region_supervision import parse_field_rule

    counts = [Counter() for _ in range(16)]
    for row in train:
        rule = parse_field_rule(row.variant_id)
        counts[row.rotation_block]["main" if rule is None or rule.mode == "base" else rule.target] += 1
    images = config._field_program["curriculum"]["images"]
    _require(all(c["main"] == images for c in counts), "incomplete v3.1 train split")
    config._v31_passes = [
        {"pass": i + 1, "round": ROUNDS[i // 4], "rows": sum(c.values()), "draws": dict(c)}
        for i, c in enumerate(counts)
    ]


def updates(config, train_examples):
    """Close the final, possibly short batch and accumulation window of each pass."""
    _require(hasattr(config, "_v31_passes"), "load and split the 16-pass rotation before computing steps")
    sizes = [item["rows"] for item in config._v31_passes]
    _require(sum(sizes) == train_examples, "v3.1 training count changed")
    width = getattr(config, "batch_size", 1) * config.gradient_accumulation_steps
    return sum((n + width - 1) // width for n in sizes)
