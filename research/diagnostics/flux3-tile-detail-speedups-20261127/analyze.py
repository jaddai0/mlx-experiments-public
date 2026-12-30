"""Summarize the FLUX 3 tile-detail speedups A/B: the shared analyzer plus the reference-based guard for blocked arms.

Runs `diagnostics/klein-speedups-20261127/analyze.py` (paired verdict by run index, clock probes, peak memory,
compile accounting, tolerance guard against the first arm), then, when a `ref` arm ran (`fp32_attention=true`: the
same bf16 q/k/v, attention in fp32, output rounded to bf16), re-scores the arms with blocked attention:

- their training update must be at least as close to the reference's as the baseline's is:
  cosine(own, ref) >= cosine(baseline, ref) - 0.005, per run index (run i of every arm saw the same rows and noise),
  and never below an absolute floor, cosine(own, ref) >= 0.95;
- every run paired with the baseline needs its reference run: a missing one fails the arm (no silent n-1);
- every other check of the shared guard still applies (last-half loss within +-1% of baseline, paired loss CI,
  no non-finite skips, update norm within +-10%); only "update cosine to baseline >= 0.99" is replaced.

Why (grad_parity.py, 2026-11-27): the unfused bf16 backward is the noisier one here (blocked is 1.4-2.8x closer to
the fp32 reference in gradient), and AdamW's first updates are sign-like, so the cosine between two bf16 backwards
measures their noise, not which is wrong. Every arm also gets `update_cosine_to_ref` for information.

For a ref-guarded arm the shared per-run `quality_guard[*].pass` (the baseline rule it replaces) is renamed
`baseline_rule_pass` and marked `superseded_by: ref_guard`, so `quality_guard_pass` is the only verdict.

Caveat: the guard is effectively n = 1. The runs are deterministic (run i of every arm repeats run 0's rows, noise and
trajectory, so all three cosines are the same number), it reads two blocks' adapters (first text block, last joint
block) after about 12 updates. `grad_parity.json` (whole-adapter gradients against the fp32 reference) is the
stronger evidence.

CPU only, no GPU. Usage: python analyze.py OUTPUT_ROOT [SUMMARY.json]
       python analyze.py --rescore SUMMARY.json   (re-apply these rules to a summary whose run dirs are gone)
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

SHARED = Path(__file__).resolve().parents[1] / "klein-speedups-20261127" / "analyze.py"
REF_ARM = "ref"
REF_MARGIN = 0.005
REF_FLOOR = 0.95
FLOOR_CHECK = "update_cosine_to_ref_ge_0_95"
BLOCKED_ENV = {
    "MLX_SDPA_VJP_MODE": "auto",
    "MLX_SDPA_VJP_BLOCKED": "1",
    "MLX_SDPA_VJP_ATTENTION_BYTES_THRESHOLD": "1000000000000000",
}


def _shared():
    spec = importlib.util.spec_from_file_location("shared_speedups_analyze", SHARED)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def update_cosine(shared, path_a: str, path_b: str) -> float | None:
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    da, _ = shared.update_vectors(path_a)
    db, _ = shared.update_vectors(path_b)
    if da.keys() != db.keys() or not da:
        return None
    dot = sa = sb = 0.0
    for key in da:
        x, y = da[key].astype(mx.float32).reshape(-1), db[key].astype(mx.float32).reshape(-1)
        dot += float(mx.sum(x * y).item())
        sa += float(mx.sum(x * x).item())
        sb += float(mx.sum(y * y).item())
    return dot / (sa * sb) ** 0.5 if sa and sb else None


def ref_guard_from(pair_checks: dict, own_cos: float | None, base_cos: float | None) -> dict:
    """One run's reference guard from its shared-guard checks and the two cosines to the reference."""
    checks = {k: v for k, v in pair_checks.items() if k != "update_cosine_ge_0_99"}
    checks["update_at_least_as_close_to_ref_as_baseline"] = (
        own_cos is not None and base_cos is not None and own_cos >= base_cos - REF_MARGIN
    )
    checks[FLOOR_CHECK] = own_cos is not None and own_cos >= REF_FLOOR
    return {"update_cosine_to_ref": own_cos, "baseline_update_cosine_to_ref": base_cos, "margin": REF_MARGIN,
            "floor": REF_FLOOR, "checks": checks, "pass": all(checks.values())}


def score_ref_arm(row: dict, guards: list[dict], missing_ref_runs: list) -> None:
    """Set the arm's verdict from its reference guards; relabel the shared baseline-rule verdict it replaces."""
    row["ref_guard"] = guards
    row["ref_guard_missing_runs"] = list(missing_ref_runs)
    row["quality_guard_pass"] = bool(guards) and not missing_ref_runs and all(g["pass"] for g in guards)
    row["guard_rule"] = row_rule()
    for g in row.get("quality_guard", []):
        if "pass" in g:
            g["baseline_rule_pass"] = g.pop("pass")
        g["superseded_by"] = "ref_guard"


def rescore(path: Path) -> dict:
    """Re-apply the rules to a stored summary (positions of quality_guard and ref_guard are the paired runs)."""
    out = json.loads(path.read_text())
    for row in out["arms"].values():
        if "ref_guard" not in row:
            continue
        old, pairs = row["ref_guard"], row.get("quality_guard", [])
        guards = [ref_guard_from(pairs[k]["checks"], g["update_cosine_to_ref"], g["baseline_update_cosine_to_ref"])
                  for k, g in enumerate(old)]
        score_ref_arm(row, guards, list(range(len(old), len(pairs))))
    out["guard_rules"]["blocked_attention"] = row_rule()
    return out


def row_rule() -> str:
    return (f"update cosine to the fp32 reference >= baseline's - {REF_MARGIN} and >= {REF_FLOOR} "
            "(+ loss, norm, finite checks); a paired run without its reference run fails")


def main() -> int:
    if sys.argv[1] == "--rescore":
        path = Path(sys.argv[2])
        text = json.dumps(rescore(path), indent=1, default=str)
        path.write_text(text + "\n")
        print(text)
        return 0
    root = Path(sys.argv[1])
    shared = _shared()
    argv, sys.argv = sys.argv, [str(SHARED), str(root)]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            shared.main()
    finally:
        sys.argv = argv
    out = json.loads(buf.getvalue())
    runs = shared.load_runs(root)
    base_name = out["baseline"]
    base, ref = runs[base_name], runs.get(REF_ARM, {})
    out["guard_rules"] = {"default": "update cosine to baseline >= 0.99 (+ loss, norm, finite checks)"}
    if ref:
        out["guard_rules"]["blocked_attention"] = row_rule()
    for name, row in out["arms"].items():
        arm = runs[name]
        if ref:
            row["update_cosine_to_ref"] = [
                update_cosine(shared, arm[i]["guard_update_path"], ref[i]["guard_update_path"])
                for i in sorted(arm) if i in ref and arm[i].get("guard_update_path") and ref[i].get("guard_update_path")
            ]
        if name == base_name:
            continue
        if name == REF_ARM:
            row["guard_rule"] = "reference arm (fp32 attention), not a speed candidate"
            row["quality_guard_pass"] = None
        elif row["sdpa_env"] == BLOCKED_ENV and ref:
            pairs = {i: g for i, g in zip(sorted(i for i in arm if i in base), row["quality_guard"])}
            usable = {i for i in pairs if i in ref and ref[i].get("guard_update_path") and arm[i].get("guard_update_path")
                      and base[i].get("guard_update_path")}
            guards = [ref_guard_from(pairs[i]["checks"],
                                     update_cosine(shared, arm[i]["guard_update_path"], ref[i]["guard_update_path"]),
                                     update_cosine(shared, base[i]["guard_update_path"], ref[i]["guard_update_path"]))
                      for i in sorted(usable)]
            score_ref_arm(row, guards, sorted(set(pairs) - usable))
        else:
            row["guard_rule"] = out["guard_rules"]["default"]
    text = json.dumps(out, indent=1, default=str)
    print(text)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
