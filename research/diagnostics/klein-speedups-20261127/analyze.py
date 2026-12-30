"""Summarize the FLUX.2 Klein speedups A/B (scripts/benchmark_flux2_klein_step.py --guard-dump).

Same analysis as the Anima lane's (diagnostics/anima-speedups-20261127/analyze.py). Per arm: run medians of seconds
per optimizer update, paired verdict against the first arm by run index (run i of every arm sits in the same
interleaved round), clock probes, peak memory, non-finite skips, compile trace accounting, and the tolerance
quality guard:

- mean loss over the last half of the timed updates within +-1% of the baseline run with the same index;
- paired per-update loss difference: its 95% CI covers 0 or stays inside +-1%;
- zero non-finite update skips;
- cosine >= 0.99 between the candidate's and the baseline's training update (final minus initial adapter) over the
  dumped tensors (first joint block and last single block);
- total update norm (all trainable tensors) within +-10%.

A baseline-vs-baseline control (run 0 vs run 1 of the first arm) shows how far two eager runs of the same
configuration agree on this device. CPU only, no GPU. Usage: python analyze.py OUTPUT_ROOT [SUMMARY.json]
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def t95(df: int) -> float:
    return T95.get(df, 1.96 if df > 30 else 2.0)


def ci(values: list[float]) -> tuple[float, float]:
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, float("inf")
    return mean, t95(len(values) - 1) * statistics.stdev(values) / math.sqrt(len(values))


def load_runs(root: Path) -> dict[str, dict[int, dict]]:
    runs: dict[str, dict[int, dict]] = {}
    for path in sorted(root.glob("*/run*/benchmark_run.json")):
        payload = json.loads(path.read_text())
        payload["_dir"] = str(path.parent)
        runs.setdefault(payload["arm"], {})[payload["run_index"]] = payload
    return runs


def run_median(run: dict) -> float:
    return run["units"]["optimizer_update"]["median_seconds"]


def update_vectors(path: str):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    data = mx.load(path)
    return {k: v for k, v in data.items() if k.startswith("delta/")}, data["update_norms"]


def guard_pair(base: dict, cand: dict) -> dict:
    import mlx.core as mx

    a, b = base["losses_per_update"], cand["losses_per_update"]
    half = max(1, len(a) // 2)
    mean_a, mean_b = statistics.fmean(a[-half:]), statistics.fmean(b[-half:])
    mean_rel = 100.0 * (mean_b - mean_a) / mean_a
    diffs = [100.0 * (y - x) / x for x, y in zip(a, b) if x]
    d_mean, d_hw = ci(diffs)
    ci_ok = (d_mean - d_hw <= 0 <= d_mean + d_hw) or (abs(d_mean) + d_hw <= 1.0)
    cosine = norm_rel = None
    if base.get("guard_update_path") and cand.get("guard_update_path"):
        da, na = update_vectors(base["guard_update_path"])
        db, nb = update_vectors(cand["guard_update_path"])
        if da.keys() == db.keys() and da:
            dot = sa = sb = 0.0
            for key in da:
                x, y = da[key].astype(mx.float32).reshape(-1), db[key].astype(mx.float32).reshape(-1)
                dot += float(mx.sum(x * y).item())
                sa += float(mx.sum(x * x).item())
                sb += float(mx.sum(y * y).item())
            cosine = dot / math.sqrt(sa * sb) if sa and sb else None
        total_a = float(mx.sqrt(mx.sum(na * na)).item())
        total_b = float(mx.sqrt(mx.sum(nb * nb)).item())
        norm_rel = 100.0 * (total_b - total_a) / total_a if total_a else None
    skips = cand["coverage"]["non_finite_update_skips"]
    checks = {
        "mean_loss_last_half_within_1pct": abs(mean_rel) <= 1.0,
        "paired_update_loss_ci_ok": ci_ok,
        "no_non_finite_skips": skips == 0,
        "update_cosine_ge_0_99": cosine is not None and cosine >= 0.99,
        "update_norm_within_10pct": norm_rel is not None and abs(norm_rel) <= 10.0,
    }
    return {
        "mean_loss_last_half_rel_pct": round(mean_rel, 4),
        "paired_update_loss_delta_pct": round(d_mean, 4),
        "paired_update_loss_ci95_pct": round(d_hw, 4),
        "update_cosine": cosine,
        "update_norm_rel_pct": None if norm_rel is None else round(norm_rel, 4),
        "losses_bitwise": a == b,
        "first_differing_update": next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None),
        "checks": checks,
        "pass": all(checks.values()),
    }


def main() -> int:
    root = Path(sys.argv[1])
    summary = json.loads((root / "benchmark_summary.json").read_text()) if (root / "benchmark_summary.json").exists() else {}
    runs = load_runs(root)
    order = [arm["name"] for arm in summary.get("arms", [])] or sorted(runs)
    base_name = order[0]
    base = runs[base_name]
    out: dict = {"output_root": str(root), "baseline": base_name, "arms": {}}
    for name in order:
        arm = runs[name]
        indices = sorted(arm)
        row: dict = {
            "run_medians_s": [round(run_median(arm[i]), 4) for i in indices],
            "median_of_run_medians_s": round(statistics.median(run_median(arm[i]) for i in indices), 4),
            "microstep_median_s": [round(arm[i]["units"]["microstep"]["median_seconds"], 4) for i in indices],
            "peak_mlx_gb_measured_window": [round(arm[i]["memory"]["mlx_peak_gb_measured_window"], 2) for i in indices],
            "peak_mlx_gb_including_warmup": [
                None if arm[i]["memory"].get("mlx_peak_gb_including_warmup") is None
                else round(arm[i]["memory"]["mlx_peak_gb_including_warmup"], 2)
                for i in indices
            ],
            "clock_tflops_before_after": [
                tuple(
                    round(((arm[i].get("clock_probe") or {}).get(side) or {}).get("median_tflops", float("nan")), 2)
                    for side in ("before", "after")
                )
                for i in indices
            ],
            "non_finite_skips": [arm[i]["coverage"]["non_finite_update_skips"] for i in indices],
            "sdpa_env": {
                k: arm[indices[0]]["runtime_identity"]["env_after_policy"].get(k)
                for k in ("MLX_SDPA_VJP_MODE", "MLX_SDPA_VJP_BLOCKED", "MLX_SDPA_VJP_ATTENTION_BYTES_THRESHOLD")
            },
            "mlx_version": arm[indices[0]]["runtime_identity"]["mlx_version"],
            "compile_train_step": [arm[i].get("compile_train_step") for i in indices],
        }
        if name != base_name:
            paired = [100.0 * (run_median(arm[i]) / run_median(base[i]) - 1.0) for i in indices if i in base]
            mean, hw = ci(paired)
            resolved = len(paired) >= 3 and (mean + hw < 0 or mean - hw > 0)
            row["vs_baseline"] = {
                "paired_run_delta_pct": [round(x, 3) for x in paired],
                "mean_pct": round(mean, 3),
                "ci95_half_width_pct": round(hw, 3),
                "verdict": ("RESOLVED" if resolved else "MARGINAL" if len(paired) < 3 else "INSIDE NOISE"),
                "direction": "faster" if mean < 0 else "slower",
            }
            row["quality_guard"] = [guard_pair(base[i], arm[i]) for i in indices if i in base]
            row["quality_guard_pass"] = all(g["pass"] for g in row["quality_guard"])
            # Compile accounting: per-update seconds vs the same updates of the baseline run.
            traces = row["compile_train_step"]
            if any(t and t.get("enabled") for t in traces):
                ga = arm[indices[0]]["config_identity"]["gradient_accumulation_steps"]
                row["compile_traced_updates"] = [
                    sorted({c // ga for c in (t.get("trace_calls") or [])}) for t in traces if t
                ]
        out["arms"][name] = row
    if len(base) >= 2:
        out["baseline_control_run0_vs_run1"] = guard_pair(base[0], base[1])
    text = json.dumps(out, indent=1, default=str)
    print(text)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
