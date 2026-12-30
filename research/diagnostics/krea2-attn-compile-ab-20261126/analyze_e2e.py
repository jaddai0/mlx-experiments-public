"""Summarize the end-to-end A/B (benchmark_krea2_step.py results.json): per-arm run medians, paired verdicts, clock
probes, peak memory, quality guards, compile trace accounting and bitwise loss check. CPU only, no GPU.
Usage: python analyze_e2e.py RESULTS.json [OUT.json]
"""

import json
import statistics
import sys

doc = json.load(open(sys.argv[1]))
comp = doc["comparison"]
warmup = doc["signature"]["args"]["warmup"]
runs = doc["runs"]
out = {"results": sys.argv[1], "arms": {}}
base = comp["baseline"]
for arm, entry in comp["arms"].items():
    row = {
        "run_medians_s": [round(x, 3) for x in entry["run_medians"]],
        "median_of_run_medians_s": round(statistics.median(entry["run_medians"]), 3),
        "peak_memory_gb": [round(x, 2) for x in entry["peak_memory_gb"] if x is not None],
        "clock_probe_tflops_before_after": [
            (
                round((r.get("clock_probe") or {}).get("before", {}).get("median_tflops", float("nan")), 2),
                round((r.get("clock_probe") or {}).get("after", {}).get("median_tflops", float("nan")), 2),
            )
            for r in runs[arm]
        ],
        "mlx_build": sorted({(r.get("mlx_build") or {}).get("version", "?") for r in runs[arm]}),
        "non_finite_skips": [r.get("non_finite_update_skips") for r in runs[arm]],
    }
    if "vs_baseline" in entry:
        row["vs_baseline"] = entry["vs_baseline"]
    if "quality_guard" in entry:
        row["quality_guard_pass"] = entry["quality_guard"]["pass"]
        row["quality_guard_runs"] = [
            {k: g.get(k) for k in ("mean_loss_last_half_rel_pct", "paired_step_delta_pct", "adapter_cosine",
                                   "mean_abs_B_rel_pct", "checks")}
            for g in entry["quality_guard"]["runs"]
        ]
    if arm != base:
        row["losses_bitwise_vs_baseline"] = [a["losses"] == b["losses"] for a, b in zip(runs[base], runs[arm])]
        row["first_loss_diff_update"] = [
            next((i for i, (x, y) in enumerate(zip(a["losses"], b["losses"])) if x != y), None)
            for a, b in zip(runs[base], runs[arm])
        ]
    traces = [(r.get("compile_train_step") or {}).get("trace_calls") for r in runs[arm]]
    if any(t is not None for t in traces):
        steady = []
        for b_run, c_run, t in zip(runs[base], runs[arm], traces):
            hits = [i for i in range(warmup, len(c_run["update_seconds"])) if i not in set(t)]
            misses = [i for i in range(warmup, len(c_run["update_seconds"])) if i in set(t)]
            steady.append({
                "trace_calls": t,
                "timed_cache_hits": hits,
                "hit_delta_pct_vs_baseline_same_updates": [
                    round(100 * (c_run["update_seconds"][i] / b_run["update_seconds"][i] - 1), 2) for i in hits
                ],
                "miss_extra_s_vs_baseline_same_updates": [
                    round(c_run["update_seconds"][i] - b_run["update_seconds"][i], 2) for i in misses
                ],
            })
        row["compile_accounting"] = steady
    out["arms"][arm] = row
text = json.dumps(out, indent=1, default=str)
print(text)
if len(sys.argv) > 2:
    open(sys.argv[2], "w").write(text)
