# When a faster update fails a check

Give a student the same lesson twice. The second lesson takes less time. Did the student learn the same thing? Measuring the time is easy. Here we could also inspect what the lesson changed inside the model.

The [data](comparisons.json) cover every tracked file ending in `summary.json` directly inside a diagnostic project in the December 29 snapshot. There are 21 such files. Seventeen contain 64 timed variants including controls and repeat checks. Ten failed their original numerical test. All ten were faster by the median. Repeated cases share data. These counts overlap research discussed in [the notebook](../) and should be kept separate from the 24 decision records.

## Three runs per variant, November 27

Median of run medians, seconds per optimizer update. Lower is faster. A cross means a numerical check failed in the original comparison. It says nothing by itself about final image quality. Blocking changes how the attention gradient is computed. Compilation groups operations in the training step.

| Trainer | Baseline | Blocked | Compiled | Both |
| --- | ---: | ---: | ---: | ---: |
| Anima | 30.1002 | 27.7390 ✗ | 28.1136 | 26.5936 ✗ |
| Cosmos 3 Edge | 0.2887 | 0.2815 | 0.2563 | 0.2513 |
| FLUX 3 tile detail | 26.4990 | 25.1298 | 25.1125 | 24.2352 |
| MOSS | 7.5782 | 7.1182 ✗ | 7.1443 | 6.9746 ✗ |
| Z-Image | 6.6527 | 6.6010 | 6.1732 | 6.1901 |

**Anima and MOSS.** In Anima the first blocked run shifted late loss by −3.335% and reached an update cosine of 0.96866. The checks asked for ±1% and at least 0.99. A lower loss can still breach an equivalence test. MOSS failed the cosine test. Separate gradient comparisons against higher precision passed for both models. A gradient at one point, an optimizer update across multiple steps and the finished model answer three different questions.

**FLUX 3.** The original rule assumed that moving away from the baseline meant getting worse. For blocked attention this study instead measured cosine to a third run with FP32 attention. A candidate had to stay within 0.005 of the baseline's cosine to that reference and at or above 0.95. The other checks still applied. The legacy variant passed once in the short trial, then failed the longer comparison. Its update took 25.0379 s. Three timing runs replayed the same training examples and noise. They give only one trajectory for the update test.

**Krea 2 and Z-Image.** The Krea 2 rotary kernel took 17.135 s compared with 17.463 s for the current path. Adding another fusion took 17.189 s. The extra change alone took 17.577 s. Z-Image's blocked-only result fell inside the measured noise. In neither case did combining the changes give the lowest median.

**MiniCPM.** Its gradient comparison remained inconclusive. An expert-routing change can send two runs through different parameters. Recheck the routes before comparing their gradients.

## Check the arithmetic

Run from the repository root with Python 3. Standard library only.

```sh
python research/diagnostics/report.py
python research/diagnostics/report.py --failures
```

The report recomputes percent change from the published medians. The original `vs_baseline` uses paired runs where available. These estimates can differ. The string `Infinity` preserves an unbounded interval from a single run. Missing checks stay absent. An explicit false in `quality_guard_pass` counts as a failure. A reference-based decision can supersede individual comparisons to the baseline.

The data retain the source digest, selected numerical fields, build labels, and the original decision where present. The table measures update windows. It excludes most preparation, compilation outside the window, waiting and retries. Run costs and long-term quality cannot be recovered from it.

The [Anima](anima-speedups-20261127/analyze.py), [Klein](klein-speedups-20261127/analyze.py), [FLUX](flux3-tile-detail-speedups-20261127/analyze.py) and [Krea](krea2-attn-compile-ab-20261126/analyze_e2e.py) analysis scripts preserve the original rules. They expect the original directory structure and private tensor dumps or run files. The compact public data support the report above. They cannot reconstruct missing tensors.

For an independent check of identical rows during decoding, see [the single-token probe](rope_rows.py) and [the failure notes](../failures.md).
