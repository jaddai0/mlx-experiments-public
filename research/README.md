# What held up and what broke

This notebook covers image models, language, vision and speech. The test machine for the Metal work was a Mac Studio with an M3 Ultra and 512 GB of unified memory. Software versions and workloads changed over the year. Compare rows within a study.

[Failures and corrections](failures.md) · [Training comparisons](diagnostics/) · [Measured timings](timings.json) · [MOSS images and activation counts](moss/) · [Study register](studies.json) · [Older code](prototypes/) · [Host integrations](host/)

## How to read the record

A check can pass because it caught a mistake. A project can pass while one approach fails. The register preserves all 24 tracked diagnostic decision records with constraint JSON in the December 29 source snapshot, including all 171 checks marked pass, 35 marked reject and two still pending. Each row retains its original check key and status. A digest identifies the source record without exposing its contents. Some records predate check lists. Sections below follow their numeric IDs.

This is the extent of that count. Other studies appear in the notes and the MOSS comparison. Private runs, missing logs and ideas abandoned before a record was made leave gaps. An untested follow-up is marked separately from a measured loss. Historical decisions describe what happened at the time. They carry no guarantee on another machine.

## Image generation and training

### 1–2 · Why was the first pass so slow?

**Plain language.** The graphics chip kept waiting for one processor thread to hand it another job. A background setting made that thread slow. Changing where it ran helped more than changing the math.

**Technical.** The accumulation comparison in study 1 has no usable verdict. In study 2 a random 200-row sample took 0.3798 s per row. A sample matched to the images in flight took 0.4114. Neither explained the 0.7634 s observed. Two launch configurations differed in process type. Three 150-row passes per arm gave 1.0563 versus 2.6772 entries/s, with the same 10.80 GB MLX peak. The slow arm ran the serial dispatch loop at background priority. Reject sample composition as a sufficient explanation.

### 6 · FLUX 3 restoration and the price of a batch

**Plain language.** Processing four tiles at once can make each tile take longer. An image used as a reference can also change its influence at each step even if its pixels stay fixed.

**Technical.** On MLX 0.32.3, the compiled path and cached rotary tables preserved pixels on 12 held-out 1024 crops. At 1024, batches of 1, 2 and 4 took 5.28, 5.37 and 5.55 seconds per tile-step. Fused projections changed numbers without beating compilation. The reference stream depends on the target timestep, so caching the whole stream was invalid. Autoencoder work cost 1.6 s at 1024 and 8.1 s at 1920, about 2% and 1.6% of total. Lower precision changed pixels for less than 1% overall. Reference preparation plus PNG writing took 0.063 s of an 82.5 s tile. Overlapping that work offered little.

Kandinsky SR repeated the batching loss at 1.80, 1.86 and 1.87 seconds per tile. Eight-bit weights saved memory and cost 2–6% in speed. On MiniMax H3 the two-image, FP16 and warmup trials showed no clear gain under contention. Repeat those trials on an idle device before drawing a stronger conclusion.

### 7–9 · Faster arithmetic, slower training

**Plain language.** A short test can tell us how fast a wheel spins. We still have to put it back on the bicycle. Here the two measurements sometimes pointed in opposite directions.

**Technical.** In study 7 the new matrix kernel lost to both stock MLX and an earlier Steel tile on the target MOSS projection. Three feed-forward chain sizes supported the loss. In study 8 the native matrix BF16 probe failed. A second shader called Turner failed at runtime and in the offline compiler. Tinygrad won five paired comparisons on one Anima input-gradient shape. No trainer result followed. In study 9 a candidate attention layout saved 0.44445% across six paired rounds. Its interval included zero and missed the 0.7% threshold. That stopped the forward and score layout split and the longer production test. Neither was timed.

A separate [CPU row split](../src/mlx_experiments/cpu_split.py) cut a two-projection chain from 178.8 to 162.5 ms. In Anima LoRA at batch four it raised image-step time from 1.373 to 1.475 s. All six pairs lost. The mean penalty was 0.103 s with a 95% interval of 0.096–0.111. The extra scheduling and shared memory traffic are suspects. The trial did not isolate them.

### 10–13 · Small wins that did and did not add up

**Plain language.** Some work disappears when two calculations share the same trip to memory. Splitting the work between two processes meant paying for coordination. The answer also depended on which image model was training.

**Technical.** Anima rank 256 went from 1.938 to 1.637 s per image-step at the median shape in round two. The measured saving over the shape mix was 13.6%. Eager MOSS rank 512 went from 5.665 to about 5.00 s. These runs combined several changes. They cannot supply an isolated speed claim for QK rotation.

| Trial | Observation and decision |
| --- | --- |
| MLX queue and buffer tuning | Defaults took 1.632 and 1.639 s. Buffer, operation, breadth and synchronization settings ranged from a tie to 3.1% slower. Keep defaults. |
| Frozen matrix tiles | Early forward probes gained 8–15%, input gradients 5–11%. Integration was deferred until partial rows worked. Later round-three tests retained the tuned path. |
| Two training processes | Exact results. Anima batch one went from 6.252 to 6.564 s per update, 4.8% fewer images/hour. MOSS lost 3.7%. Removed the trainer path and its worker tests. A coupled batch-four follow-up was left unrun. |
| MLX 0.33 development build | Against 0.32.5, compiled Anima slowed 0.7% and eager MOSS 1.6%. This only describes the build tested. |
| Freeze the LoRA A matrix | Its gradients accounted for 3.29% and 3.53% of matrix FLOPs. Skipped the quality trial. This is a ceiling estimate. |
| Graph pipelining | Tracing and graph building took 0.9% of the step. No measurable gain from overlap. |
| Fused adapter layouts | Concatenation, custom gradients and addmm stayed inside ±4% without a consistent winner. |
| FP16 in place of BF16 | Throughput tied. No basis for changing precision. |
| Short text encoding | Using the true length at 40 tokens moved the output by 1.5% relative. A padding change altered the computation. |
| CPU text and gradients | Text was 15× slower. Adapter gradient products took 0.585 s on CPU versus 0.108 s on GPU. |
| Two GPU streams | Between a tie and a 1.5% loss. |
| Full training fused optimizer | About 0.33 s saved per 16-image update against 0.01–0.02 s repeat spread. The reported arrays matched. This is a separate optimizer from the adapter package. |
| Cache cap | Seven 16-update runs. No faster cap or watchdog floor. Memory policy still matters for fitting the job. |

Study 12 was a timing audit. It made no independent promotion. A later FP16 folded copy saved 3.05% on Anima at batch four. Its FP32 version broke even. In MOSS training the FP16 fold lost 0.13% in all eight rounds while a separate attention fit saved 0.83%. The [inference example](moss/) answers a different question.

## Language and vision

### 3–4 · Two very different reasons to keep or drop a port

**Plain language.** A new way to read compressed weights gave the same words more slowly. A second project succeeded because it preserved a model on another platform. Speed was never established for that one.

**Technical.** Bonsai 2-bit greedy decoding matched 12 of 12 outputs. Native/stock throughput was 0.985 with 95% interval 0.975–0.996. Serving measured 0.984 [0.964, 1.003]. With DFlash2 the native variant beat stock drafting by 1.3%, yet reached only 0.879 of plain stock [0.795, 0.962]. Rejected deployment. DiffusionGemma 26B BF16 passed strict text and vision loading after name normalization with source tensor bytes preserved. Kept for compatibility.

### 14–15 · MiniCPM

**Plain language.** A trainer can learn faster while a model port still gets different answers on pictures. We measured those separately.

**Technical.** At equal image count, batch eight, bucketing, completion-only cross-entropy, no activation checkpointing and no periodic cache clear gave about 1.95× baseline speed and lower held-out loss. The reference comparison stayed open. The 1B model agreed on 98–99% of top choices. The 35B text path agreed on 98.5–99.9%, with KL at most 0.001. On images KL ranged from 0.04 to 1.7. A text-only check would have missed the divergence.

### 16–21 · Nemotron

**Plain language.** The large model could read a long input after it had lost the ability to give a useful reply. On the small model, padding a batch and running scorers at the same time both consumed resources the trainer needed.

**Technical.** The 14B study stopped short of its speed goal. A staged tile took two to three times as long as MLX. An exact eight-row alternative took 535 versus 267 microseconds on the 4-bit gate. Long replies deteriorated around 24–28K tokens and looped by 32–65K on the test prompts. The context sweep reached 65,536 in BF16 and 4,096 in 8-bit. The planned 4-bit context sweep stayed unrun.

The 3B evaluation throughput record (17) and 8B accepted-token record (21) have no final decision beyond inconclusive. Study 18 left two items open, the matched no-teacher control and checkpoint-level pilot evaluation. On long rows the speculative teacher adapter reduced verifier agreement from 0.525 to 0.489 and accuracy from 0.583 to 0.512. Ordinary autoregressive targets were unchanged. Over 24 mixed rows, grouping the teacher by two and four achieved 0.784× and 0.615× single-row speed. Sorting by length improved those to 0.967× and 0.775×.

Study 19 found training alone 2.8× faster than training beside two evaluation jobs. Study 20 retained selective recomputation. Checkpointing every stream added roughly 26% time on the 96% of rows that fit without it. Batching the same 96 mixed rows raised median update time from 19.93 to 21.39 s over updates 3–12. Keep the memory safeguard for long rows.

### 22 and 24 · Decoding and retrieval

**Plain language.** Guessing several words at a time helped when the main model could check them cheaply. Reading a smaller picture also helped one search model. Other pictures may need the lost detail.

**Technical.** Embedded multi-token prediction reached 1.54–1.96× conventional decode across four Qwen 3.8 27B variants at batch one. It beat DFlash2 by 3–9% on these tests. WEMM Omni image capping improved image throughput about fourfold without a measured retrieval loss. One long run per arm leaves timing variance unknown.

## Speech

### 5 and 23 · When a finished file still fails

**Plain language.** One compressed speech system sounded close enough on the tested samples. Another emitted an entire long answer that listeners could barely follow. Completion is a weak test for speech.

**Technical.** Drama3 kept four-bit affine experts in groups of 64, eight-bit routing and remaining weights, and an FP32 codec. Word error, character error and similarity were within the observed sampling noise. Realtime Venus completed 162 words and 3,120 speech codes but reached 54.94% word error on a long reply. The original speech and waveform decoders also garbled the captured conditioning. Switching decoder precision did not fix it. Retained bounded experiments only. The full conditioning comparison remains open.

## Later studies outside the 24 records

### Anima full training

**Plain language.** Giving the model fewer patches let it finish sooner. Where the patches came from changed how often the trainer had to restrain an update. Short tests also showed that a faster run could learn less.

**Technical.** Eight warmup updates shared 128 presentations, two sizes and matched noise. All 685 trainable tensors participated. Times include both checked delta exports in the active column. Queue time is separate.

| Selection | Retained | Active s | Queue s | MLX peak GB | Updates clipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 100% | 257.67 | 112.12 | 124.25 | 1/8 |
| Scattered | 50.6% | 142.46 | 92.19 | 91.27 | 8/8 |
| Progress | 50.6% | 148.79 | 17.13 | 91.28 | 8/8 |
| Static latent | 50.6% | 135.85 | 298.31 | 91.28 | 8/8 |
| Contiguous within strata | 50.6% | 137.03 | 317.10 | 91.27 | 2/8 |
| Two budgets | 50.6% | 196.29 | 336.50 | 82.40 | 2/8 |

In a separate eight-update comparison with a two-update warmup, even the dense baseline worsened flow loss against the untrained model on all 32 held-out families. Compression added 0.0008853 mean loss over dense, or 0.0003346 with EMA. The compressed EMA won on only five families. This is evidence against declaring equal learning from timing. A matched longer warmup would test whether the penalty persists. See [patch selection](../src/mlx_experiments/training/adaptive_patches.py).

### What to try to disprove next

Measure first-call and warm behavior on a smaller Apple GPU. Keep queue, setup, synchronization and end-to-end costs. Recheck maximum errors, gradients and restart state. For images, retain a matched hard prompt and score randomized pairs before reading the method labels. Publish the difference even if it costs the result.
