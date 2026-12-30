# Results that changed the question

These cases come from dated test reports and incident reviews outside the structured register. They include mistakes in the experiments themselves. Only the small probes and published counts can be checked from this checkout alone.

## April 17 · Two steps were too short

**What happened.** The first two training steps finished. Loss fell from 20.59 to 11.41. The third step hit a resource limit. The computer eventually restarted. A two-step test would have cleared the job.

**Technical record.** The Qwen3.5 4B four-bit LoRA run used a development build of MLX 0.31.2. In training, 24 of 32 layers took a recurrent fallback that built a graph one token at a time. Metal reported a limit of 499,000 resources. Roughly 300 GB of wired pages persisted after the worker exited. The sequence of events supports a resource-pressure diagnosis. It cannot assign the kernel panic to a specific allocation. Check graph growth across long examples, backward passes and multiple updates before declaring a configuration usable.

## July 30 · A timing test manufactured a win

**What happened.** One runner took every turn in the morning. The second took every turn in the afternoon. Any change in the weather looked like a difference between the runners. Our timing program did the same thing.

**Technical record.** A review of the Anima benchmark found a 3.90% session shift confounded with a reported 3.755% RMSNorm gain. Even a permutation test with p = 0.0079 could not separate time from method. We withdrew that speed claim. In a simulation of two identical methods with 12% linear drift and ten trials each, the blocked schedule produced an apparent −6.141% delta. Interleaving reduced it to −0.598%. A second mistake used twice the observed range as a threshold. Its simulated threshold grew from 6.994% to 27.526% as trials rose from two to forty per method. More evidence made acceptance harder. Alternate methods and compare paired measurements. The audit used stored data and simulation, so it cannot supply the missing fair RMSNorm timing.

## August · A vision path lost the picture

**What happened.** A model received hundreds of spaces reserved for a picture. The picture had been put into those spaces. The next stage rebuilt the prompt from scratch and erased it. The model could still produce words.

**Technical record.** In a local Nemotron Diffusion VLM 8B build the image occupied 414 of 480 prompt positions. Linear speculation used the merged embeddings. The block-diffusion prefill embedded the placeholder IDs again. Earlier runs through that branch cannot count as image tests. Passing through the merged embeddings fixed five regressions and passed seven end-to-end checks. A separate text-only degenerate response survived the fix. The wider suite had three pre-existing failures in 2,158 tests. One comparison also used the wrong saved prompt. Remeasuring the old build gave 224 tokens in 101 forwards. The patched path matched those values.

## August 18–19 · Four measurements that looked inconsistent

**What happened.** A model that guesses ahead can write quickly if the guesses are easy. Let it run past the point where it would have stopped and the job changes. Counting the extra words made the machine look faster.

| What the earlier claim missed | Measured on the local 8B BF16 build |
| --- | --- |
| The supposed 74 tokens/s ceiling treated accepted tokens per pass as fixed. | Same 501-token image prompt, eight initial guesses. With stopping enabled, 204 tokens took 99 passes at 66.2 decode tokens/s. Suppressing the stop produced 512 in 131 at 107.5. Withdraw the ceiling. |
| A limit on guesses need never be reached. | On a different 64-token test, caps of 2, 3, 4, 8 and 32 took 64, 48, 44, 42 and 42 passes. All output hashes agreed. In a separate stack test widths 1 and 5 took 25.00 and 24.97 ms. Width 16 took 44.40. |
| A lookup found zero adapter matches by name. | The loader remapped all 34 layers. Five interleaved pairs took median 4.8111 versus 4.7095 s. The draft adapter cut passes from 153 to 147 on one 237-token response. Output bytes agreed. The advantage was small. |
| A numerical error can flip a threshold yet leave one workload untouched. | In 12 synthetic cases, BF16 confidence crossed the 0.9 threshold incorrectly once, 0.8828 versus FP32's 0.9307. The 128-token image run used 79 passes with BF16, FP32 and restored BF16. All three hashes matched. |

## August 21–22 · The first row passed

**What happened.** Ask the same question four times in one batch. With deterministic decoding the answers should agree. The first was correct. Checking only that answer hid the problem.

**Technical record.** On the tested MLX 0.31.2 build, identical input rows diverged in rotary position encoding at sequence length one and batch size above one. Prefill and single-row tests missed it. With eight rows the historical 169.8 tokens/s result was invalid. Tests of 0.32.0 and 0.32.1 restored agreement. The latter reached 230.5 tokens/s in a 48-token text test. A separate MiniCPM path never called this primitive in the measured run. Test the actual call path before extrapolating.

Run `python research/diagnostics/rope_rows.py` on an idle Apple GPU to check four identical rows against row zero. The December 30 rerun on MLX 0.32.5 found zero spread. It cannot detect an error common to every row. Use a separate mathematical reference and a whole-model comparison for stronger evidence.

## September 16 · The vision transplant plateaued

**What happened.** Two models used the same visual encoder. They still read charts very differently. More lessons and a teacher failed to close the gap. One apparent weakness in descriptions also depended on how long the answers were.

**Technical record.** The Nemotron 3B recovery experiment trained a projector and rank-16 adapters, about 41.49 million parameters. At step 600 the model scored 44.8 versus donor Ministral's 67.1 on 1,000 ChartQA examples, and 79.9 versus 91.3 on the document test. Progress stalled near update 500. Gold-answer distillation and the later chart-heavy run failed the preregistered checks. Page reading slipped by 4.1 points even in the no-teacher control. On-policy reverse KL yielded no clear gain. The donor averaged 178 words per description versus 76. Matching length reversed the ordering on mentions of reference content. That result weakens a claim about perception based on raw mention counts. It leaves the chart gap unexplained.

## September 25 · Memory survived the tensors

**What happened.** An answer finished. Its working memory stayed reserved. Each new answer needed a slightly different size. The first attempt died. We mistook the cause and repeated it. The second attempt ended the desktop session.

**Technical record.** The Qwen 27B teacher capture scored a 248,000-token vocabulary with roughly 3 GB of variable-shaped scratch per answer. Cache growth approached 70 GB in 20 seconds. One controlled 20 GB allocation later showed zero active MLX bytes and a 20.3 GB process footprint after release to cache. The first job fell to low swap. The second preceded a window-server watchdog logout. Boot time stayed fixed. With bounded scratch and cache controls the capture finished at roughly 22 GB peak footprint, 1,878,654 tokens in 125 minutes including 10.5 minutes of pauses.

The trained prediction head improved offline sampled acceptance from 0.7053 to 0.7421 after 1,320 updates. Across 18 live pairs it moved 52.56 to 52.80 tokens/s. The paired bootstrap ratio was 1.005 with 95% interval 0.971–1.037. Prose and technical prompts moved in opposite directions. Kept the stock head. Quantization's contribution remained open.

## December 11 · Sharing a latent took four attempts

**What happened.** The same picture had four captions. We had been asking the image encoder to look at it four times. Sharing what it saw nearly halved preparation time on one sample. The route there included a memory failure and a comparison that crashed.

**Technical record.** The first two attempts hit import and device scheduling bugs. The third lacked a cache cap and was killed under low swap. Other processes were lost too. The fourth completed but NumPy could not compare BF16 directly. Comparing the underlying bits on CPU verified all 204 rows, including conditioning, identity and size. A schema mismatch also made negative and preview entries regenerate. The reader and writer were brought into agreement.

One old-first test of 54 distinct images cut VAE calls from 204 to 54, encoding from 158.44 to 80.93 s and storage from 723 to 516 MB. Both arms used a fresh cache. The times exclude the failed attempts. They measure preparation, with no estimate of variance. This reuse depends on deterministic encoding and identical pixel transforms. A new random crop per caption would break that assumption.

[Training checks and timing data](diagnostics/) · [Study register](studies.json) · [MOSS inference](moss/)
