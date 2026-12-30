# Earlier inference experiments

These are historical sources. They sit outside the installed package. Some assume the MLX-LM or MLX-VLM API of their day. Comments with speed, memory or quality estimates are original hypotheses unless a paired comparison appears in the [study register](../README.md). No model weights are included.

| Question | Technical trail | What could break |
| --- | --- | --- |
| Can one token take a shorter path through the model? | [First mixture-of-experts kernel](moe/fast_single_token_moe.py) and [SIMD revision](moe/fast_single_token_moe_v2.py) | The second version changes from a threadgroup tree to one SIMD group per row. It assumes one token, dense experts and a particular routing rule. It cannot stand in for a quantized or sharded run. |
| Can a model remember the image while it generates more text? | [Vision cache](vision/vision_kv_cache.py), [first failing case](vision/test_bug_scenario.py), [mask regression](vision/test_attention_mask_fix.py) | The early mask counted the new text and overlooked cached text. Subsequent calls could produce incompatible key and mask lengths. |
| Can we skip parts of a picture? | [Token pruning](vision/vision_token_pruner.py) and [3D position encoding](vision/rope3d_mlx.py) | A rare word might occupy one low-scoring patch. Test text accuracy and spatial order before timing. |
| Can we replace attention or move experts? | [Linear attention](vision/lightning_attention.py), [three-axis variant](vision/lightning_attention_3d.py), [offloading](vision/offloaded_moe.py) and [prefetch](vision/speculative_moe.py) | An approximation changes the model. A cache miss can consume the entire gain from prefetch. |
| Does serving more requests together help? | [Batch control](batching/core.py), [local quantized path](batching/local_quant_batch.py), [vision path](batching/vlm.py) | A throughput ratio without the same token counts can reward a shorter answer. Compare total work, time to first token and tail latency. |

Keep unsuccessful versions beside their successors. Their presence records the experiment and gives no assurance that an old script runs on current dependencies.
