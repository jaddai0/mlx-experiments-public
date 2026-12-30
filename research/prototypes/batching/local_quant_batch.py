# Historical prototype. Performance estimates in comments are unverified.
"""Local quantized batch wrapper when upstream BatchGenerator lacks KV quant args."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Optional, Union

import mlx.core as mx
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import apply_top_k, apply_top_p, categorical_sampling


class _OptimizedLocalBatchGenerator(BatchGenerator):
    """BatchGenerator with grouped per-step sampling for repeated sampler configs."""

    @staticmethod
    def _sampler_signature(sampler: Optional[Callable]) -> Optional[tuple]:
        if sampler is None:
            return ("default",)
        temp = getattr(sampler, "_mlx_batch_temp", None)
        top_p = getattr(sampler, "_mlx_batch_top_p", None)
        top_k = getattr(sampler, "_mlx_batch_top_k", None)
        if temp is None or top_p is None or top_k is None:
            return None
        return ("param", float(temp), float(top_p), int(top_k))

    @staticmethod
    def _sample_group(logits: mx.array, signature: tuple, fallback: Callable[[mx.array], mx.array]) -> mx.array:
        mode = signature[0]
        if mode == "default":
            return fallback(logits)

        _, temp, top_p, top_k = signature
        if temp == 0.0:
            return mx.argmax(logits, axis=-1)

        sampled_logits = logits
        if 0.0 < top_p < 1.0:
            sampled_logits = apply_top_p(sampled_logits, top_p)
        if top_k > 0:
            sampled_logits = apply_top_k(sampled_logits, top_k)
        return categorical_sampling(sampled_logits, temp)

    def _step(
        self,
        input_tokens: mx.array,
        prompt_cache: list[Any],
        samplers: list | None,
        logits_processors: list | None,
        tokens: list[mx.array],
    ):
        batch_size = input_tokens.shape[0]

        logits = self.model(input_tokens, cache=prompt_cache)
        logits = logits[:, -1, :]

        # Keep the standard per-sequence processor application for correctness.
        if any(logits_processors):
            processed_logits = []
            for e in range(batch_size):
                sample_logits = logits[e : e + 1]
                for processor in logits_processors[e]:
                    sample_logits = processor(tokens[e], sample_logits)
                processed_logits.append(sample_logits)
            logits = mx.concatenate(processed_logits, axis=0)

        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        if not any(samplers):
            sampled = self.sampler(logprobs)
            return sampled, list(logprobs)

        signatures: list[Optional[tuple]] = [self._sampler_signature(s) for s in samplers]
        if any(sig is None for sig in signatures):
            all_samples = []
            for e in range(batch_size):
                sample_sampler = samplers[e] or self.sampler
                sampled_token = sample_sampler(logprobs[e : e + 1])
                all_samples.append(sampled_token)
            sampled = mx.concatenate(all_samples, axis=0)
            return sampled, list(logprobs)

        groups: dict[tuple, list[int]] = defaultdict(list)
        for idx, sig in enumerate(signatures):
            groups[sig].append(idx)

        sampled = mx.zeros((batch_size,), dtype=mx.int32)
        for signature, indices in groups.items():
            index_array = mx.array(indices, dtype=mx.int32)
            group_logits = logprobs[index_array]
            group_samples = self._sample_group(group_logits, signature, self.sampler)
            sampled[index_array] = group_samples

        return sampled, list(logprobs)


class LocalQuantBatchGenerator:
    """BatchGenerator-compatible wrapper with guarded KV quantization hooks."""

    Response = _OptimizedLocalBatchGenerator.Response

    def __init__(
        self,
        model,
        max_tokens: int = 128,
        stop_tokens: Optional[set] = None,
        sampler: Optional[Callable] = None,
        logits_processors: Optional[list[Callable]] = None,
        completion_batch_size: int = 32,
        prefill_batch_size: int = 8,
        prefill_step_size: int = 2048,
        prompt_progress_callback: Optional[Callable] = None,
        max_kv_size: Optional[int] = None,
        kv_bits: Optional[int] = None,
        kv_group_size: int = 64,
        quantized_kv_start: int = 0,
    ):
        self.kv_bits = kv_bits if kv_bits is not None and kv_bits > 0 else None
        self.kv_group_size = kv_group_size
        self.quantized_kv_start = quantized_kv_start
        self._active_cache_quantization_done = False

        effective_max_kv_size = None if self.kv_bits is not None else max_kv_size
        self._generator = _OptimizedLocalBatchGenerator(
            model,
            max_tokens=max_tokens,
            stop_tokens=stop_tokens,
            sampler=sampler,
            logits_processors=logits_processors,
            completion_batch_size=completion_batch_size,
            prefill_batch_size=prefill_batch_size,
            prefill_step_size=prefill_step_size,
            prompt_progress_callback=prompt_progress_callback,
            max_kv_size=effective_max_kv_size,
        )

    def _offset_value(self, cache_entry: Any) -> Optional[int]:
        offset = getattr(cache_entry, "offset", None)
        if offset is None:
            return None
        if isinstance(offset, (int, float)):
            return int(offset)
        if hasattr(offset, "item"):
            try:
                return int(offset.item())
            except Exception:
                return None
        return None

    @staticmethod
    def _is_quantized_cache_entry(cache_entry: Any) -> bool:
        return type(cache_entry).__name__ == "QuantizedKVCache"

    def _quantize_cache_entry(self, cache_entry: Any) -> tuple[Any, bool]:
        if self.kv_bits is None:
            return cache_entry, False
        if self._is_quantized_cache_entry(cache_entry):
            return cache_entry, False
        to_quantized = getattr(cache_entry, "to_quantized", None)
        if not callable(to_quantized):
            return cache_entry, False
        offset_value = self._offset_value(cache_entry)
        if offset_value is not None and offset_value < self.quantized_kv_start:
            return cache_entry, True
        try:
            return to_quantized(group_size=self.kv_group_size, bits=self.kv_bits), False
        except NotImplementedError:
            return cache_entry, False

    def _maybe_quantize_prompt_cache(self, prompt_cache: Any) -> tuple[Any, bool]:
        if self.kv_bits is None or not isinstance(prompt_cache, list):
            return prompt_cache, False
        retry_required = False
        for idx, entry in enumerate(prompt_cache):
            updated_entry, needs_retry = self._quantize_cache_entry(entry)
            prompt_cache[idx] = updated_entry
            retry_required = retry_required or needs_retry
        return prompt_cache, retry_required

    def _maybe_quantize_unprocessed(self) -> None:
        if self.kv_bits is None:
            return
        updated = []
        retry_required = False
        for uid, prompt, max_tokens, cache, sampler, logits_processors in self._generator.unprocessed_prompts:
            quantized_cache, needs_retry = self._maybe_quantize_prompt_cache(cache)
            retry_required = retry_required or needs_retry
            updated.append(
                (
                    uid,
                    prompt,
                    max_tokens,
                    quantized_cache,
                    sampler,
                    logits_processors,
                )
            )
        self._generator.unprocessed_prompts = updated
        self._active_cache_quantization_done = not retry_required

    def _maybe_quantize_active_batch(self) -> None:
        if self.kv_bits is None or self._active_cache_quantization_done:
            return
        active_batch = self._generator.active_batch
        if active_batch is None:
            return
        if not hasattr(active_batch, "cache"):
            self._active_cache_quantization_done = True
            return
        _, retry_required = self._maybe_quantize_prompt_cache(active_batch.cache)
        self._active_cache_quantization_done = not retry_required

    def insert(
        self,
        prompts,
        max_tokens: Union[list[int], int, None] = None,
        caches=None,
        samplers: list | None = None,
        logits_processors: list | None = None,
    ):
        self._active_cache_quantization_done = False
        if caches is not None:
            caches = [self._maybe_quantize_prompt_cache(cache)[0] for cache in caches]
        uids = self._generator.insert(
            prompts=prompts,
            max_tokens=max_tokens,
            caches=caches,
            samplers=samplers,
            logits_processors=logits_processors,
        )
        self._maybe_quantize_unprocessed()
        return uids

    def remove(self, uids, return_prompt_caches: bool = False):
        return self._generator.remove(uids, return_prompt_caches=return_prompt_caches)

    @property
    def prompt_cache_nbytes(self):
        return self._generator.prompt_cache_nbytes

    def stats(self):
        return self._generator.stats()

    def next(self):
        responses = self._generator.next()
        self._maybe_quantize_active_batch()
        return responses

    def close(self):
        self._generator.close()
