# Historical prototype. Performance estimates in comments are unverified.
"""
Core batch inference functionality for MLX models.

Benchmark Results (GLM-4.7 6-bit on M3 Ultra):
  Batch=1: 15.48 tok/s, 64.6 ms/token
  Batch=2: 22.21 tok/s, 1.43x speedup
  Batch=4: 27.10 tok/s, 1.75x speedup
  Batch=8: 33.27 tok/s, 2.15x speedup

Optimal batch sizes:
  - Interactive with variations: 2-4
  - Batch processing: 8
  - Memory constrained: 4
"""

from collections import OrderedDict
from dataclasses import dataclass
import inspect
import json
import time
from typing import Any, Optional, Sequence, Union

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_logits_processors, make_sampler

from .local_quant_batch import LocalQuantBatchGenerator


@dataclass
class BatchResult:
    """Result from batch generation."""

    responses: list[str]
    total_tokens: int
    elapsed_time: float
    tokens_per_second: float
    batch_size: int
    requested_tokens: int = 0
    over_generation_tokens: int = 0
    generator_mode: str = "upstream_batch"

    @property
    def per_sequence_tps(self) -> float:
        if self.batch_size <= 0:
            return 0.0
        return self.tokens_per_second / self.batch_size


class BatchInference:
    """
    Batch inference wrapper for MLX models.

    Usage:
        bi = BatchInference("/path/to/model")

        # Generate N variations of a prompt
        results = bi.generate_variations("Write a poem about stars", n=4)

        # Process multiple different prompts
        results = bi.process_batch(["prompt1", "prompt2", "prompt3"])
    """

    # Optimal batch sizes based on benchmarking
    OPTIMAL_BATCH_SIZES = {
        "interactive": 4,  # Best balance of speed vs latency
        "throughput": 8,  # Maximum throughput
        "memory_safe": 4,  # Conservative for large models
    }
    SINGLE_FASTPATH_MODES = {"auto", "direct_generate", "single_batch"}

    def __init__(
        self,
        model_path: str,
        default_max_tokens: int = 256,
        default_batch_size: int = 4,
        max_kv_size: Optional[int] = None,
        kv_bits: Optional[int] = 8,
        kv_group_size: int = 64,
        quantized_kv_start: int = 0,
        prefill_step_size: int = 2048,
        single_fastpath: bool = True,
        single_fastpath_mode: str = "auto",
        single_kv_short_max_tokens: int = 128,
        single_canary_tokens: int = 32,
        single_canary_runs: int = 2,
        force_local_quant_batch: bool = False,
    ):
        """
        Initialize batch inference.

        Args:
            model_path: Path to MLX model directory
            default_max_tokens: Default max tokens per response
            default_batch_size: Default batch size (4 recommended)
            kv_bits: KV cache quantization bits (None disables quantization)
            kv_group_size: KV quantization group size
            quantized_kv_start: Token offset to start KV quantization
            prefill_step_size: Prefill chunk size for long prompts
            single_fastpath_mode: bs=1 strategy mode (auto/direct_generate/single_batch)
            single_kv_short_max_tokens: Delay KV quantization for short bs=1 requests
            single_canary_tokens: Token budget for one-time bs=1 canary benchmarking
            single_canary_runs: Number of measured runs per canary strategy
        """
        if single_fastpath_mode not in self.SINGLE_FASTPATH_MODES:
            raise ValueError(
                "single_fastpath_mode must be one of "
                f"{sorted(self.SINGLE_FASTPATH_MODES)}, got {single_fastpath_mode!r}"
            )
        if single_kv_short_max_tokens < 1:
            raise ValueError("single_kv_short_max_tokens must be >= 1")
        if single_canary_tokens < 1:
            raise ValueError("single_canary_tokens must be >= 1")
        if single_canary_runs < 1:
            raise ValueError("single_canary_runs must be >= 1")

        self.model_path = model_path
        self.default_max_tokens = default_max_tokens
        self.default_batch_size = default_batch_size
        self.max_kv_size = max_kv_size
        self.kv_bits = kv_bits
        self.kv_group_size = kv_group_size
        self.quantized_kv_start = quantized_kv_start
        self.prefill_step_size = prefill_step_size
        self.single_fastpath = single_fastpath
        self.single_fastpath_mode = single_fastpath_mode
        self.single_kv_short_max_tokens = single_kv_short_max_tokens
        self.single_canary_tokens = single_canary_tokens
        self.single_canary_runs = single_canary_runs
        self.force_local_quant_batch = force_local_quant_batch

        self._model = None
        self._tokenizer = None
        self._batch_generator_params = set(inspect.signature(BatchGenerator.__init__).parameters.keys())
        self._generate_params = set(inspect.signature(generate).parameters.keys())
        self._supports_quantized_kv = all(
            key in self._batch_generator_params for key in ("kv_bits", "kv_group_size", "quantized_kv_start")
        )
        self._prefer_local_quant_batch = bool(
            self.kv_bits is not None and (self.force_local_quant_batch or not self._supports_quantized_kv)
        )
        self._single_strategy_cache: dict[str, str] = {}
        self._sampler_cache: OrderedDict[tuple[float, float, int], Any] = OrderedDict()
        self._logits_processors_cache: OrderedDict[tuple[float], tuple[Any, ...]] = OrderedDict()
        self._sampler_cache_max_size = 128
        self._logits_processors_cache_max_size = 128
        self._log_event(
            "batch_inference_initialized",
            model_path=self.model_path,
            kv_bits=self.kv_bits,
            kv_group_size=self.kv_group_size,
            quantized_kv_start=self.quantized_kv_start,
            max_kv_size=self.max_kv_size,
            single_fastpath=self.single_fastpath,
            single_fastpath_mode=self.single_fastpath_mode,
            single_kv_short_max_tokens=self.single_kv_short_max_tokens,
            single_canary_tokens=self.single_canary_tokens,
            single_canary_runs=self.single_canary_runs,
            force_local_quant_batch=self.force_local_quant_batch,
            supports_quantized_kv=self._supports_quantized_kv,
            prefer_local_quant_batch=self._prefer_local_quant_batch,
        )

    def _log_event(self, event: str, **fields) -> None:
        payload = {"event": event, **fields}
        print(f"[mlx-batch] {json.dumps(payload, sort_keys=True, default=str)}")

    def _ensure_loaded(self):
        """Lazy load model on first use."""
        if self._model is None:
            print(f"Loading model from {self.model_path}...")
            self._model, self._tokenizer = load(self.model_path)
            mx.eval(self._model.parameters())
            print("Model loaded.")

    @property
    def model(self):
        self._ensure_loaded()
        return self._model

    @property
    def tokenizer(self):
        self._ensure_loaded()
        return self._tokenizer

    def _normalize_per_prompt(
        self,
        value: Optional[Union[float, int, Sequence[Union[float, int]]]],
        batch_size: int,
        default_value: Union[float, int],
        name: str,
    ) -> list[Union[float, int]]:
        if value is None:
            return [default_value] * batch_size
        if isinstance(value, (int, float)):
            return [value] * batch_size
        values = list(value)
        if len(values) != batch_size:
            raise ValueError(f"{name} length mismatch: expected {batch_size}, got {len(values)}")
        return values

    def _normalize_max_tokens(
        self,
        max_tokens: Optional[Union[int, Sequence[int]]],
        batch_size: int,
    ) -> list[int]:
        values = self._normalize_per_prompt(
            max_tokens,
            batch_size=batch_size,
            default_value=self.default_max_tokens,
            name="max_tokens",
        )
        normalized = [int(v) for v in values]
        if any(v < 1 for v in normalized):
            raise ValueError("All max_tokens values must be >= 1")
        return normalized

    @staticmethod
    def _percentile(values: list[float], pct: float) -> float:
        if not values:
            return 0.0
        if len(values) == 1:
            return values[0]
        ordered = sorted(values)
        idx = (len(ordered) - 1) * pct
        low = int(idx)
        high = min(low + 1, len(ordered) - 1)
        frac = idx - low
        return ordered[low] * (1 - frac) + ordered[high] * frac

    @staticmethod
    def _build_sampler_uncached(temperature: float, top_p: float, top_k: int):
        sampler = make_sampler(temp=temperature, top_p=top_p, top_k=top_k)
        try:
            setattr(sampler, "_mlx_batch_temp", float(temperature))
            setattr(sampler, "_mlx_batch_top_p", float(top_p))
            setattr(sampler, "_mlx_batch_top_k", int(top_k))
        except Exception:
            pass
        return sampler

    @staticmethod
    def _build_logits_processors_uncached(repetition_penalty: float):
        if repetition_penalty == 1.0:
            return []
        processors = make_logits_processors(repetition_penalty=repetition_penalty)
        for processor in processors:
            try:
                setattr(processor, "_mlx_batch_repetition_penalty", float(repetition_penalty))
            except Exception:
                pass
        return processors

    @staticmethod
    def _touch_lru(cache: OrderedDict, key: Any, value: Any, max_size: int) -> Any:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > max_size:
            cache.popitem(last=False)
        return value

    def _build_sampler(self, temperature: float, top_p: float, top_k: int):
        key = (float(temperature), float(top_p), int(top_k))
        cached = self._sampler_cache.get(key)
        if cached is not None:
            self._sampler_cache.move_to_end(key)
            return cached
        sampler = self._build_sampler_uncached(
            temperature=key[0],
            top_p=key[1],
            top_k=key[2],
        )
        return self._touch_lru(self._sampler_cache, key, sampler, self._sampler_cache_max_size)

    def _build_logits_processors(self, repetition_penalty: float):
        penalty = float(repetition_penalty)
        key = (penalty,)
        cached = self._logits_processors_cache.get(key)
        if cached is not None:
            self._logits_processors_cache.move_to_end(key)
            return list(cached)

        processors = tuple(self._build_logits_processors_uncached(repetition_penalty=penalty))
        self._touch_lru(
            self._logits_processors_cache,
            key,
            processors,
            self._logits_processors_cache_max_size,
        )
        return list(processors)

    def _single_strategy_cache_key(self) -> str:
        return (
            f"{self.model_path}|kv_bits={self.kv_bits}|kv_group={self.kv_group_size}|"
            f"qstart={self.quantized_kv_start}|prefill={self.prefill_step_size}"
        )

    def _effective_single_quantized_kv_start(self, *, prompt_tokens: int, max_tokens: int) -> int:
        if self.kv_bits is None:
            return self.quantized_kv_start
        if int(max_tokens) <= self.single_kv_short_max_tokens:
            return int(prompt_tokens) + int(max_tokens) + 1
        return self.quantized_kv_start

    def _effective_max_kv_size(self, quantized_kv_enabled: bool) -> Optional[int]:
        # Rotating cache quantization is not implemented in mlx_lm.
        if quantized_kv_enabled and self.max_kv_size is not None:
            return None
        return self.max_kv_size

    def _single_generate_kwargs(self, overrides: dict, *, quantized_kv_start: Optional[int] = None) -> dict:
        quantized_kv_enabled = self.kv_bits is not None
        effective_quantized_kv_start = (
            self.quantized_kv_start if quantized_kv_start is None else int(quantized_kv_start)
        )
        kwargs = {
            "prefill_step_size": self.prefill_step_size,
            "max_kv_size": self._effective_max_kv_size(quantized_kv_enabled),
            "kv_bits": self.kv_bits if quantized_kv_enabled else None,
            "kv_group_size": self.kv_group_size,
            "quantized_kv_start": effective_quantized_kv_start,
        }
        kwargs.update(overrides)
        return {k: v for k, v in kwargs.items() if k in self._generate_params}

    def _upstream_batch_kwargs(self, overrides: dict, quantized_kv_enabled: bool) -> dict:
        kwargs = {
            "prefill_step_size": self.prefill_step_size,
            "max_kv_size": self._effective_max_kv_size(quantized_kv_enabled),
        }
        if quantized_kv_enabled and self._supports_quantized_kv:
            kwargs.update(
                {
                    "kv_bits": self.kv_bits,
                    "kv_group_size": self.kv_group_size,
                    "quantized_kv_start": self.quantized_kv_start,
                }
            )
        kwargs.update(overrides)
        return {k: v for k, v in kwargs.items() if k in self._batch_generator_params}

    def _should_use_local_quant_batch(self, quantized_kv_enabled: bool, force_upstream: bool) -> bool:
        if force_upstream or not quantized_kv_enabled:
            return False
        if self.force_local_quant_batch:
            return True
        return not self._supports_quantized_kv

    def _build_batch_generator(self, *, quantized_kv_enabled: bool, force_upstream: bool, overrides: dict):
        generator_overrides = dict(overrides)
        resolved_prefill_step_size = int(generator_overrides.pop("prefill_step_size", self.prefill_step_size))
        resolved_max_kv_size = generator_overrides.pop(
            "max_kv_size",
            self._effective_max_kv_size(quantized_kv_enabled),
        )
        resolved_kv_bits = generator_overrides.pop(
            "kv_bits",
            self.kv_bits if quantized_kv_enabled else None,
        )
        resolved_kv_group_size = int(generator_overrides.pop("kv_group_size", self.kv_group_size))
        resolved_quantized_kv_start = int(generator_overrides.pop("quantized_kv_start", self.quantized_kv_start))

        use_local_quant = self._should_use_local_quant_batch(
            quantized_kv_enabled=quantized_kv_enabled,
            force_upstream=force_upstream,
        )
        if use_local_quant:
            mode = "local_quant_batch"
            generator = LocalQuantBatchGenerator(
                self.model,
                stop_tokens=self.tokenizer.eos_token_ids,
                prefill_step_size=resolved_prefill_step_size,
                max_kv_size=resolved_max_kv_size,
                kv_bits=resolved_kv_bits,
                kv_group_size=resolved_kv_group_size,
                quantized_kv_start=resolved_quantized_kv_start,
                **generator_overrides,
            )
            self._log_event(
                "batch_generator_selected",
                mode=mode,
                quantized_kv_enabled=quantized_kv_enabled,
                effective_max_kv_size=resolved_max_kv_size,
                quantized_kv_start=resolved_quantized_kv_start,
            )
            return generator, mode

        mode = "upstream_batch"
        if quantized_kv_enabled and self.kv_bits is not None and not self._supports_quantized_kv:
            self._log_event(
                "quantized_kv_unsupported_by_upstream_batch_generator",
                mode=mode,
                kv_bits=self.kv_bits,
                kv_group_size=self.kv_group_size,
                quantized_kv_start=resolved_quantized_kv_start,
            )
        kwargs = self._upstream_batch_kwargs(
            overrides={
                "prefill_step_size": resolved_prefill_step_size,
                "max_kv_size": resolved_max_kv_size,
                "kv_bits": resolved_kv_bits,
                "kv_group_size": resolved_kv_group_size,
                "quantized_kv_start": resolved_quantized_kv_start,
                **generator_overrides,
            },
            quantized_kv_enabled=quantized_kv_enabled,
        )
        generator = BatchGenerator(
            self.model,
            stop_tokens=self.tokenizer.eos_token_ids,
            **kwargs,
        )
        self._log_event(
            "batch_generator_selected",
            mode=mode,
            quantized_kv_enabled=quantized_kv_enabled,
            effective_max_kv_size=kwargs.get("max_kv_size"),
        )
        return generator, mode

    def _run_batch_generation(
        self,
        tokenized_prompts: list[list[int]],
        max_tokens: list[int],
        samplers: list,
        logits_processors: list[list],
        *,
        quantized_kv_enabled: bool,
        force_upstream: bool = False,
        **kwargs,
    ) -> tuple[list[str], int, str]:
        generator, generator_mode = self._build_batch_generator(
            quantized_kv_enabled=quantized_kv_enabled,
            force_upstream=force_upstream,
            overrides=kwargs,
        )
        try:
            uids = generator.insert(
                tokenized_prompts,
                max_tokens=max_tokens,
                samplers=samplers,
                logits_processors=logits_processors,
            )
            generated_tokens: dict[int, list[int]] = {uid: [] for uid in uids}

            while responses := generator.next():
                for response in responses:
                    if response.finish_reason != "stop":
                        generated_tokens[response.uid].append(response.token)

            texts = [self.tokenizer.decode(generated_tokens[uid]) for uid in uids]
            actual_generated_tokens = sum(len(generated_tokens[uid]) for uid in uids)
            return texts, actual_generated_tokens, generator_mode
        finally:
            generator.close()

    def _batch_generate_with_controls(
        self,
        tokenized_prompts: list[list[int]],
        max_tokens: list[int],
        samplers: list,
        logits_processors: list[list],
        **kwargs,
    ) -> tuple[list[str], int, str]:
        quantized_kv_enabled = self.kv_bits is not None
        try:
            return self._run_batch_generation(
                tokenized_prompts=tokenized_prompts,
                max_tokens=max_tokens,
                samplers=samplers,
                logits_processors=logits_processors,
                quantized_kv_enabled=quantized_kv_enabled,
                force_upstream=False,
                **kwargs,
            )
        except Exception as exc:
            if not quantized_kv_enabled or not self._should_use_local_quant_batch(True, False):
                raise
            signature = f"{exc.__class__.__name__}: {exc}"
            self._log_event(
                "local_quant_batch_failed_fallback_upstream",
                model_path=self.model_path,
                exception=signature,
            )
            return self._run_batch_generation(
                tokenized_prompts=tokenized_prompts,
                max_tokens=max_tokens,
                samplers=samplers,
                logits_processors=logits_processors,
                quantized_kv_enabled=False,
                force_upstream=True,
                **kwargs,
            )

    def _estimate_generated_tokens(self, text: str, requested_tokens: int) -> int:
        try:
            estimated = len(self.tokenizer.encode(text))
        except Exception:
            estimated = max(1, len(text.split())) if text else 0
        return min(max(int(estimated), 0), int(requested_tokens))

    def _run_single_direct_generate(
        self,
        *,
        prompt: str,
        max_tokens: int,
        sampler: Any,
        logits_processors: list[Any],
        prompt_tokens: int,
        **kwargs,
    ) -> tuple[str, int]:
        effective_quantized_kv_start = self._effective_single_quantized_kv_start(
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
        )
        generation_kwargs = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "verbose": False,
            "sampler": sampler,
            **self._single_generate_kwargs(
                kwargs,
                quantized_kv_start=effective_quantized_kv_start,
            ),
        }
        if logits_processors:
            generation_kwargs["logits_processors"] = logits_processors

        text = generate(self.model, self.tokenizer, **generation_kwargs)
        generated_tokens = self._estimate_generated_tokens(text, requested_tokens=max_tokens)
        return text, generated_tokens

    def _run_single_batch_generate(
        self,
        *,
        prompt: str,
        tokenized_prompt: Optional[list[int]],
        max_tokens: int,
        sampler: Any,
        logits_processors: list[Any],
        prompt_tokens: int,
        **kwargs,
    ) -> tuple[str, int]:
        tokenized_prompt = tokenized_prompt if tokenized_prompt is not None else self.tokenizer.encode(prompt)
        effective_quantized_kv_start = self._effective_single_quantized_kv_start(
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
        )
        generation_kwargs = dict(kwargs)
        if self.kv_bits is not None:
            generation_kwargs["quantized_kv_start"] = effective_quantized_kv_start

        responses, generated_tokens, generator_mode = self._batch_generate_with_controls(
            tokenized_prompts=[tokenized_prompt],
            max_tokens=[max_tokens],
            samplers=[sampler],
            logits_processors=[logits_processors],
            **generation_kwargs,
        )
        if generator_mode != "upstream_batch":
            self._log_event(
                "single_batch_generator_mode",
                mode=generator_mode,
                model_path=self.model_path,
            )
        return (responses[0] if responses else ""), int(generated_tokens)

    def _run_single_mode(
        self,
        mode: str,
        *,
        prompt: str,
        tokenized_prompt: Optional[list[int]],
        max_tokens: int,
        sampler: Any,
        logits_processors: list[Any],
        prompt_tokens: int,
        **kwargs,
    ) -> tuple[str, int]:
        if mode == "direct_generate":
            return self._run_single_direct_generate(
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
                prompt_tokens=prompt_tokens,
                **kwargs,
            )
        if mode == "single_batch":
            return self._run_single_batch_generate(
                prompt=prompt,
                tokenized_prompt=tokenized_prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
                prompt_tokens=prompt_tokens,
                **kwargs,
            )
        raise ValueError(f"Unsupported single mode: {mode}")

    def _select_auto_single_fastpath_mode(self) -> str:
        cache_key = self._single_strategy_cache_key()
        cached = self._single_strategy_cache.get(cache_key)
        if cached is not None:
            return cached

        canary_prompt = "Single fastpath canary: reply with OK."
        canary_tokenized_prompt = self.tokenizer.encode(canary_prompt)
        canary_prompt_tokens = len(canary_tokenized_prompt)
        sampler = self._build_sampler(temperature=0.0, top_p=1.0, top_k=0)
        logits_processors = self._build_logits_processors(repetition_penalty=1.0)

        timings: dict[str, float] = {}
        failures: dict[str, str] = {}
        for mode in ("direct_generate", "single_batch"):
            try:
                self._run_single_mode(
                    mode,
                    prompt=canary_prompt,
                    tokenized_prompt=canary_tokenized_prompt,
                    max_tokens=self.single_canary_tokens,
                    sampler=sampler,
                    logits_processors=logits_processors,
                    prompt_tokens=canary_prompt_tokens,
                )
                latencies: list[float] = []
                for _ in range(self.single_canary_runs):
                    start = time.perf_counter()
                    self._run_single_mode(
                        mode,
                        prompt=canary_prompt,
                        tokenized_prompt=canary_tokenized_prompt,
                        max_tokens=self.single_canary_tokens,
                        sampler=sampler,
                        logits_processors=logits_processors,
                        prompt_tokens=canary_prompt_tokens,
                    )
                    latencies.append(time.perf_counter() - start)
                timings[mode] = self._percentile(latencies, 0.50)
            except Exception as exc:
                failures[mode] = f"{exc.__class__.__name__}: {exc}"

        selected_mode = "direct_generate"
        direct_p50 = timings.get("direct_generate")
        single_batch_p50 = timings.get("single_batch")
        if direct_p50 is None and single_batch_p50 is not None:
            selected_mode = "single_batch"
        elif direct_p50 is not None and single_batch_p50 is not None and direct_p50 > 0:
            improvement = (direct_p50 - single_batch_p50) / direct_p50
            if improvement >= 0.03:
                selected_mode = "single_batch"

        self._single_strategy_cache[cache_key] = selected_mode
        self._log_event(
            "single_fastpath_canary_selected",
            cache_key=cache_key,
            selected_mode=selected_mode,
            direct_generate_p50=direct_p50,
            single_batch_p50=single_batch_p50,
            failures=failures,
            measured_runs=self.single_canary_runs,
            canary_tokens=self.single_canary_tokens,
        )
        return selected_mode

    def _resolve_single_fastpath_mode(self) -> str:
        if not self.single_fastpath:
            return "direct_generate"
        if self.single_fastpath_mode != "auto":
            return self.single_fastpath_mode
        return self._select_auto_single_fastpath_mode()

    def _generate_single_with_metrics(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        **kwargs,
    ) -> tuple[str, int, str]:
        tokenized_prompt = self.tokenizer.encode(prompt)
        prompt_tokens = len(tokenized_prompt)
        sampler = self._build_sampler(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        logits_processors = self._build_logits_processors(repetition_penalty=repetition_penalty)
        mode = self._resolve_single_fastpath_mode()

        try:
            text, generated_tokens = self._run_single_mode(
                mode,
                prompt=prompt,
                tokenized_prompt=tokenized_prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
                prompt_tokens=prompt_tokens,
                **kwargs,
            )
            return text, int(generated_tokens), mode
        except Exception as exc:
            if mode == "direct_generate":
                raise
            signature = f"{exc.__class__.__name__}: {exc}"
            self._single_strategy_cache[self._single_strategy_cache_key()] = "direct_generate"
            self._log_event(
                "single_fastpath_runtime_fallback",
                selected_mode=mode,
                fallback_mode="direct_generate",
                exception=signature,
            )
            text, generated_tokens = self._run_single_mode(
                "direct_generate",
                prompt=prompt,
                tokenized_prompt=tokenized_prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
                prompt_tokens=prompt_tokens,
                **kwargs,
            )
            return text, int(generated_tokens), "direct_generate"

    def generate_single(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        **kwargs,
    ) -> str:
        """Generate single response."""
        resolved_max_tokens = int(max_tokens or self.default_max_tokens)
        text, _, _ = self._generate_single_with_metrics(
            prompt=prompt,
            max_tokens=resolved_max_tokens,
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
            **kwargs,
        )
        return text

    def generate_variations(
        self,
        prompt: str,
        n: int = 4,
        max_tokens: Optional[int] = None,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        **kwargs,
    ) -> BatchResult:
        """
        Generate N variations of the same prompt.

        This is ideal for creative writing - get multiple drafts at once.

        Args:
            prompt: The prompt to generate variations for
            n: Number of variations (2-8 recommended)
            max_tokens: Max tokens per response
            temperature: Higher = more variation (0.7-1.0 for creative)
            top_p: Nucleus sampling
            top_k: Top-k sampling cutoff
            repetition_penalty: Penalty for repeated tokens

        Returns:
            BatchResult with all variations
        """
        return self.process_batch(
            prompts=[prompt] * n,
            max_tokens=max_tokens,
            temperature=[temperature] * n,
            top_p=[top_p] * n,
            top_k=[top_k] * n,
            repetition_penalty=[repetition_penalty] * n,
            bucket_by_length=False,
            **kwargs,
        )

    def process_batch(
        self,
        prompts: list[str],
        max_tokens: Optional[Union[int, Sequence[int]]] = None,
        temperature: Optional[Union[float, Sequence[float]]] = None,
        top_p: Optional[Union[float, Sequence[float]]] = None,
        top_k: Optional[Union[int, Sequence[int]]] = None,
        repetition_penalty: Optional[Union[float, Sequence[float]]] = None,
        bucket_by_length: bool = True,
        legacy_mode: bool = False,
        **kwargs,
    ) -> BatchResult:
        """
        Process multiple different prompts in a batch.

        Args:
            prompts: List of prompts to process
            max_tokens: Max tokens (single int or per-prompt list)
            temperature: Temperature (single float or per-prompt list)
            top_p: Top-p (single float or per-prompt list)
            top_k: Top-k (single int or per-prompt list)
            repetition_penalty: Repetition penalty (single float or per-prompt list)
            bucket_by_length: Sort by prompt length inside batch to reduce padding

        Returns:
            BatchResult with all responses
        """
        if not prompts:
            return BatchResult([], 0, 0.0, 0.0, 0, requested_tokens=0, over_generation_tokens=0)

        batch_size = len(prompts)
        max_tokens_list = self._normalize_max_tokens(max_tokens=max_tokens, batch_size=batch_size)
        temperatures = [float(v) for v in self._normalize_per_prompt(temperature, batch_size, 0.7, "temperature")]
        top_ps = [float(v) for v in self._normalize_per_prompt(top_p, batch_size, 0.95, "top_p")]
        top_ks = [int(v) for v in self._normalize_per_prompt(top_k, batch_size, 0, "top_k")]
        repetition_penalties = [
            float(v)
            for v in self._normalize_per_prompt(repetition_penalty, batch_size, 1.0, "repetition_penalty")
        ]
        if legacy_mode:
            max_token_scalar = max(max_tokens_list)
            max_tokens_list = [max_token_scalar] * batch_size
            temperatures = [temperatures[0]] * batch_size
            top_ps = [top_ps[0]] * batch_size
            top_ks = [top_ks[0]] * batch_size
            repetition_penalties = [repetition_penalties[0]] * batch_size
            bucket_by_length = False

        if batch_size == 1 and self.single_fastpath and not legacy_mode:
            start = time.perf_counter()
            text, generated_tokens, mode = self._generate_single_with_metrics(
                prompt=prompts[0],
                max_tokens=max_tokens_list[0],
                temperature=temperatures[0],
                top_p=top_ps[0],
                top_k=top_ks[0],
                repetition_penalty=repetition_penalties[0],
                **kwargs,
            )
            elapsed = time.perf_counter() - start
            requested_tokens = max_tokens_list[0]
            over_generation = max(0, generated_tokens - requested_tokens)
            generated_tokens = min(generated_tokens, requested_tokens)
            tokens_per_second = generated_tokens / elapsed if elapsed > 0 else 0.0
            return BatchResult(
                responses=[text],
                total_tokens=generated_tokens,
                elapsed_time=elapsed,
                tokens_per_second=tokens_per_second,
                batch_size=1,
                requested_tokens=requested_tokens,
                over_generation_tokens=over_generation,
                generator_mode=mode,
            )

        tokenized = [self.tokenizer.encode(prompt) for prompt in prompts]
        order = list(range(batch_size))
        if bucket_by_length:
            order.sort(
                key=lambda idx: len(tokenized[idx]) + 0.5 * max_tokens_list[idx],
                reverse=True,
            )

        ordered_prompts = [tokenized[idx] for idx in order]
        ordered_max_tokens = [max_tokens_list[idx] for idx in order]
        ordered_samplers = [
            self._build_sampler(
                temperature=temperatures[idx],
                top_p=top_ps[idx],
                top_k=top_ks[idx],
            )
            for idx in order
        ]
        ordered_logits_processors = [
            self._build_logits_processors(repetition_penalty=repetition_penalties[idx])
            for idx in order
        ]

        generation_kwargs = dict(kwargs)
        if "prefill_batch_size" not in generation_kwargs and batch_size >= 8:
            # Empirically, larger prefill chunks improve mixed bs=8 latency
            # on Apple Silicon without affecting correctness.
            generation_kwargs["prefill_batch_size"] = 16

        start = time.perf_counter()
        ordered_responses, actual_generated_tokens, generator_mode = self._batch_generate_with_controls(
            tokenized_prompts=ordered_prompts,
            max_tokens=ordered_max_tokens,
            samplers=ordered_samplers,
            logits_processors=ordered_logits_processors,
            **generation_kwargs,
        )
        elapsed = time.perf_counter() - start

        responses = [""] * batch_size
        for ordered_idx, original_idx in enumerate(order):
            responses[original_idx] = ordered_responses[ordered_idx]

        requested_tokens = sum(max_tokens_list)
        over_generation_tokens = max(0, actual_generated_tokens - requested_tokens)
        tokens_per_second = actual_generated_tokens / elapsed if elapsed > 0 else 0.0
        return BatchResult(
            responses=responses,
            total_tokens=actual_generated_tokens,
            elapsed_time=elapsed,
            tokens_per_second=tokens_per_second,
            batch_size=batch_size,
            requested_tokens=requested_tokens,
            over_generation_tokens=over_generation_tokens,
            generator_mode=generator_mode,
        )

    def process_chunks(
        self,
        prompts: list[str],
        batch_size: Optional[int] = None,
        max_tokens: Optional[Union[int, Sequence[int]]] = None,
        progress_callback=None,
        temperature: Optional[Union[float, Sequence[float]]] = None,
        top_p: Optional[Union[float, Sequence[float]]] = None,
        top_k: Optional[Union[int, Sequence[int]]] = None,
        repetition_penalty: Optional[Union[float, Sequence[float]]] = None,
        bucket_by_length: bool = True,
        legacy_mode: bool = False,
        **kwargs,
    ) -> list[str]:
        """
        Process a large list of prompts in optimal batch chunks.

        Args:
            prompts: List of all prompts to process
            batch_size: Batch size per chunk (default: 8 for max throughput)
            max_tokens: Max tokens per response
            progress_callback: Optional callback(completed, total)
            temperature: Temperature (single float or per-prompt list)
            top_p: Top-p (single float or per-prompt list)
            top_k: Top-k (single int or per-prompt list)
            repetition_penalty: Repetition penalty (single float or per-prompt list)
            bucket_by_length: Group prompts by length to reduce padding waste

        Returns:
            List of all responses in original prompt order
        """
        if not prompts:
            return []

        batch_size = batch_size or self.OPTIMAL_BATCH_SIZES["throughput"]
        total = len(prompts)

        max_tokens_list = self._normalize_max_tokens(max_tokens=max_tokens, batch_size=total)
        temperatures = [float(v) for v in self._normalize_per_prompt(temperature, total, 0.7, "temperature")]
        top_ps = [float(v) for v in self._normalize_per_prompt(top_p, total, 0.95, "top_p")]
        top_ks = [int(v) for v in self._normalize_per_prompt(top_k, total, 0, "top_k")]
        repetition_penalties = [
            float(v) for v in self._normalize_per_prompt(repetition_penalty, total, 1.0, "repetition_penalty")
        ]

        order = list(range(total))
        if bucket_by_length and not legacy_mode:
            prompt_lengths = [len(self.tokenizer.encode(prompt)) for prompt in prompts]
            order.sort(
                key=lambda idx: prompt_lengths[idx] + 0.5 * max_tokens_list[idx],
                reverse=True,
            )

        all_responses = [""] * total
        completed = 0

        for start_idx in range(0, total, batch_size):
            chunk_indices = order[start_idx : start_idx + batch_size]
            chunk_prompts = [prompts[idx] for idx in chunk_indices]
            chunk_max_tokens = [max_tokens_list[idx] for idx in chunk_indices]
            chunk_temps = [temperatures[idx] for idx in chunk_indices]
            chunk_top_ps = [top_ps[idx] for idx in chunk_indices]
            chunk_top_ks = [top_ks[idx] for idx in chunk_indices]
            chunk_rep_penalties = [repetition_penalties[idx] for idx in chunk_indices]

            chunk_result = self.process_batch(
                chunk_prompts,
                max_tokens=chunk_max_tokens,
                temperature=chunk_temps,
                top_p=chunk_top_ps,
                top_k=chunk_top_ks,
                repetition_penalty=chunk_rep_penalties,
                bucket_by_length=False,
                legacy_mode=legacy_mode,
                **kwargs,
            )
            for original_idx, response in zip(chunk_indices, chunk_result.responses):
                all_responses[original_idx] = response

            completed += len(chunk_indices)
            if progress_callback:
                progress_callback(completed, total)

        return all_responses


# Convenience functions for quick use

def generate_variations(
    model_path: str,
    prompt: str,
    n: int = 4,
    max_tokens: int = 256,
    **kwargs,
) -> list[str]:
    """
    Quick function to generate N variations of a prompt.

    Example:
        variations = generate_variations(
            "/path/to/model",
            "Write a haiku about coding",
            n=4
        )
        for i, v in enumerate(variations):
            print(f"--- Variation {i+1} ---")
            print(v)
    """
    bi = BatchInference(model_path, default_max_tokens=max_tokens)
    result = bi.generate_variations(prompt, n=n, **kwargs)
    return result.responses


def process_prompt_batch(
    model_path: str,
    prompts: list[str],
    max_tokens: int = 256,
    batch_size: int = 8,
    **kwargs,
) -> list[str]:
    """
    Quick function to process a list of prompts with optimal batching.

    Example:
        prompts = ["prompt1", "prompt2", "prompt3", ...]
        responses = process_prompt_batch("/path/to/model", prompts)
    """
    bi = BatchInference(model_path, default_max_tokens=max_tokens)
    return bi.process_chunks(prompts, batch_size=batch_size, **kwargs)
