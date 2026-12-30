# Historical prototype. Performance estimates in comments are unverified.
"""
VLM Batch Inference for MLX

Extends batch inference capabilities to Vision-Language Models (VLMs) like Qwen3-VL.
Leverages mlx-vlm for core functionality with additional optimizations.

Key Features:
    - Batch processing of multiple images + prompts
    - Support for video inputs (frame extraction)
    - Memory-efficient processing with automatic batching
    - Integration with MoE optimization patterns

Supported Models:
    - Qwen3-VL (1B, 3B, 8B, 32B variants)
    - LLaVA variants
    - Other mlx-vlm compatible models

Usage:
    from batch_tools.vlm import VLMBatchInference, generate_vlm_variations

    # Simple usage
    variations = generate_vlm_variations(
        model_path="/path/to/qwen3-vl",
        image="photo.jpg",
        prompt="Describe this image in detail",
        n=4,
    )

    # Full control
    vlm = VLMBatchInference("/path/to/model")
    results = vlm.process_batch(
        images=["img1.jpg", "img2.jpg"],
        prompts=["Describe this", "What do you see?"],
    )
"""

import time
from typing import Optional, Union
from dataclasses import dataclass, field
from pathlib import Path

try:
    import mlx_vlm
    from mlx_vlm import load, generate, batch_generate
    HAS_MLX_VLM = True
except ImportError:
    HAS_MLX_VLM = False

try:
    import mlx.core as mx
except ImportError:
    pass


@dataclass
class VLMBatchResult:
    """Result from VLM batch generation."""
    responses: list[str]
    total_tokens: int
    elapsed_time: float
    tokens_per_second: float
    batch_size: int
    images_processed: int
    model_name: str = ""

    @property
    def per_sequence_tps(self) -> float:
        return self.tokens_per_second / self.batch_size if self.batch_size > 0 else 0


class VLMBatchInference:
    """
    VLM batch inference wrapper optimized for Apple Silicon.

    Provides batched inference for Vision-Language Models with
    automatic optimization for MoE architectures.

    Example:
        vlm = VLMBatchInference("mlx-community/Qwen3-VL-8B-4bit")

        # Single image, multiple interpretations
        result = vlm.generate_variations(
            image="photo.jpg",
            prompt="What's happening in this image?",
            n=4,
            temperature=0.8,
        )

        # Multiple images, single prompt each
        result = vlm.process_batch(
            images=["img1.jpg", "img2.jpg", "img3.jpg"],
            prompts=["Describe this"] * 3,
        )
    """

    OPTIMAL_BATCH_SIZES = {
        "interactive": 4,    # Responsive for UI
        "throughput": 8,     # Maximum throughput (MoE sweet spot)
        "memory_safe": 2,    # Conservative for large images
    }

    def __init__(
        self,
        model_path: str,
        default_max_tokens: int = 256,
        default_batch_size: int = 4,
    ):
        """
        Initialize VLM batch inference.

        Args:
            model_path: Path or HuggingFace model ID for mlx-vlm compatible model
            default_max_tokens: Default max tokens per response
            default_batch_size: Default batch size for operations
        """
        if not HAS_MLX_VLM:
            raise ImportError(
                "mlx-vlm is required for VLM batch inference. "
                "Install with: pip install mlx-vlm"
            )

        self.model_path = model_path
        self.default_max_tokens = default_max_tokens
        self.default_batch_size = default_batch_size
        self.model_name = Path(model_path).name if "/" in model_path else model_path

        self._model = None
        self._processor = None

    def _ensure_loaded(self):
        """Lazy load model on first use."""
        if self._model is None:
            print(f"Loading VLM from {self.model_path}...")
            self._model, self._processor = load(self.model_path)
            print(f"VLM loaded: {self.model_name}")

    @property
    def model(self):
        self._ensure_loaded()
        return self._model

    @property
    def processor(self):
        self._ensure_loaded()
        return self._processor

    def generate_single(
        self,
        image: Union[str, list[str]],
        prompt: str,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """Generate single VLM response (no batching)."""
        max_tokens = max_tokens or self.default_max_tokens

        result = generate(
            self.model,
            self.processor,
            prompt=prompt,
            image=image,
            max_tokens=max_tokens,
            verbose=False,
            **kwargs
        )
        return result.text

    def generate_variations(
        self,
        image: Union[str, list[str]],
        prompt: str,
        n: int = 4,
        max_tokens: Optional[int] = None,
        temperature: float = 0.8,
        **kwargs
    ) -> VLMBatchResult:
        """
        Generate N variations of the same image+prompt combination.

        Useful for getting diverse interpretations or descriptions
        of the same visual content.

        Args:
            image: Path to image file or URL
            prompt: The prompt to use
            n: Number of variations (2-8 recommended)
            max_tokens: Max tokens per response
            temperature: Higher = more variation

        Returns:
            VLMBatchResult with all variations
        """
        max_tokens = max_tokens or self.default_max_tokens

        # Duplicate image and prompt for batch
        images = [image] * n
        prompts = [prompt] * n

        start = time.perf_counter()

        result = batch_generate(
            self.model,
            self.processor,
            images=images,
            prompts=prompts,
            max_tokens=max_tokens,
            verbose=False,
            temp=temperature,
            **kwargs
        )

        elapsed = time.perf_counter() - start

        # Extract response texts
        responses = [r.text for r in result.responses]
        total_tokens = sum(r.generation_tokens for r in result.responses)

        return VLMBatchResult(
            responses=responses,
            total_tokens=total_tokens,
            elapsed_time=elapsed,
            tokens_per_second=total_tokens / elapsed if elapsed > 0 else 0,
            batch_size=n,
            images_processed=n,
            model_name=self.model_name,
        )

    def process_batch(
        self,
        images: list[str],
        prompts: list[str],
        max_tokens: Optional[Union[int, list[int]]] = None,
        **kwargs
    ) -> VLMBatchResult:
        """
        Process multiple image-prompt pairs in a batch.

        Each image is paired with its corresponding prompt.
        For MoE models, batching amortizes expert weight loading.

        Args:
            images: List of image paths/URLs
            prompts: List of prompts (must match length of images)
            max_tokens: Max tokens (single int or per-item list)

        Returns:
            VLMBatchResult with all responses
        """
        if len(images) != len(prompts):
            raise ValueError(
                f"Number of images ({len(images)}) must match prompts ({len(prompts)})"
            )

        max_tokens = max_tokens or self.default_max_tokens

        start = time.perf_counter()

        result = batch_generate(
            self.model,
            self.processor,
            images=images,
            prompts=prompts,
            max_tokens=max_tokens,
            verbose=False,
            **kwargs
        )

        elapsed = time.perf_counter() - start

        responses = [r.text for r in result.responses]
        total_tokens = sum(r.generation_tokens for r in result.responses)

        return VLMBatchResult(
            responses=responses,
            total_tokens=total_tokens,
            elapsed_time=elapsed,
            tokens_per_second=total_tokens / elapsed if elapsed > 0 else 0,
            batch_size=len(images),
            images_processed=len(images),
            model_name=self.model_name,
        )

    def process_chunks(
        self,
        images: list[str],
        prompts: list[str],
        batch_size: Optional[int] = None,
        max_tokens: Optional[int] = None,
        progress_callback=None,
        **kwargs
    ) -> list[str]:
        """
        Process large lists of images in optimal batch chunks.

        Automatically chunks work into batches for memory efficiency.

        Args:
            images: List of all images to process
            prompts: List of all prompts (must match images length)
            batch_size: Chunk size (default: 8 for MoE throughput)
            max_tokens: Max tokens per response
            progress_callback: Optional callback(completed, total)

        Returns:
            List of all responses in order
        """
        if len(images) != len(prompts):
            raise ValueError("Images and prompts must have same length")

        batch_size = batch_size or self.OPTIMAL_BATCH_SIZES["throughput"]
        max_tokens = max_tokens or self.default_max_tokens

        all_responses = []
        total = len(images)

        for i in range(0, total, batch_size):
            chunk_images = images[i:i + batch_size]
            chunk_prompts = prompts[i:i + batch_size]

            result = self.process_batch(
                images=chunk_images,
                prompts=chunk_prompts,
                max_tokens=max_tokens,
                **kwargs
            )
            all_responses.extend(result.responses)

            if progress_callback:
                progress_callback(len(all_responses), total)

        return all_responses

    def describe_images(
        self,
        images: list[str],
        detail_level: str = "detailed",
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> VLMBatchResult:
        """
        Batch describe multiple images.

        Convenience method for common image description task.

        Args:
            images: List of image paths
            detail_level: "brief", "detailed", or "comprehensive"
            max_tokens: Override max tokens

        Returns:
            VLMBatchResult with descriptions
        """
        prompts_by_level = {
            "brief": "Describe this image in one sentence.",
            "detailed": "Provide a detailed description of this image, including objects, scene, and notable features.",
            "comprehensive": "Provide a comprehensive analysis of this image including: main subjects, actions, setting, colors, composition, mood, and any text visible.",
        }

        prompt = prompts_by_level.get(detail_level, prompts_by_level["detailed"])
        prompts = [prompt] * len(images)

        return self.process_batch(
            images=images,
            prompts=prompts,
            max_tokens=max_tokens or (64 if detail_level == "brief" else self.default_max_tokens),
            **kwargs
        )

    def compare_images(
        self,
        images: list[str],
        comparison_prompt: str = "Compare and contrast these images, noting similarities and differences.",
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Compare multiple images in a single response.

        Note: Requires model that supports multiple images per prompt.

        Args:
            images: List of images to compare (typically 2-4)
            comparison_prompt: Prompt for comparison
            max_tokens: Max response tokens

        Returns:
            Single response comparing all images
        """
        return self.generate_single(
            image=images,  # Pass all images to single call
            prompt=comparison_prompt,
            max_tokens=max_tokens or self.default_max_tokens * 2,
            **kwargs
        )


# =============================================================================
# Convenience Functions
# =============================================================================

def generate_vlm_variations(
    model_path: str,
    image: str,
    prompt: str,
    n: int = 4,
    max_tokens: int = 256,
    **kwargs
) -> list[str]:
    """
    Quick function to generate N VLM variations.

    Example:
        variations = generate_vlm_variations(
            "mlx-community/Qwen3-VL-8B-4bit",
            "photo.jpg",
            "What's happening in this image?",
            n=4,
        )
        for i, v in enumerate(variations):
            print(f"--- Variation {i+1} ---")
            print(v)
    """
    vlm = VLMBatchInference(model_path, default_max_tokens=max_tokens)
    result = vlm.generate_variations(image, prompt, n=n, **kwargs)
    return result.responses


def process_image_batch(
    model_path: str,
    images: list[str],
    prompts: list[str],
    max_tokens: int = 256,
    batch_size: int = 8,
    **kwargs
) -> list[str]:
    """
    Quick function to process a batch of images with prompts.

    Example:
        images = ["img1.jpg", "img2.jpg", "img3.jpg"]
        prompts = ["Describe this"] * 3
        responses = process_image_batch("/path/to/model", images, prompts)
    """
    vlm = VLMBatchInference(model_path, default_max_tokens=max_tokens)
    return vlm.process_chunks(images, prompts, batch_size=batch_size, **kwargs)


# =============================================================================
# Video Support
# =============================================================================

def extract_video_frames(
    video_path: str,
    num_frames: int = 8,
    uniform: bool = True,
) -> list[str]:
    """
    Extract frames from video for VLM processing.

    Args:
        video_path: Path to video file
        num_frames: Number of frames to extract
        uniform: If True, extract uniformly spaced frames

    Returns:
        List of paths to extracted frame images
    """
    try:
        import cv2
        import tempfile
        import os
    except ImportError:
        raise ImportError("opencv-python required for video processing")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if uniform:
        # Uniformly spaced frame indices
        indices = [int(i * total_frames / num_frames) for i in range(num_frames)]
    else:
        # First N frames
        indices = list(range(min(num_frames, total_frames)))

    frame_paths = []
    temp_dir = tempfile.mkdtemp(prefix="vlm_frames_")

    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            path = os.path.join(temp_dir, f"frame_{i:04d}.jpg")
            cv2.imwrite(path, frame)
            frame_paths.append(path)

    cap.release()
    return frame_paths


class VLMVideoProcessor:
    """
    Video analysis using VLM batch inference.

    Extracts frames and processes them in batches for video understanding.
    """

    def __init__(self, model_path: str, frames_per_batch: int = 4):
        self.vlm = VLMBatchInference(model_path)
        self.frames_per_batch = frames_per_batch

    def analyze_video(
        self,
        video_path: str,
        prompt: str = "Describe what's happening in this frame.",
        num_frames: int = 8,
        max_tokens: int = 128,
    ) -> dict:
        """
        Analyze video by processing extracted frames.

        Args:
            video_path: Path to video file
            prompt: Prompt for each frame
            num_frames: Number of frames to analyze
            max_tokens: Max tokens per frame description

        Returns:
            Dictionary with frame analyses and summary
        """
        frames = extract_video_frames(video_path, num_frames=num_frames)
        prompts = [prompt] * len(frames)

        result = self.vlm.process_batch(
            images=frames,
            prompts=prompts,
            max_tokens=max_tokens,
        )

        return {
            "num_frames": len(frames),
            "frame_descriptions": result.responses,
            "total_tokens": result.total_tokens,
            "processing_time": result.elapsed_time,
            "tokens_per_second": result.tokens_per_second,
        }


# =============================================================================
# Main / Test
# =============================================================================

if __name__ == "__main__":
    print("VLM Batch Inference Module")
    print("=" * 50)

    if not HAS_MLX_VLM:
        print("ERROR: mlx-vlm not installed")
        print("Install with: pip install mlx-vlm")
        exit(1)

    print("\nAvailable classes:")
    print("  - VLMBatchInference: Main batch inference class")
    print("  - VLMVideoProcessor: Video analysis via frame extraction")

    print("\nAvailable functions:")
    print("  - generate_vlm_variations(): Quick N variations")
    print("  - process_image_batch(): Process multiple images")
    print("  - extract_video_frames(): Extract frames from video")

    print("\nExample usage:")
    print("""
    from batch_tools.vlm import VLMBatchInference

    vlm = VLMBatchInference("mlx-community/Qwen3-VL-8B-4bit")

    # Generate 4 descriptions of an image
    result = vlm.generate_variations(
        image="photo.jpg",
        prompt="Describe this image",
        n=4,
    )

    for i, response in enumerate(result.responses):
        print(f"Variation {i+1}: {response}")
    """)
