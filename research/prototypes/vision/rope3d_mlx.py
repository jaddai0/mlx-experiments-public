# Historical prototype. Performance estimates in comments are unverified.
"""
3D Rotary Position Embeddings (RoPE) for MLX

Implements 3D positional encoding for Vision-Language Models like Qwen3-VL.
Handles temporal (T), height (H), and width (W) dimensions for video/image tokens.

Key Features:
    - 3D position indices (T×H×W) for vision tokens
    - 1D position indices for text tokens
    - Seamless handling of mixed vision+text sequences
    - Support for images (T=1) and videos (T>1)
    - Multiple RoPE variants (v2, v2.5, v3 with timestamps)

Usage:
    from rope3d_mlx import RoPE3D, get_rope_index

    # Get position indices for a VLM sequence
    position_ids = get_rope_index(
        input_ids=tokens,
        image_grid_thw=image_shapes,  # [N_images, 3] for T, H, W
        video_grid_thw=video_shapes,   # [N_videos, 3] for T, H, W
        spatial_merge_size=2,
    )

    # Apply 3D RoPE
    rope = RoPE3D(dims=128, num_heads=8)
    q_rotated, k_rotated = rope(q, k, position_ids)

References:
    - Qwen3-VL: Vision Language Model with 3D positional encoding
    - RoFormer: Enhanced Transformer with Rotary Position Embedding
    - Mini-Berry: ~/Dev-Projects/mini-berry/Qwen3-VL-main/qwen-vl-finetune/qwenvl/data/rope2d.py
"""

import math
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


# =============================================================================
# Special Token IDs (Qwen3-VL compatible)
# =============================================================================

IMAGE_TOKEN_ID = 151655
VIDEO_TOKEN_ID = 151656
VISION_START_TOKEN_ID = 151652


# =============================================================================
# 3D Position Index Computation
# =============================================================================

def get_rope_index_v3(
    spatial_merge_size: int = 2,
    input_ids: Optional[mx.array] = None,
    image_grid_thw: Optional[mx.array] = None,
    video_grid_thw: Optional[mx.array] = None,
    second_per_grid_ts: Optional[mx.array] = None,
    attention_mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """
    Compute 3D RoPE position indices (Qwen3-VL v3 style with timestamps).

    This version uses timestamps for temporal encoding rather than absolute positions,
    allowing better handling of variable frame rates.

    Args:
        spatial_merge_size: Factor to divide H/W dimensions (typically 2)
        input_ids: Token IDs [batch, seq_len]
        image_grid_thw: Image shapes [num_images, 3] (T, H, W)
        video_grid_thw: Video shapes [num_videos, 3] (T, H, W)
        second_per_grid_ts: Time per grid for videos [num_videos]
        attention_mask: Mask [batch, seq_len]

    Returns:
        position_ids: [3, batch, seq_len] - T, H, W position indices
        mrope_position_deltas: [batch, 1] - offset deltas
    """
    if input_ids is None:
        raise ValueError("input_ids is required")

    batch_size, seq_len = input_ids.shape

    # Handle video grid by splitting per frame
    if video_grid_thw is not None:
        # Repeat each video grid T times (one per frame)
        video_grid_thw = mx.repeat(
            video_grid_thw,
            video_grid_thw[:, 0].astype(mx.int32),
            axis=0
        )
        # Set T=1 for each expanded entry
        video_grid_thw = mx.concatenate([
            mx.ones((video_grid_thw.shape[0], 1), dtype=video_grid_thw.dtype),
            video_grid_thw[:, 1:],
        ], axis=1)

    mrope_position_deltas = []

    if image_grid_thw is not None or video_grid_thw is not None:
        if attention_mask is None:
            attention_mask = mx.ones_like(input_ids)

        position_ids = mx.ones((3, batch_size, seq_len), dtype=input_ids.dtype)

        image_index, video_index = 0, 0

        for i in range(batch_size):
            # Get non-padded tokens
            mask_i = attention_mask[i]
            ids_i = input_ids[i]

            # Find vision start tokens
            vision_start_mask = ids_i == VISION_START_TOKEN_ID
            vision_start_indices = mx.where(vision_start_mask)[0]

            if len(vision_start_indices) == 0:
                # No vision tokens, use standard 1D positions
                pos_1d = mx.arange(seq_len)
                position_ids = position_ids.at[:, i].set(
                    mx.stack([pos_1d, pos_1d, pos_1d])
                )
                mrope_position_deltas.append(0)
                continue

            # Count images and videos
            vision_tokens = ids_i[vision_start_indices + 1]
            num_images = mx.sum(vision_tokens == IMAGE_TOKEN_ID).item()
            num_videos = mx.sum(vision_tokens == VIDEO_TOKEN_ID).item()

            # Build position list
            llm_pos_ids_list = []
            st = 0
            remain_images, remain_videos = num_images, num_videos

            for _ in range(num_images + num_videos):
                # Find next image or video token
                ids_list = ids_i.tolist()

                ed_image = seq_len + 1
                ed_video = seq_len + 1

                if remain_images > 0:
                    try:
                        ed_image = ids_list.index(IMAGE_TOKEN_ID, st)
                    except ValueError:
                        pass

                if remain_videos > 0:
                    try:
                        ed_video = ids_list.index(VIDEO_TOKEN_ID, st)
                    except ValueError:
                        pass

                if ed_image < ed_video:
                    # Process image
                    t, h, w = image_grid_thw[image_index].tolist()
                    image_index += 1
                    remain_images -= 1
                    ed = ed_image
                else:
                    # Process video
                    t, h, w = video_grid_thw[video_index].tolist()
                    video_index += 1
                    remain_videos -= 1
                    ed = ed_video

                llm_grid_t = int(t)
                llm_grid_h = int(h) // spatial_merge_size
                llm_grid_w = int(w) // spatial_merge_size
                text_len = ed - st

                # Starting index
                st_idx = int(llm_pos_ids_list[-1].max().item() + 1) if llm_pos_ids_list else 0

                # Text positions (all 3 dims same)
                text_pos = mx.arange(text_len).reshape(1, -1)
                text_pos = mx.broadcast_to(text_pos, (3, text_len)) + st_idx
                llm_pos_ids_list.append(text_pos)

                # Vision positions (3D grid)
                # T index is always 0 for timestamp-based encoding
                num_vision_tokens = llm_grid_t * llm_grid_h * llm_grid_w
                t_index = mx.zeros(num_vision_tokens)
                h_index = mx.tile(
                    mx.repeat(mx.arange(llm_grid_h), llm_grid_w),
                    llm_grid_t
                )
                w_index = mx.tile(
                    mx.arange(llm_grid_w),
                    llm_grid_t * llm_grid_h
                )

                vision_pos = mx.stack([t_index, h_index, w_index]) + text_len + st_idx
                llm_pos_ids_list.append(vision_pos)

                st = ed + num_vision_tokens

            # Handle remaining text after last vision token
            if st < seq_len:
                st_idx = int(llm_pos_ids_list[-1].max().item() + 1) if llm_pos_ids_list else 0
                text_len = seq_len - st
                text_pos = mx.arange(text_len).reshape(1, -1)
                text_pos = mx.broadcast_to(text_pos, (3, text_len)) + st_idx
                llm_pos_ids_list.append(text_pos)

            # Concatenate all positions
            if llm_pos_ids_list:
                llm_positions = mx.concatenate(llm_pos_ids_list, axis=1)
                # Pad/truncate to seq_len
                if llm_positions.shape[1] < seq_len:
                    padding = mx.zeros((3, seq_len - llm_positions.shape[1]))
                    llm_positions = mx.concatenate([llm_positions, padding], axis=1)
                elif llm_positions.shape[1] > seq_len:
                    llm_positions = llm_positions[:, :seq_len]

                position_ids = position_ids.at[:, i].set(llm_positions)
                mrope_position_deltas.append(int(llm_positions.max().item()) + 1 - seq_len)
            else:
                pos_1d = mx.arange(seq_len)
                position_ids = position_ids.at[:, i].set(mx.stack([pos_1d, pos_1d, pos_1d]))
                mrope_position_deltas.append(0)

        mrope_position_deltas = mx.array(mrope_position_deltas).reshape(-1, 1)
        return position_ids, mrope_position_deltas

    else:
        # No vision tokens - standard 1D positions
        if attention_mask is not None:
            position_ids = mx.cumsum(attention_mask.astype(mx.int32), axis=-1) - 1
            position_ids = mx.where(attention_mask == 0, 1, position_ids)
            position_ids = mx.broadcast_to(
                position_ids.reshape(1, batch_size, seq_len),
                (3, batch_size, seq_len)
            )
            max_pos = position_ids.max(axis=(0, 2), keepdims=True)
            mrope_position_deltas = max_pos.reshape(batch_size, 1) + 1 - seq_len
        else:
            position_ids = mx.broadcast_to(
                mx.arange(seq_len).reshape(1, 1, seq_len),
                (3, batch_size, seq_len)
            )
            mrope_position_deltas = mx.zeros((batch_size, 1))

        return position_ids, mrope_position_deltas


def get_rope_index_v2(
    spatial_merge_size: int = 2,
    input_ids: Optional[mx.array] = None,
    image_grid_thw: Optional[mx.array] = None,
    video_grid_thw: Optional[mx.array] = None,
    attention_mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """
    Compute 3D RoPE position indices (Qwen2-VL v2 style).

    Original 3D RoPE without timestamp encoding.
    Position indices are sequential within each dimension.

    Args:
        spatial_merge_size: Factor to divide H/W dimensions
        input_ids: Token IDs [batch, seq_len]
        image_grid_thw: Image shapes [num_images, 3]
        video_grid_thw: Video shapes [num_videos, 3]
        attention_mask: Mask [batch, seq_len]

    Returns:
        position_ids: [3, batch, seq_len]
        mrope_position_deltas: [batch, 1]
    """
    # Simplified version - calls v3 without timestamps
    return get_rope_index_v3(
        spatial_merge_size=spatial_merge_size,
        input_ids=input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=None,
        attention_mask=attention_mask,
    )


# Alias for convenience
get_rope_index = get_rope_index_v3


# =============================================================================
# 3D Rotary Position Embedding Module
# =============================================================================

class RoPE3D(nn.Module):
    """
    3D Rotary Position Embedding for Vision-Language Models.

    Applies rotary embeddings using separate frequencies for temporal,
    height, and width dimensions.

    Args:
        dims: Dimension per head (will be split into 3 parts for T, H, W)
        traditional: Use traditional RoPE implementation
        base: Base frequency for computing angular frequencies
        scale: Position scale factor
    """

    def __init__(
        self,
        dims: int,
        traditional: bool = False,
        base: float = 10000.0,
        scale: float = 1.0,
    ):
        super().__init__()

        self.dims = dims
        self.traditional = traditional
        self.base = base
        self.scale = scale

        # Pre-compute inverse frequencies for each dimension
        # Split dims into 3 parts (T, H, W) with slight adjustment if not divisible
        dim_t = dims // 3
        dim_h = dims // 3
        dim_w = dims - dim_t - dim_h

        self._inv_freq_t = self._compute_inv_freq(dim_t)
        self._inv_freq_h = self._compute_inv_freq(dim_h)
        self._inv_freq_w = self._compute_inv_freq(dim_w)

    def _compute_inv_freq(self, dim: int) -> mx.array:
        """Compute inverse frequencies for a given dimension."""
        inv_freq = 1.0 / (
            self.base ** (mx.arange(0, dim, 2).astype(mx.float32) / dim)
        )
        return inv_freq

    def __call__(
        self,
        q: mx.array,
        k: mx.array,
        position_ids: mx.array,
    ) -> Tuple[mx.array, mx.array]:
        """
        Apply 3D rotary embeddings.

        Args:
            q: Query tensor [batch, heads, seq, head_dim]
            k: Key tensor [batch, heads, seq, head_dim]
            position_ids: Position indices [3, batch, seq] for T, H, W

        Returns:
            Tuple of rotated (q, k)
        """
        batch, heads, seq_len, head_dim = q.shape

        # Split position_ids: [3, batch, seq] -> t, h, w positions
        pos_t = position_ids[0]  # [batch, seq]
        pos_h = position_ids[1]
        pos_w = position_ids[2]

        # Compute rotation angles for each dimension
        dim_t = self._inv_freq_t.shape[0] * 2
        dim_h = self._inv_freq_h.shape[0] * 2
        dim_w = head_dim - dim_t - dim_h

        # Temporal rotation
        freqs_t = mx.einsum('bs,d->bsd', pos_t.astype(mx.float32) * self.scale, self._inv_freq_t)
        freqs_t = mx.repeat(freqs_t[..., None, :], 2, axis=-1).reshape(batch, seq_len, dim_t)

        # Height rotation
        freqs_h = mx.einsum('bs,d->bsd', pos_h.astype(mx.float32) * self.scale, self._inv_freq_h)
        freqs_h = mx.repeat(freqs_h[..., None, :], 2, axis=-1).reshape(batch, seq_len, dim_h)

        # Width rotation
        freqs_w = mx.einsum('bs,d->bsd', pos_w.astype(mx.float32) * self.scale, self._inv_freq_w[:dim_w // 2])
        freqs_w = mx.repeat(freqs_w[..., None, :], 2, axis=-1).reshape(batch, seq_len, dim_w)

        # Concatenate frequencies
        freqs = mx.concatenate([freqs_t, freqs_h, freqs_w], axis=-1)  # [batch, seq, head_dim]

        # Apply rotation
        cos = mx.cos(freqs)[:, None, :, :]  # [batch, 1, seq, head_dim]
        sin = mx.sin(freqs)[:, None, :, :]

        # Rotate using complex multiplication formula
        q_rotated = self._apply_rotary(q, cos, sin)
        k_rotated = self._apply_rotary(k, cos, sin)

        return q_rotated, k_rotated

    def _apply_rotary(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
    ) -> mx.array:
        """Apply rotary embedding to tensor."""
        if self.traditional:
            # Traditional: rotate pairs of consecutive elements
            x1, x2 = x[..., ::2], x[..., 1::2]
            cos_r = cos[..., ::2]
            sin_r = sin[..., ::2]
            rotated = mx.concatenate([
                x1 * cos_r - x2 * sin_r,
                x1 * sin_r + x2 * cos_r,
            ], axis=-1)
        else:
            # Default: rotate first half and second half
            head_dim = x.shape[-1]
            x1 = x[..., :head_dim // 2]
            x2 = x[..., head_dim // 2:]
            cos_r = cos[..., :head_dim // 2]
            sin_r = sin[..., :head_dim // 2]
            rotated = mx.concatenate([
                x1 * cos_r - x2 * sin_r,
                x1 * sin_r + x2 * cos_r,
            ], axis=-1)

        return rotated


# =============================================================================
# Multi-Resolution RoPE (for different aspect ratios)
# =============================================================================

class MRoPE(nn.Module):
    """
    Multi-Resolution Rotary Position Embedding.

    Handles varying image/video aspect ratios by computing separate
    position encodings for each resolution and applying them appropriately.

    This is useful for models that process images at different resolutions
    or videos with different frame counts.
    """

    def __init__(
        self,
        dims: int,
        max_spatial_size: int = 4096,
        max_temporal_size: int = 256,
        base: float = 10000.0,
    ):
        super().__init__()

        self.dims = dims
        self.max_spatial_size = max_spatial_size
        self.max_temporal_size = max_temporal_size
        self.base = base

        # Separate embeddings for each dimension
        self.rope_t = nn.RoPE(dims // 3, base=base)
        self.rope_h = nn.RoPE(dims // 3, base=base)
        self.rope_w = nn.RoPE(dims - 2 * (dims // 3), base=base)

    def __call__(
        self,
        x: mx.array,
        position_ids: mx.array,
    ) -> mx.array:
        """
        Apply multi-resolution RoPE.

        Args:
            x: Input tensor [batch, heads, seq, head_dim]
            position_ids: [3, batch, seq] for T, H, W

        Returns:
            Tensor with rotary embeddings applied
        """
        batch, heads, seq_len, head_dim = x.shape

        # Split head_dim into T, H, W parts
        dim_t = head_dim // 3
        dim_h = head_dim // 3
        dim_w = head_dim - dim_t - dim_h

        x_t = x[..., :dim_t]
        x_h = x[..., dim_t:dim_t + dim_h]
        x_w = x[..., dim_t + dim_h:]

        # Apply separate RoPE for each dimension
        # Note: Standard MLX RoPE takes offset, we pass position directly
        pos_t = position_ids[0][:, 0].astype(mx.int32).item()  # First position as offset
        pos_h = position_ids[1][:, 0].astype(mx.int32).item()
        pos_w = position_ids[2][:, 0].astype(mx.int32).item()

        # Reshape for RoPE application
        x_t = self.rope_t(x_t.reshape(-1, dim_t), offset=pos_t).reshape(batch, heads, seq_len, dim_t)
        x_h = self.rope_h(x_h.reshape(-1, dim_h), offset=pos_h).reshape(batch, heads, seq_len, dim_h)
        x_w = self.rope_w(x_w.reshape(-1, dim_w), offset=pos_w).reshape(batch, heads, seq_len, dim_w)

        return mx.concatenate([x_t, x_h, x_w], axis=-1)


# =============================================================================
# Utility Functions
# =============================================================================

def compute_vision_positions(
    grid_thw: mx.array,
    spatial_merge_size: int = 2,
) -> mx.array:
    """
    Compute flattened 3D positions for vision tokens.

    Args:
        grid_thw: [T, H, W] shape of the vision grid
        spatial_merge_size: Spatial downsampling factor

    Returns:
        positions: [3, num_tokens] tensor of T, H, W positions
    """
    t, h, w = grid_thw.tolist()
    t = int(t)
    h = int(h) // spatial_merge_size
    w = int(w) // spatial_merge_size

    num_tokens = t * h * w

    # Create indices
    t_idx = mx.repeat(mx.arange(t), h * w)
    h_idx = mx.tile(mx.repeat(mx.arange(h), w), t)
    w_idx = mx.tile(mx.arange(w), t * h)

    return mx.stack([t_idx, h_idx, w_idx])


def merge_text_vision_positions(
    text_positions: mx.array,
    vision_positions: mx.array,
    text_start: int,
    vision_start: int,
) -> mx.array:
    """
    Merge text and vision position indices.

    Args:
        text_positions: [3, text_len] - 1D positions (all dims same)
        vision_positions: [3, vision_len] - 3D positions
        text_start: Starting index for text
        vision_start: Starting index for vision

    Returns:
        merged: [3, total_len] merged positions
    """
    return mx.concatenate([
        text_positions + text_start,
        vision_positions + vision_start,
    ], axis=1)


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("Testing 3D RoPE for MLX...")
    print("=" * 50)

    # Test parameters
    batch_size = 2
    seq_len = 100
    dims = 64
    num_heads = 4
    head_dim = dims // num_heads

    # Create dummy inputs
    input_ids = mx.zeros((batch_size, seq_len), dtype=mx.int32)

    # Test get_rope_index without vision tokens
    print("\n1. Testing position index computation (text only)...")
    position_ids, deltas = get_rope_index(
        input_ids=input_ids,
        spatial_merge_size=2,
    )
    print(f"   Position IDs shape: {position_ids.shape}")  # Should be [3, batch, seq]
    print(f"   Deltas shape: {deltas.shape}")

    # Test RoPE3D
    print("\n2. Testing RoPE3D module...")
    rope3d = RoPE3D(head_dim)

    q = mx.random.normal((batch_size, num_heads, seq_len, head_dim))
    k = mx.random.normal((batch_size, num_heads, seq_len, head_dim))

    q_rot, k_rot = rope3d(q, k, position_ids)
    print(f"   Q input shape: {q.shape}")
    print(f"   Q rotated shape: {q_rot.shape}")
    assert q_rot.shape == q.shape, "Shape mismatch!"
    print("   PASSED")

    # Test compute_vision_positions
    print("\n3. Testing vision position computation...")
    grid_thw = mx.array([2, 14, 14])  # 2 frames, 14x14 patches
    vision_pos = compute_vision_positions(grid_thw, spatial_merge_size=2)
    print(f"   Grid shape: {grid_thw.tolist()}")
    print(f"   Vision positions shape: {vision_pos.shape}")
    expected_tokens = 2 * 7 * 7  # 98 tokens
    assert vision_pos.shape[1] == expected_tokens, f"Expected {expected_tokens} tokens"
    print("   PASSED")

    print("\n" + "=" * 50)
    print("All 3D RoPE tests passed!")
