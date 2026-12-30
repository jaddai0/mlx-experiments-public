# Historical prototype. Performance estimates in comments are unverified.
"""
Test to verify the attention mask shape mismatch fix.

This test validates that the attention mask correctly accounts for:
1. Static vision cache length
2. Accumulated text cache length (not just new tokens)
"""

import mlx.core as mx
from vision_kv_cache import VLMKVCacheManager


def test_attention_mask_shape_with_cache_growth():
    """Test that attention mask shape matches KV cache as cache grows."""
    print("Testing Attention Mask Shape Fix")
    print("=" * 60)

    # Setup
    batch_size = 1
    num_layers = 1
    num_heads = 8
    head_dim = 64
    vision_seq_len = 100

    cache_manager = VLMKVCacheManager(num_layers=num_layers)

    # Step 1: Cache vision KV
    print("\n1. Caching vision KV...")
    vision_keys = mx.random.normal((batch_size, num_heads, vision_seq_len, head_dim))
    vision_values = mx.random.normal((batch_size, num_heads, vision_seq_len, head_dim))
    cache_manager.cache_vision_kv(vision_keys, vision_values, layer_idx=0)
    print(f"   Vision cache: {vision_seq_len} tokens")

    # Step 2: First decode step with attention mask
    print("\n2. First decode step (new_tokens=1)...")
    new_keys_1 = mx.random.normal((batch_size, num_heads, 1, head_dim))
    new_values_1 = mx.random.normal((batch_size, num_heads, 1, head_dim))

    # Create 2D attention mask for new token only
    attention_mask_1 = mx.ones((batch_size, 1), dtype=mx.float32)

    combined_k_1, combined_v_1, adjusted_mask_1 = cache_manager.update_text_kv(
        new_keys_1, new_values_1, layer_idx=0, attention_mask=attention_mask_1
    )

    # Verify shapes match
    expected_kv_seq_1 = vision_seq_len + 1  # vision + 1 text token
    print(f"   Combined KV shape: {combined_k_1.shape}")
    print(f"   Expected KV seq: {expected_kv_seq_1}")
    print(f"   Adjusted mask shape: {adjusted_mask_1.shape}")

    assert combined_k_1.shape[2] == expected_kv_seq_1, \
        f"KV seq mismatch: expected {expected_kv_seq_1}, got {combined_k_1.shape[2]}"
    assert adjusted_mask_1.shape[1] == expected_kv_seq_1, \
        f"Mask seq mismatch: expected {expected_kv_seq_1}, got {adjusted_mask_1.shape[1]}"
    print(f"   ✓ Shapes match: KV and mask both have seq_len={expected_kv_seq_1}")

    # Step 3: Second decode step - CRITICAL TEST
    print("\n3. Second decode step (new_tokens=1, accumulated=2)...")
    new_keys_2 = mx.random.normal((batch_size, num_heads, 1, head_dim))
    new_values_2 = mx.random.normal((batch_size, num_heads, 1, head_dim))

    # Attention mask ONLY for new token (not accumulated)
    attention_mask_2 = mx.ones((batch_size, 1), dtype=mx.float32)

    combined_k_2, combined_v_2, adjusted_mask_2 = cache_manager.update_text_kv(
        new_keys_2, new_values_2, layer_idx=0, attention_mask=attention_mask_2
    )

    # Verify shapes match after cache growth
    expected_kv_seq_2 = vision_seq_len + 2  # vision + 2 accumulated text tokens
    print(f"   Combined KV shape: {combined_k_2.shape}")
    print(f"   Expected KV seq: {expected_kv_seq_2}")
    print(f"   Adjusted mask shape: {adjusted_mask_2.shape}")

    assert combined_k_2.shape[2] == expected_kv_seq_2, \
        f"KV seq mismatch: expected {expected_kv_seq_2}, got {combined_k_2.shape[2]}"
    assert adjusted_mask_2.shape[1] == expected_kv_seq_2, \
        f"Mask seq mismatch: expected {expected_kv_seq_2}, got {adjusted_mask_2.shape[1]}"
    print(f"   ✓ Shapes match: KV and mask both have seq_len={expected_kv_seq_2}")

    # Step 4: Multiple decode steps
    print("\n4. Running 10 more decode steps...")
    for step in range(10):
        new_k = mx.random.normal((batch_size, num_heads, 1, head_dim))
        new_v = mx.random.normal((batch_size, num_heads, 1, head_dim))
        mask = mx.ones((batch_size, 1), dtype=mx.float32)

        combined_k, combined_v, adjusted_mask = cache_manager.update_text_kv(
            new_k, new_v, layer_idx=0, attention_mask=mask
        )

        expected_seq = vision_seq_len + (step + 3)  # +3 because we already did 2 steps
        assert combined_k.shape[2] == expected_seq, \
            f"Step {step}: KV seq mismatch"
        assert adjusted_mask.shape[1] == expected_seq, \
            f"Step {step}: Mask seq mismatch"

    final_text_len = cache_manager.text_seq_len
    final_total_len = cache_manager.total_seq_len
    print(f"   Final text cache: {final_text_len} tokens")
    print(f"   Final total (vision + text): {final_total_len} tokens")
    print(f"   ✓ All mask shapes matched KV cache shapes across 12 decode steps")

    # Step 5: Test 4D attention mask (causal)
    print("\n5. Testing 4D causal attention mask...")
    cache_manager.clear()
    cache_manager.cache_vision_kv(vision_keys, vision_values, layer_idx=0)

    # First step with 4D mask
    q_seq = 1
    new_k = mx.random.normal((batch_size, num_heads, q_seq, head_dim))
    new_v = mx.random.normal((batch_size, num_heads, q_seq, head_dim))

    # 4D causal mask: [batch, heads, q_seq, kv_seq]
    # For decode with q_seq=1, kv_seq should equal new tokens
    mask_4d = mx.ones((batch_size, num_heads, q_seq, 1), dtype=mx.float32)

    combined_k, combined_v, adjusted_mask = cache_manager.update_text_kv(
        new_k, new_v, layer_idx=0, attention_mask=mask_4d
    )

    expected_kv_seq = vision_seq_len + 1
    print(f"   Combined KV shape: {combined_k.shape}")
    print(f"   Adjusted 4D mask shape: {adjusted_mask.shape}")

    assert adjusted_mask.shape == (batch_size, num_heads, q_seq, expected_kv_seq), \
        f"4D mask shape mismatch: expected {(batch_size, num_heads, q_seq, expected_kv_seq)}, got {adjusted_mask.shape}"
    print(f"   ✓ 4D mask shape correct: {adjusted_mask.shape}")

    # Second step - cache grows
    new_k = mx.random.normal((batch_size, num_heads, q_seq, head_dim))
    new_v = mx.random.normal((batch_size, num_heads, q_seq, head_dim))
    mask_4d = mx.ones((batch_size, num_heads, q_seq, 1), dtype=mx.float32)

    combined_k, combined_v, adjusted_mask = cache_manager.update_text_kv(
        new_k, new_v, layer_idx=0, attention_mask=mask_4d
    )

    expected_kv_seq = vision_seq_len + 2
    assert adjusted_mask.shape[3] == expected_kv_seq, \
        f"4D mask kv_seq mismatch: expected {expected_kv_seq}, got {adjusted_mask.shape[3]}"
    print(f"   ✓ 4D mask shape after cache growth: {adjusted_mask.shape}")

    print("\n" + "=" * 60)
    print("✅ ALL TESTS PASSED!")
    print("\nThe attention mask fix correctly handles:")
    print("  1. Vision tokens (static cache)")
    print("  2. Accumulated text tokens (growing cache)")
    print("  3. Both 2D and 4D attention mask formats")
    print("  4. Mask padding for historical cached tokens")


if __name__ == "__main__":
    test_attention_mask_shape_with_cache_growth()
