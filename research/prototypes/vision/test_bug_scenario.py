# Historical prototype. Performance estimates in comments are unverified.
"""
Demonstrate the bug that was fixed.

BEFORE FIX:
- attention_mask only covered new tokens (size=1)
- After prepending vision tokens, mask size = vision_seq + 1
- But combined KV cache size = vision_seq + accumulated_text_seq
- Shape mismatch occurred when accumulated_text_seq > 1

AFTER FIX:
- attention_mask is padded to cover all accumulated text tokens
- Adjusted mask size = vision_seq + accumulated_text_seq
- Mask shape matches KV cache shape perfectly
"""

import mlx.core as mx
from vision_kv_cache import VLMKVCacheManager


def demonstrate_bug_scenario():
    """Show the exact scenario where the bug would manifest."""
    print("Demonstrating the Attention Mask Bug Scenario")
    print("=" * 70)

    batch_size = 1
    num_heads = 4
    head_dim = 32
    vision_seq = 50  # 50 vision tokens

    cache_manager = VLMKVCacheManager(num_layers=1)

    # Setup: cache vision KV
    print("\n[SETUP] Caching vision KV...")
    vision_k = mx.random.normal((batch_size, num_heads, vision_seq, head_dim))
    vision_v = mx.random.normal((batch_size, num_heads, vision_seq, head_dim))
    cache_manager.cache_vision_kv(vision_k, vision_v, layer_idx=0)
    print(f"  Vision KV cached: seq_len={vision_seq}")

    # Decode step 1
    print("\n[DECODE STEP 1] Adding first text token...")
    new_k1 = mx.random.normal((batch_size, num_heads, 1, head_dim))
    new_v1 = mx.random.normal((batch_size, num_heads, 1, head_dim))
    mask1 = mx.ones((batch_size, 1))  # Mask for 1 new token

    combined_k1, combined_v1, adjusted_mask1 = cache_manager.update_text_kv(
        new_k1, new_v1, layer_idx=0, attention_mask=mask1
    )

    print(f"  Input mask shape: {mask1.shape} (covers new token)")
    print(f"  Combined KV seq: {combined_k1.shape[2]} = {vision_seq} (vision) + 1 (text)")
    print(f"  Adjusted mask shape: {adjusted_mask1.shape}")
    print(f"  ✓ Shapes match: {adjusted_mask1.shape[1]} == {combined_k1.shape[2]}")

    # Decode step 2 - THIS IS WHERE THE BUG WOULD OCCUR
    print("\n[DECODE STEP 2] Adding second text token (BUG SCENARIO)...")
    new_k2 = mx.random.normal((batch_size, num_heads, 1, head_dim))
    new_v2 = mx.random.normal((batch_size, num_heads, 1, head_dim))
    mask2 = mx.ones((batch_size, 1))  # Mask for 1 new token (NOT 2!)

    combined_k2, combined_v2, adjusted_mask2 = cache_manager.update_text_kv(
        new_k2, new_v2, layer_idx=0, attention_mask=mask2
    )

    print(f"  Input mask shape: {mask2.shape} (covers only new token)")
    print(f"  Combined KV seq: {combined_k2.shape[2]} = {vision_seq} (vision) + 2 (accumulated text)")
    print(f"  Adjusted mask shape: {adjusted_mask2.shape}")

    # BEFORE FIX: This would have been vision_seq + 1 = 51
    # AFTER FIX: This correctly becomes vision_seq + 2 = 52
    print(f"\n  BEFORE FIX would have:")
    print(f"    - KV cache: seq={combined_k2.shape[2]} (vision={vision_seq} + text=2)")
    print(f"    - Mask: seq={vision_seq + 1} (vision={vision_seq} + new_text=1)")
    print(f"    - MISMATCH: {combined_k2.shape[2]} != {vision_seq + 1}")
    print(f"\n  AFTER FIX we have:")
    print(f"    - KV cache: seq={combined_k2.shape[2]} (vision={vision_seq} + text=2)")
    print(f"    - Mask: seq={adjusted_mask2.shape[1]} (vision={vision_seq} + text=2)")
    print(f"    - ✓ MATCH: {adjusted_mask2.shape[1]} == {combined_k2.shape[2]}")

    # Verify the fix
    assert adjusted_mask2.shape[1] == combined_k2.shape[2], \
        "Mask shape should match KV cache shape!"

    # Decode steps 3-10 to show it continues to work
    print("\n[DECODE STEPS 3-10] Continuing generation...")
    for step in range(3, 11):
        new_k = mx.random.normal((batch_size, num_heads, 1, head_dim))
        new_v = mx.random.normal((batch_size, num_heads, 1, head_dim))
        mask = mx.ones((batch_size, 1))

        combined_k, combined_v, adjusted_mask = cache_manager.update_text_kv(
            new_k, new_v, layer_idx=0, attention_mask=mask
        )

        expected_seq = vision_seq + step
        assert adjusted_mask.shape[1] == combined_k.shape[2] == expected_seq, \
            f"Step {step}: shapes should match!"

    final_seq = combined_k.shape[2]
    print(f"  Final combined KV seq: {final_seq} (vision={vision_seq} + text=10)")
    print(f"  Final adjusted mask seq: {adjusted_mask.shape[1]}")
    print(f"  ✓ All {10} decode steps maintained shape consistency")

    print("\n" + "=" * 70)
    print("✅ BUG FIX VERIFIED!")
    print("\nThe fix ensures that attention mask always covers:")
    print("  [vision_tokens + ALL_accumulated_text_tokens]")
    print("\nNot just:")
    print("  [vision_tokens + new_tokens]  ← This was the bug!")


if __name__ == "__main__":
    demonstrate_bug_scenario()
