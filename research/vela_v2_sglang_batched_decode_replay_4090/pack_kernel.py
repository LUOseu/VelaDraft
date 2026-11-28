"""Pack one ordered causal KV rail per live verifier query."""

import triton
import triton.language as tl


@triton.jit
def pack_rails(prefix_ptr, prefix_slots, proposed_slots, output_ptr, output_slots,
               WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    request = row // WIDTH
    local = row % WIDTH
    start = tl.load(prefix_ptr + request)
    count = tl.load(prefix_ptr + request + 1) - start
    pos = tl.program_id(1) * TILE + tl.arange(0, TILE)
    from_prefix = pos < count
    valid = pos < count + local + 1
    old = tl.load(prefix_slots + start + pos, from_prefix, 0)
    new = tl.load(proposed_slots + request * WIDTH + pos - count, valid & ~from_prefix, 0)
    tl.store(output_slots + tl.load(output_ptr + row) + pos, tl.where(from_prefix, old, new), valid)
