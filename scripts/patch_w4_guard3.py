#!/usr/bin/env python3
"""W4 fix v3: run_front guard must accept the staged front's end.

rows_layer() is the first PLE layer (=1 here); run_staged_front calls
run_front(batch, stage_split_=20, tap) and the guard `end > rows_layer()`
throws. The rows-path front ends at a small boundary; the staged front ends
at the stage split (design A: the call site owns the guard).
"""
import sys

P = "/mnt/hp-ex900/volta/volta-revival-main/src/models/qwen4_exp/execution/forward.cpp"
s = open(P).read()

old = """        batch.block_start_rope.ne[0] != 3 || end > rows_layer()) {
"""
new = """        batch.block_start_rope.ne[0] != 3 ||
        // The staged front ends at the stage split, not the rows boundary: rows_layer() is the
        // first PLE layer and run_staged_front hands off at the split (design A owns the guard).
        (end > rows_layer() && end != static_cast<std::uint32_t>(stage_split_))) {
"""

n = s.count(old)
if n != 1:
    sys.exit(f"count={n} (expected 1) -- ABORT")
open(P, "w").write(s.replace(old, new))
print("patched OK")