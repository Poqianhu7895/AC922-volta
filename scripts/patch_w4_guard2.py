#!/usr/bin/env python3
"""W4 fix v2: close guard_r1 under the rank-1 switch.

VramBudgetSource::query() is bare cudaMemGetInfo -- it measures whichever device is
current. guard_r1->begin() ran under ScopedDeviceRank(1) (card two) but end() ran after
the block with card one current, booking rank-1's step against card one (the 149 MiB).
"""
import sys

P = "/mnt/hp-ex900/volta/volta-revival-main/src/models/qwen4_exp/program/program.cpp"
s = open(P).read()

old = """        if (const std::uint64_t spilled = guard.end(allocated - allocated_r1) +
                                          (guard_r1 ? guard_r1->end(allocated_r1) : 0); spilled != 0) {
"""
new = """        // Rank 1's guard measures its own card through bare cudaMemGetInfo, which reads whichever
        // device is current: close it under the same rank switch or it books card two's step
        // against card one.
        std::uint64_t spill_r1 = 0;
        if (guard_r1) {
            ScopedDeviceRank rank_one_end{device_, 1};
            spill_r1 = guard_r1->end(allocated_r1);
        }
        if (const std::uint64_t spilled = guard.end(allocated - allocated_r1) + spill_r1; spilled != 0) {
"""

n = s.count(old)
if n != 1:
    sys.exit(f"count={n} (expected 1) -- ABORT")
open(P, "w").write(s.replace(old, new))
print("patched OK")