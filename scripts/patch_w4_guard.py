#!/usr/bin/env python3
"""W4 fix: per-rank SpillGuard in qwen4_exp program.cpp (anchored, exact).

Rank-1 fixed backings land on card two; the single SpillGuard measures card
one's free memory -> every rank-1 byte booked as sysmem spill (718-768 MiB
FATAL). Same misattribution: rank-1 frame pool resize() got *vram_ (card one).
"""
import sys

P = "/mnt/hp-ex900/volta/volta-revival-main/src/models/qwen4_exp/program/program.cpp"
s = open(P).read()
orig = s

EDITS = []

# A: declarations before the rank-1 block
a_old = "        // --stage-split rank 1: the second card's fixed backings, bound under a rank switch so they\n"
a_new = """        // Rank 1's backings land on card two, where card one's free memory does not drop for them:
        // they are charged to their own SpillGuard on their own card's budget source, or the guard
        // below would book every rank-1 byte against card one as sysmem spill.
        std::uint64_t allocated_r1 = 0;
        std::unique_ptr<VramBudgetSource> vram_r1;
        std::unique_ptr<SpillGuard> guard_r1;
        // --stage-split rank 1: the second card's fixed backings, bound under a rank switch so they
"""
EDITS.append(("A", a_old, a_new))

# B: own source + guard, begin under the rank switch
b_old = """            stage_split_ = plan_.stage_split;
            ScopedDeviceRank rank_one{device_, 1};
"""
b_new = """            stage_split_ = plan_.stage_split;
            vram_r1 = open_vram_budget_source(device_.rank(1).device);
            guard_r1 = std::make_unique<SpillGuard>(*vram_r1);
            ScopedDeviceRank rank_one{device_, 1};
            guard_r1->begin();
"""
EDITS.append(("B", b_old, b_new))

# C: parallel rank-1 accounting (5 sites)
for f in ("state_r1", "kv_r1", "workspace_r1", "staging_r1", "residency_r1"):
    o = f"            allocated += plan_.bytes.{f};\n"
    n = o + f"            allocated_r1 += plan_.bytes.{f};\n"
    EDITS.append((f"C-{f}", o, n))

# D: guard.end split per card
d_old = "        if (const std::uint64_t spilled = guard.end(allocated); spilled != 0) {\n"
d_new = """        if (const std::uint64_t spilled = guard.end(allocated - allocated_r1) +
                                          (guard_r1 ? guard_r1->end(allocated_r1) : 0); spilled != 0) {
"""
EDITS.append(("D", d_old, d_new))

# E: rank-1 frame pool resize gets card two's budget source
e_old = "                residency_r1_->resize(sizing_.frames, device_.rank(1).stream, *vram_);\n"
e_new = """                residency_r1_->resize(sizing_.frames, device_.rank(1).stream,
                                      vram_r1 ? *vram_r1 : *vram_);
"""
EDITS.append(("E", e_old, e_new))

for name, old, new in EDITS:
    n = s.count(old)
    if n != 1:
        sys.exit(f"{name}: count={n} (expected 1) -- ABORT, file untouched")

for name, old, new in EDITS:
    s = s.replace(old, new)

open(P, "w").write(s)
print(f"patched OK ({len(EDITS)} edits, +{len(s)-len(orig)} bytes)")