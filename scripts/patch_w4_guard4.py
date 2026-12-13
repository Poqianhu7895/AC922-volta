#!/usr/bin/env python3
"""W4 fix v4: hand the per-slot views to rank 1 during the back layers.

run_staged_back swaps the state_/kv_/experts_ members, but the GDN/QSA layer paths resolve
rows_->slot_state[slot]/rows_->slot_kv[slot] directly (rank-0's views, card-one VMM access
only) -> illegal address at the first back-half attention layer. Temporarily swap the slot's
per-segment views for the rank-1 views (post-swap members) for the duration of layers().
"""
import sys

P = "/mnt/hp-ex900/volta/volta-revival-main/src/models/qwen4_exp/execution/forward.cpp"
s = open(P).read()

old = """        residual_ = stage_x;
        layers(stage_split_, config_.num_hidden_layers, batch_r1, tap);
        rt.back->send(residual_.data, residual_.bytes(), slot, device_.stream);
"""
new = """        residual_ = stage_x;
        // The GDN/QSA layer paths resolve rows_->slot_*[segment.slot] directly, not the swapped
        // members: hand this handoff slot's per-segment views to rank 1 for the duration of the
        // back layers (the captures bake this same slot), then restore them.
        ForwardKV saved_slot_kv    = rows_->slot_kv[slot];
        ForwardState saved_slot_state = rows_->slot_state[slot];
        if (slot < rows_->slot_kv.size()) {
            rows_->slot_kv[slot]    = kv_;
            rows_->slot_state[slot] = state_;
        }
        layers(stage_split_, config_.num_hidden_layers, batch_r1, tap);
        if (slot < rows_->slot_kv.size()) {
            rows_->slot_kv[slot]    = std::move(saved_slot_kv);
            rows_->slot_state[slot] = std::move(saved_slot_state);
        }
        rt.back->send(residual_.data, residual_.bytes(), slot, device_.stream);
"""

n = s.count(old)
if n != 1:
    sys.exit(f"count={n} (expected 1) -- ABORT")
open(P, "w").write(s.replace(old, new))
print("patched OK")