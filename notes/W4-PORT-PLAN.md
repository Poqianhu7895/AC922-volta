# W4 port plan — qwen4_exp StagePlan (2-rank layer split) — FINAL DESIGN

## Topology / geometry (locked)
- 40 layers, hidden 2048, residual width W = S*H (hc_count 4 → streams 4? residual_width), 256 experts/layer top-8.
- PLE at 0-based layer 1 (ple_layer_ids=[2] one-based) → rows_layer()=1.
- GDN layers: 30; full-attn layers: 10 (attn ids every 4th, 0-based {3,7,...,39} — VERIFY from conversion.json).
- K = stage_layers split, default 20,20 (--stage-layers 20,20). rank0 = layers [0,20) + embed + head + final_mixer + MTP + DFlash2? no (drafter own weights, rank0). rank1 = layers [20,40).
- DFlash2 taps 20/24/28/32/36 → all rank1.
- ECC usable 15,360 MiB/card. Expert banks 15.65 GiB total → ~7.8 GiB/rank.

## Round shapes (program.cpp)
- decode() @2806: B>1 → try_speculate_rows → decode_rows; B=1 → try_speculate → plain round:
  upload_inputs → cache_before_round → join_gdn_fold → rows_in_graph(front&&back)? run_decode_round() (flag-wait in-graph) : run_decode(Front) → upload_rows → run_decode(Back); sample; cache_route_download; synchronize.
- run_decode(Part) @5514: Front → graph replay of single-seq front (run_front b,split) ; Back → run_back + cast.
- run_rows_part @5715: per-lane-list graph pair (RowsGraphs{front_graph,front_exec,front_runs,back_graph,back_exec,back_runs,last_use}); key=B<<4|lanes; LRU evict; body Front=run_rows_front(batch) / Back=run_rows_back(batch,wide32)+cast.
- prefill: run_front(b,split) @2720 / @5434 → upload → run_back(b,split) (eager, chunked).
- verify single @6490: run_front(batch(W,true),split) → graph/replay → upload_rows(S,W) → run_back → argmax/accept.
- verify_rows @1802 forward.cpp: per-row tails + run_rows_verify_front/back + accept_row per row.

## Forward internals (forward.cpp)
- rows_layer() @840: first ple layer (else 40).
- run_front @847: guard end>rows_layer() THROWS → end≤1. work_->reset(); residual_ = work/residual_work alloc {W,T}; segments→segment_rope; scope{embed→x0, scatter, hc_expand→residual_}; layers(0,end,batch,tap).
- layers @895: loop layer(l,batch,residual_,tap).
- run_back @905: guard residual set + logits FP32 [vocab,cols]; layers(begin,40); residual_out memcpy D2D; mtp_cells(*batch.mtp_chunk,residual) + per-seg select_row(slot)+mtp_cells(slice); scope{ final_x=mix(final_mixer,residual); last=alloc{H,cols}; gather_columns(final_x,logit_columns,last); projection_fp32(last,output_head,logits) }.
- layer @933: block=parameters_.layers[l]; ple→block.ple; inject alloc; y alloc; scope{xa=mix(attn_hc,residual,&inject); drafter_tap(layer,xa); gdn|attention}; feed_forward→xm,ym; steer; taps.
- select_row @461: state_=rows_->slot_state[slot].
- use_workspace(WorkspaceArena& work, WorkspaceArena* residual_work) @516; residual_outside(arena,columns) @521.
- WorkspaceArena = DeviceArena (arena.h:161). ScopedArenaRank(arena,rank) arena.h:167-178. ScopedDeviceRank(DeviceContext&,rank) device.h:285-296.

## Artifact layer (RANK-AWARE, zero changes needed)
- binder.cpp:121 Binder::device_rank(object,rank) (+conflict check :129); finish() :225-263 groups by rank; evictable tail rank-0 only.
- materializer.h:28-30 object.rank; device_capacity_by_rank; materializer.cpp:359 rank_count.
- materialize_model(plan, DeviceContext&, observer) — multi-rank ctx → per-rank arenas. WeightView = absolute ptrs → Parameters per-device automatically.

## Load side (qwen4_exp/load.cpp, 597 lines, Bindings@54)
- Bindings: parameter(name,shape,input,exact_format,residency=Device); NO place() yet.
- ADD: void Bindings::place(WeightId, std::size_t rank) — copy q35 prepare.cpp:131-142 body (Device-residency check + binder.device_rank per part).
- ADD: std::vector<WeightId> layer_weights(const BlockWeights&) — attn_hc{norm,down,up,inject} + mlp_hc{same} + mixer (Attention: query_gate,key,value,output,query_norm,key_norm,index_query,index_key,index_query_norm,index_key_norm / Gdn: qkv,z,a_projection,b_projection,decay,dt_bias,convolution,norm,output) + moe{router,shared_score,shared_gate,shared_up,shared_down} (SKIP experts=pinned bank) | dense{gate,up,down} + ple{key_projection,value_projection,key_norm,query_norm,conv_norm,convolution}.
- ADD: plan_stage_plan(layers=40, options) — options.stage_layers "20,20" → StagePlan (core/stage_plan.h); equal split if empty; throw if count mismatch.
- Placement: in construct_qwen4_exp between plan_load and materialize: for l in [0,40): rank=stage(l); if rank!=0: for id in layer_weights(model.weights().layers[l]) place(id,rank). token_embedding/output_head/final_mixer/MTP/vision = rank0 default (no call).
- NOTE: expert bank (MoeWeights::experts) = Pinned host → place() would throw → skipped in layer_weights. VRAM frames are Program-side per-rank residency (separate).

## Instance side (qwen4_exp_instance.cpp, 969 lines)
- validate() @307-310: RELAX — devices>1 OK when all device ids valid; stage_layers non-empty OK (compute StagePlan, store for program_options()).
- program_options() @460: add stages field.
- size_expert_frames @~571: per-rank: rank0 frames = K*256 experts budget, rank1 = (40-K)*256; each ≥5,120 check; refuse text per rank.
- construct_qwen4_exp(options, DeviceContext&) @395: pass stages into placement + ProgramOptions.
- engine.cpp initialize_device @42-65: already builds multi-rank DeviceContext from options.devices. NO CHANGE.
- model_instance.cpp:452 control-vector gate: already exempted. NO CHANGE.
- apps/serve/main.cpp:163-175 gate: run_router/catalog path only. NO CHANGE.

## Program side (program.h + program.cpp 8783 lines) — THE BIG ONE
### ProgramOptions (program.h ~405-575)
- ADD: core::StagePlan stages (or vector<uint32_t> stage_layers + rank_of). Include core/stage_plan.h.
- Existing: int device=0 @411; use_cuda_graph=true; context_cache_bytes=0 default; ngram_keepalive_ms=40; mtp_draft_tokens=0; dflash2 optional; partial_ram_residency; hot_embedding_rows=0; cpu_verify_misses=false.

### plan_layout @773 (static; callers plan_device@2045, checkpoint_geometry@2052, ctor@1147)
- Keep single plan for rank0-global accounting; ADD rank1 deltas:
  - state sections for layers [K,40): gdn_conv/gdn_recurrent/qsa_tails per owned layer; ple_conv rank0 only; mtp_tails rank0; slot_ids duplicated.
  - kv: per-rank pools split by attn-layer ownership (rank0 attn layers <K, rank1 ≥K).
  - residency: per-rank expert frames (K*256 / (40-K)*256), same frame_stride/max_frames.
  - work: per-rank arena sizes.
  - graph_bound: per-rank graph counts.
- ProgramDevicePlan (program.h:343): add rank1 sub-plan or fields.

### ProgramImpl ctor @1145 (allocs 1173/1183/1197/1264/1266/1293/1307)
- rank1 mirrors: vram arena/device pool on rank1 (ScopedDeviceRank(device_,1) alloc), state backing r1, kv pool r1, work arena r1 (DeviceArena per rank), handoff buffers: handoff1 on rank1 {W,Tmax} BF16, handoff2 on rank0 {W,Tmax} BF16; events E0,E1 (cudaEventDisableTiming); per-rank ExpertResidency (residency_, residency_r1_); forward view sets.
- ForwardRowsState assembly @1382-1415: split per rank: gdn_conv/gdn_recurrent/qsa_tails entries for owned layers; slot_ids both; mtp_tails rank0; ple_conv rank0.
- ForwardKV @: kv_.layers views per rank; block_table per rank (or shared? paged pool per rank → per-rank block_table).
- ExpertResidency: residency_ rank0 (frames K*256), residency_r1_ (frames (40-K)*256); ExpertStream banks per-layer already (stream_banks[l] — rank1 banks for l≥K); frame_base per rank → MoeExpertSource picks rank base.

### forward_options() @1768-1805
- Wire: stages_, per-rank work arenas, handoff1/2, events, per-rank views into Forward.

### Forward (forward.h 792 / forward.cpp)
- Members ADD: stage info (K, num_layers, rank_of(l)); per-rank: WorkspaceArena* work_r_[2]; ForwardState state table r1 (rows: slot_state per rank); ForwardKV kv_r1_; residual views handoff1_/handoff2_ (Tensor); events.
- set_stage(l): work_ = work_r_[rank]; ScopedDeviceRank scope on device_ (member-held cudaSetDevice switch); state_ = rank table (plain) / rows slot table; kv_ = kv_r1_ if rank1; experts base per rank.
- layers() @895: call set_stage(l) per layer when staged.
- NEW: run_middle(batch, begin, end, tap) — residual_ already set (front's, rank0); loop layers; TAIL: cudaMemcpyAsync D2D residual→handoff1 (rank1 buffer) on device_.stream (rank0 stream; peer write NVLink2).
- NEW: run_back_staged(batch, begin, logits, tap) — residual_ = handoff1 view {W,T}; layers(begin,40) on rank1; TAIL: memcpy residual→handoff2 (rank0).
- NEW: run_head(batch, logits, tap) — residual_ = handoff2 view; residual_out copy; mtp_cells(+per-seg select_row — slot tables per rank, mtp weights rank0); mix+gather+projection → logits (rank0 io).
- ROWS variants: run_rows_middle / run_rows_back_staged / run_rows_head (same bodies, rows_batch).
- select_row: per-rank slot tables.
- moe()/MoeExpertSource: per-rank frame_base + bank records for l≥K.

### Round code (program.cpp)
- run_decode(Part) @5514: Front → front graph (layer0, rank0); Back → MIDDLE graph (rank0, layers[1,K)+tail memcpy) → E0 record(rank0 stream) → wait E0(rank1 stream) → BACK graph (rank1, layers[K,40)+tail memcpy→handoff2) → E1 record(rank1) → wait E1(rank0) → HEAD graph (rank0: residual_out+mtp+head) → cast.
  Graph sets: per lane: front/middle/back/head graphs+execs+runs (extend lane graph struct + G() counters middle_runs/head_runs).
- run_decode_round (flag-wait in-graph) @5532: if W3 uses it → staged variant: front+middle in rank0 graph, back in rank1 graph (captured on rank1 stream), head in rank0 graph; flag-wait node position — CHECK W3_FLAGS first; if not used, leave eager fallback path only (rows_in_graph false).
- decode_rows → run_rows_part: extend RowsGraphs to 4 parts (front/middle/back/head); key same; body parts call run_rows_* staged.
- prefill @2720/5434: run_front(b,1) → upload → run_middle(b,1,K) → run_back_staged(b,K,logits) → run_head(b,logits) eager (per chunk).
- verify @6490 single: run_front(b,1) → graph replay front → upload_rows(S,W) → middle/back/head staged (W cols) → argmax/accept.
- verify_rows @1802: staged equivalents.
- draft paths (try_speculate/dflash2): Phase 2 — taps from rank1 (handoff copy of tap tensors or read via peer ptr), mtp draft reads final residual (handoff2/export) + rank0 weights; DFlash2 drafter own weights rank0, taps 20-36 rank1 → copy taps rank1→rank0 at draft time.
- ngram upload: unchanged (io_device_ rank0; before middle).
- sample/config/mask upload: rank0 ✓ (after head).
- cache_route_download / cache_before_round: rank0 stream ✓.
- join_gdn_fold: before round ✓.

### Graphs & capture
- ONE capture site: graph.capture(device_.stream, body) @1884. During back-graph capture: ScopedDeviceRank(device_,1) so capture on rank1 stream. lane_graphs_ resize(plan_.lanes) @1590 → per-lane struct gains middle/head graphs. rows_graphs_ per lane-list gains middle/head.
- Handoff memcpy nodes INSIDE graphs (captured D2D memcpy — legal).
- Events E0/E1 OUTSIDE graphs (record/wait between launches) — pattern: replay(front); replay(middle); cudaEventRecord(E0, s0); cudaStreamWaitEvent(s1, E0); replay(back); cudaEventRecord(E1, s1); cudaStreamWaitEvent(s0, E1); replay(head).
- capture isolation: each graph single-stream capture on its rank's stream; no cross-stream nodes inside graphs.

## Sanity/serve
- serve_options.cpp: --devices/--stage-layers parsed+validated already. NO CHANGE.
- W4 launch: serve-w3-launch.sh minus --partial-ram-residency, plus --devices 0,1 --stage-layers 20,20; KEYFILE .serve8080-w4.key; logs serve8080-w4-*.log.
- Sanity 4a: single card --devices 0 (stages empty → unchanged path). 4b: dual --devices 0,1 --stage-layers 20,20; short greedy prompt; both cards active (nvidia-smi during); experts ~100% resident (no --partial-ram-residency); logs show per-rank frames.
- Bench: 30K/121K wikitext ×3 median; A=--spec mtp --draft-tokens 2; B=--spec dflash2 --draft-model .../dflash2-drafter --draft-tokens 7 --draft-min-p 0.5 (no --cpu-verify-misses); C=B+MTP if B ok. All --max-context 131072 --kv-dtype int8. Bench pitfalls: content-only counting; prompt_n new-tokens-only; per-run char offset 8192→120K nonce.
- Target: single-stream decode ≥150 tok/s. W3 baseline 87-88. Skill baseline 2×V100 73.4.

## Build
- /mnt/hp-ex900/volta/build (out-of-tree). PATH=/opt/rh/gcc-toolset-12/root/usr/bin:$PATH; JOB_POOLS ninfer_link=1; ninja -j24. Budget out → don't kill, report log path.
- Edit local mirror cache/w4-src → rsync → AC922 → ninja. Baseline diff = mirror.
- cuda_fp4.h fixed ✓; CMakeLists.txt:156 VERSION_LESS 12.4 ✓ (verified s1).

## Open items to verify before/during code
1. attn layer ids from conversion.json (expect {3,7,...,39} 0-based) → KV split.
2. W3_FLAGS content (flag-wait? context-cache?) — pruned key 7c731d9e or serve8080-w3.log cmdline.
3. ctor alloc region 1145-1330 exact types (DeviceBuffer vs VmmArena) to mirror rank1.
4. forward_options() @1768-1830 exact wiring.
5. instance program_options() @440-480 (context_cache_bytes source).
6. G() struct (front_runs/back_runs) location.
7. mtp_cells body (spec path, Phase 2).
8. ExpertStream creation condition with full residency (1527-1560) — does it no-op?
9. rows_in_graph condition @2853 — when true (front_runs>0&&back_runs>0 = graphs warm).
10. residual_width() value (W = streams*H? hc_count 4 → W=4*2048=8192? verify).

## Milestones
- M1 (build 1): load-side place + gate relax + ProgramOptions.stages + instance per-rank frames. Dual-card LOADS + runs (weights per-rank via peer ptrs; state/kv still rank0) → correctness smoke.
- M2 (build 2): program per-rank state/kv/experts/work + staged forward + 4-part graphs + events. Full staged decode.
- M3: spec paths staged (draft/verify/taps) → bench A/B/C.
- M4: report + ComfyUI restore.

##红线 (task book)
- 8081 Strata GPU2-5 untouched; 8191/8192 stop+pull back (authorized).
- No killing others' processes; stuck → ask operator.
- Measured numbers only; secrets out of report; logs → /mnt/hp-ex900/volta/.
- Idempotent phase 1 (done). Phase 2: don't modify qwen3_5 code. Phase 3: budget out → report log. Phase 4: no --partial-ram-residency; ulimit -l unlimited; key file 0600. Phase 5: ×3 median, W3 corpus. Phase 6: restore 8191+8192 (cwd+cmdline, nohup, PPID=1), curl 200, nvidia-smi card face, BENCH-REPORT-W4.md (125-line W3 format).