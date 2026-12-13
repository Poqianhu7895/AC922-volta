# W4 M2 设计笔记（staged 前向环）— 2026-12-13 深夜波

## 0. 已确认的机器事实（12-13 波 recon）
- 源码镜像: AC922 /mnt/hp-ex900/ninfer/src ↔ 本地 cache/w4-src/src（rsync 双向）。
- 树里有 **两份** stage_runtime.h（qwen3_5/execution/stage_runtime.h 与 program/program_impl/）；
  权威 = models/qwen3_5/execution/stage_runtime.h（101 行）。
- core/stage_link.h: StageLink<StagedHost>（D2H+H2D pinned 槽环 slots=2，send/recv 自带 fences，
  单 capture 跨两端合法；同 device → local transport 直接 D2D）。
- core/device.h: DeviceContext::size()/rank(r)/active_rank()/stream_for_rank(r)/transfer_stream_for_rank(r);
  RankBinding(dev, rank); ScopedDeviceRank(dev, r)@285; ScopedDeviceRankGuard@302。
- core/arena.h: DeviceArena=WorkspaceArena 基类; attach_rank_storage(DeviceSpan)@113;
  activate_rank@121; alloc 按 active rank 取 backing; ScopedArenaRank@167 保存 rank+offset;
  reset() 清 **所有** rank 的 offset（arena.cu:33-39 for 循环）。
- q35 StageRuntime（execution/stage_runtime.h）: forward/back/controls 三条 StageLink + next_slot
  + RankFenceSet rank_fences; StageRuntime::links{forward,back,controls}; next_link() 交替槽。
  构造参数: DeviceContext&, forward_bytes, boundary_columns, forward_bytes, control_count,
  control_shapes(span<const Tensor>)。⚠ qwen4_exp 没有 LinearAttentionStatePool/GdnReplayRecords
  同构物 —— **qwen4_exp 只要 links，不要 state/replay 部分**（GDN 状态按层分片在 state backing 里）。
- q35 run_prepared 围栏（program/graph_execution.h）: capture=run_prepared+capture_graph；
  launch=graph_launch_exec → join_into 全部 rank → exec.launch → release_from 全部 rank。
  qwen4_exp 唯一真捕获点 = program.cpp launch_round@1884（graph 路径）+ replay()@1860（front/back 分图）。
- launch_round 现状（1884-1931）: ngram flag 机制; wait_for_rows(1)=wait_flag_sequence+upload_pinned;
  run_front→wait_for_rows→run_back 全在一个 capture 里。
- run_decode（5514）: Part::Front/Back 各自 replay（front_graph/back_exec）。
- 单流 decode 路径（2836-2890）: try_speculate | 普通轮: upload_inputs→cache_before_round→
  join_gdn_fold→[run_decode_round | Front/upload_rows/Back]→sample→sync。
- prefill: run_call(begin,width,wide,next)@5406; wide 时 use_workspace(*wide_work_, work_.get())
  （wide_work_ 租帧 arena@4922/5007, direct_wide_buf_ 或 lent frames）; 完事 use_workspace(*work_)。
- rows 路径: decode_rows@5591 + run_rows_part@5715（B 路图键）。B=1 单流可能走 rows？——
  sequences.size()>1 才走 decode_rows；单流走单序列路径。✓ bench 单流只碰单序列路径。
- Forward ctor 两个（单序列 333 / rows 389）。单序列版校验 state/kv/experts 完整性。
- ForwardState: gdn_conv[30]/gdn_recurrent[30]/ple_conv/ple_slot/qsa_tails[10]（compact 索引）。
- ForwardKV: layers[10](PagedKVLayerView)/pooled[10]/block_table(pages)/max_visible_keys。
- ForwardExperts: frame_base/frame_stride/frames[40]/host_slots/route_log/staging/zero_copy/cpu/stream。
- layer() 读: parameters_.layers[l]（绝对指针，权重两侧同一份——权重在 host bank，residency 拷帧）;
  work_（arena，rank 切）; state_（按 compact 索引）; kv_（按 compact 索引）; experts_（frames[l]）。
- gdn(): 只读 state+weights+records，无 io 块读。attention(): 读 batch.rope_positions/batch.positions
  （rank0 io_device_ 里的张量！）+ kv_ + qsa_tails + block_table。**rank1 的 attention 需要 rope/positions
  → UVA 直读 rank0 io（T=1 时 16B，可忽略延迟）或控制链拷贝。M2 选 UVA 直读（最简，先跑通）**。
- select_row@461: 按 slot 切 state_/kv_/mtp_ 视图（rows 用）。
- residual_outside@521: residual 放 residual_work_（宽调用时）; run_back 尾部 memcpy 回 residual_。
- plan_layout@773 全读: chunk=1024(prefill_chunk), wide_chunk=8192, columns=max; kv=KvLayout::plan
  (c, pool_pages, attention_layers+(drafts>0?1:0), pages*lanes); io=IoLayout::plan; sections 按
  [30×2 GDN][PLE][10 QSA tail][slot word][drafter tail]; state_total=slots_at+4*lanes; work=workspace_bytes
  (c, widest=max(chunk,lanes,...)); wide_work=workspace_bytes(c, wide_chunk); staging=kStagingSlots*stride;
  residency=ExpertResidency::table_bytes; frame_stride; max_frames=ExpertResidency::max_frames。
- bytes 核对: ctor 里 allocated != plan_.bytes.fixed_bytes() 硬校验@1319 → **新增分配要进 ProgramDevicePlan**。
- ctor 关键分配: state_backing_(DeviceBuffer plan_.bytes.state)@1173; kv_vmm_(VmmRange)@1183 或 kv_backing_;
  io_device_(plan_.bytes.io)@1197; work_(WorkspaceArena plan_.work+shared_expert)@1264; staging_@1266;
  spec_backing_@1269; residency_(ExpertResidency 从 host banks)@1307; forward_@1569; dflash2_@1573。
- ExpertResidency: VMM arena frames; resize(frames, stream, vram); frame_base()/frame_stride()/table(l)/
  frames()/max_frames(c)/route_log。专家权重源 = parameters_.model.expert_banks()（host_records）。
- 全 VRAM 常驻: expert_cache 帧装全部 40 层×256 专家；frame_stride×max_frames vs 2×15.3GB。

## 1. M2 切分设计（K = num_hidden_layers/2 = 20）
### 1.1 层归属
- rank0: layers[0,20)（PLE=1, GDN=0..19 里的 GDN 层, attn=0..19 里的 QSA 层 0..4? 按 compact 索引算）
  + 全部 io/head/mtp/drafter/embedding/final_mixer。
- rank1: layers[20,40)。
- K 从哪来: StagePlan（program.h 已加 std::optional<StagePlan> stages，M1 已移植）——需确认 StagePlan
  字段（AC922 上 program.h 里看）。若没有 split 字段就用 layers/2 或 options 加 --stage-split。

### 1.2 plan_layout 按 rank 出预算
- kv: rank0 = KvLayout::plan(c, pool_pages, attn0 + drafter?1:0, ...)；rank1 = KvLayout::plan(c, pool_pages, attn1, ...)
  其中 attn0 = attention_layers ∩ [0,K)，attn1 = ∩ [K,40)。block_table 两边各一份（绑定/增长时双写）。
- sections: rank0 image = [GDN conv/rec for gdn layers<K][PLE][QSA tails for attn<K][slot word][drafter tail];
  rank1 image = 其余。state_total_r0/r1。backing 两个：state_backing_(r0) + state_backing_r1_(r1)。
- work: rank1 arena 尺寸 = 与 rank0 同（workspace_bytes 是 max 不是 sum，MoE 主导）→ rank1 挂
  work + wide_work 同尺寸（保守）或精确算 rank1 层的 workspace_bytes（moe 项相同 → 一样大）。
  **决策: rank1 挂同样 work + wide_work 尺寸**（安全，VRAM 够：15.3GB×2）。
- experts: residency 按层分两半 —— 方案 A: 两个 ExpertResidency（r0: 层[0,K)，r1: 层[K,40)）；
  方案 B: 一个 residency，frames 里按层段分（帧池是线性的，table(l) 指帧 l 段——看 ExpertResidency
  内部 frames 布局再定）。**倾向 A（两个 residency 实例，各 resize 各的帧数），但 frame_base 分开、
  experts.frames[] 按 rank 取各自的**。需读 expert_residency 实现确认 table(l) 是否 = frame_base + l*stride*...
- staging: 两边各一份（kStagingSlots*stride）或共享（staging 只在 miss 时写，M2 全常驻 → staging_slots=0
  零拷贝路径，staging 可不动）。
- io: 不动（rank0）。logits/lane_logits 不动。

### 1.3 ctor 改动
- state_backing_r1_ 分配（若 rank1 有 GDN/attn 层）。
- kv: VmmRange 两个（kv_vmm_ r0 / kv_vmm_r1_ r1）；block_table 双份；bind/growth 双写。
- work_: attach_rank_storage(rank1 span)（rank1 backing = 新 DeviceBuffer/VmmRange rank1_work_buf_）。
- residency_r1_（或方案 B）。
- forward_: 不变（一个 Forward，device_ 多 rank context）。
- StageRuntime（qwen4 版）: 只要 links: forward（rank0→rank1, residual_width*T*2 bytes）、back（rank1→rank0）、
  无 controls（M2 用 UVA 直读 rope/positions）。next_slot 交替。
- StageLink 尺寸: slot_bytes = max_columns × residual_width × 2；max_columns = plan_.columns（wide 8192）
  → slot = 8192×8192×2 = 134MB?? 不对——residual 是 S*H=4×2048=8192 维 BF16 = 16KB/列。
  slot_bytes = columns × 16KB = 8192 × 16384 = 134MB/slot × 2 slots × 2 links = 537MB pinned host。
  q35 同款问题 → q35 用 stage_boundary_columns(plan) 缩小（只按实际 boundary 宽）。
  **决策: slot_bytes 按 plan_.chunk(1024)×16KB=16MB/slot 起步；wide 调用单独处理（wide 前向环可以
  每 chunk 走 chunk 宽——wide 只是 prefill 内部 chunk 8192，boundary 交接在 chunk 间？不——wide 调用
  一次 run_front/run_back 全 8192 列。交接量 = 8192 列×16KB=134MB。pinned 134MB×2slot×2link=537MB host
  ——可以接受（host RAM 大）。先按 columns 全宽开槽。**
- ProgramDevicePlan 加字段: rank1_work, kv_r1, state_r1（或复用 bytes 结构扩展）；fixed_bytes() 同步。

### 1.4 Forward 改动（execution/forward.h/.cpp）
- 新增成员: StageRuntime* stages_（或 shared_ptr）; std::int32_t stage_split_;
  stage_x_（rank1 arena 里的交接张量，每轮 alloc，地址由 arena 确定性保证——⚠ graph capture 要求地址
  稳定：arena reset 后同地址 alloc 序列确定 → OK，但 capture 的 body 必须走同一路径）。
- 新方法:
  - `run_front_staged(b, end, flag_wait_rows)`: guard 放宽（staged 时 end>K 不 throw）;
    work_->reset(); residual_ 分配; embed/hc_expand; [可选 wait_for_rows]; 然后 ScopedDeviceRank(0)
    已在外层…… 实际上 front 全在 rank0（end=K），back 全在 rank1。
  - `run_back_staged(b, begin=K, ...)`: ScopedDeviceRank(device_,1)+ScopedArenaRank(*work_,1);
    fwd_link->recv(stage_x, slot); layers(K,40)（work_ 激活 rank1 → arena alloc 落 rank1 backing;
    state_/kv_/experts_ 用 rank1 视图）; back_link->send(stage_x); 回 rank0。
  - `run_back_tail(b, logits, tap)`: rank0 尾（residual_out/mtp_cells/select_row/mixer/head/cast）。
  - 或者更简单：**run_staged_ring(b, split)** 一个函数全包：front 段 + recv + back 段 + send + tail。
    program 层 launch_round 里调它。
- state_/kv_/experts_ 的 rank1 视图: ctor 传入 ForwardStateR1/ForwardKVR1/ForwardExpertsR1？
  **决策: 给 Forward 加第二组视图成员 state_r1_/kv_r1_/experts_r1_（ctor 可选参数），layer() 里
  按 layer >= stage_split_ 选组。** gdn()/attention() 的 state 选择同理。
- 图捕获体（run_decode_round/run_call 的 capture body）里 run_staged_ring 的 send/recv fences 自动
  把 rank1 stream 拉进 capture（StageLink 注释保证）。

### 1.5 program.cpp 围栏
- launch_round@1884: capture body 换成 staged ring（staged 时）；launch 后加 rank fence：
  join_into（launch 前 rank0 stream 等 rank1 stream 上已排队工作）+ release_from（launch 后 rank1
  等 rank0 graph launch）。**M2 简化: graph launch 前后用 cudaStreamWaitEvent 手工围栏**（q35 的
  RankFenceSet 语义：launch 前 rank0 等 rank1 已排队；launch 后 rank1 等 rank0）。
  实际上 run_staged_ring 里 StageLink 的 fences 已覆盖环内顺序；围栏管的是 **环外**（round 间
  rank1 stream 上的残留/预排队）。单流 bench 每轮 sync → 围栏压力小。M2 可先不做围栏，S3 sanity
  若撞竞态再补。⚠ 记录在案。
- cache_before_round/join_gdn_fold: GDN fold 状态按层分片 → join_gdn_fold 要等两侧（fold_stream 是
  rank0 的？gdn_async_commit fold 在 fold_stream_——M2 bench 配置先不开 --gdn-async-commit 或
  确认 fold 按层落对应 rank）。
- run_call（prefill）: staged 时 run_front_staged + wait/rows + run_back_staged + tail。

### 1.6 instance（任务卡第 5 项）
- check_vram/size_expert_frames per-rank: device_bytes(rank) 已就位（M1）→ check_vram 按 rank 分别
  查 free，residency_r0/r1 各 resize。读 qwen4_exp_instance.cpp 的 size_expert_frames/check_vram。

## 2. 未读清单（写码前最后补）
1. program.h 的 StagePlan 定义（M1 加的）+ ProgramDevicePlan 全字段。
2. q35 run_staged 函数体（text.cpp ~1490-1700）——环的精确写法。
3. expert_residency 实现（table(l) 布局、resize、frame_base）→ 定方案 A/B。
4. instance size_expert_frames/check_vram/device_bytes(rank)。
5. try_speculate 的 verify 图路径（run_front/run_back 多 width 图）。
6. select_lane（slot 切换）+ cache_before_round + join_gdn_fold。
7. IoLayout/KvLayout 字段（io.rope/io.positions 偏移——rank1 UVA 直读要用）。
8. main.cpp/serve 的 --stage* 参数怎么传进 ProgramOptions（M1 移植时 load.cpp 已接？）。

## 3. 风险/坑备忘
- bytes 硬校验@1319: 新分配全进 plan_.bytes。
- graph capture 地址稳定性: arena 确定性 alloc 序列 OK；stage_x 每轮 alloc 在 ring 内（capture body
  内）→ 每轮同地址。
- StageLink recv dest 张量指针 baked into graph → stage_x 必须是 ring 内 alloc（稳定）。
- next_slot 交替: 环内 front.send/back.send 各自 next_slot；capture 时 slot 序号固定进图 → 两轮交替
  会换 slot！⚠ q35 怎么处理？——StageLink::next_slot 在 capture body 里调 → 图捕获固定了 slot 选择；
  第二轮 replay 用同一 slot → 槽环退化但正确（slot0 永远）。可接受（q35 同款？需看 q35 是否 capture
  外做 next_slot）。**看 q35 run_staged 确认**。
- rope/positions UVA 直读: rank1 kernel 读 rank0 device memory——需 peer access 或 UVA 默认。V100 SXM2
  同板 P2P 大概率开。sanity 先验证。备选: 控制链拷贝（加 controls link）。
- 权重: parameters_.layers[l] 的 Linear 权重指针 = 权重在 host bank（GGUF mmap）还是 device？
  load 时 place_prefix 放到 device（M1 移植过 place_prefix 前缀遍历）→ 权重按 rank 放对应 device！
  **⚠ 权重本身可能也要分侧**（place_prefix 已做——M1 的 load.cpp 改动就是按 rank 放置权重？需确认）。
---
## W2 续勘（12-13 晚）：M2 锁定设计 + 机器事实（防再压缩）

### 源/构建坐标（AC922）
- ssh ac922 = root@192.168.8.201。源码真相源 `/mnt/hp-ex900/volta/volta-revival-main/src`，build dir `/mnt/hp-ex900/volta/build`（CMAKE_HOME_DIRECTORY=volta-revival-main）。`build/src` 是旧副本忽略。
- 本地只读镜像 `/home/dxc/.hermes/profiles/dxc-workorder/cache/w4-src/src`（1197 文件/19M，与 AC922 md5 一致）。**改本地镜像 → rsync 回 AC922 → ninja**。
- GPU 面（开工时）：GPU0 1718MiB(ComfyUI 8192)、GPU1 8807MiB(ComfyUI 8191)、GPU2-5 11-14G(Strata 8081 生产)。6× V100-SXM2-16GB。盘 469G/345G用/100G剩 78%。

### StageRuntime（唯一权威 = models/qwen3_5/execution/stage_runtime.h，`struct StageRuntime`）
- 字段：state(vector<LinearAttentionStatePool*>)、state_first_layer、replay、forward/back/control/features(optional<StageLink>)、rank_fences(vector<RankFenceSet>)、next_slot。
- 方法：join_into(RankFenceSet&)/release_from(RankFenceSet&)、next_link(slot)→links[slot%2]、link_count。
- qwen4_exp 无自己的 stage_runtime.h → **直接复用 q35 的**（qwen4_exp/program/program.cpp 已 include qwen3_5 头；state/replay 留空）。
- q35 make_stage_runtime（program_impl.cpp:160-230）：residual link slot_bytes=columns×hidden×2；control link=(6×columns+16)×4；slots=2；rank_fences 每 rank 一个 RankFenceSet(device.rank(r))；make_rank_workspaces 每 rank 一个 arena(RankBinding)。

### q35 run_staged 环（text.cpp:1505-1640）——q4 照抄的模板
- slot=runtime.next_slot; next_slot=(slot+1)%slots（每 call 推进，图捕获时固定）。
- control 张量打包成一块 int32，先 send rank0→各 stage（与 stage0 compute 重叠），各 stage recv+ScopedControl 重绑（tensor data 指针替换）。
- run_stage_layers(0,x,ph,tap)@rank0 → forward[0].send(x) → 每 stage：ScopedDeviceRank(ctx_,stage)+ScopedArenaRank(work_,stage)，work_.scope()，stage_x=work_.alloc(rank backing)，forward[stage-1].recv(stage_x)，control recv+重绑，run_stage_layers，forward/back send。
- back->recv(x.data)@rank0。DFlash feature tap：features[stage] link 回传（q4 若 tap 层跨 stage 才需要）。

### q4 Forward 结构（execution/forward.h/.cpp）
- ctor@472：Forward(parameters_, device_, *work_, ForwardState, ForwardKV, ForwardExperts, drafter, options)。forward_=make_unique@program.cpp:1569。
- ForwardState@41：gdn_conv[]、gdn_recurrent[]、ple_conv、ple_slot、qsa_tails[]（**per attention block 紧凑索引**）。
- ForwardKV@50：layers[](PagedKVLayerView per attn block)、pooled[]、block_table、max_visible_keys。
- ForwardExperts@59：frame_base、frame_stride、frames[](per layer 全 40 索引)、host_slots、route_log、route_stride、staging_base、staging_slots、error、zero_copy_misses。
- run_front@847：guard `end<=rows_layer()`（rows 路径 front/back 界，小值）；work_->reset()；residual_=work_->alloc[WF,T]；segment rope；scope{x0=alloc[H,T]; embed; vision scatter; hc_expand(x0→residual_)}；layers(0,end)。
- layers@895：loop layer(l,batch,residual_,tap)。run_back@905：layers(begin,40)；residual_out copy；mtp_cells；scope{final_x=mix(final_mixer,residual); last=alloc[H,logit_cols]; gather_columns; projection_fp32→logits}。
- **rows_layer()@840** = 现有 front/back 分割（ngram/rows 界，非 stage rank）。stage split=20 会撞 run_front 的 `end>rows_layer()` guard → **run_staged 需自带 front（不套该 guard）**。
- use_workspace(arena, residual_work)@516 重绑 arena；residual_outside@585。
- member：work_(arena ptr)、residual_work_、residual_（call residual，run_front→run_back 间在 workspace）。

### attention()/gdn() 读的 batch 字段（rank1 需从 rank0 拿的 control）
- batch.rope_positions[T,3]（rmsnorm_pair_rope、qsa ops、qsa_index_query）、batch.positions[T]（kv_cache_append、qsa_pool_keys、qsa_select_blocks、qsa_attention、segment slices）、batch.positions_end（标量）、batch.block_start_rope[3,1]（qsa_pool_keys）。
- batch.ngram_rows（仅 PLE=layer1→rank0）、batch.ids（embed→rank0）、batch.verify->{...}（verify scratch，spec_backing_ rank0）、batch.logit_columns/residual_out/mtp_chunk（tail→rank0）。
- kv_.block_table+pooled（rank1 自己）、state_.qsa_tails（rank1 自己）、records（verify，spec_backing_ rank0）。
- **peer access**：core/device.cu:221-252 DeviceContext 多 rank ctor 开 P2P + 跟踪可达性。V100-SXM2 NVLink → **v1 用 UVA 让 rank1 kernel 直读 rank0 的 rope/positions/verify**（小，延迟可忽略）；StageLink 只搬 residual（大）。peer 不可达才降级 controls link。

### plan_layout（program.cpp:773-1023）关键字段
- Layout@656：chunk/wide_chunk/columns/token_domain/neural_drafts/expert_route_columns/wide_work/lanes/pages/pool_pages/base_pages/kv(KvLayout)/io(IoLayout)/sections(vector<StateSection>)/state_total/slots_at/state/gdn_conv/gdn_recurrent/ple/tail/work/staging/mask_words/frame_stride/sms/vmm/drafts/max_width/spec(SpecLayout)/bytes(ProgramDevicePlan)。
- hidden_size=2560（Qwen3.8-Flash-Next）。d.kv=KvLayout::plan(c,pool_pages,attention_layers+(drafts>0?1:0),pages*lanes)@883。d.io=IoLayout::plan(io_columns,ngram_column_bytes,max_width,drafts,vision,lanes)@897。
- sections@907-928：gdn_conv/gdn_recurrent per gdn layer、ple、tail per attn layer、slot word、drafter tail。state=align(image)、slots_at=align(at)、state_total=slots_at+align(4*lanes)。
- work=Forward::workspace_bytes(c,widest,pages*128,{null,sms},moe_precast)+sampling+hc_fused@953；wide_work@969。
- b.*=ProgramDevicePlan@975-1021：kv_pages/kv_max/kv/workspace/shared_expert_workspace/mtp_constrained_masks/mtp_draft_probs/hot_embedding/cpu_misses/hc_int8_bytes/mtp_draft_head/dflash2/steering/lora/ngram_flag_wait/staging/state/endpoint_staging/io/residency/speculation/expert_record_stride/max_frames/graph_bound。
- **KvLayout::plan**@413：per layer 5 planes(k,v,k_scales,v_scales,pooled_keys)，page_bytes 从 head_dim/kv_heads/pooled；table_bytes=table_words*4（block tables 全 lanes）。layers=attn+drafter。
- **IoLayout::plan**@477：positions@0(4*columns)、rope(12*columns)、block_rope(12)、logit_columns、rows/steer/lora/vision/mtp/draft regions、ngram 最后。rank1 control 读 io.rope/io.positions/io.block_rope。
- **SpecLayout::plan**@585：gdn records、ple、qsa_keys[di*W*attn_layers*2]、mtp_keys、tails、mtp_tail、conv、slot、residuals、saved、chain、ones、words+rows 区。qsa_keys per-layer 索引=紧凑 attn 索引。

### ctor 分配锚点（program.cpp ProgramImpl）
- state_backing_@1173、slots init@1179、kv_backing_@1188、kv_base_@1190、io_host_@1199、work_=WorkspaceArena(work+shared)@1264、staging_@1266、endpoint_staging_@1293、residency_=ExpertResidency(c_,banks,bank_strides,...)@1307、resize/frames@1331-1372、state image@1386、kv.block_tables@1428、ForwardExperts@1456-1479（frame_base/stride/route_log/route_stride/staging_base/staging_slots/frames(l)/host_slots）、wide_work stream banks@1530-1551、forward_@1569。
- use_workspace(*work_)@5097；run_front/run_back 调用点@2720/2731（rows verify）、5434/5437（run_call）、5518/5521、5537/5539。

### M2 锁定设计（2-rank，单流）
- **Option 3 additive**：Layout 保持 rank0 视图+sizing 输入；ctor 派生 rank1：kv_r1=KvLayout::plan(c,pool_pages,attn1,table_words)、state_r1=rank1 sections、work_r1=work、staging_r1=staging、residency_r1（第二 ExpertResidency，layers[split,40)）。ProgramDevicePlan 加 rank1 字节字段给 instance per-rank vram。
- **sections 分**：rank0=gdn[0,K)+ple+tail[0,K)+slot word+drafter tail；rank1=gdn[K,40)+tail[K,40)+slot word 副本。
- **Forward view-swap**：set_stage(split, State_r1, KV_r1, Experts_r1, work_r1)。run_staged 内 rank1 段前 swap state_/kv_/experts_/work_/residual_→rank1，layers[split,40)，swap 回。layer()/gdn()/attention() 读成员不变（最小 diff）。
- **run_staged**（Forward 新方法）：rank0 front(embed+hc_expand+layers[0,split)，不套 rows_layer guard)→StageLink.forward.send(residual)→rank1(ScopedDeviceRank+work_r1_.reset+alloc stage_x+recv+layers[split,40)+back.send)→rank0(back.recv(residual)+tail)。slot=runtime.next_slot 每 call 推进。
- **program round**：launch_round/run_call/decode 在 stages()>1 时走 staged ring（Phase C）。图捕获：整环一张图（q35 run_prepared 模式）。
- **instance**：check_vram per-rank（r0 fixed=io+kv_r0+state_r0+work_r0+staging_r0+spec+dflash2+...+residency_r0；r1 fixed=kv_r1+state_r1+work_r1+staging_r1+residency_r1+block_table 副本）；size_expert_frames per-rank。device_bytes(rank) 已就位（model.h:63→materialization.device_capacity(rank)）。
- **引擎**：engine.cpp:716 construct_qwen4_exp 单调用传多 rank DeviceContext（device.size()=rank 数）。DeviceContext(span<const int> device_ids) 多 rank ctor。

---

## 1. M2 落地实录（12-13 深夜→12-14 凌晨，勘察段 6–24 + 收口波）

**状态：六项全部落码，首次编译已起（/mnt/hp-ex900/volta/build-w4-m2.log，dirty ~12 targets）。**
改动面 = 本地镜像 cache/w4-src/src → rsync AC922 volta-revival-main/src → ninja。md5 5/5 双侧一致
（program.h / program.cpp / forward.h / forward.cpp / qwen4_exp_instance.cpp）。

### ① 预算（plan_layout 按 rank 出）
- program.h `ProgramDevicePlan` +5 rank1 字段（kv_r1/state_r1/workspace_r1/staging_r1/residency_r1，uint64=0）。
- program.cpp `struct Layout` +10 rank1 字段（stage_split / gdn_layers_r1 / attn_layers_r1 / kv_r1(KvLayout) /
  sections_r1(vector<StateSection>) / state_total_r1 / slots_at_r1 / state_r1 / work_r1 / staging_r1）。
- plan_layout@773 rank1 预算块（graph_bound 之后）：`o.stages && stages()->stages()>1`；**v1 只认 2 rank**
  （stages()!=2 → throw「plans two ranks for now」）；K=`StagePlan::stage_end(0)`；
  kv_r1=KvLayout::plan(c,pool_pages,attn_layers_r1,table_words)；sections_r1 两趟 push（先 GDN 对→再 attn tail）；
  work_r1/staging_r1=per-card 同尺寸副本。
- plan_device@2045 = plan_layout 薄包装（无需改）。
- fixed_bytes()@412 已把 rank1 五项求和；**新增 fixed_bytes_r1()**（kv_r1+state_r1+workspace_r1+staging_r1+residency_r1）
  给 instance 侧扣除。

### ② ctor（per-rank arena + ExpertResidency + StageRuntime）— 蓝图 q35 program_impl.cpp:100-430
- **Patch A（成员区@8114）**：residency_ 之后插 stage_split_=0 / state_backing_r1_ / kv_backing_r1_ / kv_base_r1_ /
  work_r1_backing_ / staging_r1_ / residency_r1_ / stage_runtime_(unique_ptr)——全声明在 **forward_ 之前**
  （成员声明顺序=生命周期契约）。
- **Patch B（ctor@1403）**：`if(plan_.stage_split>0){ stage_split_=...; ScopedDeviceRank{device_,1};
  state_backing_r1_=DeviceBuffer(bytes.state_r1); cudaMemcpy(slots→slots_at_r1); kv_backing_r1_...; }`
- **Patch C（resize）**：`residency_->resize(sizing_.frames,...); if(residency_r1_){ ScopedDeviceRank;
  residency_r1_->resize(sizing_.frames, device_.rank(1).stream, *vram_); }`
- **Patch D（forward_@1569→~1685）**：捕获 ngram_next_/r1_staging_slots/r1_zero_copy → forward_=make_unique →
  `if(stage_split_>0)` 装配 ForwardRowsState/KV/Experts rank1 → **两趟消费**（GDN 全层→attn tail，对齐 sections_r1 push 顺序）
  → make_stage_runtime 镜像 → set_stage 接线。
- **ExpertResidency 按 rank 建实例、每实例持全 40 banks**（ctor@83 要求）→ route 驱动 view-swap（route_log 按全局层号写）。
- **rank1 arena = 同一 WorkspaceArena 的第二 backing**（attach_rank_storage 单次调用自动物化 rank0+追加 rank1，arena.cu:341）。
- **StageRuntime 复用 q35 版**（qwen3_5::execution::StageRuntime，plain struct）：
  runtime->forward.emplace_back(device_,0,1,residual) / back.emplace(device_,1,0,residual) / rank_fences per rank；
  slot_bytes = dim(c_.residual_width())*plan_.columns*2，slots=2。

### ③ staged 前向环（forward.h/.cpp）
- **run_back 重构**：layers(begin, N, batch, tap) + run_tail(batch, logits)（tail 拆出，供 two-graph back 半）。
- **set_stage(split, rows_r1, kv_r1, experts_r1, runtime)**：guard(0<split<N, runtime!=null) → 装配 ForwardState view
  （GDN null-guard / ple_conv / ple_slot / attn tails null-guard）+ ForwardKV（block_table slice + per-layer 重绑）→ 成员。
  **空条目守卫**：data==nullptr → push Tensor{}（Tensor::slice 越界 throw 而非返空）。
- **run_staged_front**：guard → entry=device_.stream(rank0) → slot=rt.next_slot → run_front(batch, stage_split_, tap)
  → rt.forward.front().send(residual_, bytes, slot, entry)。
- **run_staged_back**：guard → slot=rt.next_slot → home=residual_（存 rank0 residual）→
  {ScopedDeviceRank{device_,1}+ScopedArenaRank{*work_,1} → stage_x=work_->alloc → forward.recv(stage_x) →
  batch_r1=batch → swap state_/kv_/experts_ → residual_=stage_x → layers(split,N,batch_r1,tap) → back.send} →
  swap 回 + residual_=home → back.recv(residual_, entry) → next_slot 轮转 → run_tail(batch, logits)。
- **run_staged** = 原子整环（eager 路径，内部自调 run_front）；**the pair** = two-graph decode/verify。
- **batch 张量 peer 直读**（rank1 kernel 读 rank0 的 rope/positions/verify，UVA；StageLink 只搬 residual）。

### ④ 图发射围栏（q35 run_prepared 模式）
- q4 只两个捕获点：**launch_round@2080（capture@2083 + replay@2091 同体）** + **replay()@6321**。
- 语义：**launch 前 join_into、launch 后 release_from**（join_into(device, entry) / release_from(device, entry)，
  定义在 q35 stage_runtime.h）。q4 调用式 `stage_runtime_->join_into(device_, stream)` / `release_from(device_, stream)`。
- **两处都加围栏**（front_graph/back_graph/verify 图全走 replay/launch_round）。

### ⑤ instance per-rank VRAM（qwen4_exp_instance.cpp check_vram@553）
- 现状：dense=plan.device_bytes()(rank0) / 单 vram->query() / 单 size_expert_frames。
- **fixed_bytes_r1()>0 分支**：demand0.fixed = dense + (fixed_bytes() - fixed_bytes_r1())；
  demand1.fixed = plan.device_bytes(1) + fixed_bytes_r1()；sized0=size_expert_frames(*before,demand0)；
  sized1=size_expert_frames(vram1->query(),demand1)（vram1=open_vram_budget_source(device.rank(1).device)，
  query 失败降级 sized0）；**check = frames 更紧者**。
- device_bytes(1)==0（全留 rank0）→ min 取 rank0 → 单卡路径不变。
- before=std::optional<VramSnapshot>，query() 返值，*before 解引用。

### ⑥ 引擎 — 不改
- engine.cpp:716 construct_qwen4_exp 单调用传多 rank DeviceContext。

### dispatch 改造（5 处，design A：改调用点、不改 run_front/run_back 内部）
- run_staged 原子（内部自调 run_front）→ 定 design A。
- **5 处**：prefill@2918 / forward-lambda@5631 / run_decode@5714 / run_decode_round@5732 / verify front()+back()@6709。
- prefill/forward-lambda（eager）→ run_staged（原子整环）；decode/verify（two-graph）→ run_staged_front + run_staged_back（拆）。
- **split 取法**：forward_->stage_split()（>0）否则 rows_layer()。
- **n-gram 行采集 + upload_pinned 前移到环之前**（原夹在 front/back 之间）。
- verify 两图路径（round/two-graph）共用同一 front()/back() lambda → 一处改两路。
- logits32/logits16 + cast_fp32_to_bf16 不动。

### include 链（已核）
- program.cpp:53 → execution/forward.h:24 → models/qwen3_5/execution/stage_runtime.h:3-6 → core/device.h + stage_link.h。
- program.h:20 → core/stage_plan.h。program.cpp:31/35/37/65 arena/device/vision_control/expert_residency。
- program.cpp 直接 include qwen3_5 ngram_proposer/tokenizer（M1）。StageRuntime/StageLink 经 forward.h 传递进。

### 7 处 edit 批量落盘（execute_code 原子，count==1 断言）
- 5 dispatch + 2 围栏。7/7 命中。教训：单点 patch 也必须先 READ 实文再发（凭记忆重建 old_string 两次失配）。

### S3 watch 项（风险）
1. **PLE 层归属**：rows_layer()=第一个 PLE 层，run_front guard end≤rows_layer() → K≤PLE 索引 → PLE 在后半（rank1）。
   set_stage 从 state_r1 赋 ple_conv → Patch D 两趟必须真填 state_r1.ple_conv。（预算注释说「PLE 留 rank0」——待核两趟是否覆盖 PLE。）
2. **slot 烘焙**：next_slot 轮转是 host 操作；graph capture 时烘进当时 slot。两半 capture 时都读 rt.next_slot
   （front 不轮转、back 轮转）→ 两图烘同一 slot。replay 时 slot 固定（轮转不重跑）→ 实际单槽串行，安全
   （同 stream send/recv 有序）。q35 同款。
3. **peer access**：全树无 cudaDeviceEnablePeerAccess（device.cu:221-252 DeviceContext 多 rank ctor 开 P2P）→ S3 验 rank1 直读 rank0。
4. **n-gram 前移**：前移到环前仍正确（PLE 边界）——已落码，未实测。
5. **K≤PLE 守卫**：现仅 run_front 运行时 throw；plan_layout/ctor 未显式校验。
6. **wide_call()/wide_work_ 在 staged 模式**路径归属未定。

### build
- 首次编译：/mnt/hp-ex900/volta/build-w4-m2.log，dirty ~12 targets（dflash2_drafter + q4 program/forward/instance + link）。
- ninja -j24，PATH=/opt/rh/gcc-toolset-12/root/usr/bin。nohup，AC922 pid 2964859。
