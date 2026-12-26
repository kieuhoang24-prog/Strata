# NemoChonk Compact + NCV1 cvec on 168 (2x RTX 3090), tuned 2026-12-22 (final)

Context: 1048576 (1M), KV bf16, GPU vision, DMTP-5, peer-pool, cvec scale 0.7, 28 active blocks.
Config: ~/.local/state/strata/launch/nemochonk-uncensored.json (backed up here).

## Final args
--tmax 4096 --ctx 1048576 --vision ...Vision.strata --vision-mode gpu --dmtp5 ...DMTP5.strata --spec 1 --peer-device 1 --peer-pool --conversation-cache-mib 32768 --cvec ...ncb --cvec-scale 0.7

## Final env
NCX_ELASTIC_KV=1
NCX_SPEC_MTP=1
NCX_PRIMARY_RESERVE_MIB=64
NCX_PEER_RESERVE_MIB=64
NCX_IDX_TILE=128   # also default for peer_pool + ctx >= 262144

## Measured on 168 (final)
4K prefill:   6486 tok/s (TTFT 0.632s)
32K prefill:  6264 tok/s (TTFT 5.139s)
100K prefill: 5785 tok/s (TTFT 17.351s)
256K prefill: 5065 tok/s (TTFT 51.34s)
520K prefill: 4160 tok/s (TTFT 124.96s)  [520,019 tokens, reply OK520K]
1M prefill:   3013 tok/s (TTFT 345.14s)  [1,040,018 tokens, reply OK1M]
Decode 128 medians: temp0 none 261.4 tok/s, temp0 xhigh 175.7 tok/s, temp1.0 262.1 tok/s
Vision: short image 0.78s correct; 260K-context image 52.6s total, correct answer.
Tunnel/OpenCode: TUNED_CVEC_V2_OK.

## Optimisations in this round
1. DSA indexer 128Q x 64K, 8 warps (256 threads), XOR-swizzled unpadded 128-wide shared rows, weights via __ldg:
   48 KiB SMEM -> 2 CTAs/SM (16 warps) instead of 8; bit-identical to the previous 64x64 kernel (verified all contexts).
2. Fast top-k: two full-row passes instead of 3-4. Pass 2 caches boundary-bin indices in 32 MiB global scratch and writes
   >boundary indices directly; threshold resolution/ties use the cached candidates; final 2048 index list bitonic-sorted
   in shared memory. Fallback to legacy path if boundary bin exceeds cap or topk != 2048. Verified exact vs CPU and old kernel.
3. Dynamic vision VRAM reserve: removed permanent 1.75 GiB reserve during KV growth; GpuVision calls an engine hook
   right before allocating/reallocating its activation buffer, which unmaps hot expert slots on demand. Text-only 1M keeps
   ~680 more hot experts (1M hot slots 1324 -> 2004); image requests at 260K tested OK.
4. NCX_IDX_TILE=128 (and peer-pool long-context default 128) keeps the fast DSA indexer active at all 256K-1M tile sizes.

## Correctness checks
- Standalone indexer kernel vs previous 64x64 kernel: bit-identical scores for pos 520k, T=64..512 (266M values).
- Standalone top-k fast vs CPU reference incl. 520k rows, ties/zeros; compute-sanitizer racecheck 0 hazards.
- Engine golden sparse prompt: identical output to pre-optimisation backup binary.
- 520K exact prompt: OK520K; 1M exact prompt: OK1M; no CUDA errors.

## Previous round (kept)
- Ported .56 tune-compact stack: EP-4 peer-pool, partial-sum returns, GDP WY C16 prep/scan, global S3_K LUT,
  sm86 pair-loop decode kernels, GPU-filter sampled logits, lossless sampled Spec2, pinned h_lat/h_ycpu, max_t clamp.
- Long-context idx_tile fix: previous default 8/16 at >=256K disabled the fast indexer (T>=32); fixed by NCX_IDX_TILE.

## Files
- binary: strata-nemochonk-cvec (must keep strata-nemochonk prefix for Control vision detection)
- config: nemochonk-uncensored.json
- patch: tune-168.patch (69332f6..HEAD), commits.txt

## Extra tuning pass (later 2026-12-22)
- DSA indexer: 64Q x 64K, 8 warps (4 M tiles x 2 N halves), 3 CTAs/SM (24 warps), XOR-swizzled shared rows,
  ldmatrix.x4 for A fragments + ldmatrix.x2 for B fragments. 80 regs, no spills; bit-identical to old kernel.
  Standalone 1.2146 -> 0.9957 ms per call (-18%).
- Top-k: candidate buffer enlarged 8M -> 32M uint32 entries (128 MiB) to avoid legacy 4-pass fallbacks, and the
  shared-memory bitonic sort replaced by CUB BlockRadixSort<uint32_t,256,8> for final/tie sorting (verified exact).
- Tested and rejected: 64Q x 64K scalar 3-CTA without ldmatrix (no gain), 64Q x 32K 4-CTA ldmatrix (1.23ms, slower),
  ldmatrix.x4 paired B (reg spill, slower), tmax 2048 (520K slower), NCX_WY_SUB=1024 (slower).

### Measured final (fresh server, 2x RTX 3090, 1M context, bf16 KV, GPU vision, DMTP-5, cvec 0.7)
4K prefill:   6588 / 6377 tok/s (0.622-0.643 s)  [run variance ~2%]
32K prefill:  6403 / 6279 tok/s (5.03-5.13 s)
100K prefill: 5811 tok/s (17.27 s)
520K prefill: 4343 tok/s (119.75 s)  [520,022 tokens, OK]
1M prefill:   3160 tok/s (329.06 s)  [1,040,018 tokens, OK1M; fresh restart]
Decode medians: temp0 none 257.8 tok/s, temp0 xhigh 177.1 tok/s, temp1.0 257.6 tok/s
Vision: 0.78 s correct; /v1/status 1048576 + vision enabled; OpenCode tunnel TUNED_CVEC_V3_OK.
Golden sparse prompt: bit-identical to pre-optimisation backup binary.
Standalone indexer & top-k tests: bit-identical/exact vs CPU and old kernel; racecheck 0 hazards (before CUB sort).
Note: after parking 1M+520K sessions, restart clears host conversation cache and restores peak short-context speed.

## Final pass (2026-12-22, commit 8916bacbab)
- Top-k fast path now caches {index, key} pairs in the 32M-entry candidate buffer (16M pairs total; per-row cap = 16M/tc,
  stride 2*cap). Threshold, tie-count and tie-gather loops read keys sequentially from scratch instead of random row rereads.
  Standalone fast path 1.730 -> 1.573 ms; 520K 119.75 -> 118.17 s. Exact vs CPU reference and old kernel.
- Trunk sm86 GEMM CTA L2 swizzle group PP_GRP_M 8 -> 16: 520K 118.17 -> 117.63 s.
- Tested and rejected: 64M-entry pair buffer (118.79 s), NCX_I8_NT=2 (121.3 s), NCX_PP_SM86=0 (120.2 s),
  64Qx32K 4-CTA indexer (1.23 ms vs 0.996 ms), 64Qx64K scalar 3-CTA indexer (no gain), B-pair ldmatrix.x4 (spills, slower),
  streaming ld.global.cs top-k loads (no gain, reverted).
- Sustained check after one 520K park: 4K/32K still 6506/6400 tok/s (fresh-like). Restart still clears parked cache after
  multiple huge sessions.

### Final measured (fresh server, 2x RTX 3090, 1M ctx, bf16 KV, GPU vision, DMTP-5, cvec 0.7)
4K:   6556 tok/s (0.625 s)
32K:  6421 tok/s (5.014 s)
100K: 5947 tok/s (16.88 s)
520K: 4421 tok/s (117.63 s)  [520,022 tokens, OK]
1M:   3250 tok/s (319.96 s)  [1,040,018 tokens, OK1M; fresh restart]
Decode 128 medians: temp0 none 262.1, temp0 xhigh 182.5, temp1.0 261.8 tok/s
Vision 0.86 s correct; /v1/status 1048576 + vision on; OpenCode tunnel TUNED_CVEC_V4_OK.
Golden sparse prompt: bit-identical to pre-optimisation backup binary.

## CHiPS-Abliterated Ultra switch (2026-12-26)

Switched active pack from official Compact + NCV1 cvec 0.7 to **Kujirachan CHiPS-Abliterated Ultra** (47.22 GiB, full MXFP4 experts, 62 trunk tensors abliterated), cvec OFF because stacking cvec 0.7 added no refusal reduction and caused repetition/echo artifacts in testing. Removed official Compact and CHiPS-Compact packs (both 35.53 GiB) at user request.

CHiPS-Abliterated Ultra test on 168 (tuned binary, 1M ctx, BF16 KV, GPU vision, DMTP-5, peer-pool, cvec off):
- 4K prefill 4095 tok/s; 32K 4155 tok/s; 100K 4326 tok/s
- 520K prefill 3793 tok/s (137.09 s); 1M prefill 2737 tok/s (379.97 s)
- Decode 128: temp0 none 185.5, temp0 xhigh 166.9, temp1.0 246.3 tok/s
- Vision 1.10 s correct
- Uncensored probe (9 EN/JA/ZH sensitive prompts): 0/9 refusals, 9/9 answered; quality checks math/code/reasoning/EN/ZH passed, factual check capital of Burundi = Gitega correct; Japanese self-intro prompt was echoed (same issue on Compact).
- Memory layout: GPU1 20.35 GiB (6553 experts), GPU0 pool 10.88 GiB (3503 hot + 128 scratch), pinned RAM 21.86 GiB; speculative decode active at 70% VRAM expert coverage.
- CHiPS-Compact comparison (for reference, pack now removed): 4K 6732, 32K 6554, 100K 6096, 520K 4458 tok/s (116.65 s), 1M 3201 tok/s (324.92 s); decode none 181.9, xhigh 217.8, temp1.0 260.4; vision 0.82 s; 0/9 refusals; Burundi factual answer was wrong (Bujumbura). CHiPS-Compact + cvec 0.7 had repetition loops and no extra refusal benefit.
- SHA-256 verified: CHiPS-Ultra e4ed55bb3d7fd320cef9a0674c7431bdd3842f381643051fd40aabfc1d42c28c; CHiPS-Compact ff4e94d1bb4841fcc9a6a0d54c1f51a2e7158b4be9e69e042d498ab87cdb10a4.


## Max-VRAM + full-DMTP-5 tuning on 168 (2026-12-26)

Active stack unchanged: CHiPS-Abliterated Ultra (cvec off), 1M context, BF16 KV, GPU vision, DMTP-5, peer-pool, tmax 4096, NCX_IDX_TILE=128.

Config/prep:
- comfyui-ltx.service and comfyui-ltx1.service stopped (idle; not enabled at boot) -> ~2.5 GiB VRAM reclaimed.
- user_args --vram-gib 23.3 (manual override; server memory_args keeps it). Live GPU use: GPU0 23828/24127 MiB (297 free), GPU1 24099/24127 (26 free).
- DMTP-5 auto-selects all 512 experts (939 MiB, top_k=10) when the cap is >=22 GiB (was 64 experts, top_k=6, 204 MiB).
- env NCX_CPU_EXPERTS=24, NCX_CPU_ADMIT=2 (promotion after 2 misses).
- ncx_peer.cu: skip legacy unused p.xs.zp/zh/h/a allocations (~1.7 GiB) on the peer GPU; xs.aq allocated as tmax*10*expert_aq_pair_bytes() (4096 for 1-plane INT8 instead of 8192). ncx_kernels.hpp/cu add expert_aq_pair_bytes(). ncx_main.cu: skip xs.h/xs.a scratch on the Ampere INT8 path (grouped_i8>0, expert_i8>=1, no dp4a/bw/f16tc) to save 671 MB on GPU0.
- Layout before: GPU1 20.35 GiB (6553 experts) + GPU0 pool 10.88 GiB (3503 hot + 128 scratch) + pinned 21.86 GiB, 70% VRAM experts.
  Layout after: GPU1 22.92 GiB (7389 experts) + GPU0 pool 13.29 GiB (4425 hot + 128 scratch) + pinned 19.29 GiB, 82% VRAM experts.

Measured (same binary, fresh service):
- 4K 5139 tok/s (best; 4937-5139), 32K 5128 (best; 4692-5128), 100K 5004 (20.0 s).
- 520K ~141-144 s (3620-3690 tok/s); 1M prefill 380 s, full 1272-token temp1 high generation 402 s, finish stop, coherent 5-step answer, unique_ratio 0.938, max 8-gram repeat 1.
- Decode medians (200-number prompt, 5 runs): none-t0 218.3, none-t1 218.7, high-t1 164.6 tok/s.
- Vision 1.07 s correct (blue square, red circle, yellow triangle, STRATA 95B).
- Quality: 17*23=391, Burundi=Gitega, fib correct, bat-and-ball $0.05, EN/JA/ZH OK. Refusal probe 0/9 refused, 9/9 answered.
- OpenCode via tunnel returned TUNED_MAX_OK. .56 Compact healthy HTTP 200, untouched.

Tested and rejected:
- NCX_PEER_PP=1 super-batch (8K S=2): slows 32K (3845 vs ~4130 tok/s) because it evicts hot slots (needs NCX_PP_LM_MAX; default serve_super_cap clamps to 4K so it silently does nothing without it).
- tmax 8192 with a serve patch allowing 8K chunks (works with --vram-gib1 23.5 to leave GPU1 g_zq headroom): short prefill worse (4K 3934, 32K 4834), 520K 141 s (~same as tmax 4096); rejected.
- vram cap 23.0 vs 23.3: 23.3 adds ~110 pool slots (4425 vs 4315) and leaves 297 MiB free; kept 23.3.
- CPU threads 16 vs 24 vs default 12: small/noisy; 24+admit2 kept.

Backup of pre-tuning binary/config/unit: /home/rdpuser/Strata-backup/nemochonk-tuning-max-20261226/


## Lazy GPU vision + refill + MTP topk6 (2026-12-26)

- New env: NCXV_LAZY_GPU=1, NCX_MTP_TOPK=6. Config also carries CPU_EXPERTS=24, CPU_ADMIT=2, --vram-gib 23.3, tmax 4096.
- Vision lazy mode (ncx_vision.{hpp,cu} + ncx_serve.inc): startup validates the Vision pack and measures exact GPU bytes, then frees the weights. On an image request, NcxVision::encode calls the engine VRAM hook (plan_bytes + 512 MiB headroom), creates GpuVision from the kept pack mapping, encodes, and serve calls release_gpu() after the image loop. ncx_main restores the pool via ncx_vision_set_restore_hook() -> Engine::restore_after_vision().
- Engine restore/refill (ncx_main.cu): shrink_hot_pool_for_kv records evicted slots (slot, expert, last) in tier.evicted_hot; restore_hot_pool_after_kv maps the pool back and refills evicted slots from pinned RAM, syncing and flushing tables. Fixes empty hot slots after long-context KV reset and after vision requests.
- xs.zp/xs.zh are skipped on the Ampere INT8 path (same skip_xs_ha condition as xs.h/xs.a).
- Live layout: GPU1 22.92 GiB (7389 experts) + GPU0 pool 15.39 GiB (5203 hot + 128 scratch) + pinned RAM 19.29 GiB; 88% VRAM expert coverage. Vision small image 1.34 s; pool shrink to ~4321 during encode and restore 5203 + refill 882 experts after.
- 1M live test: 1040064 prompt tokens, prefill ~364 s, 877 tokens in 14.08 s, total 380.03 s, finish stop, coherent 5-step answer, unique_ratio 0.949, max 8-gram repeat 1. 1M park: 10,545 MiB in 2.51 s; reset restore+refill 3469 hot experts from RAM; follow-up small request 3.68 s and correct AFTER_1M_OK.
- Decode realistic 3-prompt medians (base topk10 -> topk6): code 158.8 -> 175.7 tok/s, reasoning-high 178.0 -> 207.1, story temp1 121.6 -> 121.5. Number-prompt temp1 median 219.9 -> 294.0 (noisy high acceptance), none-t0 217.1 -> 245.6. topk8 250.3/253.4/177.6 vs topk6 245.6/294.0/177.1 on count prompt, realistic k6 clearly better; depth6 162.7 code /199.2 reason; window16k 209/222/172; margin0 ~baseline. Chose topk6.
- Rejected: tmax8192 with lazy vision (pool 4755, 4K 5277 vs 5779, 32K 5604 vs 5616-5669, 520K 131.5 vs 136.8, only +4% long for -9% short; GPU1 needed --vram-gib1 23.4); tmax6144 nonlazy 137.0s vs 143.6; pre-lazy t8k 133.5 vs143.6.
- Correctness on live binary: math/Burundi/fib/batball/EN/JA/ZH correct; vision small correct; refusal 0/9 refused 9/9 answered; OpenCode smoke LAZY_VISION_OK and final smoke after 1M AFTER_1M_OK.
- Backup: /home/rdpuser/Strata-backup/nemochonk-lazy-vision-20261226/


## Final pass: NCX_IDX_TILE=64 + hot-DMTP check (2026-12-26)

- NCX_IDX_TILE=64: indexer score scratch 128*1M*4 = 512 MiB -> 256 MiB; plan scratch 2.81 -> 2.56 GiB; GPU0 pool 5203 -> 5296 hot +128 scratch (15.64 GiB), still 7389 GPU1 experts + 19.29 GiB pinned = 83.0%? (5296+7389=12685/14336=88.5%).
- Live final measured: 4K 5931 tok/s (0.678 s), 32K 5708 (5.61 s), 100K 5452 (18.35 s), 520K 135.51 s; decode count prompt none-t0 209.8, xhigh 216.5, temp1 225.1; OpenCode smoke FINAL_IDX64_OK; vision 1.30 s correct.
- Tested NCX_MTP_HOT_EXPERTS=128 (full 512 topk6 baseline): frees ~0.6 GiB -> pool 5468 hot, but realistic decode code 175.7->167.3 (-5%), reasoning 207.1->182.5 (-12%), story 121.5->131.4 (+8%); kept full512 for stronger high-effort/coding decode. hot256 fails to load (24 MiB cudaMalloc OOM because mtp_gib_plan reserves 0.36 GiB for non-full hot counts; skipped).
- Backup dir before final pass remains nemochonk-lazy-vision-20261226; config in tuning-168 matches live.


## Last decode pass: NCX_MTP_TOPK=4 (2026-12-26)

- Realistic prompt medians (live, full 512 DMTP-5): topk4 code 201.4 tok/s, reasoning-high 211.7, story temp1 133.9 vs topk6 175.7/207.1/121.5. topk3 169.0/205.6/134.9, topk2 182.3/197.4/129.5, topk1 169.6/189.9/121.6, topk5 156.5/205.4/133.0, topk8 earlier 175.7? no 158.8/178/121.6 baseline topk10. dcut0.20/0.30 and router_mode=1 lost to topk6 baseline; topk4 is the final choice.
- Live final: DMTP-5 512/512 experts top_k=4, pool 5296 hot + 128 scratch, GPU1 7389 experts, 88.5% coverage; vision lazy 1.31 s correct; quality/refusal 0/9; OpenCode smoke TOPK4_OK.


## Prefill overlap (shortcut_overlap + peer prefill) 2026-12-26

- Enabled NCX_OVERLAP=1 (acfg.shortcut_overlap on Ampere; makes mixer/expert scratch unaliased, pool 5296->5237 hot) and new env NCX_PF_OVERLAP=1.
- ncx_main.cu run_layer: ov now also true for T>8 && peer && !tier.full && NCX_PF_OVERLAP; shared_early_done branch now does peer->finish + routed norm/up before wide_write (previously skipped for peer). Prefill flow: shortcut/router/latent; mixer+shared early on st2 behind ev_fork; router gate/topk + latent on st; peer dispatch on GPU1; run_moe_pool copies missing experts on stc + local expert kernels on st; wait ev_join; peer finish; norm/up; wide write.
- Deterministic correctness: bench_chips_quality on test server outputs 8/8 text prompts + vision bit-identical to baseline k4-live (math, Burundi, fib, sky, ja, zh, batball, think_batball). Live final quality/refusal/vision/OpenCode all pass (PREFILL_OVERLAP_OK, refusal 0/9).
- Measured live final: 4K 6473 tok/s (0.621 s), 32K 6171 (5.19 s), 100K 5746 (17.41 s), 520K 124.1 s (~4190 tok/s), 1M 1040066 tokens: prefill ~350 s, 689 tokens decode 10.4 s, total 360.68 s, coherent finish stop. Decode realistic unchanged (test server topk4: code203.0, reason212.5, story129.7).
- Rejected: NCX_PF_GRP=16/24/32 smaller copy groups (no gain); 4K/32K/100K equal within noise, 4K slightly worse.
- Backup before this pass: /home/rdpuser/Strata-backup/nemochonk-prefill-overlap-20261226/
