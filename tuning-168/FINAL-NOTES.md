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
