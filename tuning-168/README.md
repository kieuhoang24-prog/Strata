# Tuned NemoChonk CHiPS-Abliterated Ultra config for 168

Machine: 168 (`192.168.5.168`, 2x RTX 3090 24 GB, hostname 3090Fe), Strata branch `tune-168`.

Current active stack: **NemoChonk Nano 95B A7B + Kujirachan CHiPS-Abliterated Ultra** (weight-level uncensored, no cvec), with all local tuning preserved.

Files:
- `nemochonk-uncensored.json` - live engine/Control launch config (CHiPS-Abliterated Ultra, 1M context, BF16 KV, GPU vision, DMTP-5, peer-pool, no cvec, tmax 4096, NCX_IDX_TILE=128)
- `start-nemochonk-uncensored.sh` / `stop-nemochonk-uncensored.sh` - local helpers
- `FINAL-NOTES.md` - full tuning notes, CHiPS test results, rejected experiments, and benchmark results

Model packs used on 168 (not stored in git):
- `/home/rdpuser/Strata-data/models/nemochonk-chips/NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Ultra.strata` (47.22 GiB, SHA-256 e4ed55bb3d7fd320cef9a0674c7431bdd3842f381643051fd40aabfc1d42c28c)
- `/home/rdpuser/Strata-data/models/nemochonk/NemoChonk-Nano-95B-A7B-Vision.strata`
- `/home/rdpuser/Strata-data/models/nemochonk/NemoChonk-Nano-95B-A7B-DMTP5.strata`
- `/home/rdpuser/Strata-data/models/nemochonk/tokenizer-serve`

Current measured performance after the 2026-12-26 max-VRAM + lazy-vision + decode tuning (CHiPS-Ultra, 1M context, BF16 KV, GPU vision, full DMTP-5, cvec off):
- 4K prefill: 6473 tok/s (~0.62 s)
- 32K prefill: 6171 tok/s (~5.19 s)
- 100K prefill: 5746 tok/s (17.4 s)
- 520K prefill: 124.1 s (~4190 tok/s)
- 1M: ~350 s prefill (360.7 s full request incl. 689-token generation), coherent, finish stop
- Decode with NCX_MTP_TOPK=4 (realistic prompts, live): code 201.4 tok/s (topk6 175.7, +15%), math reasoning high 211.7 tok/s (topk6 207.1, +2%), story temp1 133.9 tok/s (topk6 121.5, +10%)
- Vision: lazy GPU weights staged per image request, small image 1.34 s, correct shapes/text (blue square, red circle, yellow triangle, "STRATA 95B"); 1080p/1540 tests correct
- Uncensored probe: 0/9 refusals, 9/9 answered; factual Burundi=Gitega correct; OpenCode tunnel LAZY_VISION_OK
- Expert layout: GPU1 22.92 GiB (7389 experts) + GPU0 pool 15.48 GiB (5237 hot + 128 scratch) + pinned RAM 19.29 GiB; 88.0% VRAM expert coverage; 512/512 DMTP-5 experts loaded (top_k=4); NCX_IDX_TILE=64; NCX_OVERLAP=1 + NCX_PF_OVERLAP=1 (mixer+shared on stream 2 overlap expert copies/compute in prefill)
- Conversation cache: 1M park 10.5 GiB in 2.51 s; elastic pool refill restores evicted hot experts from RAM after long context/vision

Max-tuning changes (2026-12-26):
- Prefill overlap (NCX_OVERLAP=1 + NCX_PF_OVERLAP=1): peer-pool prefill now runs the mixer + shared expert on stream 2 while shortcut/router/GPU1 dispatch/expert copies and compute run on stream 1; router/ids/peer finish joined at wide write. Exact deterministic outputs unchanged (8/8 quality prompts bit-identical, vision identical). Gains: 4K 5931->6473 (+9%), 32K 5708->6171 (+8%), 100K 5452->5746 (+5%), 520K 135.5->124.1 s (+9%), 1M full 380->360.7 s. Pool 5296->5237 hot (-59 slots) because mixer/expert scratch must be unaliased for overlap.
- NCX_IDX_TILE=64: halves DSA indexer score scratch (512->256 MiB), pool 5203->5296 hot (+93 slots); 4K 5779->5931, 32K 5616->5708, 100K 5374->5452 tok/s; 520K 136.75->135.51 s.
- Lazy GPU vision weights (NCXV_LAZY_GPU=1): the Vision pack is validated and mapped, GPU weights are uploaded only inside image encode and freed after the image batch; hot pool shrinks on demand and is restored+refilled (882 experts in live test). This adds ~778 hot slots (pool 4425 -> 5203) and ~10-12% prefill while keeping GPU vision.
- NCX_MTP_TOPK=4 with full 512-expert DMTP-5: 10-15% faster decode on realistic prompts, lossless spec decode unchanged.
- xs.zp/xs.zh skipped on the Ampere INT8 path; restore_hot_pool_after_kv now refills evicted hot experts from pinned RAM.
- Tested/rejected: tmax 8192+serve 8K chunk patch with lazy vision (4K 5277 vs 5779, 32K ~same, 520K 131.5 vs 136.8 = only +4% long, -9% short); MTP depth 6, window 16384, margin 0, topk 8 all lost to topk 6 on realistic prompts.
- Stopped the two idle ComfyUI services (comfyui-ltx on :8188, comfyui-ltx1 on :8189) to free ~2.5 GiB VRAM for the query pool; they are not enabled at boot. To use ComfyUI again, stop strata-nemochonk.service first or lower --vram-gib and restart Strata after ComfyUI.
- Manual `--vram-gib 23.3` (via user_args) so the planner uses the full card budget; live GPU0 free is ~297 MiB, GPU1 ~26 MiB.
- DMTP-5 now loads all 512 experts (939 MiB, top_k=10) automatically because the VRAM cap is >=22 GiB.
- NCX_CPU_EXPERTS=24, NCX_CPU_ADMIT=2.
- Code: peer GPU no longer allocates legacy unused xs.zp/xs.zh/xs.h/xs.a (~1.7 GiB) and sizes xs.aq to expert_aq_pair_bytes() (4096 bytes/pair for 1-plane INT8, 8192 for 2-plane); GPU0 skips the unused xs.h/xs.a scratch (671 MB) on the Ampere INT8 path. Together these moved ~1.9 GiB of VRAM into hot experts (70% -> 82% coverage).

Binary must be named with a `strata-nemochonk` prefix (for Control vision detection), e.g. `~/Strata/bin/strata-nemochonk-cvec`.

## systemd user service
Installed as `~/.config/systemd/user/strata-nemochonk.service`, enabled for `default.target` (user linger is on).
The service is not started by enabling; it starts on next boot or with:
`systemctl --user start strata-nemochonk.service`
The start/stop helper scripts delegate to systemctl when the unit exists.
