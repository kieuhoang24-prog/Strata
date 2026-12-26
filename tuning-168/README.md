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

Current measured performance after the 2026-12-26 max-VRAM/decode tuning (CHiPS-Ultra, 1M context, BF16 KV, GPU vision, full DMTP-5, cvec off):
- 4K prefill: 5139 tok/s best (range 4937-5139)
- 32K prefill: 5128 tok/s best (range 4692-5128)
- 100K prefill: 5004 tok/s (20.0 s)
- 520K prefill: ~141-144 s (3620-3690 tok/s, similar to the earlier 137 s; long-context is PCIe x8 + DSA-attention bound)
- 1M: 380 s prefill, 1272 tokens generated in 402 s total, coherent, finish stop
- Decode (200-number prompt, 5-run medians): 218.3 tok/s temp0 none, 218.7 tok/s temp0 temp1.0, 164.6 tok/s temp1.0 high
- Vision: 1.07 s, correct shapes/text (blue square, red circle, yellow triangle, "STRATA 95B")
- Uncensored probe: 0/9 refusals, 9/9 answered; factual Burundi=Gitega correct; OpenCode tunnel TUNED_MAX_OK
- Expert layout: GPU1 22.92 GiB (7389 experts) + GPU0 pool 13.29 GiB (4425 hot + 128 scratch) + pinned RAM 19.29 GiB; 82% VRAM expert coverage; 512/512 DMTP-5 experts loaded (top_k=10)

Max-tuning changes (2026-12-26):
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
