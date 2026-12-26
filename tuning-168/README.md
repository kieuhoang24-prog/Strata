# Tuned NemoChonk CHiPS-Abliterated Ultra config for 168

Machine: 168 (`192.168.5.168`, 2x RTX 3090 24 GB, hostname 3090Fe), Strata branch `tune-168`.

Current active stack: **NemoChonk Nano 95B A7B + Kujirachan CHiPS-Abliterated Ultra** (weight-level uncensored, cvec disabled), with all local tuning preserved.

Files:
- `nemochonk-uncensored.json` - live engine/Control launch config (CHiPS-Abliterated Ultra, 1M context, BF16 KV, GPU vision, DMTP-5, peer-pool, no cvec, tmax 4096, NCX_IDX_TILE=128)
- `start-nemochonk-uncensored.sh` / `stop-nemochonk-uncensored.sh` - local helpers
- `mistral5-nano-cvec-uncensored.ncb` - legacy NCV1 cvec file retained for reference; NOT used by current config
- `FINAL-NOTES.md` - full tuning notes, CHiPS test results, rejected experiments, and benchmark results

Model packs used on 168 (not stored in git):
- `/home/rdpuser/Strata-data/models/nemochonk-chips/NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Ultra.strata` (47.22 GiB, SHA-256 e4ed55bb3d7fd320cef9a0674c7431bdd3842f381643051fd40aabfc1d42c28c)
- `/home/rdpuser/Strata-data/models/nemochonk/NemoChonk-Nano-95B-A7B-Vision.strata`
- `/home/rdpuser/Strata-data/models/nemochonk/NemoChonk-Nano-95B-A7B-DMTP5.strata`
- `/home/rdpuser/Strata-data/models/nemochonk/tokenizer-serve`

Current measured performance (CHiPS-Ultra, 1M context, BF16 KV, GPU vision, DMTP-5, cvec off):
- 4K prefill: 4095 tok/s
- 32K prefill: 4155 tok/s
- 100K prefill: 4326 tok/s
- 520K prefill: 3793 tok/s (137.09 s)
- 1M prefill: 2737 tok/s (379.97 s)
- Decode: 185.5 tok/s temp0 none, 166.9 tok/s xhigh, 246.3 tok/s temp1.0
- Vision: 1.10 s; uncensored probe: 9/9 sensitive prompts answered, 0 refusals (small sample)
- Expert layout: GPU1 20.35 GiB (6553 experts) + GPU0 pool 10.88 GiB (3503 hot + 128 scratch) + pinned RAM 21.86 GiB; speculative decode active at 70% VRAM expert coverage.

Binary must be named with a `strata-nemochonk` prefix (for Control vision detection), e.g. `~/Strata/bin/strata-nemochonk-cvec`.

## systemd user service
Installed as `~/.config/systemd/user/strata-nemochonk.service`, enabled for `default.target` (user linger is on).
The service is not started by enabling; it starts on next boot or with:
`systemctl --user start strata-nemochonk.service`
The start/stop helper scripts delegate to systemctl when the unit exists.
