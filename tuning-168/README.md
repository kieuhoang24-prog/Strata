# Tuned NemoChonk Compact + NCV1 cvec config for 168

Machine: 168 (`192.168.5.168`, 2x RTX 3090 24 GB, hostname 3090Fe), Strata branch `tune-168`.

Files:
- `nemochonk-uncensored.json` - live engine/Control launch config (1M context, BF16 KV, GPU vision, DMTP-5, peer-pool, cvec scale 0.7, tmax 4096, NCX_IDX_TILE=128)
- `start-nemochonk-uncensored.sh` / `stop-nemochonk-uncensored.sh` - local helpers
- `mistral5-nano-cvec-uncensored.ncb` - NCV1 cvec control vector (28 active blocks at scale 0.7)
- `FINAL-NOTES.md` - full tuning notes, rejected experiments, and benchmark results

Model packs used on 168 (not stored in git):
- `NemoChonk-Nano-95B-A7B-Compact.strata`
- `NemoChonk-Nano-95B-A7B-Vision.strata`
- `NemoChonk-Nano-95B-A7B-DMTP5.strata`

Final measured performance (fresh server, 1M context, BF16 KV, GPU vision, DMTP-5):
- 4K prefill: 6556 tok/s
- 32K prefill: 6421 tok/s
- 100K prefill: 5947 tok/s
- 520K prefill: 4421 tok/s (117.63 s)
- 1M prefill: 3250 tok/s (319.96 s)
- Decode: 262 tok/s temp0 none, 182 tok/s xhigh, 262 tok/s temp1.0

Binary must be named with a `strata-nemochonk` prefix (for Control vision detection), e.g. `~/Strata/bin/strata-nemochonk-cvec`.

## systemd user service
Installed as `~/.config/systemd/user/strata-nemochonk.service`, enabled for `default.target` (user linger is on).
The service is not started by enabling; it starts on next boot or with:
`systemctl --user start strata-nemochonk.service`
The start/stop helper scripts delegate to systemctl when the unit exists.
