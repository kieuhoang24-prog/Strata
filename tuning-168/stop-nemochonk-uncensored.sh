#!/bin/sh
pkill -f "^/home/rdpuser/.local/share/strata/components/control/0.1.87/python/bin/python3.12 -m serve.server --engine strata --config /home/rdpuser/.local/state/strata/launch/nemochonk-uncensored" 2>/dev/null || true
sleep 2
pkill -f "ncx --serve --model /home/rdpuser/Strata-data/models/nemochonk/NemoChonk-Nano-95B-A7B-Compact.strata" 2>/dev/null || true
