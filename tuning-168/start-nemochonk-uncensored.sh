#!/bin/sh
cd /home/rdpuser/.local/share/strata/components/control/0.1.87 || exit 1
exec /home/rdpuser/.local/share/strata/components/control/0.1.87/python/bin/python3.12 -m serve.server --engine strata --config /home/rdpuser/.local/state/strata/launch/nemochonk-uncensored.json --host 192.168.5.168 --port 8080 --parallel 1
