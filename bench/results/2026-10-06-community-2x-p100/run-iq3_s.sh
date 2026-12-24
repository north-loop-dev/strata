#!/bin/sh
cd "$HOME/Strata"
exec "$HOME/Strata/.venv/bin/python" "$HOME/Strata/serve/server.py" "--engine" "strata" "--config" "$HOME/Strata/strata-iq3_s.json" "--port" "8080" "--open"
