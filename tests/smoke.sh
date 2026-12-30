#!/usr/bin/env bash
# smoke.sh — one-command smoke test (trains 600 steps, prints eval)
set -e
cd "$(dirname "$0")/.."
python perpetual_transformer.py --demo --steps 600
