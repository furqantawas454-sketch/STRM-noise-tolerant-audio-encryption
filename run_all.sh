#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
for s in [01]*.py; do echo "== $s"; python "$s"; done
