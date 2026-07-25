#!/usr/bin/env bash
set -e
script_dir="${BASH_SOURCE[0]%/*}"
if [[ "$script_dir" == "${BASH_SOURCE[0]}" ]]; then
  script_dir="."
fi
cd "$script_dir"
exec uv run python main.py
