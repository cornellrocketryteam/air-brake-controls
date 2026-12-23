#!/bin/sh
# Rebuild + reinstall the Python bindings (run after any Rust change or LUT regeneration).
set -e
cd "$(dirname "$0")"
maturin build --release -q 2>&1 | grep -v -E '^(🐍|🔗|📦)' || true
pip install --break-system-packages -q --force-reinstall target/wheels/abpy-*.whl 2>&1 | grep -v -i warning || true
