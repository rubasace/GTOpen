#!/usr/bin/env bash
# Metal GPU correctness checks (Apple silicon). Independent of the app:
# run it in another terminal while ./start.sh serves the solver.
#
#   tools/test_metal.sh             # every GPU-vs-CPU check
#   tools/test_metal.sh exploit     # only tests whose name contains "exploit"
#
# Each test solves the same spot on the GPU and on the CPU and compares them,
# so the CPU half sets the pace. It builds into its own target directory so it
# never waits on, or invalidates, the app's build.
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target/metal-tests}"
exec cargo test --release -p solver --features metal --test gpu -- --test-threads=1 "$@"
