#!/usr/bin/env bash
# Fetches the authors' LGES code and builds the environment it runs in, the reference of the LGES
# lane.
#
#   benchmarks/start_lges.sh    # then: lges_cpu.py, with the exports this script prints
#
# LGES is CausalAILab/lges at the commit below (MIT; its `ges` package is a fork of juangamella/ges).
# The benchmark runs it unmodified as a measurement reference and copies none of it: the script
# checks the repository out under `$ANDREY_BENCH_LGES` (default `benchmarks/.lges`), and the adapter
# imports `ges` and `src.experiments.utils` (the generator and the scores of its experiments) from
# there. requirements-lges.txt pins every package of the environment, `.venv-lges`: the code asks
# for NumPy 1, sempler, and torch (its `src.scm` imports it). The environment imports none of
# Andrey; the driver scores the results in bench-env. Export what it prints before running
# lges_cpu.py.

set -euo pipefail

REPO="$(git rev-parse --show-toplevel)"
DEST="${ANDREY_BENCH_LGES:-$REPO/benchmarks/.lges}"
VENV="$REPO/benchmarks/.venv-lges"
LOCK="$REPO/benchmarks/requirements-lges.txt"
COMMIT="0fd41f7f2b31fde0607f17c27fe19389457436ad"

echo ">> LGES $COMMIT"
if [[ ! -e "$DEST/.git" ]]; then
    git clone --no-checkout https://github.com/CausalAILab/lges.git "$DEST"
fi
git -C "$DEST" cat-file -e "$COMMIT^{commit}" 2>/dev/null || git -C "$DEST" fetch origin "$COMMIT"
git -C "$DEST" checkout --quiet "$COMMIT"
git -C "$DEST" diff --quiet "$COMMIT" -- ges src || { echo "$DEST differs from $COMMIT" >&2; exit 1; }

echo ">> lges-env"
uv venv "$VENV" --python 3.11 --clear
uv pip install --python "$VENV/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu -r "$LOCK"
sha256sum "$LOCK"

# One small fit of the released code and one dataset of the authors' generator.
ANDREY_BENCH_LGES="$DEST" "$VENV/bin/python" - <<'PY'
import importlib.metadata as m
import os
import sys

sys.path.insert(0, os.environ["ANDREY_BENCH_LGES"])
import numpy as np
from sempler.generators import dag_avg_deg

import ges.ges as ges
from src.experiments.utils import get_random_data

np.random.seed(0)
dag = dag_avg_deg(8, 2, 1, 1, random_state=0)
data = get_random_data(dag, 500, "linear-gaussian", random_state=0)[0]
est, _ = ges.fit(ges.scores.GaussObsL0Pen(data), score_based=True, prune=True)
print(
    f"lges-env OK numpy {np.__version__} scipy {m.version('scipy')} sempler {m.version('sempler')} "
    f"| {int(est.sum())} marks"
)
PY
printf 'export ANDREY_BENCH_LGES=%q\n' "$(cd "$DEST" && pwd)"
printf 'export ANDREY_BENCH_LGES_PYTHON=%q\n' "$VENV/bin/python"
