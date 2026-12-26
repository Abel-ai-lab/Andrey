"""Print the SHA-256 of each generated dataset of the identity corpus, as JSON.

The script reads the ``qa.identity`` of the working directory, not the one beside it, so that the
previous release's tree can hash the corpus its own harness builds. ``--base`` first installs the
stand-ins of :mod:`qa.identity_base`, for the head's harness on the previous release's package.
:mod:`qa.release_identity` runs it for each side and compares the hashes.

    PYTHONPATH=src python qa/corpus_hash.py > head.json
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys

if __name__ == "__main__":
    sys.path[0] = os.getcwd()
    if sys.argv[1:] == ["--base"]:
        importlib.import_module("qa.identity_base").install()
    identity = importlib.import_module("qa.identity")
    # The datasets per id: ``COUNT``, which was ``SEEDS`` before 0.22.0.
    count = identity.COUNT if hasattr(identity, "COUNT") else identity.SEEDS
    hashes = {
        f"{method} {dataset} {position}": hashlib.sha256(x.tobytes()).hexdigest()
        for method, dataset, position, x in identity.corpus(identity.FITS, count)
    }
    json.dump(hashes, sys.stdout, indent=0)
