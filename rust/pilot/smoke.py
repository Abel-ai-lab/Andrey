"""Report which andrey-core file an environment installed, and call the compiled module if any.

    python rust/pilot/smoke.py native|pure

Reads the installed distribution's files without importing ``andrey``, so it runs in an
environment without Andrey's dependencies. Exits 1 when the wheel kind is not the expected one.
"""

import array
import importlib.metadata
import importlib.util
import json
import platform
import sys


def main(expect: str) -> int:
    dist = importlib.metadata.distribution("andrey-core")
    tag = [x.split(": ")[1] for x in dist.read_text("WHEEL").splitlines() if x.startswith("Tag")]
    native = [f for f in dist.files if f.name.startswith("_native.")]
    fact = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "gil": getattr(sys, "_is_gil_enabled", lambda: True)(),
        "tag": tag,
        "kind": "native" if native else "pure",
    }
    if native:
        path = str(dist.locate_file(native[0]))
        spec = importlib.util.spec_from_file_location("_native", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # a -> b - c, a and c not adjacent: Meek's rule 1 orients b -> c.
        adj = array.array("b", [0, 1, 0, 2, 0, 1, 0, 1, 0])
        # One ambiguous-triple key that names no triple of this graph.
        rounds = module.meek(adj, 3, array.array("q", [26]))
        fact |= {"abi": module.abi(), "rounds": rounds, "oriented": adj[5] == 1 and adj[7] == 2}
    print("FACT smoke " + json.dumps(fact))
    return 0 if fact["kind"] == expect and fact.get("oriented", True) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
