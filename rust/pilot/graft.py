"""Give a platform wheel the metadata of the pure-Python wheel of the same version.

    python rust/pilot/graft.py PLATFORM_WHEEL PURE_WHEEL OUT_DIR

The platform wheel keeps its files, its ``WHEEL`` tag, and the compiled module; its ``METADATA``
is replaced by the pure wheel's, and ``RECORD`` is rewritten. Fails when the two wheels differ in
any Python source file.
"""

import base64
import hashlib
import sys
import zipfile
from pathlib import Path


def _digest(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def main(platform_wheel: str, pure_wheel: str, out_dir: str) -> None:
    with zipfile.ZipFile(pure_wheel) as pure:
        pure_files = {n: pure.read(n) for n in pure.namelist() if not n.endswith("/")}
    metadata = next(n for n in pure_files if n.endswith(".dist-info/METADATA"))
    out = Path(out_dir) / Path(platform_wheel).name
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(platform_wheel) as src:
        infos = [i for i in src.infolist() if not i.is_dir()]
        files = {i.filename: src.read(i) for i in infos}
    source = {n: d for n, d in files.items() if n.endswith(".py")}
    if source != {n: d for n, d in pure_files.items() if n.endswith(".py")}:
        raise SystemExit("the two wheels differ in their Python source files")
    files[metadata] = pure_files[metadata]
    record = next(n for n in files if n.endswith(".dist-info/RECORD"))
    rows = [f"{n},sha256={_digest(d)},{len(d)}" for n, d in files.items() if n != record]
    files[record] = ("\n".join([*rows, f"{record},,"]) + "\n").encode()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in infos:
            dst.writestr(info, files[info.filename])
    print(f"FACT wheel={out.name} bytes={out.stat().st_size}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
