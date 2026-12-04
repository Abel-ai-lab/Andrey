"""Check that a platform wheel differs from the pure wheel only by its compiled module and tag.

python rust/pilot/same_metadata.py PLATFORM_WHEEL PURE_WHEEL
"""

import sys
import zipfile
from pathlib import Path


def _files(wheel: str) -> dict[str, bytes]:
    with zipfile.ZipFile(wheel) as archive:
        return {n: archive.read(n) for n in archive.namelist() if not n.endswith("/")}


def main(platform_wheel: str, pure_wheel: str) -> int:
    built, pure = _files(platform_wheel), _files(pure_wheel)
    skip = ("/WHEEL", "/RECORD")
    extra = sorted(set(built) - set(pure))
    differ = sorted(n for n in pure if not n.endswith(skip) and built.get(n) != pure[n])
    print(
        f"FACT wheel={Path(platform_wheel).name} bytes={Path(platform_wheel).stat().st_size} "
        f"extra={extra} differ={differ}"
    )
    return 0 if not differ and len(extra) == 1 and "/_native." in extra[0] else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
