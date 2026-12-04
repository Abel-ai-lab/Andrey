"""Count fused multiply-add instructions in a wheel's compiled module.

    python rust/pilot/fma.py WHEEL

Disassembles with the ``llvm-objdump`` of the Rust toolchain (``rustup component add
llvm-tools``). Prints the fused count and, to show the disassembly has floating-point code, the
count of plain floating-point multiplies.
"""

import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

FUSED = re.compile(r"\b(vfn?m(add|sub)\w*|fn?m(add|sub)|fml[as]|fnml[as])\b")
MULTIPLY = re.compile(r"\b(v?mul[sp]d|fmul)\b")


def main(wheel: str) -> None:
    sysroot = subprocess.run(
        ["rustc", "--print", "sysroot"], capture_output=True, text=True, check=True
    ).stdout.strip()
    objdump = next(Path(sysroot).glob("lib/rustlib/*/bin/llvm-objdump*"))
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(wheel) as archive:
        name = next(n for n in archive.namelist() if "/_native." in n)
        library = archive.extract(name, tmp)
        text = subprocess.run(
            [str(objdump), "-d", "--no-show-raw-insn", library],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    fused = len(FUSED.findall(text))
    print(
        f"FACT fma wheel={Path(wheel).name} module={Path(name).name} fused={fused} "
        f"multiplies={len(MULTIPLY.findall(text))} lines={text.count(chr(10))}"
    )


if __name__ == "__main__":
    main(sys.argv[1])
