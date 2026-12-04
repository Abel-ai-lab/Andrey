"""Build hook for platform wheels: compiles the Rust core into the wheel as ``andrey._native``.

Off by default, so ``uv sync``, ``uv build`` and a build from the sdist need no Rust and give the
pure-Python wheel. A platform wheel is built with the hook on and a Rust toolchain installed::

    HATCH_BUILD_HOOKS_ENABLE=1 uv build --wheel

The wheel is tagged ``cp311-abi3-<platform>``: one wheel per platform serves Python 3.11 and
later. On Linux the platform is the build machine's own manylinux level, so the wheel is built in
a manylinux container; on macOS it is the deployment target the module is compiled for.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from packaging.tags import platform_tags

_MACOS_TARGET = "11.0"
# Cargo's file name for the compiled binding, and its name inside the package.
_LIBRARY = {"linux": "lib_native.so", "darwin": "lib_native.dylib", "win32": "_native.dll"}
_MODULE = {"linux": "_native.abi3.so", "darwin": "_native.abi3.so", "win32": "_native.pyd"}


def _platform_tag() -> str:
    if sys.platform == "darwin":
        return f"macosx_{_MACOS_TARGET.replace('.', '_')}_{platform.machine()}"
    # The build machine's most specific level: the first manylinux or musllinux tag on Linux.
    generic = f"linux_{platform.machine()}"
    return next(tag for tag in platform_tags() if tag != generic)


class NativeBuildHook(BuildHookInterface):
    """Compile ``rust/andrey-py`` and add it to the wheel."""

    def initialize(self, version: str, build_data: dict) -> None:
        """Run cargo, then mark the wheel as platform-specific and include the module."""
        if self.target_name != "wheel" or version == "editable":
            return
        workspace = Path(self.root) / "rust"
        # An extension module takes Python's symbols from the interpreter that loads it.
        env = {**os.environ, "PYO3_PYTHON": sys.executable, "PYO3_BUILD_EXTENSION_MODULE": "1"}
        if sys.platform == "darwin":
            env["MACOSX_DEPLOYMENT_TARGET"] = _MACOS_TARGET
        subprocess.run(
            ["cargo", "build", "--release", "--locked", "-p", "andrey-py"],
            cwd=workspace,
            env=env,
            check=True,
        )
        library = workspace / "target" / "release" / _LIBRARY[sys.platform]
        build_data["force_include"][str(library)] = f"andrey/{_MODULE[sys.platform]}"
        build_data["pure_python"] = False
        build_data["tag"] = f"cp311-abi3-{_platform_tag()}"
