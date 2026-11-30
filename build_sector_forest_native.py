#!/usr/bin/env python3
"""Build the optional exact C accelerator, using only standard-library tools.

Normal build: python3 build_sector_forest_native.py
No-SDK macOS build: add --minimal-abi --linker /path/to/ld64.lld.
The latter uses public bootstrap declarations only on explicitly checked
64-bit, non-debug CPython 3.10--3.12 builds. Runtime needs no compiler or LLVM.
"""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shlex
import struct
import subprocess
import sys
import sysconfig
import tempfile


ROOT = Path(__file__).resolve().parent
SOURCES = [ROOT / "_sector_forest_native.c", ROOT / "sector_forest_native_abi.h"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default=os.environ.get("CC", sysconfig.get_config_var("CC") or "cc"))
    parser.add_argument("--linker", type=Path)
    parser.add_argument("--minimal-abi", action="store_true")
    args = parser.parse_args()
    if sys.implementation.name != "cpython":
        parser.error("the accelerator requires CPython; the Python implementation remains available")
    if args.minimal_abi:
        if (not (3, 10) <= sys.version_info[:2] <= (3, 12) or struct.calcsize("P") != 8
                or any(sysconfig.get_config_var(k) for k in ("Py_TRACE_REFS", "Py_DEBUG", "Py_GIL_DISABLED"))):
            parser.error("minimal bootstrap supports only 64-bit release CPython 3.10--3.12")
        if sys.platform != "darwin" or args.linker is None:
            parser.error("minimal bootstrap requires macOS and an explicit ld64.lld linker")
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in SOURCES)).hexdigest()
    target = ROOT / ("_sector_forest_native" + sysconfig.get_config_var("EXT_SUFFIX"))
    cc = shlex.split(args.cc)
    with tempfile.TemporaryDirectory(prefix="sector-forest-build-") as temporary:
        build = Path(temporary)
        obj = build / "kernel.o"
        binary = build / target.name
        flags = ["-O3", "-std=c11", "-fPIC", "-fno-stack-protector", "-Wall", "-Wextra",
                 "-Werror", "-I", str(ROOT), f'-DSF_SOURCE_SHA256="{digest}"']
        if args.minimal_abi:
            flags += ["--no-default-config", "-DSF_MINIMAL_ABI=1", "-fno-builtin",
                      "-mmacosx-version-min=11.0"]
        else:
            flags += ["-I", sysconfig.get_path("include")]
        subprocess.run(cc + flags + ["-c", str(SOURCES[0]), "-o", str(obj)], check=True)
        if args.linker:
            env = os.environ.copy()
            libraries = ["/opt/homebrew/opt/llvm/lib", "/opt/homebrew/opt/zstd/lib",
                         str(args.linker.resolve().parents[1] / "lib")]
            env["DYLD_LIBRARY_PATH"] = ":".join(libraries + [env.get("DYLD_LIBRARY_PATH", "")])
            # A declaration of the OS library dependency, not a replacement
            # library. The real libSystem is supplied by macOS's dyld cache.
            (build / "libSystem.tbd").write_text(
                "--- !tapi-tbd\ntbd-version: 4\ntargets: [ arm64-macos, x86_64-macos ]\n"
                "install-name: /usr/lib/libSystem.B.dylib\ncurrent-version: 1351\n"
                "compatibility-version: 1\n...\n")
            command = [str(args.linker), "-bundle", "-arch", platform.machine(),
                       "-platform_version", "macos", "11.0", "26.0", "-undefined", "dynamic_lookup",
                       "-L", str(build), "-lSystem", "-o", str(binary), str(obj)]
            subprocess.run(command, env=env, check=True)
        else:
            link = ["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
            subprocess.run(cc + link + [str(obj), "-o", str(binary)], check=True)
        os.replace(binary, target)
    print(target)


if __name__ == "__main__":
    main()
