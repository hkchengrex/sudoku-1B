import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class WindowsBuild(build_ext):
    """Use a build-only C compiler on Windows without requiring Visual Studio."""

    def run(self):
        for ext in self.extensions:
            output = Path(self.get_ext_fullpath(ext.name))
            output.parent.mkdir(parents=True, exist_ok=True)
            dll = sysconfig.get_config_var("LDLIBRARY")
            library = Path(sys.base_prefix) / "libs" / Path(dll).with_suffix(".lib")
            subprocess.run([
                sys.executable, "-m", "ziglang", "cc", "-shared", "-O3", "-s", "-mcpu=baseline",
                "-Wno-psabi", "-I", sysconfig.get_path("include"), *ext.sources, str(library), "-o", str(output),
            ], check=True)


setup(
    ext_modules=[Extension(
        "sudoku1b._native",
        sources=["native/module.c", "native/generate.c", "native/catalog.c"],
        depends=sorted(p.as_posix() for p in Path("native").glob("*.h")),
        extra_compile_args=["-O3", "-std=gnu11", "-Wno-psabi", "-Wno-unused-function"],
    )],
    cmdclass={"build_ext": WindowsBuild} if sys.platform == "win32" else {},
)
