"""Build the independent checked runtime from the shared Rust sources."""

from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext
from setuptools.command.sdist import sdist

ROOT = Path(__file__).resolve().parent
# An sdist carries the exact same sources; a checkout shares the repository core.
RUST = ROOT if (ROOT / "Cargo.toml").is_file() else ROOT.parents[1]
NAME = {"win32": "bosdi.dll", "darwin": "libbosdi.dylib"}.get(
    sys.platform, "libbosdi.so"
)


class RuntimeBuild(build_ext):
    def get_ext_filename(self, name):
        return str(Path(*name.split(".")[:-1]) / NAME)

    def build_extension(self, ext):
        target = Path(self.build_temp).resolve() / "cargo"
        subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "--manifest-path",
                str(RUST / "Cargo.toml"),
                "--target-dir",
                str(target),
            ],
            check=True,
        )
        destination = Path(self.get_ext_fullpath(ext.name))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target / "release" / NAME, destination)


class RuntimeWheel(bdist_wheel):
    def get_tag(self):
        _, _, platform = super().get_tag()
        return "py3", "none", platform


class RuntimeSdist(sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        destination = Path(base_dir)
        for name in ("Cargo.toml", "Cargo.lock"):
            shutil.copy2(RUST / name, destination / name)
        shutil.copytree(
            RUST / "src",
            destination / "src",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("*.py", "__pycache__", "*.so", "*.egg-info"),
        )
        shutil.copytree(RUST / "include", destination / "include", dirs_exist_ok=True)


setup(
    package_dir={"": "src"},
    packages=["bosdi"],
    ext_modules=[Extension("bosdi.libbosdi", sources=[])],
    cmdclass={
        "build_ext": RuntimeBuild,
        "bdist_wheel": RuntimeWheel,
        "sdist": RuntimeSdist,
    },
    zip_safe=False,
)
