"""Discover the installed, Python-independent BOSDI C ABI runtime.

Use ``python -m bosdi.runtime`` to print the absolute shared-library path.
This module only imports the Python standard library; discovery does not load
any runtime or initialize JAX. No build-tree or extension-module fallback exists.
"""

from pathlib import Path
import sys


def runtime_library_path() -> Path:
    """Return the packaged native library, or fail if installation is incomplete.

    Treat the returned path as belonging to this installed package. Keep that
    installation present for the entire lifetime of native consumers.
    """
    name = {"win32": "bosdi.dll", "darwin": "libbosdi.dylib"}.get(
        sys.platform, "libbosdi.so"
    )
    path = Path(__file__).resolve().with_name(name)
    if not path.is_file():
        raise FileNotFoundError(
            f"BOSDI native runtime is missing: {path}; install a built bosdi-runtime wheel"
        )
    return path


def main() -> None:
    print(runtime_library_path())


if __name__ == "__main__":
    main()
