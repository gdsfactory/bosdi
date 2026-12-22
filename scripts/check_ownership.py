"""Verify installed BOSDI distribution ownership in an isolated interpreter."""

import argparse
import importlib.metadata as md
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    from bosdi.runtime import runtime_library_path

    library = runtime_library_path()
    assert library.resolve().is_relative_to(Path(sys.prefix).resolve())
    assert not {"jax", "jaxlib", "equinox"} & sys.modules.keys()
    owners = {}
    for name in ("bosdi-runtime", "bosdi") if args.full else ("bosdi-runtime",):
        distribution = md.distribution(name)
        for file in distribution.files or []:
            if file.suffix == ".pyc" or ".dist-info/" in str(file):
                continue
            path = file.locate().resolve()
            assert path not in owners, (path, name, owners.get(path))
            owners[path] = name
            assert path.is_file(), (name, path)
    assert owners[library.resolve()] == "bosdi-runtime"
    if args.full:
        # SCM development versions carry a suffix; their declared runtime cohort
        # must still match exactly. Release validation separately enforces equal
        # distribution versions for published artifacts.
        expected = f"bosdi-runtime=={md.version('bosdi-runtime')}"
        requirements = [value.replace(" ", "") for value in md.requires("bosdi") or []]
        assert expected in requirements, (expected, requirements)
    else:
        installed = {d.metadata["Name"].lower() for d in md.distributions()}
        assert not {"jax", "jaxlib", "equinox", "sax", "circulax"} & installed
    print("Installed BOSDI ownership passed")


if __name__ == "__main__":
    main()
