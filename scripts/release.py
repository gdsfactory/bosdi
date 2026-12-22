"""Validate release tags and distribution metadata before publishing."""

import argparse
from email.parser import BytesParser
from pathlib import Path
import re
import tarfile
import zipfile

from packaging.utils import parse_sdist_filename, parse_wheel_filename
from packaging.version import Version


def release_version(tag: str) -> Version:
    if not re.fullmatch(r"v\d+\.\d+\.\d+(?:a\d+|b\d+|rc\d+|\.dev\d+)?", tag):
        raise ValueError(
            f"Invalid release tag: {tag!r}; use vX.Y.Z, optionally aN/bN/rcN/.devN"
        )
    version = Version(tag[1:])
    if str(version) != tag[1:]:
        raise ValueError(f"Release tag must use the canonical version: v{version}")
    return version


def validate_dist(directory: Path, version: Version) -> None:
    files = sorted(p for p in directory.iterdir() if not p.name.startswith("."))
    if not any(p.suffix == ".whl" for p in files) or not any(
        p.name.endswith(".tar.gz") for p in files
    ):
        raise ValueError("Release must contain both wheels and an sdist")
    seen = set()
    for path in files:
        if path.suffix == ".whl":
            name, file_version, _, tags = parse_wheel_filename(path.name)
            with zipfile.ZipFile(path) as archive:
                entries = [
                    n for n in archive.namelist() if n.endswith(".dist-info/METADATA")
                ]
                if len(entries) != 1:
                    raise ValueError(f"Expected one METADATA file in {path.name}")
                metadata = archive.read(entries[0])
                platforms = {tag.platform for tag in tags}
                if all(platform.startswith("win") for platform in platforms):
                    runtime = "bosdi/bosdi.dll"
                elif all(platform.startswith("macosx") for platform in platforms):
                    runtime = "bosdi/libbosdi.dylib"
                elif all("linux" in platform for platform in platforms):
                    runtime = "bosdi/libbosdi.so"
                else:
                    raise ValueError(f"Unsupported native wheel platform: {platforms}")
                if name == "bosdi-runtime" and (
                    archive.namelist().count(runtime) != 1 or not archive.read(runtime)
                ):
                    raise ValueError(
                        f"Missing independent native runtime in {path.name}: {runtime}"
                    )
                if (
                    name == "bosdi-runtime"
                    and "bosdi/runtime.py" not in archive.namelist()
                ):
                    raise ValueError(
                        f"Missing installed runtime discovery in {path.name}"
                    )

                if name == "bosdi" and any(
                    entry in archive.namelist()
                    for entry in (runtime, "bosdi/runtime.py", "bosdi/__init__.py")
                ):
                    raise ValueError(f"Adapter overlaps runtime ownership: {path.name}")

        elif path.name.endswith(".tar.gz"):
            name, file_version = parse_sdist_filename(path.name)
            with tarfile.open(path) as archive:
                for member in archive.getmembers():
                    relative = member.name.partition("/")[2]
                    if relative.startswith(("tests/compiled_osdi/", "tests/pdks/")):
                        raise ValueError(
                            f"Generated or external test artifact in {path.name}: {relative}"
                        )
                entries = [
                    m
                    for m in archive.getmembers()
                    if m.name.count("/") == 1 and m.name.endswith("/PKG-INFO")
                ]
                if len(entries) != 1:
                    raise ValueError(f"Expected one root PKG-INFO file in {path.name}")
                with archive.extractfile(entries[0]) as stream:
                    metadata = stream.read()
        else:
            raise ValueError(f"Unexpected release artifact: {path.name}")
        headers = BytesParser().parsebytes(metadata)
        if (
            name not in {"bosdi", "bosdi-runtime"}
            or headers["Name"].replace("_", "-") != name
        ):
            raise ValueError(f"Unexpected package name in {path.name}")
        if file_version != version or Version(headers["Version"]) != version:
            raise ValueError(f"{path.name} does not match release version {version}")
        if name == "bosdi-runtime" and headers.get_all("Requires-Dist", []):
            raise ValueError("Runtime must have no Python runtime dependencies")
        if name == "bosdi" and f"bosdi-runtime=={version}" not in [
            requirement.replace(" ", "")
            for requirement in headers.get_all("Requires-Dist", [])
        ]:
            raise ValueError("Adapter must depend on the exact matching runtime")
        seen.add((name, "wheel" if path.suffix == ".whl" else "sdist"))
        print(f"Validated {path.name}")
    if seen != {
        (name, kind)
        for name in ("bosdi", "bosdi-runtime")
        for kind in ("wheel", "sdist")
    }:
        raise ValueError(
            "Release requires wheels and sdists for both bosdi and bosdi-runtime"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--dist", type=Path)
    args = parser.parse_args()
    version = release_version(args.tag)
    if args.dist:
        validate_dist(args.dist, version)
    else:
        # Suitable for appending to GITHUB_OUTPUT in the tag validation job.
        print(f"version={version}")
        print(
            f"prerelease={str(version.is_prerelease or version.is_devrelease).lower()}"
        )


if __name__ == "__main__":
    main()
