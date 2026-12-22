"""Install the pinned OSDI 0.5 portable compiler from cdaunt/OpenVAF."""

import argparse
import hashlib
import io
import os
from pathlib import Path
import platform
import subprocess
import urllib.request
import zipfile

REVISION = "00c2906f951f02785044b4b6ff5409a6f6623030"
RELEASE = "openvaf-r-osdi05-arrays-20261219"
BUNDLES = {
    "Linux": (
        "linux",
        "28bbff24abdb83c789dd0d30197f08d8bf1597dad4cf1cbf865202bc213c215a",
        "31f773c8417eb3d37c7e654ce5bbcb9d4ed88c7380e344f940020bfd33e9fe7b",
    ),
    "Windows": (
        "windows",
        "233a8ff86241fcd084b292ca8e8a15553824ff3ff5f04168620acb86d2db03ff",
        "f265c0364c0ba58f1f34d2b5dc94288cec322ca38237a6056ce6ae7957d5afa1",
    ),
}


def checked(data: bytes, checksum: str) -> bytes:
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("OpenVAF archive SHA-256 mismatch")
    return data


def install(bundle: Path, destination: Path, system: str) -> Path:
    target, outer_hash, inner_hash = BUNDLES[system]
    name = f"openvaf-r-osdi05-x86_64-{target}-{REVISION}"
    with zipfile.ZipFile(io.BytesIO(checked(bundle.read_bytes(), outer_hash))) as outer:
        compiler = checked(outer.read(f"{name}.zip"), inner_hash)
    with zipfile.ZipFile(io.BytesIO(compiler)) as archive:
        for entry in archive.infolist():
            path = destination / entry.filename
            if not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Invalid OpenVAF archive member")
            archive.extract(entry, destination)
            # zipfile otherwise discards the Unix executable bits.
            if system == "Linux" and not entry.is_dir():
                path.chmod((entry.external_attr >> 16) & 0o777)
    suffix = ".exe" if system == "Windows" else ""
    executable = destination / name / "bin" / f"openvaf-r{suffix}"
    if not executable.is_file():
        raise ValueError("OpenVAF compiler missing from archive")
    return executable.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, help="Use an already downloaded bundle")
    args = parser.parse_args()
    system = platform.system()
    target = BUNDLES[system][0]
    bundle = args.bundle
    if bundle is None:
        bundle = args.destination / "bundle.zip"
        bundle.parent.mkdir(parents=True, exist_ok=True)
        name = f"openvaf-r-osdi05-x86_64-{target}-{REVISION}-bundle.zip"
        urllib.request.urlretrieve(
            f"https://github.com/cdaunt/OpenVAF/releases/download/{RELEASE}/{name}",
            bundle,
        )
    executable = install(bundle, args.destination, system)
    subprocess.run([str(executable), "--version"], check=True)
    # Keep the legacy 0.4 compiler on PATH; tests opt into 0.5 explicitly.
    if "GITHUB_ENV" in os.environ:
        with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
            env.write(f"BOSDI_OPENVAF_CURRENT={executable}\n")
    print(executable)


if __name__ == "__main__":
    main()
