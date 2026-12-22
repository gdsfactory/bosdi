"""Standalone optional C-ABI contracts; no model compiler or JAX needed.

Run against a newly built cdylib with BOSDI_TEST_LIBRARY=/absolute/libbosdi.so.
"""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("mutating", [False, True])
def test_observed_checked_contract(tmp_path, mutating):
    library = os.environ.get("BOSDI_TEST_LIBRARY")
    if not library:
        pytest.skip("set BOSDI_TEST_LIBRARY to the newly built native cdylib")
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("C compiler required")
    root = Path(__file__).resolve().parents[1]
    provider = tmp_path / "fixture.osdi"
    executable = tmp_path / "observation-smoke"
    flags = ["-DMUTATING_FIXTURE"] if mutating else []
    subprocess.run(
        [
            compiler,
            "-O2",
            "-shared",
            "-fPIC",
            *flags,
            "-I" + str(root / "tests/headers"),
            str(root / "tests/fixtures/embedder.c"),
            "-o",
            str(provider),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            compiler,
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            *flags,
            "-I" + str(root / "include"),
            str(root / "tests/fixtures/observation_smoke.c"),
            str(Path(library).resolve()),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run([str(executable), str(provider)], check=True, capture_output=True)
