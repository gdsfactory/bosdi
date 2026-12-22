"""Build study-only forwarding adapters after the three Rust libraries exist."""

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build/observability"
for name, mode, library in [
    ("baseline", 0, "baseline"),
    ("disabled", 0, "observed"),
    ("chunks", 1, "chunks"),
    ("work", 2, "observed"),
    ("counts", 3, "observed"),
]:
    real = OUT / f"{library}.so"
    subprocess.run(
        [
            "cc",
            "-O2",
            "-fPIC",
            "-shared",
            "-Wall",
            "-I" + str(ROOT / "include"),
            "-DMODE=" + str(mode),
            '-DREAL="' + str(real) + '"',
            str(Path(__file__).with_name("adapter.c")),
            "-Wl,--no-as-needed",
            str(real),
            "-ldl",
            "-o",
            str(OUT / f"adapter-{name}.so"),
        ],
        check=True,
    )
