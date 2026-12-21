"""Check installed native wheels, optionally in a fresh virtual environment."""

import argparse
import ctypes as ct
import importlib.metadata
import hashlib
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import venv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-from", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="qualify discovery and standalone loading without Python dependencies",
    )
    args = parser.parse_args()
    model = args.model.resolve() if args.model else None
    if args.install_from:
        distribution = "bosdi_runtime" if args.native_only else "bosdi"
        wheels = list(args.install_from.glob(f"{distribution}-*.whl"))
        if len(wheels) != 1:
            raise ValueError(f"Expected one wheel, found {len(wheels)}")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            venv.EnvBuilder(with_pip=True, system_site_packages=False).create(root)
            python = root / (
                "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
            )
            subprocess.run(
                [
                    str(python),
                    "-m",
                    "pip",
                    "install",
                    "--find-links",
                    str(args.install_from.resolve()),
                    str(wheels[0].resolve()),
                ],
                check=True,
            )
            command = [str(python), str(Path(__file__).resolve())]
            if args.native_only:
                command += ["--native-only"]
            if model:
                command += ["--model", str(model)]
            subprocess.run(command, cwd=root, check=True)
        return

    # Discover in an isolated interpreter before importing any native extension.
    discovered = subprocess.check_output(
        [sys.executable, "-I", "-m", "bosdi.runtime"], text=True
    ).strip()
    library = Path(discovered).resolve(strict=True)
    if not library.is_relative_to(Path(sys.prefix).resolve()):
        raise AssertionError(
            f"Runtime came from outside installed environment: {library}"
        )
    with tempfile.TemporaryDirectory() as directory:
        executable = Path(directory) / (
            "native-smoke.exe" if sys.platform == "win32" else "native-smoke"
        )
        source = Path(__file__).with_name("native_runtime_smoke.c").resolve()
        compiler = shutil.which("cl" if sys.platform == "win32" else "cc")
        if compiler is None:
            raise RuntimeError("Installed-wheel gate requires a native C compiler")
        if sys.platform == "win32":
            command = [compiler, "/nologo", str(source), f"/Fe:{executable}"]
        else:
            command = [compiler, str(source), "-o", str(executable)]
            if sys.platform != "darwin":
                command += ["-ldl"]
        subprocess.run(command, cwd=directory, check=True)
        # The executable starts with no interpreter or Python library loaded.
        environment = os.environ.copy()
        for name in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "DYLD_INSERT_LIBRARIES"):
            environment.pop(name, None)
        subprocess.run(
            [str(executable), str(library)], cwd=directory, env=environment, check=True
        )
    print(
        f"Installed runtime: {library}; sha256={hashlib.sha256(library.read_bytes()).hexdigest()}"
    )

    subprocess.run(
        [
            sys.executable,
            "-I",
            str(Path(__file__).with_name("check_ownership.py")),
            *([] if args.native_only else ["--full"]),
        ],
        check=True,
    )
    if args.native_only:
        forbidden = {"jax", "jaxlib", "equinox", "sax", "circulax"}
        installed = {
            d.metadata["Name"].lower() for d in importlib.metadata.distributions()
        }
        if forbidden & installed or forbidden & sys.modules.keys():
            raise AssertionError(
                "Runtime-only installation acquired numerical Python dependencies"
            )
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
        return

    import bosdi
    from bosdi._version import __version__
    import osdi_jax
    from osdi_loader import load_osdi_model
    import osdi_shim_nb

    if __version__ != importlib.metadata.version("bosdi"):
        raise AssertionError("Installed package and generated versions differ")
    for path in bosdi.__path__:
        if not Path(path).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise AssertionError(
                f"BOSDI namespace came from outside installation: {path}"
            )
    for module in (osdi_jax, osdi_shim_nb):
        if (
            not Path(module.__file__)
            .resolve()
            .is_relative_to(Path(sys.prefix).resolve())
        ):
            raise AssertionError(
                f"Module came from outside the wheel environment: {module.__file__}"
            )
    if "circulax" in sys.modules:
        raise AssertionError("Native imports unexpectedly imported Circulax")
    addresses = osdi_shim_nb.runtime_addresses()
    parameter_symbols = (
        "bosdi_model_parameter",
        "bosdi_setup_batch_parameters_checked",
        "bosdi_setup_batch_parameters_delays_checked",
        "bosdi_stage_lanes_parameters_checked",
    )
    missing = [name for name in parameter_symbols if not addresses.get(name)]
    if missing:
        raise AssertionError(
            f"Installed wheel is missing parameter-array symbols: {missing}"
        )
    capabilities = ct.CFUNCTYPE(ct.c_uint64)(addresses["bosdi_runtime_capabilities"])()
    abi_version = ct.CFUNCTYPE(ct.c_uint32)(addresses["bosdi_runtime_abi_version"])()
    required = 128 | 256
    if abi_version != 1 or capabilities & required != required:
        raise AssertionError(
            f"Installed runtime ABI/capabilities are {abi_version}/{capabilities}, expected ABI 1 and bits 128/256"
        )
    # Exercise Rust registration and its error boundary even without a compiler.
    with tempfile.TemporaryDirectory() as directory:
        try:
            binary = Path(directory) / "invalid.osdi"
            binary.write_bytes(b"invalid shared library")
            load_osdi_model(str(binary))
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("Invalid model registration should fail")
    if model:
        import jax
        import jax.numpy as jnp
        import numpy as np

        jax.config.update("jax_enable_x64", True)
        for analysis in ("dc", "ac", "tran"):
            device = load_osdi_model(
                str(model),
                analysis=analysis,
                temperature=310,
                simparams={"gmin": 1e-12},
            )
            params = jnp.full((1, device.num_params), jnp.nan)
            params = params.at[0, device.param_names.index("R")].set(50)
            voltage = jnp.array([[1.0, 0.0]])
            states = jnp.empty((1, device.num_states))
            handle = osdi_jax.osdi_setup_batch(device.id, params)
            try:
                for evaluate in (
                    lambda v: osdi_jax.osdi_eval(device.id, v, params, states),
                    lambda v: osdi_jax.osdi_eval_with_handle(handle, v, states),
                ):
                    current, conductance, charge, capacitance, _ = jax.jit(evaluate)(
                        voltage
                    )
                    np.testing.assert_allclose(current, [[0.02, -0.02]])
                    np.testing.assert_allclose(
                        conductance.reshape(2, 2), [[0.02, -0.02], [-0.02, 0.02]]
                    )
                    np.testing.assert_allclose(charge, 0)
                    np.testing.assert_allclose(capacitance, 0)
            finally:
                handle.free()
    print(f"Installed bosdi {__version__} native wheel smoke passed")


if __name__ == "__main__":
    main()
