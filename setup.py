import os
import sys
import shutil
import subprocess
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
import nanobind

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def get_include_dirs():
    dirs = []

    # JAX/XLA headers — try jax.ffi.include_dir() first, fall back to jaxlib path
    found_xla = False
    try:
        import jax.ffi

        jax_inc = jax.ffi.include_dir()
        if os.path.exists(os.path.join(jax_inc, "xla", "ffi", "api", "ffi.h")):
            dirs.append(jax_inc)
            found_xla = True
    except (ImportError, AttributeError):
        pass

    if not found_xla:
        candidates = []
        try:
            import jaxlib

            jaxlib_dir = os.path.dirname(os.path.abspath(jaxlib.__file__))
            candidates += [os.path.join(jaxlib_dir, "include"), jaxlib_dir]
        except ImportError:
            pass
        candidates += [os.path.join(sys.prefix, "include"), os.getcwd()]
        for cand in candidates:
            if os.path.exists(os.path.join(cand, "xla", "ffi", "api", "ffi.h")):
                dirs.append(cand)
                found_xla = True
                break

    if not found_xla:
        print("WARNING: could not find xla/ffi/api/ffi.h — build will likely fail")

    dirs.append(nanobind.include_dir())
    # nanobind bundles tsl-robin-map; add it so nb_combined.cpp can find tsl/robin_map.h
    tsl_dir = os.path.join(
        os.path.dirname(nanobind.__file__), "ext", "robin_map", "include"
    )
    if os.path.exists(tsl_dir):
        dirs.append(tsl_dir)
    return dirs


# Stable C ABI filename, independent of the CPython extension suffix.
_RUNTIME_NAME = {"win32": "bosdi.dll", "darwin": "libbosdi.dylib"}.get(
    sys.platform, "libbosdi.so"
)


class BuildExt(build_ext):
    def run(self):
        # An explicit target directory keeps wheel builds isolated from user Cargo
        # configuration and gives both outputs the same source/profile/options.
        self.rust_target_dir = os.path.abspath(os.path.join(self.build_temp, "rust"))
        subprocess.check_call(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "--manifest-path",
                os.path.join(_ROOT_DIR, "Cargo.toml"),
                "--target-dir",
                self.rust_target_dir,
            ]
        )
        super().run()

    def get_ext_filename(self, ext_name):
        if ext_name in ("libbosdi", "bosdi.libbosdi"):
            parts = ext_name.split(".")[:-1]
            return os.path.join(*parts, _RUNTIME_NAME)
        return super().get_ext_filename(ext_name)

    def build_extension(self, ext):
        if ext.name == "bosdi.libbosdi":
            destination = self.get_ext_fullpath(ext.name)
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            shutil.copy2(
                os.path.join(self.rust_target_dir, "release", _RUNTIME_NAME),
                destination,
            )
            return
        if ext.name == "osdi_shim_nb":
            static_lib_name = "bosdi.lib" if sys.platform == "win32" else "libbosdi.a"
            static_lib_path = os.path.join(
                self.rust_target_dir, "release", static_lib_name
            )

            # 3. Link the Rust library
            ext.extra_objects = [static_lib_path]
            if sys.platform == "win32":
                ext.extra_link_args = list(ext.extra_link_args or []) + [
                    "ws2_32.lib",
                    "advapi32.lib",
                    "userenv.lib",
                    "bcrypt.lib",
                    "ntdll.lib",
                    "synchronization.lib",
                ]
            else:
                ext.extra_link_args = list(ext.extra_link_args or []) + [
                    "-lm",
                    "-ldl",
                    "-pthread",
                ]
                if sys.platform == "darwin":
                    ext.extra_link_args += ["-framework", "CoreFoundation"]

            # Touch the C++ source in the src/ directory
            cpp_src = os.path.join(_ROOT_DIR, "src", "osdi_shim.cpp")
            if os.path.exists(cpp_src):
                os.utime(cpp_src, None)

        super().build_extension(ext)


# Copy the entire nanobind src/ directory into the build tree.
# nb_combined.cpp #includes sibling .cpp files, so the whole directory is needed.
# A relative path is also required — absolute paths are rejected when building from an sdist.
_nb_src_dir = os.path.join(_ROOT_DIR, "_nanobind_src")
if os.path.exists(_nb_src_dir):
    shutil.rmtree(_nb_src_dir)
shutil.copytree(
    os.path.join(os.path.dirname(nanobind.__file__), "src"),
    _nb_src_dir,
)
nanobind_src = "_nanobind_src/nb_combined.cpp"

osdi_extension = Extension(
    "osdi_shim_nb",
    sources=["src/osdi_shim.cpp", nanobind_src],  # Points to the src/ folder
    include_dirs=get_include_dirs(),
    extra_compile_args=["-std=c++17"] if sys.platform != "win32" else ["/std:c++17"],
)

setup(
    name="bosdi",
    # --- THIS IS THE KEY CHANGE ---
    package_dir={"": "src"},
    # Top-level modules (back-compat): existing callers do
    # ``import osdi_loader`` / ``import osdi_jax`` directly.
    py_modules=["osdi_loader", "osdi_jax", "osdi_debug", "osdi_runtime"],
    # Verilog-A → JAX-traceable lowering (the differentiable backend).
    # Imported as ``from bosdi.va import compile_va, lower, ...``.  Optional
    # at runtime — needs the ``openvaf_py`` PyO3 binding to compile ``.va``
    # sources directly; the legacy text-MIR path (``parse_dump``) stays
    # available for environments without it.
    packages=["bosdi", "bosdi.va", "bosdi.circulax"],
    ext_modules=[osdi_extension, Extension("bosdi.libbosdi", sources=[])],
    cmdclass={"build_ext": BuildExt},
    zip_safe=False,
)
