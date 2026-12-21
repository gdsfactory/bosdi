# BOSDI native runtime

`pip install bosdi-runtime` supplies the checked native C ABI library and `bosdi.runtime.runtime_library_path()` without
JAX or a Python extension. `python -m bosdi.runtime` prints its installed path without loading it.

The full `bosdi` adapter depends on the exact matching runtime version. The runtime exclusively owns `bosdi/runtime.py`
and the native shared library. The adapter owns the remaining Python files and its JAX FFI extension. Native consumers
must retain the runtime installation for the lifetime of loaded libraries and record its actual path and SHA-256.

Building from source requires Cargo and a native Rust toolchain. It compiles the same checked Rust core with
`cargo build --locked --release`; it does not require JAX, nanobind or Python development headers.

`bosdi` is a namespace package shared by the two distributions; neither owns a package initializer. This also preserves
source/editable adapter development.
