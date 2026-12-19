/* Standalone installed-library check: deliberately never links or initializes Python. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
#define OPEN(path) LoadLibraryA(path)
#define SYMBOL(lib, name) GetProcAddress(lib, name)
#define CLOSE(lib) FreeLibrary(lib)
#else
#include <dlfcn.h>
#define OPEN(path) dlopen(path, RTLD_NOW | RTLD_LOCAL)
#define SYMBOL(lib, name) dlsym(lib, name)
#define CLOSE(lib) dlclose(lib)
#endif

int main(int argc, char **argv) {
    if (argc != 2) return 2;
#ifdef _WIN32
    HMODULE library = OPEN(argv[1]);
#else
    void *library = OPEN(argv[1]);
#endif
    if (!library) {
#ifdef _WIN32
        fprintf(stderr, "LoadLibrary failed: %lu\n", GetLastError());
#else
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
#endif
        return 3;
    }
    const char *names[] = {
        "bosdi_runtime_abi_version", "bosdi_runtime_capabilities",
        "bosdi_load_osdi_current", "bosdi_model_parameter",
        "bosdi_setup_batch_parameters_checked",
        "bosdi_setup_batch_parameters_delays_checked",
        "bosdi_stage_lanes_parameters_checked"
    };
    for (size_t i = 0; i < sizeof(names)/sizeof(names[0]); ++i) {
        if (!SYMBOL(library, names[i])) {
            fprintf(stderr, "Missing runtime symbol: %s\n", names[i]);
            return 4;
        }
    }
    uint32_t (*abi)(void) = (uint32_t (*)(void))SYMBOL(library, names[0]);
    uint64_t (*capabilities)(void) = (uint64_t (*)(void))SYMBOL(library, names[1]);
    uint64_t required = 128 | 256;
    if (abi() != 1 || (capabilities() & required) != required) return 5;
    printf("Standalone runtime ABI %u capabilities %llu passed\n",
           abi(), (unsigned long long)capabilities());
    CLOSE(library);
    return 0;
}
