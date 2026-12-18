/* Focused malformed-access/type/length fixture, reusing checked RC callbacks.
 * Numerical array qualification uses actual compiler artifacts separately. */
#include "osdi_current.c"
static int access_mode;
static void *array_access(void *i, void *m, uint32_t id, uint32_t flags) {
    if (id == 0 && access_mode == 1) return NULL;
    if (id == 0 && access_mode == 2) return (char *)i + sizeof(Instance) - 8;
    if (id == 0 && access_mode == 3) return (char *)i + 1;
    return access_param(i,m,id,flags);
}
void configure_array_fixture(uint32_t length, uint32_t type, int mode) {
    params[0].len=length;
    params[0].flags=PARA_KIND_INST | type;
    access_mode=mode;
    for (size_t j=0;j<3;j++) OSDI_DESCRIPTORS[j].access=array_access;
}
