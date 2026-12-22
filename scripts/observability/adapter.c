/* Study adapter, not BOSDI: preserve the frozen PR447 caller ABI. Stores at
 * most eight DC receipts per binding, emits them after the solve at teardown.
 * No logging/lock/allocation in BOSDI. Compile MODE=0 disabled, 1 chunks,
 * 2 counters+clocks, 3 counters only; REAL is an absolute shared-library path.
 */
#define _POSIX_C_SOURCE 200809L
#include "bosdi_runtime.h"
#include <dlfcn.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
  uint64_t sum_ns, max_ns, chunks, lanes;
} Chunk;
typedef int32_t (*Checked)(uint64_t, uint64_t, const BosdiEvalContext *, bool,
                           bool, BosdiCallError *, BosdiLogCallback, void *);
typedef int32_t (*Observe)(uint64_t, uint64_t, const BosdiEvalContext *, bool,
                           bool, BosdiCallError *, BosdiLogCallback, void *,
                           uint64_t, BosdiObservationV1 *, size_t);
typedef int32_t (*Chunks)(uint64_t, uint64_t, const BosdiEvalContext *, bool,
                          bool, BosdiCallError *, BosdiLogCallback, void *,
                          Chunk *);
typedef struct {
  uint64_t id, wall;
  int status;
  Chunk c;
  BosdiObservationV1 r;
} Row;
static void *lib;
static Checked checked;
static Observe observed;
static Chunks chunks;
static bool (*setter)(uint64_t, size_t, size_t);
static Row rows[64];
static size_t used;
static struct {
  uint64_t id, ns;
} sets[64];
static size_t nsets;
static uint64_t now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
__attribute__((constructor)) static void init(void) {
  lib = dlopen(REAL, RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    fputs(dlerror(), stderr);
    abort();
  }
  checked = (Checked)dlsym(lib, "bosdi_eval_bound_checked");
  observed = (Observe)dlsym(lib, "bosdi_eval_bound_observed_v1");
  chunks = (Chunks)dlsym(lib, "bosdi_diagnostic_eval_chunks_v2");
  setter = dlsym(lib, "bosdi_set_handle_parallel_policy");
  if (!checked || !setter || (MODE == 1 && !chunks) ||
      (MODE >= 2 && !observed)) {
    fputs("study adapter missing required symbol\n", stderr);
    abort();
  }
}
/* Frozen PR447 caller used a generic current tag. The harness verifies the
 * three pinned artifact hashes before launch; Descriptor's current layout is
 * unchanged. Translate only this study caller's tag, not the public loader. */
BosdiModelMetadata bosdi_load_osdi_current(const char *path, const char *tag,
                                           size_t index, double temp,
                                           uint32_t analysis,
                                           const char *const *names,
                                           const double *values, size_t count) {
  typedef BosdiModelMetadata (*Load)(const char *, const char *, size_t, double,
                                     uint32_t, const char *const *,
                                     const double *, size_t);
  Load load = (Load)dlsym(lib, "bosdi_load_osdi_current");
  return load(
      path, tag && !strcmp(tag, "osdi-0.5") ? BOSDI_CURRENT_OSDI_ABI_TAG : tag,
      index, temp, analysis, names, values, count);
}
/* Force dependency exports to be available through the adapter's dlsym scope.
 */
uint32_t adapter_dependency(void) { return bosdi_runtime_abi_version(); }
bool bosdi_set_handle_parallel_policy(uint64_t id, size_t lanes, size_t chunk) {
  uint64_t t = now();
  bool ok = setter(id, lanes, chunk);
  t = now() - t;
  if (nsets < 64) {
    sets[nsets].id = id;
    sets[nsets++].ns = t;
  }
  return ok;
}
static int32_t call(uint64_t id, uint64_t gen, const BosdiEvalContext *c,
                    bool res, bool finite, BosdiCallError *e,
                    BosdiLogCallback cb, void *u, Chunk *out) {
  if (MODE == 0 || !c || c->analysis != 0 || res) {
    if (out)
      memset(out, 0, sizeof(*out));
    return checked(id, gen, c, res, finite, e, cb, u);
  }
  size_t n = 0;
  for (size_t i = 0; i < used; i++)
    n += rows[i].id == id;
  if (n >= 8 || used >= 64) {
    if (out)
      memset(out, 0, sizeof(*out));
    return checked(id, gen, c, res, finite, e, cb, u);
  }
  Row *r = &rows[used++];
  r->id = id;
  uint64_t t = now();
  if (MODE == 1)
    r->status = chunks(id, gen, c, res, finite, e, cb, u, &r->c);
  else {
    r->status = observed(id, gen, c, res, finite, e, cb, u, MODE == 2 ? 1 : 0,
                         &r->r, sizeof(r->r));
    r->c = (Chunk){r->r.work.sum_ns, r->r.work.max_ns,
                   r->r.work.attempted_chunks, r->r.work.attempted_lanes};
  }
  r->wall = now() - t;
  if (out)
    *out = r->c;
  return r->status;
}
int32_t bosdi_eval_bound_checked(uint64_t id, uint64_t gen,
                                 const BosdiEvalContext *c, bool r, bool f,
                                 BosdiCallError *e, BosdiLogCallback cb,
                                 void *u) {
  return call(id, gen, c, r, f, e, cb, u, NULL);
}
int32_t bosdi_diagnostic_eval_chunks_v2(uint64_t id, uint64_t gen,
                                        const BosdiEvalContext *c, bool r,
                                        bool f, BosdiCallError *e,
                                        BosdiLogCallback cb, void *u,
                                        Chunk *out) {
  return call(id, gen, c, r, f, e, cb, u, out);
}
__attribute__((destructor)) static void dump(void) {
  for (size_t i = 0; i < used; i++) {
    Row *r = &rows[i];
    fprintf(stderr,
            "WORK_RECEIPT {\"binding\":%" PRIu64
            ",\"status\":%d,\"wall_ns\":%" PRIu64 ",\"chunk\":[%" PRIu64
            ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],\"receipt\":[",
            r->id, r->status, r->wall, r->c.sum_ns, r->c.max_ns, r->c.chunks,
            r->c.lanes);
    for (size_t j = 0; j < sizeof(r->r) / 8; j++) {
      uint64_t x;
      memcpy(&x, (char *)&r->r + j * 8, 8);
      fprintf(stderr, "%s%" PRIu64, j ? "," : "", x);
    }
    fputs("]}\n", stderr);
  }
  for (size_t i = 0; i < nsets; i++)
    fprintf(stderr, "POLICY_INIT {\"handle\":%" PRIu64 ",\"ns\":%" PRIu64 "}\n",
            sets[i].id, sets[i].ns);
}
