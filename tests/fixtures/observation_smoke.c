/* Standalone ABI contract check; fixture is embedder.c with legacy OSDI 0.5. */
#include "bosdi_runtime.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define N 128
static int logs;
static void logger(void *u, size_t lane, const char *msg, uint32_t level) {
  (void)u;
  (void)lane;
  (void)msg;
  (void)level;
  logs++;
}
int main(int argc, char **argv) {
  assert(argc == 2);
  assert(bosdi_observation_capabilities(1) == 3);
  assert(!bosdi_observation_capabilities(2));
  BosdiModelMetadata m = load_osdi_library_with_analysis(argv[1], 5, 300, 0);
  assert(m.success && m.num_nodes == 3 && m.num_params == 2);
  double params[N * 2];
  for (int i = 0; i < N; i++) {
    params[2 * i] = 1000;
    params[2 * i + 1] = 1e-9;
  }
  uint64_t h = 0;
  BosdiCallError e;
  assert(!bosdi_setup_batch_checked(m.model_id, N, 2, params, &h, &e, logger,
                                    NULL));
  size_t ng = osdi_handle_jac_count_ffi(h, false),
         nc = osdi_handle_jac_count_ffi(h, true);
  assert(ng == 4 && nc == 4);
  double v[N * 3] = {0}, f[N * 4], q[N * 4], g[N * 4], c[N * 4];
  for (int i = 0; i < N * 3; i++)
    v[i] = 0.25;
  BosdiBufferBinding b = {v, N * 3, f, N * 4, g, N * 4, q, N * 4, c, N * 4};
  uint64_t id = bosdi_bind_buffers(h, &b);
  assert(id);
  uint64_t gen = bosdi_binding_generation(id);
  BosdiEvalContext ctx = {0, 3, 0};
  BosdiObservationV1 r;
  assert(
      !bosdi_eval_bound_checked(id, gen, &ctx, false, true, &e, logger, NULL));
  double expected[N * 16];
  memcpy(expected, f, sizeof(f));
  memcpy(expected + N * 4, g, sizeof(g));
  memcpy(expected + N * 8, q, sizeof(q));
  memcpy(expected + N * 12, c, sizeof(c));
  for (size_t w = 1; w <= 12; w = w == 1 ? 4 : 12) {
    assert(bosdi_set_num_threads(w));
    for (uint64_t clocks = 0; clocks < 2; clocks++) {
      assert(!bosdi_eval_bound_observed_v1(
          id, gen, &ctx, false, true, &e, logger, NULL, clocks, &r, sizeof(r)));
      assert(r.version == 1 && r.binding == id && r.handle == h &&
             r.generation == gen);
      assert(r.requested_lanes == N && r.work.attempted_lanes == N &&
             r.work.completed_lanes == N);
      assert(r.requested_chunks == (w == 1 ? 1 : 4) &&
             r.work.attempted_chunks == r.requested_chunks &&
             r.work.completed_chunks == r.requested_chunks);
      assert(r.participating_workers >= 1 &&
             r.participating_workers <= (w == 1 ? 1 : 4));
      assert(r.pool_workers == w && r.parallel == (w > 1));
      assert(r.work.eval_calls == N && r.work.resist_residual_calls == N &&
             r.work.resist_jacobian_calls == N &&
             r.work.react_residual_calls == N &&
             r.work.react_jacobian_calls == N);
      assert(r.work.cleared_entries == N * 16 && r.work.restored_bytes > 0 &&
             !r.work.overflow);
      assert(clocks ? (r.dispatch_ns > 0 && r.work.sum_ns > 0)
                    : (r.dispatch_ns == 0 && r.work.sum_ns == 0));
      assert(!memcmp(expected, f, sizeof(f)) &&
             !memcmp(expected + N * 4, g, sizeof(g)) &&
             !memcmp(expected + N * 8, q, sizeof(q)) &&
             !memcmp(expected + N * 12, c, sizeof(c)));
    }
    if (w == 12)
      break;
  }
  assert(!logs);
  uint64_t revision = r.revision;
  // Valid request/context identities and conditional DC reactive extraction.
  for (uint32_t analysis = 0; analysis < 3; analysis++) {
    ctx = (BosdiEvalContext){analysis, 0, 2.0};
    assert(
        !bosdi_eval_bound_checked(id, gen, &ctx, false, true, &e, NULL, NULL));
    double context_expected[N * 16];
    memcpy(context_expected, f, sizeof(f));
    memcpy(context_expected + N * 4, g, sizeof(g));
    memcpy(context_expected + N * 8, q, sizeof(q));
    memcpy(context_expected + N * 12, c, sizeof(c));
    assert(!bosdi_eval_bound_observed_v1(id, gen, &ctx, false, true, &e, NULL,
                                         NULL, 1, &r, sizeof(r)));
    assert(r.analysis == analysis && r.options == 0 &&
           r.abstime_bits == UINT64_C(0x4000000000000000));
    assert(r.work.react_residual_calls == (analysis == 0 ? 0 : N));
    assert(r.work.react_jacobian_calls == (analysis == 0 ? 0 : N));
    assert(!memcmp(context_expected, f, sizeof(f)) &&
           !memcmp(context_expected + N * 4, g, sizeof(g)) &&
           !memcmp(context_expected + N * 8, q, sizeof(q)) &&
           !memcmp(context_expected + N * 12, c, sizeof(c)));
  }
  ctx = (BosdiEvalContext){0, 3, 0};
  assert(!bosdi_eval_bound_checked(id, gen, &ctx, false, true, &e, NULL, NULL));

  assert(!bosdi_eval_bound_observed_v1(id, gen, &ctx, true, true, &e, logger,
                                       NULL, 0, &r, sizeof(r)));
  assert(r.work.cleared_entries == N * 8 && r.work.resist_jacobian_calls == 0 &&
         r.work.react_jacobian_calls == 0);
  assert(!memcmp(expected + N * 4, g, sizeof(g)) &&
         !memcmp(expected + N * 12, c, sizeof(c)));
  uint64_t moved = id;
  uint64_t next = bosdi_rebind_buffers(id, &b);
  assert(next);
  assert(next != gen);
  assert(!bosdi_eval_bound_observed_v1(moved, next, &ctx, false, true, &e,
                                       logger, NULL, 1, &r, sizeof(r)));
  assert(r.revision == revision);
  assert(bosdi_eval_bound_observed_v1(moved, gen, &ctx, false, true, &e, logger,
                                      NULL, 1, &r, sizeof(r)) == -1);
  assert(!r.work.eval_calls);
  assert(bosdi_eval_bound_observed_v1(moved, next, NULL, false, true, &e,
                                      logger, NULL, 1, &r, sizeof(r)) == -2);
  assert(!r.work.eval_calls);
  ctx.analysis = 3;
  assert(bosdi_eval_bound_observed_v1(moved, next, &ctx, false, true, &e,
                                      logger, NULL, 1, &r, sizeof(r)) == -2);
  assert(!r.work.eval_calls);
  ctx.analysis = 0;
  assert(bosdi_eval_bound_observed_v1(moved, next, &ctx, false, true, &e,
                                      logger, NULL, 2, &r, sizeof(r)) == -2);
  assert(!r.version);
  assert(bosdi_eval_bound_observed_v1(moved, next, &ctx, false, true, &e,
                                      logger, NULL, 1, &r,
                                      sizeof(r) - 1) == -2);
  assert(bosdi_eval_bound_observed_v1(moved, next, &ctx, false, true, &e,
                                      logger, NULL, 1, NULL, sizeof(r)) == -2);
  // Prepared changes advance revision, while buffer relocation above did not.
  size_t lane = 0;
  double changed[2] = {2000, 1e-9};
  uint64_t stage = 0;
  assert(!bosdi_stage_lanes_checked(h, 1, &lane, 2, changed, v, 3, &ctx, &stage,
                                    &e, NULL, NULL));
  assert(!bosdi_commit_stage(stage));
  next = bosdi_rebind_buffers(moved, &b);
  assert(next);
  assert(!bosdi_eval_bound_observed_v1(moved, next, &ctx, false, true, &e, NULL,
                                       NULL, 0, &r, sizeof(r)));
  assert(r.revision != revision);
  bosdi_unbind_buffers(moved);
  osdi_free_handle_ffi(h);
  // Multiple errors still execute all lanes; exact prefix callbacks, lowest
  // lane wins.
  params[3 * 2] = -3;
  params[35 * 2] = -4;
  params[68 * 2] = -5;
  assert(!bosdi_setup_batch_checked(m.model_id, N, 2, params, &h, &e, logger,
                                    NULL));
  id = bosdi_bind_buffers(h, &b);
  gen = bosdi_binding_generation(id);
  assert(bosdi_eval_bound_observed_v1(id, gen, &ctx, false, true, &e, logger,
                                      NULL, 1, &r, sizeof(r)) == -6);
#ifdef MUTATING_FIXTURE
  // This fixture increments r before testing its nonfinite-output sentinel.
  const size_t failures = 2;
#else
  const size_t failures = 3;
#endif
  assert(e.lane == 3 && r.work.attempted_lanes == N &&
         r.work.completed_lanes == N - failures && r.work.eval_calls == N);
  assert(r.work.resist_residual_calls == N - 2 &&
         r.work.resist_jacobian_calls == N - 2);
  assert(r.work.completed_chunks == 4 - failures && logs == 1);
  assert(bosdi_handle_observed_workers(h) == 0);
  bosdi_unbind_buffers(id);
  osdi_free_handle_ffi(h);
  assert(bosdi_free_model(m.model_id));
  return 0;
}
