/* Standalone ABI consumer: only public BOSDI declarations, no implementation. */
#include "bosdi_runtime.h"
#include <assert.h>
#include <math.h>
#include <stddef.h>

int main(int argc, char **argv) {
    assert(argc == 2);
    assert(bosdi_runtime_abi_version() == 1);
    assert((bosdi_runtime_capabilities() & 479) == 479);
    assert(bosdi_temporal_abi_version() == 2);
    assert(bosdi_temporal_capabilities_v2() == 32512);
    BosdiModelMetadata m = bosdi_load_osdi_temporal_v2(argv[1], BOSDI_CURRENT_OSDI_ABI_TAG,
        0, 300, 2, NULL, NULL, 0);
    assert(m.success && m.num_nodes == 2);
    size_t transitions, ng, nc;
    assert(bosdi_temporal_model_info_v2(m.model_id, &transitions, &ng, &nc) == 0);
    assert(transitions == 1 && ng == 1 && nc == 1);
    double params[] = {NAN,NAN,NAN,NAN};
    uint64_t entities[] = {100,200}, sessions[2], tokens[2];
    BosdiCallError error;
    for (size_t j=0; j<2; ++j) {
        assert(bosdi_temporal_create_v2(m.model_id, 2, 2, params, 42, entities,
            &sessions[j], &error, NULL, NULL) == 0);
    }
    assert(!bosdi_free_model(m.model_id));
    double v[]={2,-1,3,-1}, f[6], g[2], q[6], c[2], drives[]={0,0};
    BosdiBufferBinding buffers={v,4,f,6,g,2,q,6,c,2};
    BosdiTemporalContextV2 ctx={2,sizeof(ctx),2,3,0,0,BOSDI_TEMPORAL_INITIAL,0};
    for (size_t j=0; j<2; ++j) {
        assert(bosdi_temporal_eval_v2(sessions[j], 0, &buffers, &ctx, false, drives, 2,
            &tokens[j], &error, NULL, NULL) == 0);
        assert(f[0] == 100 && f[3] == 100 && q[0] == 4 && q[3] == 6);
        assert(bosdi_temporal_validate_v2(tokens[j], &error, NULL, NULL) == 0);
    }
    assert(bosdi_temporal_publish_v2(tokens,2) == 0);
    BosdiTemporalRequestV2 requests[2];
    double slots[14];
    assert(bosdi_temporal_observe_v2(sessions[0],0,requests,2,slots,14) == 0);
    assert(requests[0].bound_step == 2 && requests[1].bound_step == 3);
    assert(slots[0] == -1 && slots[5] == 2 && slots[12] == 3);
    ctx.events=0; ctx.abstime=10; ctx.dt=.1;
    assert(bosdi_temporal_eval_v2(sessions[0],0,&buffers,&ctx,false,drives,2,
        &tokens[0],&error,NULL,NULL) == 0);
    assert(fabs(f[0]-100.2)<1e-12 && fabs(f[3]-100.3)<1e-12);
    assert(bosdi_temporal_validate_v2(tokens[0],&error,NULL,NULL) == 0);
    bosdi_temporal_discard_v2(tokens[0]); /* Host cancellation checkpoint. */
    for (size_t j=0; j<2; ++j) bosdi_temporal_free_v2(sessions[j]);
    assert(bosdi_free_model(m.model_id));
    return 0;
}
