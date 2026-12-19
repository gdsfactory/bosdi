/* Standalone public header consumer against a freshly compiled array probe. */
#include "bosdi_runtime.h"
#include <assert.h>
#include <math.h>
int main(int argc, char **argv) {
    assert(argc==2 && bosdi_runtime_abi_version()==1);
    assert(bosdi_runtime_capabilities() & BOSDI_CAP_REAL_PARAMETER_ARRAYS);
    BosdiModelMetadata m=bosdi_load_osdi_current(argv[1],BOSDI_CURRENT_OSDI_ABI_TAG,
        0,300,0,NULL,NULL,0);
    assert(m.success && m.num_nodes==1);
    uint32_t id=UINT32_MAX;
    for (uint32_t k=0;k<m.num_params;k++) {
        BosdiParameterMetadata p;
        assert(bosdi_model_parameter(m.model_id,k,&p)==0);
        if (p.len==2 && (p.flags & (3u<<30))==0) id=k;
    }
    assert(id!=UINT32_MAX);
    double values[]={2,7,3,11};
    BosdiParameterAssignment assignments[]={{0,id,BOSDI_PARAMETER_REAL,0,2},
                                          {1,id,BOSDI_PARAMETER_REAL,2,2}};
    BosdiParameterBatch parameters={assignments,2,values,4};
    BosdiCallError error;
    uint64_t h=0;
    assert(bosdi_setup_batch_parameters_checked(m.model_id,2,&parameters,&h,&error,NULL,NULL)==0 && h);
    double v[]={1,2}, f[4]={0},q[4]={0},g[2]={0},c[2]={0};
    BosdiBufferBinding buffers={v,2,f,4,g,2,q,4,c,2};
    BosdiEvalContext context={0,3,0};
    assert(bosdi_eval_handle_checked(h,&buffers,&context,false,true,&error,NULL,NULL)==0);
    assert(f[0]==12 && f[2]==144 && q[0]==35 && q[2]==220);
    assert(g[0]==36 && g[1]==216 && c[0]==70 && c[1]==220);
    size_t lane=1;
    parameters.assignments_len=1; /* assignment row 0 now targets accepted lane 1 */
    uint64_t stage=0;
    assert(bosdi_stage_lanes_parameters_checked(h,1,&lane,&parameters,v,1,&context,&stage,&error,NULL,NULL)==0);
    assert(bosdi_commit_stage(stage)==0);
    assert(bosdi_eval_handle_checked(h,&buffers,&context,false,true,&error,NULL,NULL)==0);
    assert(f[0]==12 && f[2]==96 && q[2]==140);
    osdi_free_handle_ffi(h);
    assert(bosdi_free_model(m.model_id));
}
