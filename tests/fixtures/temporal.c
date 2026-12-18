/* Controllable provider for transaction failures. No reference runtime code. */
#include "../../include/osdi_current.h"
#include <math.h>
#include <stddef.h>
typedef struct { double c; } Model;
/* A transition at offset zero deliberately tests the non-sentinel case. */
typedef struct {
    double slots[7];
    uint32_t map[2];
    double r, hidden, pending, bound, f, q, time, dt;
    uint32_t rng, pending_rng, flags;
    int32_t discontinuity;
} Instance;
void (*osdi_log)(void *, const char *, uint32_t);
uint32_t OSDI_VERSION_MAJOR=0, OSDI_VERSION_MINOR=5;
uint32_t OSDI_DESCRIPTOR_SIZE=sizeof(OsdiDescriptor), OSDI_NUM_DESCRIPTORS=1;
static void *access_param(void *i, void *m, uint32_t id, uint32_t flags) {
    (void)flags; return id == 0 ? (void *)&((Instance*)i)->r : (void *)&((Model*)m)->c;
}
static void setup_m(void *h, void *m, OsdiSimParas *p, OsdiInitInfo *res) {
    (void)h; (void)p; ((Model*)m)->c=2; res->flags=0;
}
static void setup_i(void *h, void *i, void *m, double t, uint32_t n, OsdiSimParas *p, OsdiInitInfo *res) {
    (void)m; (void)t; (void)n; (void)p;
    Instance *x=i;
    if (!(res->flags & INIT_HIDDEN_STATE)) { osdi_log(h,"hidden initialization flag missing",LOG_LVL_ERR|LOG_FMT_ERR); return; }
    x->rng=res->entity_seed; x->slots[0]=-1; x->discontinuity=-1;
    res->flags=0;
}
static uint32_t evaluate(void *h, void *i, void *m, OsdiSimInfo *s) {
    (void)h; Instance *x=i;
    double v=s->prev_solve[x->map[0]], mode=s->prev_solve[x->map[1]];
    if (mode == 10) return EVAL_RET_FLAG_FATAL;
    x->time=s->abstime; x->dt=s->dt; x->flags=s->flags;
    x->pending=x->hidden+s->dt*v;
    if (s->flags & INITIAL_STEP) x->pending+=100;
    if (s->flags & FINAL_STEP) x->pending+=1000;
    x->pending_rng=x->rng*1664525u+1013904223u;
    x->f=x->pending; x->q=((Model*)m)->c*v;
    x->bound=v; x->discontinuity=(int)mode;
    x->slots[0]=s->abstime+0.25; x->slots[1]=0.1; x->slots[2]=0.2; x->slots[3]=0.01; x->slots[4]=v;
    if (mode == 14) x->bound=NAN;
    if (mode == 15) x->bound=-INFINITY;
    if (mode == 16) x->bound=INFINITY;
    if (mode == 17) x->slots[1]=NAN;
    if (mode == 18) x->discontinuity=-2;
    if (mode == 19) x->bound=0x1p-1074;
    return 0;
}
static void accept(void *i, void *m, OsdiSimInfo *s) {
    (void)m; Instance *x=i; double mode=s->prev_solve[x->map[1]];
    if (x->time!=s->abstime || x->dt!=s->dt || x->flags!=s->flags) osdi_log(NULL,"accept context mismatch",LOG_LVL_ERR|LOG_FMT_ERR);
    x->hidden=x->pending; x->rng=x->pending_rng;
    if (s->dt==0 || x->slots[4]==x->slots[5]) x->slots[0]=-1;
    x->slots[5]=x->slots[4];
    if (mode == 11) osdi_log(NULL,"accept failure",LOG_LVL_ERR|LOG_FMT_ERR);
    if (mode == 12) x->bound=NAN;
    if (mode == 13) x->map[0]=1;
}
static void residual(void *i, void *m, double *out) { (void)m; Instance *x=i; out[x->map[0]]+=x->f; }
static void reactive(void *i, void *m, double *out) { (void)m; Instance *x=i; out[x->map[0]]+=x->q; }
static void jacobian(void *i, void *m, double *out) { (void)m; out[0]=((Instance*)i)->dt; }
static void react_jac(void *i, void *m, double *out) { (void)i; out[0]=((Model*)m)->c; }
static const char *const r_names[]={"r"}, *const c_names[]={"c"};
static OsdiParamOpvar params[]={ {.name=r_names,.flags=PARA_KIND_INST|PARA_TY_REAL}, {.name=c_names,.flags=PARA_TY_REAL} };
static OsdiJacobianEntry entries[]={ {{0,0},0,JACOBIAN_ENTRY_RESIST|JACOBIAN_ENTRY_REACT} };
#define OFF(member) offsetof(Instance,member)
static OsdiTransition transitions[]={ {0,8,16,24,32,40,48} };
OsdiDescriptor OSDI_DESCRIPTORS[]={ {
    .name="temporal",.num_nodes=2,.num_terminals=2,
    .num_jacobian_entries=1,.jacobian_entries=entries,
    .num_params=2,.num_instance_params=1,.param_opvar=params,
    .node_mapping_offset=OFF(map),.instance_size=sizeof(Instance),.model_size=sizeof(Model),
    .access=access_param,.setup_model=setup_m,.setup_instance=setup_i,.eval=evaluate,
    .load_residual_resist=residual,.load_residual_react=reactive,
    .num_resistive_jacobian_entries=1,.num_reactive_jacobian_entries=1,
    .write_jacobian_array_resist=jacobian,.write_jacobian_array_react=react_jac,
    .module_flags=MODULEFLAG_HIDDEN_STATE|MODULEFLAG_INITIAL_STEP|MODULEFLAG_FINAL_STEP,
    .bound_step_offset=OFF(bound),.accept=accept,.transition_count=1,.transitions=transitions,.discontinuity_offset=OFF(discontinuity)
} };
#ifdef BAD_SLOT
__attribute__((constructor)) static void corrupt(void) { ((uint32_t*)transitions)[BAD_SLOT-1]=sizeof(Instance); }
#endif
#ifdef BAD_OVERLAP
__attribute__((constructor)) static void overlap(void) { transitions[0].output_offset=OFF(map); }
#endif
#ifdef BAD_ABI_STATE
__attribute__((constructor)) static void state(void) { OSDI_DESCRIPTORS[0].num_states=1; }
#endif
