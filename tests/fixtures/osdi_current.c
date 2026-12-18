/* Current-layout checked provider, built from BOSDI's own contract fixture. */
#define BOSDI_CURRENT_FIXTURE
#define OSDI_DESCRIPTORS template_descriptor
#define OSDI_NUM_DESCRIPTORS template_count
#include "embedder.c"
#undef OSDI_DESCRIPTORS
#undef OSDI_NUM_DESCRIPTORS

#ifndef CURRENT_FLAGS
#define CURRENT_FLAGS MODULEFLAG_COMPACT
#endif
uint32_t OSDI_NUM_DESCRIPTORS = 3;
OsdiDescriptor OSDI_DESCRIPTORS[3];
static void accept_noop(void *i, void *m, OsdiSimInfo *s) {(void)i;(void)m;(void)s;}
/* Large probe times let the test synchronize executing workers through the
 * synchronous log callback, without relying on workload/runner speed. */
static uint32_t observed_eval(void *h, void *i, void *m, OsdiSimInfo *s) {
 if (s->abstime >= 1024) osdi_log(h, "worker probe", LOG_LVL_DEBUG | LOG_FMT_ERR);
 return eval(h, i, m, s);
}


/* Parent follows child. Hidden potential inherits optical identity and
 * overrides units. A separate electrical flow keeps coordinate axes distinct. */
uint32_t OSDI_NATURES_LEN=3, OSDI_DISCIPLINES_LEN=1, OSDI_ATTRIBUTES_LEN=4;
OsdiNature OSDI_NATURES[]={
 {.name="optical.potential",.parent=1,.ddt=UINT32_MAX,.idt=UINT32_MAX,.attr_start=2,.num_attr=1},
 {.name="OpticalAmplitude",.parent=UINT32_MAX,.ddt=UINT32_MAX,.idt=UINT32_MAX,.attr_start=0,.num_attr=2},
 {.name="Current",.parent=UINT32_MAX,.ddt=UINT32_MAX,.idt=UINT32_MAX,.attr_start=3,.num_attr=1}};
OsdiDiscipline OSDI_DISCIPLINES[]={
 {.name="optical",.potential=0,.flow=UINT32_MAX,.domain=DOMAIN_CONTINUOUS,.attr_start=4}};
OsdiAttribute OSDI_ATTRIBUTES[]={
 {.name="units",.value_type=ATTR_TYPE_STR,.value.string="sqrt(W)"},
 {.name="abstol",.value_type=ATTR_TYPE_REAL,.value.real=1e-8},
 {.name="units",.value_type=ATTR_TYPE_STR,.value.string="optical-wave"},
 {.name="units",.value_type=ATTR_TYPE_STR,.value.string="A"}};
static uint32_t unknowns[]={0,0,UINT32_MAX}, residuals[]={2,2,UINT32_MAX};

__attribute__((constructor)) static void construct(void) {
 for (size_t j=0;j<3;j++) OSDI_DESCRIPTORS[j]=template_descriptor[0];
 OSDI_DESCRIPTORS[0].name="prefix";
 OSDI_DESCRIPTORS[1].name="weak";
 OSDI_DESCRIPTORS[2].name="strict";
 for (size_t j=0;j<3;j++) {
  OSDI_DESCRIPTORS[j].module_flags=CURRENT_FLAGS;
  OSDI_DESCRIPTORS[j].eval=observed_eval;
  OSDI_DESCRIPTORS[j].accept=accept_noop;
  OSDI_DESCRIPTORS[j].bound_step_offset=UINT32_MAX;
  OSDI_DESCRIPTORS[j].discontinuity_offset=UINT32_MAX;
  OSDI_DESCRIPTORS[j].unknown_nature=unknowns;
  OSDI_DESCRIPTORS[j].residual_nature=residuals;
#ifdef STEP_REQUEST
  OSDI_DESCRIPTORS[j].bound_step_offset=0;
#endif
#ifdef TRANSITION_REQUEST
  OSDI_DESCRIPTORS[j].transition_count=1;
#endif
#ifdef DISCONTINUITY_REQUEST
  OSDI_DESCRIPTORS[j].discontinuity_offset=0;
#endif
#ifdef ABI_STATE
  OSDI_DESCRIPTORS[j].num_states=1;
#endif
 }
 for (size_t k=0;k<4;k++) entries[k].flags |= JACOBIAN_ENTRY_RESIST_WEAK_CONST | JACOBIAN_ENTRY_REACT_WEAK_CONST;
#ifdef BAD_NATURE_CYCLE
 OSDI_NATURES[1].parent=0;
#endif
#ifdef BAD_NATURE_RANGE
 OSDI_NATURES[0].ddt=3;
#endif
#ifdef BAD_ATTRIBUTE_RANGE
 OSDI_NATURES[0].num_attr=99;
#endif
#ifdef BAD_ATTRIBUTE_OVERLAP
 OSDI_NATURES[0].attr_start=0;
#endif
#ifdef BAD_COORDINATE
 unknowns[0]=3;
#endif
}
