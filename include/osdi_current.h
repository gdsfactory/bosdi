/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Generated from GDSF CircuitSim's Rust ABI declarations. Do not edit. */

#ifndef GDSF_CIRCUITSIM_OSDI_ABI_H
#define GDSF_CIRCUITSIM_OSDI_ABI_H

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define OSDI_VERSION_MAJOR_CURR 0

#define OSDI_VERSION_MINOR_CURR 5

#define PARA_TY_MASK 3

#define PARA_TY_REAL 0

#define PARA_TY_INT 1

#define PARA_TY_STR 2

#define PARA_KIND_MASK (3 << 30)

#define PARA_KIND_MODEL 0

#define PARA_KIND_INST (1 << 30)

#define PARA_KIND_OPVAR (2 << 30)

#define ACCESS_FLAG_READ 0

#define ACCESS_FLAG_SET 1

#define ACCESS_FLAG_INSTANCE 4

#define JACOBIAN_ENTRY_RESIST_CONST 1

#define JACOBIAN_ENTRY_REACT_CONST 2

#define JACOBIAN_ENTRY_RESIST 4

#define JACOBIAN_ENTRY_REACT 8

#define JACOBIAN_ENTRY_RESIST_WEAK_CONST 16

#define JACOBIAN_ENTRY_REACT_WEAK_CONST 32

#define CALC_RESIST_RESIDUAL 1

#define CALC_REACT_RESIDUAL 2

#define CALC_RESIST_JACOBIAN 4

#define CALC_REACT_JACOBIAN 8

#define CALC_NOISE 16

#define CALC_OP 32

#define CALC_RESIST_LIM_RHS 64

#define CALC_REACT_LIM_RHS 128

#define ENABLE_LIM 256

#define INIT_LIM 512

#define ANALYSIS_NOISE 1024

#define ANALYSIS_DC 2048

#define ANALYSIS_AC 4096

#define ANALYSIS_TRAN 8192

#define ANALYSIS_IC 16384

#define ANALYSIS_STATIC 32768

#define ANALYSIS_NODESET 65536

#define INITIAL_STEP 131072

#define FINAL_STEP 262144

#define INIT_HIDDEN_STATE 1

#define EVAL_RET_FLAG_LIM 1

#define EVAL_RET_FLAG_FATAL 2

#define EVAL_RET_FLAG_FINISH 4

#define EVAL_RET_FLAG_STOP 8

#define LOG_LVL_MASK 7

#define LOG_LVL_DEBUG 0

#define LOG_LVL_DISPLAY 1

#define LOG_LVL_INFO 2

#define LOG_LVL_WARN 3

#define LOG_LVL_ERR 4

#define LOG_LVL_FATAL 5

#define LOG_FMT_ERR 16

#define INIT_ERR_OUT_OF_BOUNDS 1

#define ATTR_TYPE_STR 0

#define ATTR_TYPE_INT 1

#define ATTR_TYPE_REAL 2

#define DOMAIN_NOT_GIVEN 0

#define DOMAIN_DISCRETE 1

#define DOMAIN_CONTINUOUS 2

#define NOISE_TYPE_WHITE 0

#define NOISE_TYPE_FLICKER 1

#define NOISE_TYPE_TABLE 2

#define MODULEFLAG_ABSTIME 1

#define MODULEFLAG_HIDDEN_STATE 2

#define MODULEFLAG_INITIAL_STEP 4

#define MODULEFLAG_FINAL_STEP 8

#define MODULEFLAG_COMPACT 16

/**
 * Producer-provided limiting function registration.
 */
typedef struct OsdiLimFunction {
  char *name;
  uint32_t num_args;
  void *func_ptr;
} OsdiLimFunction;

/**
 * Parallel name/value arrays of simulation parameters.
 */
typedef struct OsdiSimParas {
  char **names;
  double *vals;
  char **names_str;
  char **vals_str;
} OsdiSimParas;

/**
 * Borrowed inputs and state buffers for one evaluation.
 */
typedef struct OsdiSimInfo {
  struct OsdiSimParas paras;
  double abstime;
  double *prev_solve;
  double *prev_state;
  double *next_state;
  uint32_t flags;
  double dt;
} OsdiSimInfo;

typedef union OsdiInitErrorPayload {
  uint32_t parameter_id;
} OsdiInitErrorPayload;

typedef struct OsdiInitError {
  uint32_t code;
  union OsdiInitErrorPayload payload;
} OsdiInitError;

typedef struct OsdiInitInfo {
  uint32_t flags;
  uint32_t num_errors;
  struct OsdiInitError *errors;
  uint32_t entity_seed;
} OsdiInitInfo;

typedef struct OsdiJacobianValue {
  uint32_t resist_flags;
  uint32_t react_flags;
  uint32_t resist_off;
  uint32_t react_off;
} OsdiJacobianValue;

/**
 * Node metadata and byte offsets into instance storage.
 */
typedef struct OsdiNode {
  char *name;
  char *units;
  char *residual_units;
  uint32_t resist_residual_off;
  uint32_t react_residual_off;
  uint32_t resist_limit_rhs_off;
  uint32_t react_limit_rhs_off;
  bool is_flow;
} OsdiNode;

typedef struct OsdiNodePair {
  uint32_t node_1;
  uint32_t node_2;
} OsdiNodePair;

typedef struct OsdiJacobianEntry {
  struct OsdiNodePair nodes;
  uint32_t react_ptr_off;
  uint32_t flags;
} OsdiJacobianEntry;

typedef struct OsdiNoiseSource {
  char *name;
  struct OsdiNodePair nodes;
} OsdiNoiseSource;

typedef struct OsdiParamOpvar {
  char **name;
  uint32_t num_alias;
  char *description;
  char *units;
  uint32_t flags;
  uint32_t len;
} OsdiParamOpvar;

typedef void *(*OsdiAccess)(void*, void*, uint32_t, uint32_t);

typedef void (*OsdiSetupModel)(void*, void*, struct OsdiSimParas*, struct OsdiInitInfo*);

typedef void (*OsdiSetupInstance)(void*,
                                  void*,
                                  void*,
                                  double,
                                  uint32_t,
                                  struct OsdiSimParas*,
                                  struct OsdiInitInfo*);

typedef uint32_t (*OsdiEval)(void*, void*, void*, struct OsdiSimInfo*);

typedef void (*OsdiLoadNoise)(void*, void*, double, double*);

typedef void (*OsdiWriteVector)(void*, void*, double*);

typedef void (*OsdiRhsDc)(void*, void*, double*, double*);

typedef void (*OsdiRhsTran)(void*, void*, double*, double*, double);

typedef void (*OsdiLoadJacobian)(void*, void*);

typedef void (*OsdiLoadScaledJacobian)(void*, void*, double);

typedef uint32_t (*OsdiGivenFlag)(void*, uint32_t);

typedef void (*OsdiLoadOffsetJacobian)(void*, void*, size_t);

typedef void (*OsdiLoadNoiseParams)(void*, void*, double*, double*);

typedef struct OsdiAbsDelay {
  uint32_t y_node;
  uint32_t z_node;
  uint32_t td_offset;
  uint32_t maxdelay_offset;
} OsdiAbsDelay;

typedef void (*OsdiAccept)(void*, void*, struct OsdiSimInfo*);

/**
 * Byte offsets into producer instance storage for one host-managed transition.
 */
typedef struct OsdiTransition {
  uint32_t tbegin_offset;
  uint32_t tr_offset;
  uint32_t tf_offset;
  uint32_t time_tol_offset;
  uint32_t input_pending_offset;
  uint32_t input_accepted_offset;
  uint32_t output_offset;
} OsdiTransition;

/**
 * Producer descriptor, in OSDI 0.5 field order. Callback slots may be null.
 */
typedef struct OsdiDescriptor {
  char *name;
  uint32_t num_nodes;
  uint32_t num_terminals;
  struct OsdiNode *nodes;
  uint32_t num_jacobian_entries;
  struct OsdiJacobianEntry *jacobian_entries;
  uint32_t num_collapsible;
  struct OsdiNodePair *collapsible;
  uint32_t collapsed_offset;
  struct OsdiNoiseSource *noise_sources;
  uint32_t num_noise_src;
  uint32_t num_params;
  uint32_t num_instance_params;
  uint32_t num_opvars;
  struct OsdiParamOpvar *param_opvar;
  uint32_t node_mapping_offset;
  uint32_t jacobian_ptr_resist_offset;
  uint32_t num_states;
  uint32_t state_idx_off;
  uint32_t bound_step_offset;
  uint32_t instance_size;
  uint32_t model_size;
  OsdiAccess access;
  OsdiSetupModel setup_model;
  OsdiSetupInstance setup_instance;
  OsdiEval eval;
  OsdiLoadNoise load_noise;
  OsdiWriteVector load_residual_resist;
  OsdiWriteVector load_residual_react;
  OsdiWriteVector load_limit_rhs_resist;
  OsdiWriteVector load_limit_rhs_react;
  OsdiRhsDc load_spice_rhs_dc;
  OsdiRhsTran load_spice_rhs_tran;
  OsdiLoadJacobian load_jacobian_resist;
  OsdiLoadScaledJacobian load_jacobian_react;
  OsdiLoadScaledJacobian load_jacobian_tran;
  OsdiGivenFlag given_flag_model;
  OsdiGivenFlag given_flag_instance;
  uint32_t num_resistive_jacobian_entries;
  uint32_t num_reactive_jacobian_entries;
  OsdiWriteVector write_jacobian_array_resist;
  OsdiWriteVector write_jacobian_array_react;
  uint32_t num_inputs;
  struct OsdiNodePair *inputs;
  OsdiLoadOffsetJacobian load_jacobian_with_offset_resist;
  OsdiLoadOffsetJacobian load_jacobian_with_offset_react;
  uint32_t *unknown_nature;
  uint32_t *residual_nature;
  uint32_t *noise_source_type;
  OsdiLoadNoiseParams load_noise_params;
  uint32_t module_flags;
  uint32_t absdelay_count;
  struct OsdiAbsDelay *absdelays;
  struct OsdiJacobianValue *jacobian_values;
  OsdiAccept accept;
  uint32_t transition_count;
  struct OsdiTransition *transitions;
  uint32_t discontinuity_offset;
} OsdiDescriptor;

typedef struct OsdiNature {
  char *name;
  uint32_t parent;
  uint32_t ddt;
  uint32_t idt;
  uint32_t attr_start;
  uint32_t num_attr;
} OsdiNature;

typedef struct OsdiDiscipline {
  char *name;
  uint32_t flow;
  uint32_t potential;
  uint32_t domain;
  uint32_t attr_start;
  uint32_t num_flow_attr;
  uint32_t num_potential_attr;
  uint32_t num_user_attr;
} OsdiDiscipline;

typedef union OsdiAttributeValue {
  char *string;
  int32_t integer;
  double real;
} OsdiAttributeValue;

typedef struct OsdiAttribute {
  char *name;
  uint32_t value_type;
  union OsdiAttributeValue value;
} OsdiAttribute;

#endif  /* GDSF_CIRCUITSIM_OSDI_ABI_H */
