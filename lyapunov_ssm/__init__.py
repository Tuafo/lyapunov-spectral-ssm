"""Lyapunov-Stabilized Non-Abelian & Projective Unitary Holonomy Spectral Scan Layers (v3 + Paper-2, zero-clamp)."""

from .baselines import MIXERS, ZERO_BPTT, SeqModel, build_model, build_s5_v2_model, build_zero_bptt, n_params
from .lyapunov_cell import (HankelLyapunovCell, LyapunovNonAbelianScanLayer, certificate_gap, eig_project,
                            lyapunov_audit, lyapunov_project, svd_project)
from .paper2 import (FactoredLitSeqModel, FactoredSlotHolonomySSM, UnifiedCPQCHSSM, UnifiedSpinorSO5SSM,
                     build_factored_baseline, eval_factored_sn, factored_memory_comparison, gen_sn_factored,
                     slot_factored_mgh_loss, sn_generators, so_mgh_loss_per_head, train_factored_sn,
                     train_unified_s5)
from .scan import (blelloch_affine_scan, blelloch_cayley_int64_scan, blelloch_unitary_scan, chunked_unitary_scan,
                   diag_affine_scan, halley_polar, sequential_affine_scan, sequential_unitary_scan)
from .sr_pha import (AdjointSRPHA, NARATTISurgery, SRPHASeqModel, SparsemaxLieLLMSidecar, UnitarySegmentTree,
                     adjoint_conjugate, run_frozen_llm_sr_pha_benchmark, run_na_ratti_discrete_10k_benchmark,
                     sparsemax)
from .tasks import (TASKS, Task, gen_coxeter_braid_test, gen_narrative_clauses, gen_s5_v2, gen_s6,
                    gen_sr_pha_kv_stream, long_inputs, make_task, s5_generators, s5_parity_table, s6_generators,
                    s6_parity_table)
from .train import (eval_s5_splits, evaluate, is_unitary_model, s5_metrics, state_norm_audit, train_neural,
                    train_s5_online)
from .unitary_scan import (AbelianNegDiagSSM, CPQCHSpinorSSM, CayleyUMPS, NaiveRealCayleySSM, SpinorSO5HolonomySSM,
                           SpinorU4HolonomySSM, critical_beta, crystallize_generators, pade33_so, pade33_unitary,
                           pade_det_anomaly_audit, projective_mgh_loss, real_cayley_so, so_loop_loss,
                           state_frob_norm, unitary_cayley_ss, unitary_drift, unitary_pole_audit)

__all__ = [
    "MIXERS", "ZERO_BPTT", "SeqModel", "build_model", "build_s5_v2_model", "build_zero_bptt", "n_params",
    "HankelLyapunovCell", "LyapunovNonAbelianScanLayer", "certificate_gap", "eig_project",
    "lyapunov_audit", "lyapunov_project", "svd_project", "FactoredLitSeqModel", "FactoredSlotHolonomySSM",
    "UnifiedCPQCHSSM", "UnifiedSpinorSO5SSM", "build_factored_baseline", "eval_factored_sn",
    "factored_memory_comparison", "gen_sn_factored", "slot_factored_mgh_loss", "sn_generators",
    "so_mgh_loss_per_head", "train_factored_sn", "train_unified_s5", "blelloch_affine_scan",
    "blelloch_cayley_int64_scan", "blelloch_unitary_scan", "chunked_unitary_scan", "diag_affine_scan",
    "halley_polar", "sequential_affine_scan", "sequential_unitary_scan", "AdjointSRPHA", "NARATTISurgery",
    "SRPHASeqModel", "SparsemaxLieLLMSidecar", "UnitarySegmentTree", "adjoint_conjugate",
    "run_frozen_llm_sr_pha_benchmark", "run_na_ratti_discrete_10k_benchmark", "sparsemax", "TASKS", "Task",
    "gen_coxeter_braid_test", "gen_narrative_clauses", "gen_s5_v2", "gen_s6", "gen_sr_pha_kv_stream",
    "long_inputs", "make_task", "s5_generators", "s5_parity_table", "s6_generators", "s6_parity_table",
    "eval_s5_splits", "evaluate", "is_unitary_model", "s5_metrics", "state_norm_audit", "train_neural",
    "train_s5_online", "AbelianNegDiagSSM", "CPQCHSpinorSSM", "CayleyUMPS", "NaiveRealCayleySSM",
    "SpinorSO5HolonomySSM", "SpinorU4HolonomySSM", "critical_beta", "crystallize_generators", "pade33_so",
    "pade33_unitary", "pade_det_anomaly_audit", "projective_mgh_loss", "real_cayley_so", "so_loop_loss",
    "state_frob_norm", "unitary_cayley_ss", "unitary_drift", "unitary_pole_audit",
]
