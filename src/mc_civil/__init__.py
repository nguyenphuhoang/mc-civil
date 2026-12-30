"""mc_civil: Core reliability and Monte Carlo library for civil engineers."""

from .distributions import (
    RandomVar,
    fit_candidate_distributions,
    nataf_correlation_matrix,
    nataf_rho0_pair,
    sample_gaussian_copula,
    sample_nataf,
)
from .mechanics import (
    aisc_column_fcr_mpa,
    check_aci318_flexure,
    check_ec2_flexure,
    corroded_rebar_area_mm2,
    rc_beam_limit_state,
    rc_beam_shear_limit_state,
    rc_column_pm_capacity,
    rc_column_pm_limit_state,
    steel_column_limit_state,
)
from .geotech import (
    ec7_bearing_factors,
    infinite_slope_water_limit_state,
    retaining_wall_limit_states,
    shallow_foundation_bearing_limit_state,
    shallow_foundation_qu_kpa,
    shallow_foundation_settlement_limit_state,
    vanmarcke_variance_reduction,
)
from .variance_reduction import (
    run_cross_entropy_is,
    run_importance_sampling_mpp,
    run_subset_simulation,
    sample_lhs,
    sample_sobol_qmc,
)
from .sensitivity import (
    compute_sobol_indices,
    compute_src_prcc,
    compute_tornado,
)
from .reliability import (
    compare_mcs_vs_lhs,
    ditlevsen_series_bounds,
    run_chunked_mcs,
    run_crude_mcs,
    run_form_ihlrf,
    run_form_slsqp,
    run_lhs_single,
    run_sorm_breitung,
    wilson_ci,
)
from .hydrology import (
    flood_damage_musd,
    manning_capacity_m3s,
    peak_discharge_m3s,
    scs_runoff_depth_mm,
    urban_flood_limit_state,
)

__version__ = "1.5.0"

_SURROGATE_EXPORTS = {
    "fit_gp_surrogate",
    "predict_gp",
    "run_ak_mcs",
    "four_branch_limit_state",
}


def __getattr__(name: str):
    """Lazy-load scikit-learn-dependent surrogate utilities only when accessed."""
    if name in _SURROGATE_EXPORTS:
        from . import surrogate

        return getattr(surrogate, name)
    raise AttributeError(f"module 'mc_civil' has no attribute {name!r}")


__all__ = [
    "RandomVar",
    "fit_candidate_distributions",
    "nataf_rho0_pair",
    "nataf_correlation_matrix",
    "sample_gaussian_copula",
    "sample_nataf",
    "check_aci318_flexure",
    "check_ec2_flexure",
    "aisc_column_fcr_mpa",
    "rc_beam_limit_state",
    "rc_beam_shear_limit_state",
    "corroded_rebar_area_mm2",
    "rc_column_pm_capacity",
    "rc_column_pm_limit_state",
    "ec7_bearing_factors",
    "retaining_wall_limit_states",
    "infinite_slope_water_limit_state",
    "shallow_foundation_bearing_limit_state",
    "shallow_foundation_qu_kpa",
    "shallow_foundation_settlement_limit_state",
    "steel_column_limit_state",
    "run_cross_entropy_is",
    "run_importance_sampling_mpp",
    "run_subset_simulation",
    "sample_lhs",
    "compute_sobol_indices",
    "compute_src_prcc",
    "compute_tornado",
    "sample_sobol_qmc",
    "vanmarcke_variance_reduction",
    "ditlevsen_series_bounds",
    "run_form_ihlrf",
    "run_form_slsqp",
    "run_sorm_breitung",
    "run_crude_mcs",
    "run_chunked_mcs",
    "run_lhs_single",
    "compare_mcs_vs_lhs",
    "wilson_ci",
    "fit_gp_surrogate",
    "predict_gp",
    "run_ak_mcs",
    "four_branch_limit_state",
    "scs_runoff_depth_mm",
    "peak_discharge_m3s",
    "manning_capacity_m3s",
    "urban_flood_limit_state",
    "flood_damage_musd",
]
