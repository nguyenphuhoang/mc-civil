"""Inputs for Chapter 4. Import from the root of the companion repository."""
from mc_civil import RandomVar


def make_col_vars(pd_nom, fy_nom=345.):
    """Nominal live load equals nominal dead load, in kN. Steel strength in MPa."""
    return [
        RandomVar('fy','lognormal',1.05*fy_nom,.06),
        RandomVar('E','lognormal',200000.,.04),
        RandomVar('Ag','normal',9290.,.03),
        RandomVar('theta','lognormal',1.02,.08),
        RandomVar('D','normal',1.05*pd_nom,.10),
        RandomVar('L','gumbel',pd_nom,.18),
    ]
