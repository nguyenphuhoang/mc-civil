# Code in the printed chapters

Start Python in the repository root with the local package installed. Join continued blocks at the printed line numbers. Use a fresh namespace for each listing. Some snippets define functions only. A loop excerpt relies on the state of its enclosing function and is intended for reading.

For the runnable snippets and definitions, first run the following import.

    import numpy as np

For a row with extra imports, run those lines too. The footing and wall inputs use the order in the printed equations. The correlations are specified in the listings themselves, except for the wall matrix R_w supplied below.

| Listing | Label | Use | Extra imports or enclosing file |
|---|---|---|---|
| 1.1 | ch01_we11 | Example | — |
| 1.2 | ch01_cal | Example | — |
| 1.3 | ch01_pi | Example | — |
| 1.4 | ch01_bench | Example | — |
| 2.1 | ch02_moments | Function definition | — |
| 2.2 | ch02_we21 | Example | — |
| 2.3 | ch02_gof | Example | — |
| 2.4 | ch02_spd | Example | — |
| 2.5 | ch02_nataf | Example | — |
| 3.1 | ch03_chunk | Function definition | — |
| 3.2 | ch03_parallel | Function definition | — |
| 3.3 | ch03_form | Example | `from scripts.listing_setup import g_func, variables` |
| 3.4 | ch03_core | Loop excerpt | `src/mc_civil/reliability.py` |
| 3.5 | ch03_series | Example | — |
| 4.1 | ch04_det | Function definition | — |
| 4.2 | ch04_we41 | Example | `from scripts.listing_setup import rc_vars` |
| 4.3 | ch04_shear | Function definition | — |
| 4.4 | ch04_col | Example | — |
| 4.5 | ch04_aisc_vec | Function definition | — |
| 4.6 | ch04_rc_col | Example | — |
| 5.1 | ch05_ec7 | Function definition | — |
| 5.2 | ch05_we51 | Example | `from scripts.listing_setup import foot_vars` |
| 5.3 | ch05_we52 | Example | `from scripts.listing_setup import sys_vars, g_uls_8, g_sls_8, run_chunked_mcs` |
| 5.4 | ch05_slope | Function definition | — |
| 5.5 | ch05_vanmarcke | Function definition | — |
| 5.6 | ch05_wall | Example | `from scripts.listing_setup import wall_vars, R_w` |
| 6.1 | ch06_lhs_sobol | Function definition | `from scipy import stats`<br>`from scipy.stats import qmc`<br>`from mc_civil.variance_reduction import _map_u_to_x` |
| 6.2 | ch06_is | Example | — |
| 6.3 | ch06_sus | Loop excerpt | `src/mc_civil/variance_reduction.py` |
| 6.4 | ch06_ce | Loop excerpt | `src/mc_civil/variance_reduction.py` |
| 7.1 | ch07_sobol | Function definition | `from scipy import stats` |
| 7.2 | ch07_prcc | Loop excerpt | `src/mc_civil/sensitivity.py` |
| 8.1 | ch08_akmcs | Loop excerpt | `src/mc_civil/surrogate.py` |
| 8.2 | ch08_rbdo | Example | — |
| 9.1 | ch09_hydro | Function definition | `from mc_civil.hydrology import peak_discharge_m3s, manning_capacity_m3s` |
| 9.2 | ch09_units | Example | — |

Example 5.1 shows the negative correlation case. Set both symmetric off-diagonal entries before each new run. For Examples 5.2 and 5.5, scripts/rebuild_wall.py provides a complete replay and also records separate failure counts. Listing 8.2 recomputes all 121 grid points. The snippets initialize their own random seeds where shown. Timing results depend on your machine.
