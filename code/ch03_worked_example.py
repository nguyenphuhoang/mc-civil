"""Chapter 3 Standalone Script: Chunked MCS & Damped iHL-RF FORM (with Nataf)."""
from __future__ import annotations
import numpy as np
from mc_civil import RandomVar, run_chunked_mcs, run_form_ihlrf

def main() -> None:
    beam_vars = [
        RandomVar("Z_p", "normal", mean=1.20e-3, cov=0.04),
        RandomVar("f_y", "lognormal", mean=275.0e3, cov=0.07),
        RandomVar("theta_R", "lognormal", mean=1.02, cov=0.05),
        RandomVar("M_D", "normal", mean=110.0, cov=0.10),
        RandomVar("M_L", "gumbel", mean=95.0, cov=0.25),
    ]
    def g_beam(x):
        x2 = np.atleast_2d(x)
        r = x2[:, 2] * x2[:, 0] * x2[:, 1] - (x2[:, 3] + x2[:, 4])
        return r[0] if x.ndim == 1 else r

    f_res = run_form_ihlrf(g_beam, beam_vars)
    m_res = run_chunked_mcs(g_beam, beam_vars, n_total=2_000_000, chunk_size=500_000, seed=20260301)
    print(f"WE 3.1 FORM: beta={f_res['beta']:.4f}, Pf={f_res['pf']:.3e}, iters={f_res['iterations']}")
    print(f"WE 3.1 MCS : beta={m_res['beta']:.4f}, Pf={m_res['pf']:.3e}")
    print("Importance alpha^2 (%):", {k: round(v*100, 1) for k, v in f_res["alpha_sq"].items()})

if __name__ == "__main__":
    main()
