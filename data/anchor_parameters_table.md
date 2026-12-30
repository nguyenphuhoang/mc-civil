# Anchor Parameters Table — *Monte Carlo Simulation for Civil and Structural Engineers* (`mc_civil v1.5.0`)

Canonical baseline inputs synchronized with Table 4.2 (7-RV RC beam, Nowak & Szerszen 2003; JCSS PMC) and Chapters 5–9.

| Parameter | Distribution | Mean | COV / SD | Notes |
|---|---|---:|---:|---|
| Concrete strength $f'_c$ | Lognormal | 34.5 MPa | COV = 0.145 | Nominal $f'_c = 30$ MPa (bias 1.15) |
| Steel yield strength $f_y$ | Lognormal | 480.9 MPa | COV = 0.050 | Nominal $f_y = 420$ MPa (bias 1.145) |
| Tension steel area $A_s$ | Normal | 1,600 mm² | COV = 0.020 | Idealized total steel area (Table 4.2) |
| Effective depth $d$ | Normal | 534.6 mm | SD = 10.0 mm | Bias 0.99 × 540 mm nominal |
| Model factor $\theta_R$ | Lognormal | 1.020 | COV = 0.060 | Design point 0.9375 |
| Dead-load moment $M_D$ | Normal | 126.0 kN·m | COV = 0.100 | Nominal $M_D = 120$ kN·m (bias 1.05) |
| Live-load moment $M_L$ | Gumbel | 95.0 kN·m | COV = 0.180 | Nominal $M_L = 95$ kN·m (50-yr max) |
| Footing loads $V_D, V_L$ (Ch. 5–8) | Normal / Gumbel | 2,100 / 1,000 kN | COV = 0.10 / 0.20 | EC7 pad footing benchmark |

*Companion repo release target:* `mc-civil @ v1.5.0` (`scipy>=1.15,<2.0`).
