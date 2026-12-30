# Chapter 6 · Subset Simulation regression and accuracy

## Which checks serve which purpose?

A repeated state after a rejected move can produce equal margins even with continuous inputs. A response with an atom can assign the same value to distinct states. The implementation ranks pairs of the margin and an auxiliary uniform variable. The weight, indicator and seed selection use the same ranked sample. The auxiliary variable is refreshed conditionally even after rejection. On reaching the physical failure event, every failure counts.

At a level of 1,000 with a retention fraction of 0.10, version 1.3.0 could weight 104 observations while sending only 100 seeds to the next level. The four affected cases of the twelve archived Gaussian runs are dimension 1 with seeds 1, 2 and 42, and dimension 3 with seed 42. Their old intermediate counts were 104, 103, 101 and 101. In all four, each set of equal margins at the cutoff came from copies of a single state. For the other eight records the probability, estimated uncertainty and work agree with version 1.3.0 within the original tolerances.

The original checks are retained in the audit packet. Their two parameterized comparisons still report a difference when required to match every historic observation. The release tests in tests/test_subsim_cutoffs.py check both columns of tests/fixtures/subsim_pairs.csv, reconstruct the affected cutoff, and check discrete cases where many distinct states have the same margin. The package implementation is unchanged from local.1.

## Gaussian verification

The limit state is 2.5 minus the sum of d independent standard normals divided by the square root of d. The exact probability is Φ(−2.5), approximately 0.006209665326, in both dimensions.

The primary check uses 4,096 runs per dimension, 16,000 samples per level, a retained fraction of 0.10 and distinct seed ranges. Each 97.5% two-sided Student interval for the mean must fit inside the reference value times [0.99, 1.01]. Bonferroni adjustment gives a nominal 95% joint confidence level. This project benchmark allocates one fifth of a 5% relative precision target to potential systematic error. It does not certify the accuracy of individual runs or of other limit states.

| Dimension | Samples per level | Seeds | Mean | Relative difference | Interval for the mean |
|---:|---:|---:|---:|---:|---:|
| 1 | 16,000 | 4,096 | 0.006222219 | +0.202% | 0.006209366 to 0.006235072 |
| 3 | 16,000 | 4,096 | 0.006218264 | +0.138% | 0.006207354 to 0.006229173 |

Both intervals include the exact probability and lie inside the specified tolerance. Small samples can still show systematic error. A separate descriptive run at 1,000 samples per level in three dimensions gave a mean of 0.006346523 (+2.20%). Its 95% interval excluded the reference. Increasing sample size in this benchmark is not a universal choice for Chapter 6 applications. Report between-run scatter, vary the level size and compare with an independent solution when possible.

## Reproduce

Use the installed local package with NumPy 2.2.6 and SciPy 1.17.1. Set the BLAS thread count to one and run from the repository root. Use a fresh output directory for every benchmark. The full independent-seed check is separate from the fast release tests.

    python -B -W error::SyntaxWarning scripts/verify_release.py
    python scripts/confirm_subsim.py ../subsim-check --workers 4
    python scripts/verify_subsim_evidence.py ../subsim-check
    python scripts/rebuild_sus.py ../chapter6-replay.json

The verifier checks the protocol, simulator and driver hashes, all 12,288 seed rows, level counts, evaluation costs and six intervals. To check the archived output, pass the R4-26/confirmation directory of the evidence packet. Exact file hashes apply to the byte-preserving source ZIP and wheel.
