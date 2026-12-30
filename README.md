# mc_civil (v1.5.0)

Companion Python library, verified datasets, test suite, and Google Colab notebooks for:

**Monte Carlo Simulation for Civil and Structural Engineers**
*A Hands-On Python Guide to Uncertainty, Structural Reliability, and Risk Analysis with Worked Examples*
Nguyen Phu Hoang (2026)

## Installation

Core package (Chapters 1--7 and 9; NumPy, SciPy >= 1.15, Matplotlib):

```bash
pip install .
```

With Gaussian Process surrogate modeling for Chapter 8 (`scikit-learn`):

```bash
pip install ".[surrogate]"
```

Developer and test dependencies:

```bash
pip install ".[dev]"
```

## Running the Verification Suite

Run all automated verification and adversarial release-gate tests from the repository root:

```bash
python -B -W error::SyntaxWarning scripts/verify_release.py
```

## Repository Layout

- `src/mc_civil/`: Core library (`distributions`, `reliability`, `mechanics`, `geotech`, `variance_reduction`, `sensitivity`, `surrogate`, `hydrology`, `plotting`).
- `notebooks/`: Chapter 1--9 Google Colab notebooks (`ch01` through `ch09`).
- `tests/`: Automated chapter verification and adversarial release-gate test suites.
- `data/`: Verified chapter summary datasets and synthetic benchmark CSV (`ch02_concrete_cylinders.csv`).
- `code/`: Worked examples and the self-contained steel series-system benchmark.
- `LICENSE`: MIT License.

## Reproduce the workbook checks

To run the full gate, use python -B scripts/check_all.py from the repository root.

Run python scripts/verify_workbook.py for the independent numerical checks.
Run python code/ch04_worked_example.py for the full 10-million-draw beam in
Tables 4.1–4.3. Notebook 4 uses the same inputs with a shorter sample.
The historical 500 mm example (code/legacy_beam_500mm.py and
data/ch04_verified_summary.json) uses different inputs. The book uses
data/ch04_full_verified_summary.json. Run generators on a disposable copy.

## Printed listings

[LISTINGS.md](LISTINGS.md) gives the setup imports for each example. Run the examples from the repository root. The five loop excerpts require their enclosing functions.

Run `python scripts/cylinder_qc.py` for the cylinder data and `python scripts/column_form.py` for the column checks. Create a local `figures` folder before running optional figure generators.

## Subset Simulation checks

The release manifest includes paired continuous and discrete regression tests. See [the Chapter 6 validation note](docs/SUBSIM.md) to reproduce the separate statistical benchmark.

## Reproduce the timed examples and the footing check

The appendix reports a single CPU replay of Chapters 6 and 8. For that
environment use CPython 3.13.5 on Windows x64 in a fresh virtual environment.
From the repository root run the following commands.

    python -m pip install -r requirements-replay.txt
    python -m pip install --no-deps -e .
    python scripts/time_examples.py
    python scripts/footing_gp.py --recompute

The first script times the four SubSim studies and the nine AK-MCS runs
with the holdout check. Times include startup and file I/O and depend on
hardware and system load. The second script independently checks all 121
bearing indices and compares the 25-point GP fit with 96 held-out values.
Run it without --recompute to use the saved direct indices. Use one BLAS
thread for the reference comparison. The GP never determines feasibility.
The normal installation instructions and requirements.txt give the supported
ranges. The replay file excludes notebook, typesetting and PDF assembly tools.
