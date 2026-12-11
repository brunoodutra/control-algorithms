# Control Algorithms

Pure-Python notebooks and library derived from personal MSc/PhD control coursework.
Every technique is formulated mathematically and implemented step by step in a Jupyter notebook first, using plain NumPy so the underlying linear algebra and difference equations are completely transparent. Shared helpers live in `src/control_algorithms/utils/`. A technique graduates into the `control_algorithms` library only after its notebook passes verification.

Repository name: `control-algorithms`.
Import package: `control_algorithms`.
Repository root: `B:\projects\control-algorithms`.

## Read-only MATLAB source

Original coursework scripts live outside this repository (read-only reference):

`b:\users\bdutra\Documents\MEGA downloads\bruno\disciplinas\alogirtimos_BRUNO`

Do **not** copy `.m` files into this repository. Everything committed here is Python (`.ipynb`, `.py`, `pyproject.toml`, Markdown), plus plain-text data logs in `projects/*/data/` approved by the owner. Read the `.m` scripts from the source folder above only to inspect the original formulation, plant parameters, tuning rules, and simulation scenarios.

The source is private working material, **never cited** in committed content: no `.m` file names, source folder names, script variable names, "the script/original" wording, MATLAB parity tables or coursework-origin notes in notebooks, docstrings, comments, tests, examples or docs. Present every method on its own terms, citing textbooks and papers. When the source deviates from the literature (non-standard constants, sample-picking shortcuts, bugs), implement the textbook version as the default; a deviation may survive only as an option justified on technical grounds.

## What a notebook is for

The notebook is where the algorithm is derived and made visible:

- Write all equations in Markdown cells using LaTeX (`$...$` inline, `$$...$$` display blocks) with explicit matrix dimensions and variable definitions.
- Include a navigable **Table of Contents (`## Contents`)** right after the one-sentence summary, linking to every macro-section (`## 1.` through `## 7.` and `## References`) and every `###` subsection. Every `###` heading is its own Markdown cell.
- Implement each step of the algorithm in NumPy so the reader sees the regressor matrix, Riccati recursion, prediction matrices, gain computation, and control update directly.
- Do **not** hide the core technique behind high-level black-box calls (`python-control` design routines, MPC toolboxes, System Identification packages, or `cvxpy` wrappers) inside Section 4. `scipy.linalg` (`solve`, `lstsq`, `eig`, `expm`, `cholesky`) is fine as low-level linear algebra when appropriate.
- **Section 6 (Verification)** is the only place where external reference implementations (`scipy.signal`, `control`, analytical closed-form solutions, or known parameter recovery on synthetic data) may be called to cross-check the from-scratch implementation.
- **Didactic first, exhaustive second.** The reader should grasp the idea before the algebra:
  - Section 1 opens with `### 1.1` (the experiment or control loop and the key idea in a few sentences) and contains at least one **block diagram** and one **flowchart** of the method (decision flow or algorithm loop). Use plain descriptive headings, no jargon such as "The Big Picture".
  - Draw diagrams with `control_algorithms.utils.diagrams` (`new_canvas`, `node`, `connect`) or Matplotlib, as code cells whose saved outputs render on GitHub. Mark those cells with metadata `{"jupyter": {"source_hidden": true}, "tags": ["didactic-figure"]}`. Do not commit image files, Mermaid, or figures copied from books.
  - Prefer annotated "anatomy" plots (characteristic points, partitions of a matrix, signal flow) over plain result plots wherever a picture explains a formula.
  - Aim for about 15–20 `###` headings in total. Group closely related steps under one heading instead of one heading per small step.
  - Put long derivations, proofs and implementation details in collapsible blocks: `<details>`, `<summary><b>…</b></summary>`, a **blank line**, the Markdown/LaTeX, a **blank line**, `</details>`.
  - End Sections 2 and 5 with a `> **Key takeaways**` blockquote (3–4 bullets). After each important result, add a short **Reading the result.** paragraph whose numbers match the printed output.
  - Open Section 6 with a table listing each check, its reference and its tolerance.
- **Execution gate before commit**: Every notebook **must** be executed top-to-bottom in a fresh kernel with zero errors before it is committed. All code cells must have sequential execution counts (`1..N`), saved outputs/figures rendered inline (for GitHub viewing), and no `"output_type": "error"` tracebacks. When authoring or editing via CLI/automation, run `jupyter nbconvert --to notebook --execute --inplace <path.ipynb>` (or verify with `pytest --nbmake <path.ipynb>`) prior to staging.

## Layout

```text
pyproject.toml
AGENTS.md
notebooks/
  identification/
    least_squares.ipynb
  pid/
    discrete_pid.ipynb
  dmc/
    dynamic_matrix_control.ipynb
  kalman/
    kalman_filter.ipynb
  lqr/
    lqr.ipynb
  mpc/
    state_space_mpc.ipynb
  gpc/
  gmv/
  rst/
  fuzzy/
src/control_algorithms/
  __init__.py
  plants.py               # shared plant models (discrete/continuous parameters)
  utils/                  # shared helpers, never the control/identification technique itself
    __init__.py
    signals.py
    simulate.py
    plotting.py
    diagrams.py           # block-diagram / flowchart primitives for didactic figures
  identification.py       # created only after the corresponding notebook passes verification
  embedded.py             # RST controller with saturation/anti-windup/quantization, C code generation
examples/
  identification_arx.py   # short scripts calling the graduated library functions
projects/
  rc_circuit/             # application project: data/ + one notebook from logs to embedded controller
  propofol_anesthesia/    # application project: published model set + nonlinear patients, robust PID, infusion pump
tests/
  test_identification.py  # pytest suite checking library functions
```

Every directory under `notebooks/` contains one notebook per technique. A family with multiple methods (e.g., pole-cancellation PID, IMC PID, Dahlin, optimal LQR-PID) gets one notebook per method inside the same folder.

### Application projects (`projects/`)

A project applies the library to one specific plant, usually with real data and a paper as context, and ends with a controller ready for an embedded loop. It does not derive methods. It calls the graduated functions and classes, compares alternatives, and states why one is chosen. Rules:

- One folder per plant: `projects/<plant>/`. It holds the notebook and a `data/` folder, and nothing else. `data/` holds the plain-text logs plus a `README.md` that describes the columns, units, sampling and known defects.
- Sections:
  1. Application and Requirements: numbers, not adjectives, plus a pipeline figure.
  2. Data: sampling, resolution, noise, ranges, usable segments.
  3. Identification: several estimators, cross-validation, the model set.
  4. Controller Design.
  5. Comparison on the Model Set, with the actuator and sensor limits in the loop.
  6. Embedded Implementation with `control_algorithms.embedded`: RST form, saturation, anti-windup, quantization, generated C.
  7. Results and Next Steps.
  8. References.
- Test every explanation of a surprising result on simulated data with a known truth before writing it.
- Choose the final controller by an explicit rule over the whole model set, never on the design model alone.
- Show generated C as notebook output. Do not commit it as `.c`, `.h` or `.ino`. The notebook states whether the code was compiled and run.
- The execution gate applies (`pytest --nbmake projects/`).
- This repository is public. Logged data needs the owner's approval before it is committed.

### Mapping from `alogirtimos_BRUNO`

| Source MATLAB folder | Target in `control-algorithms` |
|---|---|
| `identificação`, `SS_mq` (excluding `subespace`), `MQR_SS` (identification scripts) | `notebooks/identification` |
| `PID`, `PID_otimo_LQR` | `notebooks/pid` |
| `DMC` | `notebooks/dmc` |
| `kalman` | `notebooks/kalman` |
| `LQR_LQG`, `compensador dinâmico` | `notebooks/lqr` |
| `MPC_SS`, `UHPC`, `MPC_cuckoo`, `MPC_PSO`, `MPC_De`, `MPC__Meta_Heuristicas` | `notebooks/mpc` |
| `GPC` | `notebooks/gpc` |
| `GMVSS`, `MQR_SS` (GMV scripts) | `notebooks/gmv` |
| `RST` | `notebooks/rst` |
| `Controle fuzzy` | `notebooks/fuzzy` |
| `plantas_processos` | `src/control_algorithms/plants.py` |

### Out of scope

Leave out of this repository:

- The rest of `disciplinas` (course notes, PDFs, published HTML, figures, `.rar`/`.zip` archives, `.mat` dumps).
- Third-party toolboxes and archives, including `SS_mq/subespace` and `redução de dimensionalidade` (`FDA.zip`, `mylda.zip`, etc.).
- Experimental hardware/DAQ logs (`daqduino`, drone logs, `Dados Testes 19.03.19`, `registro_EMG`) until the core algorithms they rely on already exist here.
- Duplicate plant definitions scattered across folders — consolidate each benchmark plant once in `src/control_algorithms/plants.py`.

## Notebook body

Follow this exact section structure in every notebook:

```markdown
# Least Squares Identification of an ARX Model

| Field | Description |
|---|---|
| **Technique** | Batch Ordinary Least Squares (OLS) for discrete-time ARX models |
| **Application** | Second-order discrete plant identification |
| **Status** | `notebook` (move to `library` once Section 6 passes) |

One-sentence summary: Estimate the parameter vector $\theta = [a_1, a_2, b_0, b_1]^\top$ of a discrete-time ARX model from input-output sequences $\{u(k), y(k)\}$.

## Contents

- [1. Problem Statement](#1-problem-statement)
  - [1.1 The Experiment and the Key Idea](#11-the-experiment-and-the-key-idea)
  - [1.2 Algorithm Flowchart](#12-algorithm-flowchart)
- [2. Mathematical Formulation](#2-mathematical-formulation)
  - [2.1 Discrete-Time ARX Difference Equation](#21-discrete-time-arx-difference-equation)
  - [2.2 Linear Regression Form](#22-linear-regression-form)
- [3. Cost Function / Design Criterion](#3-cost-function--design-criterion)
- [4. Step-by-Step Algorithm (From Scratch)](#4-step-by-step-algorithm-from-scratch)
  - [4.1 Step 1 — Experiment and Model Orders](#41-step-1--experiment-and-model-orders)
  - [4.2 Step 2 — Regressor Matrix and Target Vector](#42-step-2--regressor-matrix-and-target-vector)
  - [4.3 Step 3 — Normal Equations Solution](#43-step-3--normal-equations-solution)
  - [4.4 Step 4 — One-Step-Ahead and Free-Run Predictions](#44-step-4--one-step-ahead-and-free-run-predictions)
- [5. Worked Simulation Example](#5-worked-simulation-example)
  - [5.1 Benchmark Plant and PRBS Excitation](#51-benchmark-plant-and-prbs-excitation)
  - [5.2 Output Comparison and Residual Analysis](#52-output-comparison-and-residual-analysis)
- [6. Verification](#6-verification)
  - [6.1 Exact Noise-Free Parameter Recovery](#61-exact-noise-free-parameter-recovery)
  - [6.2 Independent Reference Cross-Check](#62-independent-reference-cross-check)
- [7. Library Candidate](#7-library-candidate)
- [References](#references)

## 1. Problem Statement

Motivate the problem in a few sentences, then describe what is known (sampled input $u(k)$, noisy output $y(k)$, orders $n_a, n_b$, delay $n_k$), what must be estimated or controlled, and the assumptions (a compact table works well).

### 1.1 The Experiment and the Key Idea

Block diagram of the experiment or control loop (didactic-figure cell) and the key idea in plain words, ideally with one annotated "anatomy" plot.

### 1.2 Algorithm Flowchart

Flowchart of the algorithm or of the choice between variants; it doubles as a road map of Sections 2–5.

## 2. Mathematical Formulation

Present the governing equations in LaTeX, defining every symbol and dimension. Example:

$$
A(q^{-1}) y(k) = B(q^{-1}) u(k - n_k) + e(k)
$$

$$
y(k) = -a_1 y(k-1) - a_2 y(k-2) + b_0 u(k-1) + b_1 u(k-2) + e(k) = \varphi^\top(k)\theta + e(k)
$$

## 3. Cost Function / Design Criterion

Write the objective function, optimality condition, or pole-placement equation explicitly:

$$
J(\theta) = \frac{1}{2} \| Y - \Phi \theta \|_2^2 \quad \Longrightarrow \quad \hat{\theta} = (\Phi^\top \Phi)^{-1} \Phi^\top Y
$$

## 4. Step-by-Step Algorithm (From Scratch)

Number the steps (typically 3–5, each a `###` heading with one or two NumPy code cells) matching the equations above; small related operations share a step:

1. Experiment & model parameters (`na`, `nb`, `nk`, `Ts`).
2. Build the regression matrix $\Phi \in \mathbb{R}^{(N-n) \times (n_a + n_b)}$ and target vector $Y$.
3. Solve the normal equations (`np.linalg.lstsq` or Cholesky/QR) for $\hat{\theta}$.
4. Compute one-step-ahead and free-run predictions $\hat{y}(k)$.

## 5. Worked Simulation Example

Define a plant from `control_algorithms.plants` (or explicit coefficients), excite it with PRBS/steps using `utils.signals` with a fixed `np.random.default_rng(seed)`, run Section 4, and plot results with `utils.plotting` (true vs. estimated output, control action, prediction error).

## 6. Verification

Validate the from-scratch implementation in Python:
- Noise-free exact parameter recovery ($\|\hat{\theta} - \theta_{\text{true}}\|_\infty < 10^{-10}$), and/or
- Cross-check against an independent Python reference (`scipy.signal`, `control`, or analytical closed-form solution) reporting maximum absolute error.

## 7. Library Candidate

Specify the clean Python signature to extract into `src/control_algorithms/<family>.py` once Section 6 passes:

```python
def arx_least_squares(y: np.ndarray, u: np.ndarray, na: int, nb: int, nk: int = 1) -> np.ndarray: ...
```

## References

Academic papers and textbooks only (verified bibliographic data; no notes on the private source):

1. Ljung, L. (1999). *System Identification: Theory for the User* (2nd ed.). Prentice Hall.
2. Åström, K. J., & Wittenmark, B. (2011). *Computer-Controlled Systems: Theory and Design* (3rd ed.). Dover.
```

Adapt Sections 2–4 to each technique while preserving all headings:
- **PID**: discrete transfer function, closed-loop characteristic polynomial / IMC / Dahlin design equations, incremental velocity-form law $\Delta u(k)$.
- **DMC**: step-response coefficients $g_i$, Toeplitz dynamic matrix $G$, free response $f$, unconstrained/constrained gain $K = (G^\top Q G + \lambda I)^{-1} G^\top Q$.
- **Kalman**: state-space model, *a priori* prediction $(\hat{x}_{k|k-1}, P_{k|k-1})$ and *a posteriori* innovation update $(K_k, \hat{x}_{k|k}, P_{k|k})$.
- **LQR / MPC**: discrete algebraic Riccati iteration or state-space prediction matrices $(\Phi, F)$ and quadratic program / Hildreth's QP procedure (`QPhild`).

## Shared code and the library

Install the package in editable mode (`pip install -e ".[dev]"`) so notebooks, examples, and tests import `control_algorithms` directly without `sys.path` hacks.

`src/control_algorithms/utils/` holds reusable building blocks that are **not** the control/identification technique under study:

- `signals.py` — PRBS, step sequences, white/colored noise using `np.random.Generator`.
- `simulate.py` — discrete-time difference-equation (`A(q^{-1})y = B(q^{-1})u`) and state-space simulation loops, ZOH discretization helpers when needed for plant setup.
- `plotting.py` — consistent Matplotlib styling for output/reference tracking, control effort, poles/zeros, and residuals.
- `diagrams.py` — `new_canvas`, `node` (block, process, decision, terminal, io shapes) and `connect` (arrows with corner points and labels) for block diagrams and flowcharts.

Workflow per technique:
1. Build and verify the notebook in `notebooks/<family>/`.
2. Once Section 6 passes, extract the clean function/class into `src/control_algorithms/<family>.py`, add unit tests in `tests/test_<family>.py` (replicating the Section 6 checks), and optionally add a concise usage script in `examples/`.
3. Keep the expanded step-by-step code inside the notebook — never replace Section 4 of a notebook with a one-line call to the library.

## Language & Style

- Everything in English: filenames, identifiers, docstrings, Markdown explanations, plot labels, and commit messages.
- `snake_case` for modules, functions, and variables; `PascalCase` for classes; ASCII only (no accents in filenames or identifiers).
- Type hints on all functions in `src/` and `tests/`; NumPy docstrings stating array shapes.
- Translate legacy Portuguese names when porting (`minimos_quadrados` $\rightarrow$ `least_squares`, `plaquinha_mimo` $\rightarrow$ descriptive plant name in `plants.py`).

## Port order

1. `identification` — batch ARX least squares, recursive least squares (RLS / forgetting factor), extended RLS, subspace/state-space LS.
2. `pid` — discrete pole-cancellation PID, IMC-PID, Dahlin, optimal LQR-PID.
3. `dmc` — SISO and MIMO Dynamic Matrix Control.
4. `kalman` — linear discrete Kalman filter, steady-state Kalman, Extended Kalman Filter (EKF).
5. `lqr` — discrete LQR, LQG, 2-DOF state-space servo compensators.
6. `mpc` — state-space MPC (unconstrained and constrained with Hildreth's QP), UHPC; metaheuristic MPC (Cuckoo Search, PSO, Differential Evolution) after the analytical/QP baseline is in place.
7. `gpc`, `gmv`, `rst`, `fuzzy`.

## Git

- Repository root is `B:\projects\control-algorithms` (outside MEGA sync).
- Keep commits granular: one technique (executed notebook + `utils`/`plants` additions, and library + `pytest` once verified) per commit.
- Never commit an unexecuted notebook, out-of-order cell execution counts, or cells containing error tracebacks — always run the notebook cleanly end-to-end first.
- Ignore binary/archive artifacts (`*.pdf`, `*.rar`, `*.zip`, `*.mat`, `*.fig`, `*.m`).
- Keep the GitHub repository private if any unpublished experimental dataset is ever added later.
