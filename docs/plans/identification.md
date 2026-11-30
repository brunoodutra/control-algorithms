# Feature plan — `identification` (branch `feat/identification-claude`)

Port of every identification script in the read-only MATLAB source
(`alogirtimos_BRUNO`) into executed, verified notebooks, each graduated into
`src/control_algorithms/identification.py` with a pytest suite, following `AGENTS.md`.

## Execution model

| Phase | Who | Output | Commit |
|---|---|---|---|
| 0. Foundation | 1 agent (sequential) | `plants.py`, `utils/{signals,simulate,plotting}.py`, `tests/test_foundation.py` | `feat(core): ...` |
| 1. Notebooks | 9 agents (parallel) | one notebook each + draft library function + draft tests in `.drafts/<technique>/` | none (agents never commit) |
| 2. Graduation | 1 agent (sequential) | merge drafts into `identification.py` + `tests/test_identification.py`, `examples/identification_arx.py`, Status → `library` | one commit per technique: notebook + library + tests |

Rules for every agent:

- Work only inside `B:\projects\control-algorithms-claude`, using `.venv\Scripts\python.exe` from that folder.
- Read MATLAB only from the read-only source folder; never copy `.m` files.
- Never read another branch or worktree of this repository.
- Phase 1 agents do not edit `src/` or `tests/`; they report missing plants/helpers instead.
- Real data logs (`datalog.txt`, `data_ciruit_2x2_24.txt`, `.mat` drone logs) are **not** committed. Scenarios are reproduced on synthetic data from `plants.py` with `np.random.default_rng(seed)`.

## Parity table — MATLAB source → notebook

| MATLAB file(s) | Functionality to preserve | Notebook (`notebooks/identification/`) |
|---|---|---|
| `identificação/minimos_quadrados.m` | 2nd-order ARX batch LS, `dlsim` free-run vs data, `d2c` (ZOH) continuous model | `least_squares.ipynb` |
| `identificação/ARX.m` | generic order-`n` multi-signal regressor builder, LS fit, fitted output | `least_squares.ipynb` |
| `identificação/MQ_coelho.m`, `identi_com_prbs.m` | random-binary / PRBS / square-wave excitation design, LS with zero initial regressors | `least_squares.ipynb` (DAQ acquisition replaced by simulation) |
| `identificação/MQ_ident.m` (option 1) | two-input (MISO) 4th-order ARX, linear free-run simulation | `least_squares.ipynb` |
| `identificação/identification_mimo_arx.m`, `MIMO_2x2/identification_mimo_arx.m` | 2×2 MIMO ARX as per-output MISO LS, MIMO TF/SS model, step comparison | `least_squares.ipynb` (synthetic data from `plaquinha_mimo`) |
| `identificação/teste_FIR.m` | FIR model LS, worked numeric example | `least_squares.ipynb` (FIR as special case) |
| `identificação/minimos_quadrados_recursivo.m`, `MQR_ident.m` | RLS with forgetting factor λ, `P0 = 1000 I`, user-chosen orders `ny, nu, nu2`, parameter trajectories | `recursive_least_squares.ipynb` |
| `identificação/MQRE.m`, `teste_impulso.m` | extended RLS for ARMAX (`C(q⁻¹)` noise estimate via residuals), ARMAX simulation, pulse test | `extended_rls_armax.ipynb` |
| `identificação/narx/narx.m`, `MQ_ident.m` (option 3) | CSTR simulation, polynomial NARX regression, comparison with linear ARX | `polynomial_narx.ipynb` |
| `identificação/FOPDT_molekamp.m` | step info (tr, tp, ts, overshoot), ζ/ωn, FOPDT/SOPDT fitting (Smith / Mollenkamp) | `fopdt_step_response.ipynb` |
| `identificação/laguerre/lagd.m`, `lagdmodel.m` | discrete Laguerre network (A_l, L0), Laguerre-based model fitting | `laguerre_basis.ipynb` |
| `SS_mq/mq_nr_ee*.m`, `SS_mq/Untitled.m`, `MQR_SS/ident_MQR_SS*.m`, `MQR_SS/MQR_SS_WB*.m`, `MQR_SS/MQR_SS_AR_drone.m`, `MQR_SS/MQ_SS_drone.m`, `MQR_SS/Indentification_Anderson.m`, `plantas_processos/MQR_SS.m`, `ident_MQR_SS_master.m`, `plantas_processos/AIC_MQR_SS.m`, `SS_mq/kalman_stochastic_gain.m` | measured-state (output + finite-difference derivatives) LS for A, B, C; noise covariances W, V, Γ; Kalman gain; AIC/fit/R²/MSE order selection; SISO + MIMO (Wood–Berry) + drone (synthetic) | `state_space_least_squares.ipynb` |
| `identificação/ident_functions/moesp.m`, `SS_mq/blkhank.m` | block-Hankel matrices, LQ + SVD, ordinary MOESP A, B, C, D | `subspace_moesp.ipynb` |
| `SS_mq/estados.m`, `estados1..4.m` | past/future Hankel partition, LQ, oblique projection `R32 R22⁺`, SVD order choice, state sequence reconstruction (PO-MOESP / N4SID style) | `subspace_past_output.ipynb` |

### Deferred (not in this feature)

| MATLAB file(s) | Reason | Target |
|---|---|---|
| `identificação/daqduino_imput_output_data.m` | DAQ hardware acquisition | out of scope |
| `MQR_SS/GMV*.m`, `MQR_SS/SS_delta*.m` | GMV controller / incremental model | `notebooks/gmv` |
| `MQR_SS/Func.m`, `MQR_SS/cucko_search2.m` | metaheuristic observer tuning | after the MPC metaheuristic baseline |

## Plants required in `plants.py` (phase 0)

`RAJ.m`, `RAJG.m` (incl. `C(q⁻¹) = 1 − 0.7344 q⁻¹ + 0.3763 q⁻²`), `altitude_drone.m`,
`plaquinha_mimo.m` (variants 1–3; `plaquinha_minmo.m` = variant 1), `planta_WB.m` (Wood–Berry with delays),
`planta_shell.m`, `lacos_2dof.m`, `quanser_2dof.m`, `ball_and_bean_model.m`, `pendulo_invertido.m`,
the CSTR from `narx.m`, the continuous test plant from `FOPDT_molekamp.m`, the ARMAX pulse-test plant from `teste_impulso.m`.

## Acceptance criteria (also the comparison criteria)

1. Every parity-table row covered by a named section in the notebook.
2. `pytest --nbmake notebooks` and `pytest` pass in the worktree venv.
3. AGENTS.md structure: header table, summary, `## Contents` with working anchors, Sections 1–7 + References, one `###` per step in Sections 2/4/5/6.
4. Section 4 uses NumPy (+ `scipy.linalg` only); external references only in Section 6.
5. Section 6: noise-free exact recovery `< 1e-10` where applicable + independent cross-check with max abs error.
6. Graduated function in `identification.py` with type hints and NumPy docstrings; tests replicate Section 6.
