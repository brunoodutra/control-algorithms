# Pediatric propofol models (model set)

`foptd_models.csv` holds the 47 patient models published in Table I of:

van Heusden, K., Ansermino, J. M., Soltesz, K., Khosravi, S., West, N., & Dumont, G. A. (2013). Quantification of the variability in response to propofol administration in children. *IEEE Transactions on Biomedical Engineering*, 60(9), 2521–2529.

The values were typed in by hand from the published table. No clinical recordings are included; only the published model parameters are. The project notebook [`../propofol_anesthesia_project.ipynb`](../propofol_anesthesia_project.ipynb) uses this file.

| Column | Unit | Meaning |
|---|---|---|
| `patient` | — | Patient number in the table |
| `age_y` | years | Age |
| `weight_kg` | kg | Body weight |
| `height_cm` | cm | Height |
| `gender` | — | `M` or `F` |
| `e0` | WAV units | Awake (baseline) effect |
| `td_s` | s | Dead time $T_d$ |
| `k_per_min` | min⁻¹ | Pole $k$ of the first-order lag $k/(s + k)$ |
| `e50_ug_kg_min` | μg/kg/min | Hill function: linear effect at half the maximum effect |
| `gamma` | — | Hill function: steepness |

Model: $E_{LTI} = \frac{k}{s+k} e^{-T_d s} u$, $E = E_0 - E_0 E_{LTI}^\gamma / (E_{50}^\gamma + E_{LTI}^\gamma)$, and the monitor $\text{WAV} = E/(8s + 1)^2$, with $u$ in μg/kg/min.

**Notes.**

- Some demographic fields are blank where the table gives no value (patients 9 and 11). The model parameters are complete.
- Patient 39 has $k = 0$, a pure integrator, and is excluded from the notebook's model set.
- Transcription check: the infusion that holds WAV = 50, $u_{50} = E_{50}((E_0 - 50)/50)^{1/\gamma}$, has median 250 μg/kg/min for ages 6–10 and 242 for ages 11–16. That is the same order of magnitude as the maintenance doses measured in the 2019 clinical study by the same group. A misread value would show up as an outlier in that check.
