# RC circuit board: logged experiments

These are open-loop experiments on an active second-order RC filter board. An Arduino acts as the DAQ: it writes the input as a filtered PWM voltage and reads the output through its ADC. The project notebook [`../rc_circuit_project.ipynb`](../rc_circuit_project.ipynb) uses these files.

| File | Logged | Samples | Input |
|---|---|---|---|
| `step_on_off_30s.txt` | 2015-10-26 | 3010 | 0 → 1 V at 0.1 s, off at 12.1 s, on at 18.1 s |
| `staircase_a.txt` | 2015-11-13 | 3610 | 0 → 1 → 2 → 1 → 2 → 0.5 → 1.5 V, 6 s per level |
| `staircase_b.txt` | 2015-11-13 | 3610 | 0 → 1 → 2 → 1 → 2 → 1.5 → 2.5 V |
| `staircase_c.txt` | 2015-11-13 | 3620 | 0 → 1 → 2 → 1 → 2 → 1.5 → 0.8 V |

All files have the same format: whitespace-separated columns `t  u  y`, with times in seconds and voltages in volts.

**Known defects.** The notebook checks each of these in Section 2.

- The **sampling period is 10 ms for every file**. The time stamps in the three staircase files step by 1 ms, which is wrong by a factor of ten, so rebuild time as `t = 0.01 * k`.
- The output is logged with a resolution of 10 mV.
- The measured output cannot go below 0 V. When a step down is large enough to make the linear response undershoot zero, the log shows a flat 0 V instead. This happens at the switch-off in `step_on_off_30s.txt` and at the 2 → 0.5 V step in `staircase_a.txt`.
