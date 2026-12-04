# Reference results

These results were generated with the `production` settings in MATLAB R2024b Update 3 on Apple silicon with one computation thread and checked against the paper's archived results.

| Reference CSV | Experiment | Included trials |
| --- | --- | --- |
| [Complete observation](full_observed_cp_ramp.csv) | `run_full_observed_benchmark` | Adaptive CP-RAMP at all four cubic sizes, ten trials per size. |
| [Onsager ablation](onsager_ablation_cp_ramp.csv) | `run_onsager_ablation_extended` | Off, diagonal, and full reactions on 60 × 60 × 60 tensors at observation ratio 0.3, ten paired trials. |

Match rows in the experiment's raw CSV by `shape`, `variant`, and `seed`. Check that `estimated_rank` and `iterations` agree exactly. For numerical comparison, use an absolute tolerance of `1e-6` dB for `nrmse_full_db` and a relative tolerance of `1e-6` for `noise_variance_est`. Wall-clock time varies with hardware and runtime settings.
