# Experiments

From the repository root, initialize the MATLAB paths for the experiment scripts.

```matlab
addpath('experiments');
setup_experiments;
```

Most scripts accept a small `smoke` configuration and a larger `production` configuration. Outputs are written under `experiments/results/`.

## Optional baseline dependencies

Set the environment variables before running `setup_experiments`, or use the default paths below. Setup uses Tensor Toolbox already on the MATLAB path or the copy associated with an installed baseline. `TENSOR_TOOLBOX_ROOT` overrides that resolution.

| Dependency | Environment variable | Default path |
| --- | --- | --- |
| FBCP with `Algorithms/BCPF_TC.m`. [Upstream FBCP](https://github.com/qbzhao/BCPF) | `FBCP_ROOT` | `third_party/BCPF` |
| PCPD-GH with `Algorithms/BCPF_ghd.m`. [Upstream PCPD-GH](https://github.com/leicheng-tensor/pcpd_gh) | `PCPD_GH_ROOT` | `third_party/pcpd_gh` |
| Tensor Toolbox for FBCP and PCPD-GH. [Tensor Toolbox](https://www.tensortoolbox.org/) | `TENSOR_TOOLBOX_ROOT` | `third_party/tensor_toolbox` |
| GAMPmatlab with `setup_MC.m` and the EM-BiG-AMP matrix-completion code. [GAMPmatlab](https://sourceforge.net/projects/gampmatlab/) | `BIGAMP_ROOT` | `third_party/GAMP` |
| Bayes-AMP reference `AMP_TCA.py` exporting `Gauss_Prior` and `TCA`. [Kadmon and Ganguli, 2018](https://proceedings.neurips.cc/paper/2018/hash/b3848d61bbbc6207c6668a8a9e2730ed-Abstract.html) | `BAYES_AMP_ROOT` | `third_party/bayes_amp` |

Bayes-AMP also requires Python with NumPy. Install it using `python3 -m pip install -r experiments/adapters/requirements.txt`. Use `CP_RAMP_PYTHON` to select the interpreter. For sparse BiG-AMP, GAMPmatlab needs a loadable platform-specific `sparseMult2` MEX. The process memory benchmark uses BSD `time` on macOS or GNU `time` on Linux.

The public FBCP implementation supports final reconstruction metrics and total runtime. FBCP time-to-error statistics use the instrumented implementation's per-iteration NRMSE and timing records.
