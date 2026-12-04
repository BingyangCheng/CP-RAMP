# CP-RAMP

MATLAB code for **Rank-Adaptive Bayesian Tensor Decomposition via Row-Wise Approximate Message Passing** (AAAI 2027). CP-RAMP estimates CP factors, effective rank, and noise variance from noisy, partially observed tensors.

## Quick start

Open the repository root in MATLAB R2024b and run the example.

```matlab
setup_cp_ramp;
result = demo_completion();
```

The example generates a noisy rank-3 tensor and reports reconstruction error on unobserved entries. It runs with base MATLAB.

## Fit your own tensor

| Function | Input |
| --- | --- |
| `run_cp_ramp_sparse_observed(data, options)` | Tensor dimensions, a vector of observed values, and one vector of 1-based coordinates per mode. |
| `run_cp_ramp_masked(Y, mask, options)` | Dense real-valued array with zeros at unobserved entries and a logical observation mask of the same size. |
| `run_cp_ramp_complete(Y, options)` | Fully observed, real-valued array. |

```matlab
data.dimensions = size(Y);
observed = find(mask);
data.observed_subscripts = cell(1, ndims(Y));
[data.observed_subscripts{:}] = ind2sub(size(Y), observed);
data.observed_values = Y(observed);

options = struct('initial_rank', 10, 'seed', 1, 'materialize_output', false);
result = run_cp_ramp_sparse_observed(data, options);
```

In coordinate form, each observed position should appear once. An observed value of zero is valid. `result.factors` holds one factor matrix per mode and `result.estimated_noise_variance` is in the input units. Use `cp_ramp_reconstruct(result.factors)` to materialize the reconstruction later. Set `return_factor_covariances` in the coordinate-list solver to retrieve posterior row covariance blocks.

By default, the solvers fit rank, noise variance, and prior precision. The complete solver defaults to the full Onsager reaction. The masked and coordinate-list solvers default to diagonal reactions. Check `result.status` and `result.message` for numerical failures, and `result.converged` for the stopping criterion.

## Experiments and data

Experiment scripts are in `experiments/`. [Optional baseline dependencies](experiments/README.md) · [Dataset setup](data/README.md) · [Reference results](experiments/reference/README.md)
