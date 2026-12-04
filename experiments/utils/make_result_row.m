function row = make_result_row(experiment, method, variant, data, opts, out)
%MAKE_RESULT_ROW Convert an algorithm output to the common raw-data schema.

row.experiment = string(experiment);
row.method = string(method);
row.variant = string(variant);
row.shape = shape_string(data.dimensions);
row.tensor_order = data.order;
row.true_rank = data.rank_true;
row.initial_rank = option_or(opts, 'initial_rank', NaN);
row.estimated_rank = output_or(out, 'estimated_rank', NaN);
row.snr_db = data.snr_db;
row.observation_ratio = data.observation_ratio;
row.seed = data.seed;
row.initialization_seed = option_or(opts, 'seed', NaN);
row.noise_type = string(data.noise_type);
row.prune_threshold = option_or(opts, 'prune_ratio', NaN);
row.onsager_mode = string(option_or(opts, 'onsager_mode', 'n/a'));
row.onsager_start_iter = option_or(opts, 'onsager_start_iter', NaN);
row.prior_variance = option_or(opts, 'prior_variance', NaN);
row.learn_rank = logical(option_or(opts, 'learn_rank', false));
row.learn_noise = logical(option_or(opts, 'learn_noise', false));
row.learn_prior = logical(option_or(opts, 'learn_prior', false));
row.oracle_rank = logical(option_or(opts, 'oracle_rank', false));
row.oracle_noise = logical(option_or(opts, 'oracle_noise', false));
row.status = string(output_or(out, 'status', 'ok'));
row.message = string(output_or(out, 'message', ''));
if row.status ~= "ok"
    row.estimated_rank = NaN;
end

if row.status == "ok" && ~isempty(output_or(out, 'tensor', []))
    metrics = evaluate_tensor_estimate(out.tensor, data);
elseif row.status == "ok" && ~isempty(output_or(out, 'factors', {}))
    estimated_tensor = cp_ramp_reconstruct(out.factors);
    metrics = evaluate_tensor_estimate(estimated_tensor, data);
else
    metrics.nrmse_full = NaN;
    metrics.nrmse_observed = NaN;
    metrics.nrmse_missing = NaN;
end

row.nrmse_full_db = linear_to_db(metrics.nrmse_full);
row.nrmse_observed_db = linear_to_db(metrics.nrmse_observed);
row.nrmse_missing_db = linear_to_db(metrics.nrmse_missing);
row.success = row.status == "ok" && isfinite(metrics.nrmse_full) ...
    && metrics.nrmse_full < 1;
if row.status == "ok" && ~isempty(output_or(out, 'factors', {}))
    row.factor_recovery_error = cp_factor_recovery_error( ...
        out.factors, data.tensor_factors);
else
    row.factor_recovery_error = NaN;
end
if row.status == "ok" && isfinite(row.estimated_rank)
    row.rank_exact = double(row.estimated_rank == data.rank_true);
else
    row.rank_exact = NaN;
end
row.noise_variance_true = data.noise_variance;
row.noise_variance_est = output_or(out, ...
    'estimated_noise_variance', NaN);
if ~isfinite(row.noise_variance_est)
    row.noise_variance_est = NaN;
end
row.noise_relative_error = abs(row.noise_variance_est ...
    - row.noise_variance_true) / max(row.noise_variance_true, eps);
row.prior_variance_est = output_or(out, ...
    'estimated_prior_variance', NaN);
if ~isfinite(row.prior_variance_est)
    row.prior_variance_est = NaN;
end
row.runtime_s = output_or(out, 'runtime', NaN);
row.algorithm_runtime_s = output_or(out, 'algorithm_runtime', NaN);
row.time_to_target_s = output_or(out, 'time_to_target', NaN);
row.target_nrmse_db = linear_to_db(option_or(opts, ...
    'target_nrmse', 1e-2));
row.iterations = output_or(out, 'iterations', NaN);
row.converged = logical(output_or(out, 'converged', false));
row.unfolding_mode = output_or(out, 'unfolding_mode', NaN);
row.sparse_mode_requested = output_or(out, ...
    'sparse_mode_requested', NaN);
row.sparse_mode = output_or(out, 'sparse_mode', NaN);
end

function value = option_or(options, field, fallback)
if isfield(options, field)
    value = options.(field);
else
    value = fallback;
end
end

function value = output_or(output, field, fallback)
if isfield(output, field)
    value = output.(field);
else
    value = fallback;
end
end
