function row = make_sparse_validation_row(experiment, method, variant, ...
        data, opts, out)
%MAKE_SPARSE_VALIDATION_ROW Common row for coordinate-list experiments.

row.experiment = string(experiment);
row.method = string(method);
row.variant = string(variant);
row.case_name = string(option_or(opts, 'case_name', ''));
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
row.prune_metric = string(option_or(opts, 'prune_metric', 'n/a'));
row.prune_start_iter = option_or(opts, 'prune_start_iter', NaN);
row.onsager_mode = string(option_or(opts, 'onsager_mode', 'n/a'));
row.onsager_start_iter = option_or(opts, 'onsager_start_iter', NaN);
row.prior_variance = option_or(opts, 'prior_variance', NaN);
row.learn_rank = logical(option_or(opts, 'learn_rank', false));
row.learn_noise = logical(option_or(opts, 'learn_noise', false));
row.learn_prior = logical(option_or(opts, 'learn_prior', false));
row.oracle_rank = logical(option_or(opts, 'oracle_rank', false));
row.oracle_noise = logical(option_or(opts, 'oracle_noise', false));
row.materialize_each_iteration = logical(output_or(out, ...
    'materialize_each_iteration', false));
row.materialize_output = logical(output_or(out, ...
    'materialize_output', true));
row.status = string(output_or(out, 'status', 'ok'));
row.message = string(output_or(out, 'message', ''));

if row.status == "ok" && ~isempty(output_or(out, 'factors', {}))
    metrics = evaluate_sparse_cp_estimate(out.factors, data);
    row.factor_recovery_error = cp_factor_recovery_error( ...
        out.factors, data.tensor_factors);
elseif row.status == "ok" && ~isempty(output_or(out, 'tensor', []))
    metrics = evaluate_sparse_tensor_estimate(out.tensor, data);
    row.factor_recovery_error = NaN;
else
    metrics.nrmse_full = NaN;
    metrics.nrmse_observed = NaN;
    metrics.nrmse_missing = NaN;
    row.factor_recovery_error = NaN;
end
if row.status == "ok" && ~isfinite(metrics.nrmse_full)
    row.status = "failed";
    row.message = append_message(row.message, ...
        "Non-finite entrywise reconstruction metric.");
end
row.nrmse_full_db = linear_to_db(metrics.nrmse_full);
row.nrmse_observed_db = linear_to_db(metrics.nrmse_observed);
row.nrmse_missing_db = linear_to_db(metrics.nrmse_missing);
row.success_threshold_db = option_or(opts, 'success_threshold_db', -10);
row.success = row.status == "ok" && isfinite(metrics.nrmse_full) ...
    && row.nrmse_full_db <= row.success_threshold_db;
row.failure = double(row.status ~= "ok");
row.diverged = double(row.status ~= "ok" ...
    || ~isfinite(metrics.nrmse_full) || metrics.nrmse_full >= 1);
row.rank_exact = double(row.status == "ok" ...
    && row.estimated_rank == data.rank_true);
row.premature_pruning = NaN;
if row.status == "ok" && isfield(out, 'active_rank_history')
    row.premature_pruning = double(any(out.active_rank_history ...
        < data.rank_true));
end
row.noise_variance_true = data.noise_variance;
row.noise_variance_est = output_or(out, ...
    'estimated_noise_variance', NaN);
row.noise_relative_error = abs(row.noise_variance_est ...
    - row.noise_variance_true) / max(row.noise_variance_true, eps);
row.prior_variance_est = output_or(out, ...
    'estimated_prior_variance', NaN);
row.runtime_s = output_or(out, 'runtime', NaN);
row.algorithm_runtime_s = output_or(out, 'algorithm_runtime', NaN);
row.time_to_target_s = output_or(out, 'time_to_target', NaN);
row.target_nrmse_db = linear_to_db(option_or(opts, ...
    'target_nrmse', 1e-2));
row.iterations = output_or(out, 'iterations', NaN);
row.converged = logical(output_or(out, 'converged', false));
row.peak_workspace_mb = output_or(out, 'peak_workspace_bytes', NaN) ...
    / 1024^2;
row.unfolding_mode = output_or(out, 'unfolding_mode', NaN);
row.sparse_mode_requested = output_or(out, ...
    'sparse_mode_requested', NaN);
row.sparse_mode = output_or(out, 'sparse_mode', NaN);
row.q0 = option_or(opts, 'q0', NaN);
end

function metrics = evaluate_sparse_cp_estimate(estimated_factors, data)
entrywise = cp_entrywise_error_metrics(estimated_factors, ...
    data.tensor_factors, data.observed_indices);
metrics.nrmse_full = entrywise.nrmse_full;
metrics.nrmse_observed = entrywise.nrmse_observed;
metrics.nrmse_missing = entrywise.nrmse_missing;
end

function metrics = evaluate_sparse_tensor_estimate(estimated_tensor, data)
truth_tensor = data.clean;
residual = estimated_tensor(:) - truth_tensor(:);
truth_values = truth_tensor(:);
observed_mask = false(numel(truth_values), 1);
observed_mask(data.observed_indices) = true;
metrics.nrmse_full = relative_error(sum(residual.^2), ...
    sum(truth_values.^2));
metrics.nrmse_observed = relative_error( ...
    sum(residual(observed_mask).^2), ...
    sum(truth_values(observed_mask).^2));
metrics.nrmse_missing = relative_error( ...
    sum(residual(~observed_mask).^2), ...
    sum(truth_values(~observed_mask).^2));
end

function value = relative_error(error_sq, truth_sq)
if ~isfinite(error_sq) || ~isfinite(truth_sq) || truth_sq <= 0
    value = NaN;
else
    value = sqrt(error_sq / truth_sq);
end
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

function message = append_message(message, suffix)
if strlength(message) == 0
    message = suffix;
else
    message = message + " " + suffix;
end
end
