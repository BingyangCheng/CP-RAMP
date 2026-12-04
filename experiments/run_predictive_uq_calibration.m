function [raw_table, summary_table] = ...
        run_predictive_uq_calibration(profile, output_dir, seed_set)
%RUN_PREDICTIVE_UQ_CALIBRATION Missing-entry predictive calibration.

% Intervals target independent noisy observations at entries excluded from
% inference. Posterior means, factor covariances, and noise variance are all
% evaluated in the physical units of the generated tensor.

if nargin < 1
    profile = 'smoke';
end
if nargin < 3
    seed_set = 'paper';
end
profile = validatestring(profile, {'smoke', 'production'});
seed_set = validatestring(seed_set, {'paper', 'original'});
cfg = predictive_uq_config(profile);
cfg.seed_set = seed_set;
if strcmp(profile, 'production') && strcmp(seed_set, 'original')
    cfg.seeds = 1:10;
end
paths = setup_experiments();
if nargin < 2 || isempty(output_dir)
    directory = 'predictive_uq_calibration';
    if strcmp(seed_set, 'original')
        directory = 'predictive_uq_calibration_original_seeds';
    end
    output_dir = fullfile(paths.experiments, 'results', profile, directory);
end
configure_benchmark_environment(cfg, output_dir);

rows = load_checkpoint(output_dir, cfg);
for snr_db = cfg.snr_db
    for seed = cfg.seeds
        if has_checkpoint_result(rows, snr_db, seed)
            continue;
        end

        data = failed_data(cfg, snr_db, seed);
        opts = sparse_options(cfg, data, seed);
        metrics = empty_uq_metrics();
        try
            data = make_synthetic_cp_observations(cfg.shape, cfg.rank, ...
                snr_db, cfg.observation_ratio, seed, 'gaussian');
            opts = sparse_options(cfg, data, seed);
            out = run_cp_ramp_sparse_observed(data, opts);
            if string(out.status) == "ok"
                metrics = evaluate_predictive_uq(data, out, cfg, seed);
            end
        catch exception
            if ~exist('out', 'var')
                out = empty_algorithm_output('failed', '');
            end
            out.status = "failed";
            out.message = exception_message(exception);
        end

        rows = append_struct(rows, make_uq_row(data, opts, out, metrics));
        write_checkpoint(rows, output_dir, cfg);
        clear out;
    end
end
validate_complete_checkpoint(rows, cfg);

[raw_table, summary_table] = write_results(rows, output_dir, cfg);
write_semantics_metadata(output_dir, cfg);
end

function cfg = predictive_uq_config(profile)
cfg.profile = profile;
cfg.rank = 5;
cfg.initial_rank = 20;
cfg.observation_ratio = 0.20;
cfg.prune_ratio = 0.10;
cfg.prune_start_iter = 2;
cfg.prune_metric = 'sum';
cfg.onsager_mode = 'diagonal_self_averaged';
cfg.onsager_start_iter = 5;
cfg.noise_floor = 1e-6;
cfg.target_nrmse = 0.1;
cfg.algorithm_seed_offset = 100000;
cfg.holdout_noise_seed_offset = 200000;
cfg.thread_count = 1;
cfg.predictive_variance_floor = 1e-12;
if strcmp(profile, 'smoke')
    cfg.shape = [7, 8, 9];
    cfg.rank = 2;
    cfg.initial_rank = 4;
    cfg.observation_ratio = 0.40;
    cfg.snr_db = [0, 10];
    cfg.seeds = 1:2;
    cfg.max_iters = 20;
    cfg.min_iters = 3;
    cfg.chunk_size = 73;
else
    cfg.shape = [40, 40, 40];
    cfg.snr_db = [0, 5, 10, 20];
    cfg.seeds = [1:7, 9:11];
    cfg.max_iters = 1000;
    cfg.min_iters = 5;
    cfg.chunk_size = 8192;
end
cfg.tol_sq = 1e-8;
end

function opts = sparse_options(cfg, data, seed)
opts.initial_rank = cfg.initial_rank;
opts.max_iters = cfg.max_iters;
opts.min_iters = cfg.min_iters;
opts.tol_sq = cfg.tol_sq;
opts.seed = cfg.algorithm_seed_offset + seed;
opts.learn_rank = true;
opts.learn_noise = true;
opts.learn_prior = true;
opts.prior_variance = 1;
opts.prune_ratio = cfg.prune_ratio;
opts.prune_start_iter = cfg.prune_start_iter;
opts.prune_metric = cfg.prune_metric;
opts.onsager_mode = cfg.onsager_mode;
opts.onsager_start_iter = cfg.onsager_start_iter;
opts.noise_floor = cfg.noise_floor;
opts.target_nrmse = cfg.target_nrmse;
opts.truth_factors = data.tensor_factors;
opts.normalize_data = true;
opts.rescale_initialization = true;
opts.materialize_output = false;
opts.materialize_each_iteration = false;
opts.return_factor_covariances = true;
opts.track_workspace_memory = false;
opts.case_name = 'synthetic_predictive_uq';
opts.oracle_rank = false;
opts.oracle_noise = false;
opts.holdout_noise_seed = cfg.holdout_noise_seed_offset + seed;
opts.chunk_size = cfg.chunk_size;
opts.verbose = false;
end

function metrics = evaluate_predictive_uq(data, out, cfg, seed)
assert(string(out.factor_covariance_units) == "physical", ...
    'CP-RAMP factor covariances must be returned in physical units.');
assert(isfinite(out.estimated_noise_variance) ...
    && out.estimated_noise_variance > 0, ...
    'The learned physical-unit noise variance is invalid.');

factors = out.factors;
covariances = out.factor_covariances;
order = numel(data.dimensions);
rank_value = out.estimated_rank;
assert(numel(factors) == order && numel(covariances) == order, ...
    'Incomplete factor posterior returned by CP-RAMP.');
for mode = 1:order
    assert(isequal(size(factors{mode}), ...
        [data.dimensions(mode), rank_value]), ...
        'Factor-mean dimensions do not match the inferred rank.');
    assert(size(covariances{mode}, 1) == rank_value ...
        && size(covariances{mode}, 2) == rank_value ...
        && size(covariances{mode}, 3) == data.dimensions(mode), ...
        'Factor-covariance dimensions do not match the inferred rank.');
end

n_entries = prod(data.dimensions);
is_observed = false(n_entries, 1);
is_observed(data.observed_indices) = true;
missing_indices = find(~is_observed);
n_missing = numel(missing_indices);
assert(n_missing > 0, 'Predictive calibration requires missing entries.');

noise_stream = RandStream('mt19937ar', 'Seed', ...
    cfg.holdout_noise_seed_offset + seed);
z90 = 1.6448536269514722;
z95 = 1.959963984540054;
coverage90_count = 0;
coverage95_count = 0;
clamp_count = 0;
width90_sum = 0;
width95_sum = 0;
nll_sum = 0;
latent_error_sum_sq = 0;
latent_truth_sum_sq = 0;
latent_variance_sum = 0;
predictive_variance_sum = 0;

for chunk_start = 1:cfg.chunk_size:n_missing
    chunk_stop = min(chunk_start + cfg.chunk_size - 1, n_missing);
    linear_indices = missing_indices(chunk_start:chunk_stop);
    n_chunk = numel(linear_indices);
    subscripts = cell(order, 1);
    [subscripts{:}] = ind2sub(data.dimensions, linear_indices);

    posterior_mean = ones(n_chunk, rank_value);
    posterior_second_moment = ones(n_chunk, rank_value^2);
    truth_components = ones(n_chunk, data.rank_true);
    for mode = 1:order
        mode_rows = subscripts{mode};
        factor_rows = factors{mode}(mode_rows, :);
        posterior_mean = posterior_mean .* factor_rows;
        covariance_rows = reshape( ...
            covariances{mode}(:, :, mode_rows), rank_value^2, []).';
        posterior_second_moment = posterior_second_moment .* ( ...
            covariance_rows ...
            + cp_ramp_khatri_rao({factor_rows.', factor_rows.'}).');
        truth_components = truth_components .* ...
            data.tensor_factors{mode}(mode_rows, :);
    end

    predicted_mean = sum(posterior_mean, 2);
    predicted_second_moment = sum(posterior_second_moment, 2);
    if chunk_start == 1
        validate_vectorized_moments(predicted_mean, ...
            predicted_second_moment, subscripts, factors, covariances);
    end
    latent_truth = sum(truth_components, 2);
    raw_latent_variance = real(predicted_second_moment ...
        - predicted_mean.^2);
    latent_variance = max(raw_latent_variance, 0);
    raw_predictive_variance = latent_variance ...
        + out.estimated_noise_variance;
    clamp_mask = raw_latent_variance < 0 ...
        | raw_predictive_variance < cfg.predictive_variance_floor;
    predictive_variance = max(raw_predictive_variance, ...
        cfg.predictive_variance_floor);
    assert(all(isfinite(predicted_mean)) ...
        && all(isfinite(predictive_variance)) ...
        && all(predictive_variance > 0), ...
        'Non-finite predictive moment encountered.');

    missing_noise = sqrt(data.noise_variance) ...
        * randn(noise_stream, n_chunk, 1);
    predictive_target = latent_truth + missing_noise;
    predictive_error = predictive_target - predicted_mean;
    predictive_std = sqrt(predictive_variance);

    coverage90_count = coverage90_count ...
        + nnz(abs(predictive_error) <= z90 * predictive_std);
    coverage95_count = coverage95_count ...
        + nnz(abs(predictive_error) <= z95 * predictive_std);
    clamp_count = clamp_count + nnz(clamp_mask);
    width90_sum = width90_sum + sum(2 * z90 * predictive_std);
    width95_sum = width95_sum + sum(2 * z95 * predictive_std);
    nll_sum = nll_sum + sum(0.5 * (log(2 * pi ...
        * predictive_variance) ...
        + predictive_error.^2 ./ predictive_variance));
    latent_error_sum_sq = latent_error_sum_sq ...
        + sum((predicted_mean - latent_truth).^2);
    latent_truth_sum_sq = latent_truth_sum_sq + sum(latent_truth.^2);
    latent_variance_sum = latent_variance_sum + sum(latent_variance);
    predictive_variance_sum = predictive_variance_sum ...
        + sum(predictive_variance);
end

metrics.n_missing = n_missing;
metrics.coverage_90 = coverage90_count / n_missing;
metrics.coverage_95 = coverage95_count / n_missing;
metrics.coverage_error_90 = abs(metrics.coverage_90 - 0.90);
metrics.coverage_error_95 = abs(metrics.coverage_95 - 0.95);
metrics.interval_width_90 = width90_sum / n_missing;
metrics.interval_width_95 = width95_sum / n_missing;
metrics.gaussian_nll = nll_sum / n_missing;
metrics.variance_clamp_fraction = clamp_count / n_missing;
metrics.missing_latent_nrmse = sqrt(latent_error_sum_sq ...
    / max(latent_truth_sum_sq, eps));
metrics.mean_latent_variance = latent_variance_sum / n_missing;
metrics.mean_predictive_variance = predictive_variance_sum / n_missing;
end

function validate_vectorized_moments(predicted_mean, predicted_m2, ...
        subscripts, factors, covariances)
rank_value = size(factors{1}, 2);
n_checked = min(3, numel(predicted_mean));
for entry_idx = 1:n_checked
    reference_mean = 0;
    reference_m2 = 0;
    for component_r = 1:rank_value
        component_mean = 1;
        for mode = 1:numel(factors)
            row = subscripts{mode}(entry_idx);
            component_mean = component_mean ...
                * factors{mode}(row, component_r);
        end
        reference_mean = reference_mean + component_mean;
        for component_s = 1:rank_value
            component_m2 = 1;
            for mode = 1:numel(factors)
                row = subscripts{mode}(entry_idx);
                component_m2 = component_m2 * ( ...
                    factors{mode}(row, component_r) ...
                    * factors{mode}(row, component_s) ...
                    + covariances{mode}( ...
                    component_r, component_s, row));
            end
            reference_m2 = reference_m2 + component_m2;
        end
    end
    mean_tolerance = 1e-10 * max(1, abs(reference_mean));
    m2_tolerance = 1e-10 * max(1, abs(reference_m2));
    assert(abs(predicted_mean(entry_idx) - reference_mean) ...
        <= mean_tolerance, ...
        'Vectorized predictive mean does not match scalar evaluation.');
    assert(abs(predicted_m2(entry_idx) - reference_m2) ...
        <= m2_tolerance, ...
        ['Vectorized predictive second moment does not match scalar ', ...
        'evaluation.']);
end
end

function row = make_uq_row(data, opts, out, metrics)
row.experiment = "predictive_uq_calibration";
row.method = "CP-RAMP";
row.variant = "adaptive";
row.shape = shape_string(data.dimensions);
row.tensor_order = data.order;
row.true_rank = data.rank_true;
row.initial_rank = opts.initial_rank;
row.estimated_rank = output_or(out, 'estimated_rank', NaN);
row.rank_error_abs = abs(row.estimated_rank - row.true_rank);
row.snr_db = data.snr_db;
row.observation_ratio = data.observation_ratio;
row.seed = data.seed;
row.initialization_seed = opts.seed;
row.holdout_noise_seed = opts.holdout_noise_seed;
row.noise_type = string(data.noise_type);
row.status = string(output_or(out, 'status', 'failed'));
row.message = string(output_or(out, 'message', ''));
row.n_missing = metrics.n_missing;
row.coverage_90 = metrics.coverage_90;
row.coverage_95 = metrics.coverage_95;
row.coverage_error_90 = metrics.coverage_error_90;
row.coverage_error_95 = metrics.coverage_error_95;
row.interval_width_90 = metrics.interval_width_90;
row.interval_width_95 = metrics.interval_width_95;
row.gaussian_nll = metrics.gaussian_nll;
row.variance_clamp_fraction = metrics.variance_clamp_fraction;
row.missing_latent_nrmse_db = linear_to_db( ...
    metrics.missing_latent_nrmse);
row.mean_latent_variance = metrics.mean_latent_variance;
row.mean_predictive_variance = metrics.mean_predictive_variance;
row.noise_variance_true = data.noise_variance;
row.noise_variance_est = output_or(out, ...
    'estimated_noise_variance', NaN);
row.noise_relative_error = abs(row.noise_variance_est ...
    - row.noise_variance_true) / max(row.noise_variance_true, eps);
row.noise_variance_ratio = row.noise_variance_est ...
    / max(row.noise_variance_true, eps);
row.rank_exact = double(row.status == "ok" ...
    && row.estimated_rank == row.true_rank);
row.runtime_s = output_or(out, 'runtime', NaN);
row.algorithm_runtime_s = output_or(out, 'algorithm_runtime', NaN);
row.iterations = output_or(out, 'iterations', NaN);
row.converged = logical(output_or(out, 'converged', false));
row.failure = double(row.status ~= "ok");
row.diverged = double(row.status ~= "ok" ...
    || ~isfinite(metrics.missing_latent_nrmse) ...
    || metrics.missing_latent_nrmse >= 1);
row.success = double(row.status == "ok" && row.diverged == 0);
row.data_scale = output_or(out, 'data_scale', NaN);
row.factor_covariance_units = string(output_or(out, ...
    'factor_covariance_units', ''));
row.chunk_size = opts.chunk_size;
end

function metrics = empty_uq_metrics()
metrics.n_missing = NaN;
metrics.coverage_90 = NaN;
metrics.coverage_95 = NaN;
metrics.coverage_error_90 = NaN;
metrics.coverage_error_95 = NaN;
metrics.interval_width_90 = NaN;
metrics.interval_width_95 = NaN;
metrics.gaussian_nll = NaN;
metrics.variance_clamp_fraction = NaN;
metrics.missing_latent_nrmse = NaN;
metrics.mean_latent_variance = NaN;
metrics.mean_predictive_variance = NaN;
end

function data = failed_data(cfg, snr_db, seed)
data.dimensions = cfg.shape;
data.order = numel(cfg.shape);
data.rank_true = cfg.rank;
data.snr_db = snr_db;
data.observation_ratio = cfg.observation_ratio;
data.seed = seed;
data.noise_type = 'gaussian';
data.noise_variance = NaN;
data.tensor_factors = {};
data.observed_indices = [];
end

function rows = load_checkpoint(output_dir, cfg)
rows = struct([]);
checkpoint_path = fullfile(output_dir, 'checkpoint.mat');
if ~isfile(checkpoint_path)
    return;
end
checkpoint = load(checkpoint_path, 'rows', 'checkpoint_config');
assert(isfield(checkpoint, 'rows') ...
    && isfield(checkpoint, 'checkpoint_config'), ...
    'Predictive-UQ checkpoint is incomplete: %s', checkpoint_path);
assert(isequaln(checkpoint.checkpoint_config, cfg), ...
    ['Predictive-UQ checkpoint configuration changed. Move the stale ', ...
    'checkpoint before rerunning: %s'], checkpoint_path);
rows = checkpoint.rows;
validate_checkpoint_subset(rows, cfg, checkpoint_path);
end

function write_checkpoint(rows, output_dir, cfg)
checkpoint_config = cfg;
checkpoint_path = fullfile(output_dir, 'checkpoint.mat');
temporary_path = [tempname(output_dir), '.mat'];
save(temporary_path, 'rows', 'checkpoint_config', '-v7.3');
[moved, message] = movefile(temporary_path, checkpoint_path, 'f');
assert(moved, 'Could not update predictive-UQ checkpoint: %s', message);
end

function present = has_checkpoint_result(rows, snr_db, seed)
present = any(result_keys(rows) == make_result_key(snr_db, seed));
end

function validate_complete_checkpoint(rows, cfg)
validate_checkpoint_subset(rows, cfg, 'completed predictive-UQ run');
actual = result_keys(rows);
expected = expected_keys(cfg);
assert(numel(actual) == numel(expected) ...
    && isequal(sort(actual), sort(expected)), ...
    'Predictive-UQ run is incomplete after checkpoint recovery.');
end

function validate_checkpoint_subset(rows, cfg, source)
actual = result_keys(rows);
assert(numel(unique(actual)) == numel(actual), ...
    'Duplicate predictive-UQ trial in checkpoint: %s', source);
assert(all(ismember(actual, expected_keys(cfg))), ...
    'Checkpoint contains a trial outside the current UQ scan: %s', source);
end

function keys = expected_keys(cfg)
keys = strings(numel(cfg.snr_db) * numel(cfg.seeds), 1);
key_idx = 0;
for snr_db = cfg.snr_db
    for seed = cfg.seeds
        key_idx = key_idx + 1;
        keys(key_idx) = make_result_key(snr_db, seed);
    end
end
end

function keys = result_keys(rows)
keys = strings(numel(rows), 1);
for row_idx = 1:numel(rows)
    keys(row_idx) = make_result_key(rows(row_idx).snr_db, ...
        rows(row_idx).seed);
end
end

function key = make_result_key(snr_db, seed)
key = compose('%.17g|%d', snr_db, seed);
end

function [raw_table, summary_table] = write_results(rows, output_dir, cfg)
raw_table = struct2table(rows);
writetable(raw_table, fullfile(output_dir, ...
    'predictive_uq_calibration_raw.csv'));
metrics = {'coverage_90', 'coverage_95', 'coverage_error_90', ...
    'coverage_error_95', 'interval_width_90', 'interval_width_95', ...
    'gaussian_nll', 'variance_clamp_fraction', ...
    'missing_latent_nrmse_db', 'mean_latent_variance', ...
    'mean_predictive_variance', 'estimated_rank', 'rank_error_abs', ...
    'rank_exact', 'noise_variance_est', 'noise_relative_error', ...
    'noise_variance_ratio', 'runtime_s', 'algorithm_runtime_s', ...
    'iterations', 'converged', 'success', 'failure', 'diverged'};
summary_table = groupsummary(raw_table, {'snr_db'}, {'mean', 'std'}, ...
    metrics);
writetable(summary_table, fullfile(output_dir, ...
    'predictive_uq_calibration_summary.csv'));
metadata = make_metadata(cfg);
save(fullfile(output_dir, 'predictive_uq_calibration_results.mat'), ...
    'raw_table', 'summary_table', 'metadata', '-v7.3');
end

function metadata = make_metadata(cfg)
metadata = cfg;
metadata.target = ...
    'independent noisy observations at entries missing during inference';
metadata.predictive_variance = ...
    'posterior latent variance plus learned noise variance';
metadata.posterior_units = 'physical tensor units';
metadata.first_mode_covariance_rescaling = 'dscale^2';
metadata.evaluation = 'chunked over every missing entry';
metadata.aggregation = ...
    'trial-level metrics summarized across seeds at each SNR';
metadata.checkpoint_granularity = 'one SNR/seed trial';
end

function write_semantics_metadata(output_dir, cfg)
file_id = fopen(fullfile(output_dir, 'experiment_semantics.txt'), 'w');
assert(file_id >= 0, 'Could not create predictive-UQ metadata.');
cleanup = onCleanup(@() fclose(file_id));
fprintf(file_id, 'target = independent noisy missing-entry observation\n');
fprintf(file_id, ['predictive_variance = posterior latent variance ', ...
    '+ learned noise variance\n']);
fprintf(file_id, 'posterior_units = physical tensor units\n');
fprintf(file_id, 'first_mode_covariance_rescaling = dscale^2\n');
fprintf(file_id, 'predictive_variance_floor = %.17g\n', ...
    cfg.predictive_variance_floor);
fprintf(file_id, ['variance_clamp_fraction counts raw negative latent ', ...
    'variances or predictive variances below the floor\n']);
fprintf(file_id, 'evaluation = chunked over every missing entry\n');
fprintf(file_id, 'chunk_size = %d\n', cfg.chunk_size);
fprintf(file_id, ['aggregation = compute each trial first, then mean/std ', ...
    'across seeds at fixed SNR\n']);
fprintf(file_id, 'checkpoint_granularity = one SNR/seed trial\n');
fprintf(file_id, 'materialize_output = false\n');
end

function message = exception_message(exception)
if isempty(exception.identifier)
    message = exception.message;
else
    message = sprintf('%s: %s', exception.identifier, exception.message);
end
end

function value = output_or(output, field, fallback)
if isfield(output, field)
    value = output.(field);
else
    value = fallback;
end
end
