function [raw_table, summary_table] = run_state_evolution_size_scaling(profile)
%RUN_STATE_EVOLUTION_SIZE_SCALING Empirical CP-RAMP versus formal SE.
if nargin < 1
    profile = 'smoke';
end
profile = validatestring(profile, {'smoke', 'production'});
cfg = se_scaling_config(profile);
paths = setup_experiments();
output_dir = fullfile(paths.experiments, 'results', profile, ...
    'state_evolution_size_scaling');
configure_benchmark_environment(struct( ...
    'profile', profile, 'algorithm_seed_offset', 100000, ...
    'thread_count', 1), output_dir);

records = struct([]);
histories = struct([]);
checkpoint_path = fullfile(output_dir, 'checkpoint.mat');
if isfile(checkpoint_path)
    [records, histories] = load_checkpoint(checkpoint_path, cfg);
end

for size_idx = 1:numel(cfg.sizes)
    dimension = cfg.sizes(size_idx);
    for seed = cfg.seeds
        need_matched = ~has_checkpoint_run(records, dimension, seed, ...
            'matched-side-channel');
        need_random = dimension == cfg.random_comparison_size ...
            && ~has_checkpoint_run(records, dimension, seed, 'random');
        if ~need_matched && ~need_random
            continue;
        end

        try
            data = make_synthetic_cp_observations( ...
                [dimension, dimension, dimension], cfg.rank, cfg.snr_db, ...
                cfg.observation_ratio, seed, 'gaussian');
            data_exception = [];
        catch exception
            data = failed_data(cfg, dimension, seed);
            data_exception = exception;
        end

        if need_matched
            if isempty(data_exception)
                try
                    se = run_CP_RAMP_SE( ...
                        [dimension, dimension, dimension], ...
                        cfg.rank, ones(cfg.rank, 1), ...
                        data.noise_variance, cfg.observation_ratio, ...
                        cfg.max_iters, cfg.se_tol, cfg.q0);
                    se_curve = pad_curve(se.nrmse_db, cfg.max_iters);
                    se_status = "ok";
                    se_message = "";
                catch exception
                    se_curve = nan(cfg.max_iters, 1);
                    se_status = "failed";
                    se_message = exception_message(exception);
                end
                try
                    matched = matched_gaussian_initialization( ...
                        data.tensor_factors, cfg.q0, 100000 + seed);
                    matched_opts = empirical_options(cfg, data, matched, ...
                        'matched-side-channel', 100000 + seed);
                    matched_out = run_cp_ramp_sparse_observed( ...
                        data, matched_opts);
                catch exception
                    matched_opts = empirical_options(cfg, data, {}, ...
                        'matched-side-channel', 100000 + seed);
                    matched_out = failed_output(exception);
                end
            else
                se_curve = nan(cfg.max_iters, 1);
                se_status = "not-run";
                se_message = exception_message(data_exception);
                matched_opts = empirical_options(cfg, data, {}, ...
                    'matched-side-channel', 100000 + seed);
                matched_out = failed_output(data_exception);
            end
            new_records = make_records(dimension, seed, ...
                'matched-side-channel', matched_out, se_curve, ...
                cfg.max_iters, matched_opts, se_status, se_message);
            records = append_records(records, new_records);
            histories = append_struct(histories, make_history( ...
                dimension, seed, 'matched-side-channel', matched_out, ...
                se_curve, matched_opts, se_status, se_message, ...
                cfg.max_iters));
            write_checkpoint(records, histories, cfg, checkpoint_path);
        end

        if need_random
            random_opts = empirical_options(cfg, data, {}, ...
                'random', 200000 + seed);
            if isempty(data_exception)
                try
                    random_out = run_cp_ramp_sparse_observed( ...
                        data, random_opts);
                catch exception
                    random_out = failed_output(exception);
                end
            else
                random_out = failed_output(data_exception);
            end
            new_records = make_records(dimension, seed, 'random', ...
                random_out, nan(cfg.max_iters, 1), cfg.max_iters, ...
                random_opts, "not-applicable", "");
            records = append_records(records, new_records);
            histories = append_struct(histories, make_history( ...
                dimension, seed, 'random', random_out, ...
                nan(cfg.max_iters, 1), random_opts, ...
                "not-applicable", "", cfg.max_iters));
            write_checkpoint(records, histories, cfg, checkpoint_path);
        end
    end
end

raw_table = struct2table(records);
writetable(raw_table, fullfile(output_dir, ...
    'state_evolution_size_scaling_raw.csv'));
summary_records = make_summary_records(raw_table);
summary_table = struct2table(summary_records);
writetable(summary_table, fullfile(output_dir, ...
    'state_evolution_size_scaling_summary.csv'));
[per_seed_final, final_summary] = make_final_summary(raw_table, cfg);
writetable(per_seed_final, fullfile(output_dir, ...
    'state_evolution_size_scaling_per_seed_final.csv'));
writetable(final_summary, fullfile(output_dir, ...
    'state_evolution_size_scaling_final_summary.csv'));
metadata = make_metadata(cfg);
save(fullfile(output_dir, 'state_evolution_size_scaling_results.mat'), ...
    'raw_table', 'summary_table', 'per_seed_final', 'final_summary', ...
    'histories', 'metadata', '-v7.3');
write_metadata_text(output_dir, metadata);
short_count = sum(per_seed_final.short_trajectory);
if short_count > 0
    warning('CPRAMP:ShortSETrajectory', ...
        ['%d SE-scaling run(s) ended before max_iters. Their own terminal ', ...
        'rows are retained in the per-seed and final summaries.'], ...
        short_count);
end
plot_state_evolution_scaling(raw_table, histories, output_dir, cfg, ...
    per_seed_final);
end

function cfg = se_scaling_config(profile)
cfg.profile = profile;
cfg.rank = 5;
cfg.snr_db = 10;
cfg.observation_ratio = 0.30;
cfg.q0 = 2e-2;
cfg.se_tol = 1e-12;
% The size-scaling diagnostic follows the reported finite-size CP-RAMP
% implementation. The formal y^2-weighted reaction is tested separately.
cfg.onsager_mode = 'diagonal_self_averaged';
cfg.onsager_start_iter = 1;
cfg.success_threshold_db = -10;
cfg.random_comparison_size = 100;
if strcmp(profile, 'smoke')
    cfg.sizes = [10, 15];
    cfg.random_comparison_size = 15;
    cfg.seeds = 1:2;
    cfg.max_iters = 8;
    cfg.min_iters = 1000;
    cfg.tol_sq = 0;
else
    cfg.sizes = [50, 100, 150];
    cfg.seeds = 1:20;
    cfg.max_iters = 300;
    cfg.min_iters = 1000;
    cfg.tol_sq = 0;
end
end

function opts = empirical_options(cfg, data, initialization, label, seed)
opts.initial_rank = cfg.rank;
opts.max_iters = cfg.max_iters;
opts.min_iters = cfg.min_iters;
opts.tol_sq = cfg.tol_sq;
opts.seed = seed;
opts.learn_rank = false;
opts.learn_noise = false;
opts.learn_prior = false;
opts.known_noise_variance = data.noise_variance;
opts.prior_variance = 1;
opts.prune_ratio = 0;
opts.prune_start_iter = inf;
opts.prune_metric = 'sum';
opts.onsager_mode = cfg.onsager_mode;
opts.onsager_start_iter = cfg.onsager_start_iter;
opts.noise_floor = 1e-12;
opts.target_nrmse = 0.1;
opts.success_threshold_db = cfg.success_threshold_db;
opts.truth_factors = data.tensor_factors;
opts.normalize_data = false;
opts.rescale_initialization = false;
opts.materialize_each_iteration = false;
opts.materialize_output = false;
opts.track_workspace_memory = false;
opts.case_name = label;
opts.oracle_rank = true;
opts.oracle_noise = true;
if isempty(initialization)
    opts.initial_factor_means = {};
    opts.initial_factor_covariances = {};
else
    opts.initial_factor_means = initialization.means;
    opts.initial_factor_covariances = initialization.covariances;
    opts.q0 = cfg.q0;
end
opts.verbose = false;
end

function records = make_records(dimension, seed, init_label, out, ...
        se_curve, max_iters, opts, se_status, se_message)
nrmse_history = output_or(out, 'nrmse_history', []);
timing_history = output_or(out, 'timing_history', []);
n = min(numel(nrmse_history), max_iters);
template = record_template(dimension, seed, init_label, out, ...
    max_iters, n, opts, se_status, se_message);
if n == 0
    template.is_terminal = true;
    records = template;
    return;
end

records = repmat(template, n, 1);
for iteration = 1:n
    records(iteration).iteration = iteration;
    records(iteration).empirical_nrmse_db = ...
        linear_to_db(nrmse_history(iteration));
    if iteration <= numel(se_curve)
        records(iteration).se_nrmse_db = se_curve(iteration);
    end
    if isfinite(records(iteration).se_nrmse_db)
        records(iteration).se_gap_db = abs( ...
            records(iteration).empirical_nrmse_db ...
            - records(iteration).se_nrmse_db);
    end
    if iteration <= numel(timing_history)
        records(iteration).runtime_s = timing_history(iteration);
    end
    records(iteration).is_terminal = iteration == n;
end
end

function record = record_template(dimension, seed, init_label, out, ...
        max_iters, completed_iters, opts, se_status, se_message)
status = string(output_or(out, 'status', 'failed'));
onsager_enabled = string(opts.onsager_mode) ~= "off" ...
    && isfinite(opts.onsager_start_iter);
record.dimension = dimension;
record.shape = shape_string([dimension, dimension, dimension]);
record.seed = seed;
record.initialization = string(init_label);
record.iteration = 0;
record.empirical_nrmse_db = NaN;
record.se_nrmse_db = NaN;
record.se_gap_db = NaN;
record.runtime_s = NaN;
record.status = status;
record.message = string(output_or(out, 'message', ''));
record.failure = status ~= "ok";
record.se_status = string(se_status);
record.se_message = string(se_message);
record.se_failure = ~ismember(string(se_status), ...
    ["ok", "not-applicable"]);
record.expected_iterations = max_iters;
record.completed_iterations = completed_iters;
record.short_trajectory = completed_iters < max_iters;
record.is_terminal = false;
record.materialize_each_iteration = logical(output_or(out, ...
    'materialize_each_iteration', opts.materialize_each_iteration));
record.materialize_output = logical(output_or(out, ...
    'materialize_output', opts.materialize_output));
record.onsager_mode = string(opts.onsager_mode);
record.onsager_start_iter = opts.onsager_start_iter;
record.onsager_enabled = onsager_enabled;
record.onsager_first_active_iteration = NaN;
if onsager_enabled
    record.onsager_first_active_iteration = opts.onsager_start_iter + 1;
end
end

function history = make_history(dimension, seed, init_label, out, ...
        se_curve, opts, se_status, se_message, max_iters)
nrmse_history = output_or(out, 'nrmse_history', []);
history.experiment = 'state_evolution_size_scaling';
history.dimension = dimension;
history.seed = seed;
history.initialization = init_label;
history.nrmse = nrmse_history;
history.timing = output_or(out, 'timing_history', []);
history.se_nrmse_db = se_curve;
history.status = string(output_or(out, 'status', 'failed'));
history.message = string(output_or(out, 'message', ''));
history.se_status = string(se_status);
history.se_message = string(se_message);
history.completed_iterations = min(numel(nrmse_history), max_iters);
history.expected_iterations = max_iters;
history.short_trajectory = history.completed_iterations < max_iters;
history.materialize_each_iteration = logical(output_or(out, ...
    'materialize_each_iteration', opts.materialize_each_iteration));
history.materialize_output = logical(output_or(out, ...
    'materialize_output', opts.materialize_output));
history.onsager_mode = opts.onsager_mode;
history.onsager_start_iter = opts.onsager_start_iter;
end

function values = pad_curve(values, length_value)
values = values(:);
if isempty(values)
    values = nan(length_value, 1);
elseif numel(values) < length_value
    values(end+1:length_value, 1) = values(end);
else
    values = values(1:length_value);
end
end

function summary_records = make_summary_records(raw_table)
grouped = groupsummary(raw_table, {'dimension', 'initialization', ...
    'iteration'}, ...
    {'mean', 'std'}, {'empirical_nrmse_db', 'se_nrmse_db', ...
    'se_gap_db', 'runtime_s', 'failure', 'se_failure'});
grouped.Properties.VariableNames{strcmp( ...
    grouped.Properties.VariableNames, 'GroupCount')} = ...
    'trajectory_count';
terminal_rows = raw_table(raw_table.is_terminal, :);
grouped.total_run_count = zeros(height(grouped), 1);
for row_idx = 1:height(grouped)
    selected = terminal_rows.dimension == grouped.dimension(row_idx) ...
        & terminal_rows.initialization == grouped.initialization(row_idx);
    grouped.total_run_count(row_idx) = sum(selected);
end
grouped.trajectory_coverage = grouped.trajectory_count ...
    ./ grouped.total_run_count;
summary_records = table2struct(grouped);
end

function [per_seed_final, final_summary] = make_final_summary(raw_table, cfg)
per_seed_final = take_per_seed_terminal_rows(raw_table);
records = struct([]);
dimensions = unique(per_seed_final.dimension);
for dimension_idx = 1:numel(dimensions)
    dimension = dimensions(dimension_idx);
    initializations = unique(per_seed_final.initialization( ...
        per_seed_final.dimension == dimension), 'stable');
    for initialization_idx = 1:numel(initializations)
        initialization = initializations(initialization_idx);
        selected = per_seed_final.dimension == dimension ...
            & per_seed_final.initialization == initialization;
        recovered = selected ...
            & per_seed_final.status == "ok" ...
            & isfinite(per_seed_final.empirical_nrmse_db) ...
            & per_seed_final.empirical_nrmse_db ...
            <= cfg.success_threshold_db;
        record.dimension = dimension;
        record.initialization = initialization;
        record.run_count = sum(selected);
        record.successful_run_count = sum( ...
            per_seed_final.status(selected) == "ok");
        record.failed_run_count = sum(per_seed_final.failure(selected));
        record.se_failed_run_count = sum( ...
            per_seed_final.se_failure(selected));
        record.short_trajectory_count = sum( ...
            per_seed_final.short_trajectory(selected));
        record.recovery_threshold_db = cfg.success_threshold_db;
        record.recovered_run_count = sum(recovered);
        record.recovery_rate = sum(recovered) / max(sum(selected), 1);
        record.mean_terminal_iteration = mean( ...
            per_seed_final.iteration(selected), 'omitnan');
        record.std_terminal_iteration = std( ...
            per_seed_final.iteration(selected), 'omitnan');
        record.min_terminal_iteration = min( ...
            per_seed_final.iteration(selected));
        record.max_terminal_iteration = max( ...
            per_seed_final.iteration(selected));
        record.mean_terminal_runtime_s = mean( ...
            per_seed_final.runtime_s(selected), 'omitnan');
        record.std_terminal_runtime_s = std( ...
            per_seed_final.runtime_s(selected), 'omitnan');
        record.mean_empirical_nrmse_db = mean( ...
            per_seed_final.empirical_nrmse_db(selected), 'omitnan');
        record.std_empirical_nrmse_db = std( ...
            per_seed_final.empirical_nrmse_db(selected), 'omitnan');
        record.mean_se_nrmse_db = mean( ...
            per_seed_final.se_nrmse_db(selected), 'omitnan');
        record.std_se_nrmse_db = std( ...
            per_seed_final.se_nrmse_db(selected), 'omitnan');
        record.mean_se_gap_db = mean( ...
            per_seed_final.se_gap_db(selected), 'omitnan');
        record.std_se_gap_db = std( ...
            per_seed_final.se_gap_db(selected), 'omitnan');
        record.mean_empirical_nrmse_db_recovered = mean( ...
            per_seed_final.empirical_nrmse_db(recovered), 'omitnan');
        record.std_empirical_nrmse_db_recovered = std( ...
            per_seed_final.empirical_nrmse_db(recovered), 'omitnan');
        record.mean_se_nrmse_db_recovered = mean( ...
            per_seed_final.se_nrmse_db(recovered), 'omitnan');
        record.std_se_nrmse_db_recovered = std( ...
            per_seed_final.se_nrmse_db(recovered), 'omitnan');
        record.mean_se_gap_db_recovered = mean( ...
            per_seed_final.se_gap_db(recovered), 'omitnan');
        record.std_se_gap_db_recovered = std( ...
            per_seed_final.se_gap_db(recovered), 'omitnan');
        records = append_struct(records, record);
    end
end
final_summary = struct2table(records);
end

function terminal_rows = take_per_seed_terminal_rows(raw_table)
group_ids = findgroups(raw_table.dimension, raw_table.initialization, ...
    raw_table.seed);
valid_groups = unique(group_ids(isfinite(group_ids)));
terminal_indices = zeros(numel(valid_groups), 1);
for group_idx = 1:numel(valid_groups)
    run_indices = find(group_ids == valid_groups(group_idx));
    terminal_iteration = max(raw_table.iteration(run_indices));
    matching = run_indices(raw_table.iteration(run_indices) ...
        == terminal_iteration);
    terminal_indices(group_idx) = matching(end);
end
terminal_rows = sortrows(raw_table(terminal_indices, :), ...
    {'dimension', 'initialization', 'seed'});
terminal_rows.is_terminal(:) = true;
end

function records = append_records(records, new_records)
if isempty(records)
    records = new_records;
else
    records = [records; new_records];
end
end

function out = failed_output(exception)
out = empty_algorithm_output('failed', exception_message(exception));
out.materialize_each_iteration = false;
out.materialize_output = false;
end

function data = failed_data(cfg, dimension, seed)
data.dimensions = [dimension, dimension, dimension];
data.order = 3;
data.rank_true = cfg.rank;
data.snr_db = cfg.snr_db;
data.observation_ratio = cfg.observation_ratio;
data.seed = seed;
data.noise_type = 'gaussian';
data.noise_variance = NaN;
data.tensor_factors = {};
end

function message = exception_message(exception)
message = string(sprintf('%s: %s', ...
    exception.identifier, exception.message));
end

function write_checkpoint(records, histories, checkpoint_config, ...
        checkpoint_path)
temporary_path = [tempname(fileparts(checkpoint_path)), '.mat'];
save(temporary_path, 'records', 'histories', ...
    'checkpoint_config', '-v7.3');
[moved, message] = movefile(temporary_path, checkpoint_path, 'f');
assert(moved, 'Could not update checkpoint: %s', message);
end

function [records, histories] = load_checkpoint(checkpoint_path, ...
        expected_config)
checkpoint = load(checkpoint_path, ...
    'records', 'histories', 'checkpoint_config');
assert(isfield(checkpoint, 'checkpoint_config'), ...
    ['Checkpoint does not contain its experiment configuration. ', ...
    'Archive it before starting this configuration.']);
assert(isequaln(checkpoint.checkpoint_config, expected_config), ...
    ['Checkpoint configuration differs from the requested experiment. ', ...
    'Archive it before starting this configuration.']);
records = checkpoint.records;
histories = checkpoint.histories;
end

function present = has_checkpoint_run(records, dimension, seed, init_label)
present = false;
if isempty(records)
    return;
end
for record_idx = 1:numel(records)
    record = records(record_idx);
    if record.dimension == dimension && record.seed == seed ...
            && string(record.initialization) == string(init_label)
        present = true;
        return;
    end
end
end

function metadata = make_metadata(cfg)
metadata = cfg;
metadata.initialization_disclosure = [ ...
    'Matched initialization: A0 = q0*Atrue + sqrt(q0*(1-q0))*G, ', ...
    'Cov0=(1-q0)I; M0=Q0=q0 I in expectation.'];
metadata.materialize_each_iteration = false;
metadata.materialize_output = false;
metadata.stopping_representation = ...
    'factor-Gram relative change; no full-tensor materialization';
metadata.onsager_activation_condition = ...
    'reaction is applied when iteration > onsager_start_iter';
metadata.onsager_enabled = true;
metadata.onsager_first_active_iteration = cfg.onsager_start_iter + 1;
metadata.onsager_enabled_semantics = sprintf( ...
    ['All empirical runs use %s; with onsager_start_iter=%d, ', ...
    'the first reaction is applied at iteration %d.'], ...
    cfg.onsager_mode, cfg.onsager_start_iter, ...
    metadata.onsager_first_active_iteration);
metadata.final_summary_policy = ...
    ['select each dimension/initialization/seed terminal row, report all ', ...
    'runs and runs with terminal empirical NRMSE at or below the recorded ', ...
    'recovery threshold separately'];
metadata.checkpoint_granularity = ...
    'one dimension/seed/initialization empirical run';
end

function write_metadata_text(output_dir, metadata)
file_id = fopen(fullfile(output_dir, 'initialization_disclosure.txt'), 'w');
assert(file_id >= 0, 'Could not create SE experiment metadata.');
cleanup = onCleanup(@() fclose(file_id));
fprintf(file_id, '%s\n', metadata.initialization_disclosure);
fprintf(file_id, 'q0 = %.12g\n', metadata.q0);
fprintf(file_id, 'sizes = %s\n', mat2str(metadata.sizes));
fprintf(file_id, 'seeds = %s\n', mat2str(metadata.seeds));
fprintf(file_id, 'materialize_each_iteration = false\n');
fprintf(file_id, 'materialize_output = false\n');
fprintf(file_id, '%s\n', metadata.onsager_enabled_semantics);
fprintf(file_id, 'final_summary_policy = %s\n', ...
    metadata.final_summary_policy);
fprintf(file_id, 'recovery_threshold_db = %.12g\n', ...
    metadata.success_threshold_db);
end

function value = output_or(output, field, fallback)
if isfield(output, field)
    value = output.(field);
else
    value = fallback;
end
end
