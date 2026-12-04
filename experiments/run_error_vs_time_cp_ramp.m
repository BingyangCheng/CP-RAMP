function [raw_table, summary_table] = run_error_vs_time_cp_ramp(profile)
%RUN_ERROR_VS_TIME_CP_RAMP Run the CP-RAMP phase before baselines.

if nargin < 1
    profile = 'smoke';
end
profile = validatestring(profile, {'smoke', 'production'});
cfg = error_time_config(profile);
paths = setup_experiments();
output_dir = fullfile(paths.experiments, 'results', profile, ...
    'error_vs_time', 'cp_ramp');
configure_benchmark_environment(struct( ...
    'profile', profile, 'algorithm_seed_offset', 100000, ...
    'thread_count', 1), output_dir);

[rows, histories] = load_checkpoint(output_dir, cfg);
for case_idx = 1:numel(cfg.cases)
    test_case = cfg.cases(case_idx);
    for seed = cfg.seeds
        if has_checkpoint_result(rows, test_case.name, seed)
            continue;
        end
        dense_data = make_synthetic_cp_data(test_case.shape, ...
            test_case.rank, cfg.snr_db, test_case.observation_ratio, ...
            seed, 'gaussian', false);
        data = dense_data_to_sparse_observations(dense_data);
        clear dense_data;
        opts = sparse_options(cfg, test_case, data, seed);
        try
            out = run_cp_ramp_sparse_observed(data, opts);
        catch exception
            out = empty_algorithm_output('failed', exception.message);
            out.materialize_each_iteration = false;
            out.materialize_output = false;
        end
        rows = append_struct(rows, make_sparse_validation_row( ...
            'error_vs_time', 'CP-RAMP', 'CP-RAMP', data, opts, out));
        histories = append_struct(histories, make_history( ...
            test_case.name, seed, out));
        write_checkpoint(rows, histories, output_dir, cfg);
    end
end
validate_complete_checkpoint(rows, histories, cfg);

[raw_table, summary_table] = write_core_validation_results(rows, ...
    histories, output_dir, "cp_ramp", {'case_name'}, cfg);
end

function [rows, histories] = load_checkpoint(output_dir, cfg)
rows = struct([]);
histories = struct([]);
checkpoint_path = fullfile(output_dir, 'checkpoint.mat');
if ~isfile(checkpoint_path)
    return;
end
checkpoint = load(checkpoint_path, 'rows', 'histories', ...
    'checkpoint_config');
required = {'rows', 'histories', 'checkpoint_config'};
assert(all(isfield(checkpoint, required)), ...
    'CP-RAMP checkpoint is incomplete: %s', checkpoint_path);
assert(isequaln(checkpoint.checkpoint_config, cfg), ...
    ['CP-RAMP checkpoint configuration changed. Archive the stale ', ...
    'checkpoint before rerunning: %s'], checkpoint_path);
rows = checkpoint.rows;
histories = checkpoint.histories;
validate_checkpoint_subset(rows, histories, cfg, checkpoint_path);
end

function write_checkpoint(rows, histories, output_dir, cfg)
checkpoint_config = cfg;
checkpoint_path = fullfile(output_dir, 'checkpoint.mat');
temporary_path = [tempname(output_dir), '.mat'];
cleanup = onCleanup(@() delete_if_present(temporary_path));
save(temporary_path, 'rows', 'histories', ...
    'checkpoint_config', '-v7.3');
[moved, message] = movefile(temporary_path, checkpoint_path, 'f');
assert(moved, 'Could not atomically update CP-RAMP checkpoint: %s', ...
    message);
clear cleanup;
end

function delete_if_present(path)
if isfile(path)
    delete(path);
end
end

function validate_complete_checkpoint(rows, histories, cfg)
validate_checkpoint_subset(rows, histories, cfg, ...
    'completed CP-RAMP phase');
actual = result_keys(rows);
expected = expected_keys(cfg);
if strcmp(cfg.profile, 'smoke')
    expected_count = 4;
else
    expected_count = 20;
end
assert(numel(expected) == expected_count, ...
    'CP-RAMP %s configuration must define %d runs.', ...
    cfg.profile, expected_count);
assert(numel(actual) == expected_count ...
    && isequal(sort(actual), sort(expected)), ...
    'CP-RAMP phase is incomplete after checkpoint recovery.');
end

function validate_checkpoint_subset(rows, histories, cfg, source)
assert(numel(rows) == numel(histories), ...
    'CP-RAMP checkpoint row/history count mismatch: %s', source);
if ~isempty(rows)
    required_rows = {'case_name', 'method', 'variant', 'seed', 'status'};
    required_histories = {'case_name', 'method', 'variant', 'seed', ...
        'status'};
    assert(all(isfield(rows, required_rows)) ...
        && all(isfield(histories, required_histories)), ...
        'CP-RAMP checkpoint schema is incomplete: %s', source);
end
actual = result_keys(rows);
history_actual = history_keys(histories);
assert(numel(unique(actual)) == numel(actual), ...
    'Duplicate CP-RAMP case/seed key in checkpoint: %s', source);
assert(numel(unique(history_actual)) == numel(history_actual) ...
    && isequal(sort(actual), sort(history_actual)), ...
    'CP-RAMP checkpoint rows and histories do not match: %s', source);
expected = expected_keys(cfg);
assert(all(ismember(actual, expected)), ...
    'CP-RAMP checkpoint contains a run outside this configuration: %s', ...
    source);
for row_idx = 1:numel(rows)
    assert(string(rows(row_idx).method) == "CP-RAMP" ...
        && string(rows(row_idx).variant) == "CP-RAMP", ...
        'Unexpected method or variant in CP-RAMP checkpoint: %s', source);
end
if ~isempty(rows)
    [present, row_indices] = ismember(history_actual, actual);
    assert(all(present), 'Unmatched CP-RAMP history: %s', source);
    row_status = strings(numel(rows), 1);
    history_status = strings(numel(histories), 1);
    for item_idx = 1:numel(rows)
        row_status(item_idx) = string(rows(item_idx).status);
        history_status(item_idx) = string(histories(item_idx).status);
    end
    assert(all(history_status == row_status(row_indices)), ...
        'CP-RAMP row/history status mismatch: %s', source);
end
end

function present = has_checkpoint_result(rows, case_name, seed)
present = any(result_keys(rows) == make_result_key(case_name, seed));
end

function keys = expected_keys(cfg)
keys = strings(numel(cfg.cases) * numel(cfg.seeds), 1);
key_idx = 0;
for case_idx = 1:numel(cfg.cases)
    for seed = cfg.seeds
        key_idx = key_idx + 1;
        keys(key_idx) = make_result_key(cfg.cases(case_idx).name, seed);
    end
end
end

function keys = result_keys(rows)
keys = strings(numel(rows), 1);
for row_idx = 1:numel(rows)
    keys(row_idx) = make_result_key(rows(row_idx).case_name, ...
        rows(row_idx).seed);
end
end

function keys = history_keys(histories)
keys = strings(numel(histories), 1);
for history_idx = 1:numel(histories)
    keys(history_idx) = make_result_key( ...
        histories(history_idx).case_name, histories(history_idx).seed);
end
end

function key = make_result_key(case_name, seed)
key = string(case_name) + "|" + string(seed);
end

function cfg = error_time_config(profile)
cfg.profile = profile;
cfg.snr_db = 10;
cfg.target_nrmse = 0.1;
if strcmp(profile, 'smoke')
    cfg.seeds = 1:2;
    cfg.max_iters = 20;
    cfg.min_iters = 3;
    cfg.tol_sq = 1e-8;
    cfg.cases(1) = struct('name', 'third-order-12', ...
        'shape', [12, 12, 12], 'rank', 3, 'initial_rank', 6, ...
        'observation_ratio', 0.30, 'prune_ratio', 0.1);
    cfg.cases(2) = struct('name', 'fourth-order-small', ...
        'shape', [6, 7, 8, 9], 'rank', 2, 'initial_rank', 4, ...
        'observation_ratio', 0.20, 'prune_ratio', 0.05);
else
    cfg.seeds = 1:10;
    cfg.max_iters = 1000;
    cfg.min_iters = 5;
    cfg.tol_sq = 1e-8;
    cfg.cases(1) = struct('name', 'third-order-100-R20', ...
        'shape', [100, 100, 100], 'rank', 20, 'initial_rank', 50, ...
        'observation_ratio', 0.20, 'prune_ratio', 0.1);
    cfg.cases(2) = struct('name', 'fourth-order-20x30x40x50', ...
        'shape', [20, 30, 40, 50], 'rank', 5, 'initial_rank', 50, ...
        'observation_ratio', 0.20, 'prune_ratio', 0.05);
end
end

function opts = sparse_options(cfg, test_case, data, seed)
opts.initial_rank = test_case.initial_rank;
opts.max_iters = cfg.max_iters;
opts.min_iters = cfg.min_iters;
opts.tol_sq = cfg.tol_sq;
opts.seed = 100000 + seed;
opts.learn_rank = true;
opts.learn_noise = true;
opts.learn_prior = true;
opts.prior_variance = 1;
opts.prune_ratio = test_case.prune_ratio;
opts.prune_start_iter = 2;
opts.prune_metric = 'sum';
opts.onsager_mode = 'diagonal_self_averaged';
opts.onsager_start_iter = 5;
opts.noise_floor = 1e-6;
opts.target_nrmse = cfg.target_nrmse;
opts.success_threshold_db = -15;
opts.truth_factors = data.tensor_factors;
opts.normalize_data = true;
opts.rescale_initialization = true;
opts.materialize_each_iteration = false;
opts.materialize_output = false;
opts.track_workspace_memory = true;
opts.case_name = test_case.name;
opts.oracle_rank = false;
opts.oracle_noise = false;
opts.verbose = false;
end

function history = make_history(case_name, seed, out)
history.experiment = 'error_vs_time';
history.case_name = case_name;
history.method = 'CP-RAMP';
history.variant = 'CP-RAMP';
history.seed = seed;
history.nrmse = output_or(out, 'nrmse_history', []);
history.timing = output_or(out, 'timing_history', []);
history.active_rank = output_or(out, 'active_rank_history', []);
history.status = string(output_or(out, 'status', 'failed'));
end

function value = output_or(output, field, fallback)
if isfield(output, field)
    value = output.(field);
else
    value = fallback;
end
end
