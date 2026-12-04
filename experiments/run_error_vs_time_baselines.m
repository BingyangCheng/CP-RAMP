function [raw_table, summary_table] = run_error_vs_time_baselines(profile)
%RUN_ERROR_VS_TIME_BASELINES Run baselines after the CP-RAMP phase.

if nargin < 1
    profile = 'smoke';
end
profile = validatestring(profile, {'smoke', 'production'});
cfg = error_time_config(profile);
paths = setup_experiments();
cp_dir = fullfile(paths.experiments, 'results', profile, ...
    'error_vs_time', 'cp_ramp');
cp_raw_path = fullfile(cp_dir, 'cp_ramp_raw.csv');
assert(isfile(cp_raw_path), ...
    'Run run_error_vs_time_cp_ramp first; its raw result is missing.');
cp_raw = readtable(cp_raw_path, 'TextType', 'string');
validate_cp_ramp_gate(cp_raw, cfg, profile);

output_dir = fullfile(paths.experiments, 'results', profile, ...
    'error_vs_time', 'baselines');
configure_benchmark_environment(struct( ...
    'profile', profile, 'algorithm_seed_offset', 100000, ...
    'thread_count', 1), output_dir);

rows = struct([]);
histories = struct([]);
specs = baseline_specs();
for method_idx = 1:numel(specs)
    spec = specs(method_idx);
    [method_rows, method_histories] = load_method_checkpoint( ...
        output_dir, spec, cfg);
    for case_idx = 1:numel(cfg.cases)
        test_case = cfg.cases(case_idx);
        if ~method_applies(spec.method, test_case)
            continue;
        end
        for seed = cfg.seeds
            if has_checkpoint_result(method_rows, spec, ...
                    test_case.name, seed)
                continue;
            end
            dense_data = make_synthetic_cp_data(test_case.shape, ...
                test_case.rank, cfg.snr_db, test_case.observation_ratio, ...
                seed, 'gaussian', false);
            data = dense_data_to_sparse_observations(dense_data);
            opts = baseline_options(spec.method, cfg, test_case, ...
                data, dense_data, paths, seed, profile);
            out = run_one_baseline(spec.method, dense_data, opts);
            out = make_dependency_failure_explicit(out, profile, spec.method);
            [method_rows, method_histories] = append_baseline( ...
                method_rows, method_histories, spec.method, spec.variant, ...
                test_case, seed, data, opts, out);
            write_method_checkpoint(method_rows, method_histories, ...
                output_dir, spec, cfg);
            clear dense_data data out;
        end
    end
    validate_method_results(method_rows, method_histories, spec, cfg);
    rows = append_struct_array(rows, method_rows);
    histories = append_struct_array(histories, method_histories);
end

[raw_table, summary_table] = write_core_validation_results(rows, ...
    histories, output_dir, "baselines", ...
    {'case_name', 'method', 'variant'}, cfg);
if strcmp(profile, 'production')
    assert(~any(string(raw_table.status) == "skipped"), ...
        'Production baseline dependencies must not be recorded as skipped.');
    if any(string(raw_table.status) ~= "ok")
        warning('ErrorVsTime:BaselineFailures', ...
            ['Production baselines completed with %d explicit failure(s). ', ...
            'Inspect baselines_raw.csv before assembly.'], ...
            nnz(string(raw_table.status) ~= "ok"));
    end
end
end

function specs = baseline_specs()
specs(1) = struct('method', 'FBCP', 'variant', 'adaptive', ...
    'checkpoint_name', 'checkpoint_fbcp.mat');
specs(2) = struct('method', 'CP-ALS', 'variant', 'oracle rank', ...
    'checkpoint_name', 'checkpoint_cp_als.mat');
specs(3) = struct('method', 'TC-AMP', 'variant', 'oracle rank', ...
    'checkpoint_name', 'checkpoint_tc_amp.mat');
end

function applies = method_applies(method, test_case)
% CP-ALS materializes a dense estimate every iteration and is only part of
% the requested fourth-order comparison.
applies = ~strcmp(method, 'CP-ALS') || numel(test_case.shape) > 3;
end

function opts = baseline_options(method, cfg, test_case, data, ...
        dense_data, paths, seed, profile)
initialization_seed = 100000 + seed;
switch method
    case 'FBCP'
        opts.max_iters = cfg.max_iters;
        opts.tol = 1e-6;
        opts.initial_rank = test_case.initial_rank;
        opts.init = 'rand';
        opts.target_nrmse = cfg.target_nrmse;
        opts.truth_factors = data.tensor_factors;
        opts.bcpf_root = paths.bcpf;
        opts.seed = initialization_seed;
        opts.case_name = test_case.name;
        opts.learn_rank = true;
        opts.learn_noise = true;
        opts.learn_prior = true;
        opts.oracle_rank = false;
        opts.oracle_noise = false;
    case 'CP-ALS'
        opts.rank = test_case.rank;
        opts.max_iters = cfg.max_iters;
        opts.min_iters = cfg.min_iters;
        opts.tol_sq = cfg.tol_sq;
        opts.seed = initialization_seed;
        opts.target_nrmse = cfg.target_nrmse;
        opts.truth_factors = data.tensor_factors;
        opts.case_name = test_case.name;
        opts.initial_rank = test_case.rank;
        opts.learn_rank = false;
        opts.learn_noise = false;
        opts.learn_prior = false;
        opts.oracle_rank = true;
        opts.oracle_noise = false;
    case 'TC-AMP'
        opts.rank = test_case.rank;
        opts.bigamp_root = paths.gamp;
        opts.seed = initialization_seed;
        opts.target_nrmse = cfg.target_nrmse;
        opts.truth_tensor = dense_data.clean;
        opts.strict_dependencies = strcmp(profile, 'production');
        opts.case_name = test_case.name;
        opts.initial_rank = test_case.rank;
        opts.learn_rank = false;
        opts.learn_noise = true;
        opts.learn_prior = false;
        opts.oracle_rank = true;
        opts.oracle_noise = false;
    otherwise
        error('Unknown baseline method: %s', method);
end
end

function out = run_one_baseline(method, dense_data, opts)
try
    switch method
        case 'FBCP'
            out = run_fbcp_adapter(dense_data.observed, ...
                dense_data.mask, opts);
        case 'CP-ALS'
            out = run_cp_als_missing_adapter(dense_data.observed, ...
                dense_data.mask, opts);
        case 'TC-AMP'
            out = run_tcamp_unfolding_adapter(dense_data.observed, ...
                dense_data.mask, opts);
        otherwise
            error('Unknown baseline method: %s', method);
    end
catch exception
    out = empty_algorithm_output('failed', exception.message);
end
end

function out = make_dependency_failure_explicit(out, profile, method)
if strcmp(profile, 'production') && string(output_or( ...
        out, 'status', 'failed')) == "skipped"
    out.status = "failed";
    out.message = "Production dependency unavailable for " ...
        + string(method) + ": " + string(output_or(out, 'message', ''));
end
end

function [rows, histories] = append_baseline(rows, histories, method, ...
        variant, test_case, seed, data, opts, out)
row = make_sparse_validation_row('error_vs_time', method, variant, ...
    data, opts, out);
row.case_name = string(test_case.name);
rows = append_struct(rows, row);

history.experiment = 'error_vs_time';
history.case_name = test_case.name;
history.method = method;
history.variant = variant;
history.seed = seed;
history.nrmse = output_or(out, 'nrmse_history', []);
history.timing = output_or(out, 'timing_history', []);
history.active_rank = output_or(out, 'active_rank_history', []);
history.status = string(output_or(out, 'status', 'failed'));
histories = append_struct(histories, history);
end

function [rows, histories] = load_method_checkpoint(output_dir, spec, cfg)
rows = struct([]);
histories = struct([]);
checkpoint_path = fullfile(output_dir, spec.checkpoint_name);
if ~isfile(checkpoint_path)
    return;
end
checkpoint = load(checkpoint_path, 'rows', 'histories', ...
    'checkpoint_config', 'checkpoint_method');
required = {'rows', 'histories', 'checkpoint_config', 'checkpoint_method'};
assert(all(isfield(checkpoint, required)), ...
    'Incomplete checkpoint: %s', checkpoint_path);
assert(strcmp(string(checkpoint.checkpoint_method), string(spec.method)), ...
    'Checkpoint method mismatch: %s', checkpoint_path);
assert(isequaln(checkpoint.checkpoint_config, cfg), ...
    ['Checkpoint configuration does not match the current driver. ', ...
    'Move the stale checkpoint before rerunning: %s'], checkpoint_path);
rows = checkpoint.rows;
histories = checkpoint.histories;
validate_checkpoint_subset(rows, histories, spec, cfg, checkpoint_path);
end

function write_method_checkpoint(rows, histories, output_dir, spec, cfg)
checkpoint_config = cfg;
checkpoint_method = spec.method;
save(fullfile(output_dir, spec.checkpoint_name), 'rows', 'histories', ...
    'checkpoint_config', 'checkpoint_method', '-v7.3');
end

function validate_checkpoint_subset(rows, histories, spec, cfg, source)
assert(numel(rows) == numel(histories), ...
    'Checkpoint row/history count mismatch: %s', source);
actual = result_keys(rows);
history_actual = history_keys(histories);
assert(numel(unique(actual)) == numel(actual), ...
    'Duplicate result keys in checkpoint: %s', source);
assert(isequal(sort(actual), sort(history_actual)), ...
    'Checkpoint row/history keys do not match: %s', source);
expected = expected_method_keys(spec, cfg);
assert(all(ismember(actual, expected)), ...
    'Checkpoint contains a result outside the current configuration: %s', ...
    source);
end

function validate_method_results(rows, histories, spec, cfg)
source = sprintf('%s final checkpoint', spec.method);
validate_checkpoint_subset(rows, histories, spec, cfg, source);
actual = result_keys(rows);
expected = expected_method_keys(spec, cfg);
assert(numel(actual) == numel(expected) ...
    && isequal(sort(actual), sort(expected)), ...
    'Baseline %s is incomplete after checkpoint recovery.', spec.method);
end

function present = has_checkpoint_result(rows, spec, case_name, seed)
key = make_result_key(case_name, spec.method, spec.variant, seed);
present = any(result_keys(rows) == key);
end

function keys = expected_method_keys(spec, cfg)
keys = strings(0, 1);
for case_idx = 1:numel(cfg.cases)
    test_case = cfg.cases(case_idx);
    if ~method_applies(spec.method, test_case)
        continue;
    end
    for seed = cfg.seeds
        keys(end + 1, 1) = make_result_key(test_case.name, ...
            spec.method, spec.variant, seed); %#ok<AGROW>
    end
end
end

function keys = result_keys(rows)
keys = strings(numel(rows), 1);
for row_idx = 1:numel(rows)
    keys(row_idx) = make_result_key(rows(row_idx).case_name, ...
        rows(row_idx).method, rows(row_idx).variant, rows(row_idx).seed);
end
end

function keys = history_keys(histories)
keys = strings(numel(histories), 1);
for history_idx = 1:numel(histories)
    keys(history_idx) = make_result_key(histories(history_idx).case_name, ...
        histories(history_idx).method, histories(history_idx).variant, ...
        histories(history_idx).seed);
end
end

function key = make_result_key(case_name, method, variant, seed)
key = string(case_name) + "|" + string(method) + "|" ...
    + string(variant) + "|" + string(seed);
end

function array = append_struct_array(array, values)
for value_idx = 1:numel(values)
    array = append_struct(array, values(value_idx));
end
end

function validate_cp_ramp_gate(cp_raw, cfg, profile)
required = {'case_name', 'method', 'variant', 'shape', 'true_rank', ...
    'initial_rank', 'snr_db', 'observation_ratio', 'seed', 'status', ...
    'failure', 'diverged'};
assert(all(ismember(required, cp_raw.Properties.VariableNames)), ...
    'CP-RAMP raw table is missing required gate columns.');

expected = strings(0, 1);
for case_idx = 1:numel(cfg.cases)
    test_case = cfg.cases(case_idx);
    for seed = cfg.seeds
        expected(end + 1, 1) = make_result_key(test_case.name, ...
            'CP-RAMP', 'CP-RAMP', seed); %#ok<AGROW>
    end
end
actual = string(cp_raw.case_name) + "|" + string(cp_raw.method) + "|" ...
    + string(cp_raw.variant) + "|" + string(cp_raw.seed);
assert(height(cp_raw) == numel(expected), ...
    'CP-RAMP gate expected %d rows but found %d.', ...
    numel(expected), height(cp_raw));
if strcmp(profile, 'production')
    assert(numel(expected) == 20, ...
        'Production CP-RAMP gate must contain exactly 20 configured runs.');
end
assert(numel(unique(actual)) == numel(actual), ...
    'CP-RAMP gate contains duplicate case/seed rows.');
assert(isequal(sort(actual), sort(expected)), ...
    'CP-RAMP gate is missing or contains unexpected case/seed rows.');
assert(all(string(cp_raw.status) == "ok"), ...
    'CP-RAMP gate contains non-ok status rows.');
if strcmp(profile, 'production')
    assert(all(cp_raw.failure == 0) && all(cp_raw.diverged == 0), ...
        ['CP-RAMP production phase contains failed or diverged rows; ', ...
        'baseline phase is deferred.']);
end
validate_cp_ramp_configuration(cp_raw, cfg);
end

function validate_cp_ramp_configuration(cp_raw, cfg)
for row_idx = 1:height(cp_raw)
    case_idx = find(string({cfg.cases.name}) ...
        == string(cp_raw.case_name(row_idx)), 1);
    assert(~isempty(case_idx), 'Unknown CP-RAMP case in gate table.');
    test_case = cfg.cases(case_idx);
    ratio_tolerance = 1 / prod(test_case.shape) + eps;
    assert(string(cp_raw.shape(row_idx)) == shape_string(test_case.shape) ...
        && cp_raw.true_rank(row_idx) == test_case.rank ...
        && cp_raw.initial_rank(row_idx) == test_case.initial_rank ...
        && abs(cp_raw.snr_db(row_idx) - cfg.snr_db) <= eps(cfg.snr_db) ...
        && abs(cp_raw.observation_ratio(row_idx) ...
        - test_case.observation_ratio) <= ratio_tolerance, ...
        'CP-RAMP gate configuration mismatch for case %s, seed %d.', ...
        test_case.name, cp_raw.seed(row_idx));
end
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

function value = output_or(output, field, fallback)
if isfield(output, field)
    value = output.(field);
else
    value = fallback;
end
end
