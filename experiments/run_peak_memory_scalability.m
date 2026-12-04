function [raw_table, summary_table] = run_peak_memory_scalability( ...
        profile, output_dir)
%RUN_PEAK_MEMORY_SCALABILITY Measure CP-RAMP peak RSS in isolated processes.
%
% Each tensor/seed/stopping configuration runs in a fresh MATLAB process.
% macOS /usr/bin/time -l or GNU /usr/bin/time -v measures process-level
% peak resident set size. The solver's whos-based workspace sum is retained
% only as a diagnostic and must not be interpreted as peak memory.

if nargin < 1
    profile = 'smoke';
end
profile = validatestring(profile, {'smoke', 'production'});
paths = setup_experiments();
if nargin < 2 || isempty(output_dir)
    output_dir = fullfile(paths.experiments, 'results', profile, ...
        'peak_memory_scalability');
end
output_dir = char(output_dir);
archive_pre_rss_results(output_dir);

cfg = memory_scaling_config(profile);
backend = resolve_rss_backend();
matlab_executable = resolve_matlab_executable();
cfg.measurement_schema_version = 2;
cfg.rss_backend = backend.name;
cfg.matlab_executable = matlab_executable;
cfg.matlab_launch_mode = '-nojvm -singleCompThread -batch';
cfg.measurement_computer = computer;
cfg.measurement_matlab_version = version;

environment = configure_benchmark_environment(struct( ...
    'profile', profile, 'algorithm_seed_offset', 100000, ...
    'thread_count', 1), output_dir);
probe = probe_rss_backend(backend, output_dir);
environment.peak_memory_metric = 'separate-process peak resident set size';
environment.rss_backend = backend.name;
environment.rss_reported_unit = backend.reported_unit;
environment.rss_csv_unit = 'MiB (bytes / 1024^2)';
environment.matlab_launch_mode = cfg.matlab_launch_mode;
environment.rss_process_scope = sprintf('%s%s%s', ...
    'fresh no-JVM MATLAB process including startup and path setup, ', ...
    'synthetic-data generation, CP-RAMP, and result serialization; ', ...
    'final validation metrics are evaluated in the parent process');
environment.workspace_memory_role = ...
    'whos-based visible-workspace sum retained as a non-peak diagnostic';
environment.output_materialization_in_total_runtime = false;
environment.iterative_materialization_variants = ...
    'factor-stop=false; materialized-stop=true';
environment.rss_backend_probe_artifact = probe.artifact_path;
write_json(fullfile(output_dir, 'environment.json'), environment);

[rows, histories] = load_checkpoint(output_dir, cfg);
for dimension = cfg.sizes
    for seed = cfg.seeds
        for materialize = [false, true]
            if has_checkpoint_result(rows, dimension, seed, materialize)
                continue;
            end
            job = make_job(cfg, dimension, seed, materialize);
            [out, measurement] = run_isolated_case(job, backend, ...
                matlab_executable, paths.experiments, output_dir);
            [data, opts, label] = build_peak_memory_scalability_case(job);
            row = make_sparse_validation_row( ...
                'peak_memory_scalability', 'CP-RAMP', label, ...
                data, opts, out);
            row = attach_process_measurement(row, measurement);
            rows = append_struct(rows, row);
            histories = append_struct(histories, make_history( ...
                dimension, seed, label, out, measurement));
            write_checkpoint(rows, histories, output_dir, cfg);
        end
    end
end
validate_complete_checkpoint(rows, histories, cfg);

metadata = cfg;
metadata.peak_memory_metric = environment.peak_memory_metric;
metadata.rss_process_scope = environment.rss_process_scope;
metadata.workspace_memory_role = environment.workspace_memory_role;
metadata.checkpoint_granularity = 'one dimension/seed/stopping run';
[raw_table, summary_table] = write_core_validation_results(rows, ...
    histories, output_dir, "peak_memory_scalability", ...
    {'shape', 'materialize_each_iteration'}, metadata);
plot_peak_memory_scalability(raw_table, histories, output_dir);
end

function cfg = memory_scaling_config(profile)
cfg.profile = profile;
cfg.rank = 10;
cfg.snr_db = 10;
cfg.observation_ratio = 0.10;
cfg.initial_rank = 20;
cfg.prune_ratio = 0.1;
cfg.prune_start_iter = 2;
cfg.onsager_start_iter = 5;
cfg.target_nrmse = 0.1;
if strcmp(profile, 'smoke')
    cfg.sizes = [10, 14];
    cfg.seeds = 1:2;
    cfg.max_iters = 12;
    cfg.min_iters = 3;
    cfg.tol_sq = 1e-8;
else
    cfg.sizes = [60, 100, 140];
    cfg.seeds = 1:5;
    cfg.max_iters = 500;
    cfg.min_iters = 5;
    cfg.tol_sq = 1e-8;
end
end

function job = make_job(cfg, dimension, seed, materialize)
job.schema_version = 1;
job.config = cfg;
job.dimension = dimension;
job.data_seed = seed;
job.initialization_seed = 100000 + seed;
job.materialize_each_iteration = logical(materialize);
job.variant = ternary(materialize, 'materialized-stop', 'factor-stop');
end

function [out, measurement] = run_isolated_case(job, backend, ...
        matlab_executable, experiment_dir, output_dir)
case_name = sprintf('I%04d_seed%04d_%s', job.dimension, ...
    job.data_seed, strrep(job.variant, '-', '_'));
case_dir = fullfile(output_dir, 'process_measurements', case_name);
if ~exist(case_dir, 'dir')
    mkdir(case_dir);
end
attempt_dir = tempname(case_dir);
mkdir(attempt_dir);

job_path = fullfile(attempt_dir, 'job.mat');
result_path = fullfile(attempt_dir, 'result.mat');
timing_path = fullfile(attempt_dir, 'time.txt');
matlab_log_path = fullfile(attempt_dir, 'matlab.log');
launcher_output_path = fullfile(attempt_dir, 'launcher_output.txt');
save(job_path, 'job', '-v7.3');

batch_command = sprintf('addpath(%s); %s(%s, %s);', ...
    matlab_literal(experiment_dir), ...
    'run_peak_memory_scalability_worker', ...
    matlab_literal(job_path), matlab_literal(result_path));
parts = {shell_quote(backend.executable), backend.flag, '-o', ...
    shell_quote(timing_path), shell_quote(matlab_executable), ...
    '-nojvm', '-singleCompThread', '-batch', shell_quote(batch_command), ...
    '-logfile', shell_quote(matlab_log_path)};
command = strjoin(parts, ' ');
[exit_code, launcher_output] = system(command);
write_text(launcher_output_path, launcher_output);

measurement = parse_rss_measurement(timing_path, backend);
measurement.process_exit_code = exit_code;
measurement.artifact_dir = string(attempt_dir);
measurement.timing_artifact = string(timing_path);
measurement.matlab_log_artifact = string(matlab_log_path);
measurement.launcher_output_artifact = string(launcher_output_path);

if isfile(result_path)
    worker_result = load(result_path, 'out');
    assert(isfield(worker_result, 'out'), ...
        'Worker result does not contain out: %s', result_path);
    out = worker_result.out;
else
    message = sprintf('Isolated MATLAB process exited %d without a result.', ...
        exit_code);
    if strlength(strtrim(string(launcher_output))) > 0
        message = message + " See " + string(launcher_output_path) + ".";
    end
    out = empty_algorithm_output('failed', message);
    out.materialize_each_iteration = job.materialize_each_iteration;
    out.materialize_output = false;
end
if exit_code ~= 0 && string(output_or(out, 'status', 'failed')) == "ok"
    out.status = "failed";
    out.message = "Worker returned a nonzero process exit code: " ...
        + string(exit_code) + ".";
end
end

function row = attach_process_measurement(row, measurement)
row.peak_rss_bytes = measurement.peak_rss_bytes;
row.peak_rss_mb = measurement.peak_rss_bytes / 1024^2;
row.process_wall_time_s = measurement.process_wall_time_s;
row.process_exit_code = measurement.process_exit_code;
row.rss_backend = string(measurement.backend);
row.rss_reported_unit = string(measurement.reported_unit);
row.rss_measurement_artifact_dir = string(measurement.artifact_dir);
end

function history = make_history(dimension, seed, label, out, measurement)
history.experiment = 'peak_memory_scalability';
history.dimension = dimension;
history.seed = seed;
history.variant = label;
history.nrmse = output_or(out, 'nrmse_history', []);
history.timing = output_or(out, 'timing_history', []);
history.active_rank = output_or(out, 'active_rank_history', []);
history.workspace_bytes = output_or(out, 'workspace_bytes_history', []);
history.peak_rss_bytes = measurement.peak_rss_bytes;
history.process_wall_time_s = measurement.process_wall_time_s;
history.process_exit_code = measurement.process_exit_code;
history.measurement_artifact_dir = string(measurement.artifact_dir);
history.status = string(output_or(out, 'status', 'failed'));
end

function backend = resolve_rss_backend()
backend.executable = '/usr/bin/time';
assert(isfile(backend.executable), ...
    ['True peak-RSS measurement requires /usr/bin/time. On macOS use ', ...
    '/usr/bin/time -l; on Linux install GNU time for /usr/bin/time -v.']);
if ismac
    backend.name = 'macos_usr_bin_time_l';
    backend.flag = '-l';
    backend.reported_unit = 'bytes';
elseif isunix
    backend.name = 'gnu_usr_bin_time_v';
    backend.flag = '-v';
    backend.reported_unit = 'KiB';
else
    error(['True peak-RSS measurement is supported on macOS and Linux. ', ...
        'Run this experiment on one of those platforms.']);
end
end

function matlab_executable = resolve_matlab_executable()
matlab_executable = getenv('CP_RAMP_MATLAB');
if isempty(matlab_executable)
    matlab_executable = fullfile(matlabroot, 'bin', 'matlab');
end
assert(isfile(matlab_executable), ...
    'MATLAB executable not found: %s', matlab_executable);
end

function probe = probe_rss_backend(backend, output_dir)
probe_dir = fullfile(output_dir, 'process_measurements', 'backend_probe');
if ~exist(probe_dir, 'dir')
    mkdir(probe_dir);
end
probe_path = [tempname(probe_dir), '.txt'];
parts = {shell_quote(backend.executable), backend.flag, '-o', ...
    shell_quote(probe_path), '/usr/bin/true'};
[status, command_output] = system(strjoin(parts, ' '));
assert(status == 0, ...
    'Peak-RSS backend probe failed (%d): %s', status, command_output);
probe = parse_rss_measurement(probe_path, backend);
probe.artifact_path = string(probe_path);
end

function measurement = parse_rss_measurement(timing_path, backend)
assert(isfile(timing_path), ...
    'Peak-RSS backend did not create its output file: %s', timing_path);
contents = fileread(timing_path);
switch backend.name
    case 'macos_usr_bin_time_l'
        rss_token = regexp(contents, ...
            '(?m)^\s*([0-9]+)\s+maximum resident set size\s*$', ...
            'tokens', 'once');
        rss_multiplier = 1;
        wall_token = regexp(contents, ...
            '(?m)^\s*([0-9]+(?:\.[0-9]+)?)\s+real(?:\s|$)', ...
            'tokens', 'once');
        if isempty(wall_token)
            process_wall_time = NaN;
        else
            process_wall_time = str2double(wall_token{1});
        end
    case 'gnu_usr_bin_time_v'
        rss_token = regexp(contents, ...
            ['(?m)^\s*Maximum resident set size ', ...
            '\(kbytes\):\s*([0-9]+)\s*$'], 'tokens', 'once');
        rss_multiplier = 1024;
        wall_token = regexp(contents, ...
            ['(?m)^\s*Elapsed \(wall clock\) time ', ...
            '\(h:mm:ss or m:ss\):\s*(\S+)\s*$'], 'tokens', 'once');
        if isempty(wall_token)
            process_wall_time = NaN;
        else
            process_wall_time = parse_gnu_elapsed(wall_token{1});
        end
    otherwise
        error('Unsupported RSS backend: %s', backend.name);
end
assert(~isempty(rss_token), ...
    ['Could not parse peak resident set size from %s. The raw backend ', ...
    'output was retained for diagnosis.'], timing_path);
peak_rss_bytes = str2double(rss_token{1}) * rss_multiplier;
assert(isfinite(peak_rss_bytes) && peak_rss_bytes >= 0, ...
    'Invalid peak resident set size in %s.', timing_path);
measurement.peak_rss_bytes = peak_rss_bytes;
measurement.process_wall_time_s = process_wall_time;
measurement.backend = backend.name;
measurement.reported_unit = backend.reported_unit;
end

function seconds = parse_gnu_elapsed(value)
fields = split(string(value), ':');
numbers = str2double(fields);
if any(~isfinite(numbers)) || ~ismember(numel(numbers), [2, 3])
    seconds = NaN;
elseif numel(numbers) == 2
    seconds = 60 * numbers(1) + numbers(2);
else
    seconds = 3600 * numbers(1) + 60 * numbers(2) + numbers(3);
end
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
    'Peak-memory checkpoint is incomplete: %s', checkpoint_path);
assert(isequaln(checkpoint.checkpoint_config, cfg), ...
    ['Peak-memory checkpoint configuration changed. Archive the stale ', ...
    'checkpoint before rerunning: %s'], checkpoint_path);
rows = checkpoint.rows;
histories = checkpoint.histories;
validate_checkpoint_subset(rows, histories, cfg, checkpoint_path);
end

function archive_pre_rss_results(output_dir)
raw_path = fullfile(output_dir, 'peak_memory_scalability_raw.csv');
checkpoint_path = fullfile(output_dir, 'checkpoint.mat');
if ~isfile(raw_path) || isfile(checkpoint_path)
    return;
end
backup_root = fullfile(output_dir, 'legacy_pre_rss_results');
if ~exist(backup_root, 'dir')
    mkdir(backup_root);
end
backup_dir = tempname(backup_root);
mkdir(backup_dir);
entries = dir(output_dir);
for entry_idx = 1:numel(entries)
    entry = entries(entry_idx);
    if ~entry.isdir
        [copied, message] = copyfile(fullfile(entry.folder, entry.name), ...
            fullfile(backup_dir, entry.name));
        assert(copied, 'Could not preserve legacy result %s: %s', ...
            entry.name, message);
    end
end
end

function write_checkpoint(rows, histories, output_dir, cfg)
checkpoint_config = cfg;
checkpoint_path = fullfile(output_dir, 'checkpoint.mat');
temporary_path = [tempname(output_dir), '.mat'];
save(temporary_path, 'rows', 'histories', 'checkpoint_config', '-v7.3');
[moved, message] = movefile(temporary_path, checkpoint_path, 'f');
assert(moved, 'Could not update checkpoint: %s', message);
end

function validate_complete_checkpoint(rows, histories, cfg)
validate_checkpoint_subset(rows, histories, cfg, ...
    'completed peak-memory run');
actual = result_keys(rows);
expected = expected_keys(cfg);
assert(numel(actual) == numel(expected) ...
    && isequal(sort(actual), sort(expected)), ...
    'Peak-memory run is incomplete after checkpoint recovery.');
end

function validate_checkpoint_subset(rows, histories, cfg, source)
assert(numel(rows) == numel(histories), ...
    'Checkpoint row/history count mismatch: %s', source);
actual = result_keys(rows);
history_actual = history_keys(histories);
assert(numel(unique(actual)) == numel(actual), ...
    'Duplicate peak-memory configuration in checkpoint: %s', source);
assert(isequal(sort(actual), sort(history_actual)), ...
    'Checkpoint rows and histories do not match: %s', source);
assert(all(ismember(actual, expected_keys(cfg))), ...
    'Checkpoint contains a case outside the current scan: %s', source);
end

function present = has_checkpoint_result(rows, dimension, seed, materialize)
present = any(result_keys(rows) ...
    == make_result_key(dimension, seed, materialize));
end

function keys = expected_keys(cfg)
keys = strings(numel(cfg.sizes) * numel(cfg.seeds) * 2, 1);
key_idx = 0;
for dimension = cfg.sizes
    for seed = cfg.seeds
        for materialize = [false, true]
            key_idx = key_idx + 1;
            keys(key_idx) = make_result_key(dimension, seed, materialize);
        end
    end
end
end

function keys = result_keys(rows)
keys = strings(numel(rows), 1);
for row_idx = 1:numel(rows)
    row = rows(row_idx);
    keys(row_idx) = make_result_key(first_dimension(row.shape), ...
        row.seed, row.materialize_each_iteration);
end
end

function keys = history_keys(histories)
keys = strings(numel(histories), 1);
for history_idx = 1:numel(histories)
    history = histories(history_idx);
    keys(history_idx) = make_result_key(history.dimension, ...
        history.seed, string(history.variant) == "materialized-stop");
end
end

function dimension = first_dimension(shape)
dimension = str2double(extractBefore(string(shape), 'x'));
end

function key = make_result_key(dimension, seed, materialize)
key = string(dimension) + "|" + string(seed) + "|" ...
    + string(logical(materialize));
end

function literal = matlab_literal(value)
single_quote = char(39);
literal = [single_quote, strrep(char(value), single_quote, ...
    [single_quote, single_quote]), single_quote];
end

function quoted = shell_quote(value)
single_quote = char(39);
replacement = [single_quote, '"', single_quote, '"', single_quote];
quoted = [single_quote, strrep(char(value), single_quote, replacement), ...
    single_quote];
end

function write_text(path, contents)
file_id = fopen(path, 'w');
assert(file_id >= 0, 'Could not create text artifact: %s', path);
cleanup = onCleanup(@() fclose(file_id));
fprintf(file_id, '%s', contents);
end

function write_json(path, value)
write_text(path, jsonencode(value, PrettyPrint=true));
end

function value = output_or(output, field, fallback)
if isfield(output, field)
    value = output.(field);
else
    value = fallback;
end
end

function value = ternary(condition, if_true, if_false)
if condition
    value = if_true;
else
    value = if_false;
end
end
