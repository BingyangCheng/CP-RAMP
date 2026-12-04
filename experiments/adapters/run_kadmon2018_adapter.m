function out = run_kadmon2018_adapter(data, options)
%RUN_KADMON2018_ADAPTER Run only the complete third-order Kadmon code.

defaults.python_executable = 'python3';
defaults.source_dir = '';
defaults.max_iters = 100;
defaults.damping = 0.5;
defaults.conv = 1e-12;
defaults.init = 1;
defaults.seed = 1;
defaults.target_nrmse = 1e-2;
opts = merge_options(defaults, options);

if data.order ~= 3 || data.observation_ratio ~= 1
    out = empty_algorithm_output('skipped', ...
        ['Kadmon 2018 is used only for complete third-order tensors; ', ...
        'it is not the unfolding TC-AMP baseline.']);
    return;
end
if isempty(opts.source_dir) || ~isfile(fullfile(opts.source_dir, 'AMP_TCA.py'))
    out = empty_algorithm_output('skipped', ...
        'Set BAYES_AMP_ROOT to a directory containing the reference AMP_TCA.py.');
    return;
end

runner = fullfile(fileparts(fileparts(mfilename('fullpath'))), ...
    'adapters', 'kadmon2018_runner.py');
dependency_command = sprintf('"%s" -c "import numpy"', ...
    opts.python_executable);
[dependency_status, dependency_message] = system(dependency_command);
if dependency_status ~= 0
    out = empty_algorithm_output('skipped', ...
        "Kadmon Python dependencies unavailable: " ...
        + strtrim(string(dependency_message)));
    return;
end

total_start = tic;
work_dir = tempname;
mkdir(work_dir);
cleanup = onCleanup(@() rmdir(work_dir, 's'));
output_path = fullfile(work_dir, 'output.npz');

write_binary(fullfile(work_dir, 'observed.bin'), data.noisy);
write_binary(fullfile(work_dir, 'x0.bin'), data.latent_factors{1});
write_binary(fullfile(work_dir, 'y0.bin'), data.latent_factors{2});
write_binary(fullfile(work_dir, 'z0.bin'), data.latent_factors{3});
metadata.dimensions = data.dimensions;
metadata.rank = data.rank_true;
metadata.noise_variance = data.noise_variance;
metadata.seed = opts.seed;
metadata.data_seed = data.seed;
metadata_file = fopen(fullfile(work_dir, 'metadata.json'), 'w');
assert(metadata_file >= 0, 'Could not create Kadmon metadata file.');
metadata_cleanup = onCleanup(@() fclose(metadata_file));
fprintf(metadata_file, '%s', jsonencode(metadata));
clear metadata_cleanup;

command = sprintf(['"%s" "%s" --input-dir "%s" --output "%s" ', ...
    '--source-dir "%s" --max-iters %d --damping %.17g ', ...
    '--conv %.17g --init %d'], opts.python_executable, runner, ...
    work_dir, output_path, opts.source_dir, opts.max_iters, ...
    opts.damping, opts.conv, opts.init);

python_start = toc(total_start);
[status_code, command_output] = system(command);
python_end = toc(total_start);
if status_code ~= 0
    out = empty_algorithm_output('failed', strtrim(command_output));
    out.runtime = toc(total_start);
    return;
end

reader = sprintf(['import json,numpy as np;', ...
    'd=np.load(r"%s");', ...
    'print(json.dumps({k:d[k].tolist() for k in d.files}))'], ...
    output_path);
[read_status, read_output] = system(sprintf('"%s" -c ''%s''', ...
    opts.python_executable, reader));
if read_status ~= 0
    out = empty_algorithm_output('failed', strtrim(read_output));
    out.runtime = toc(total_start);
    return;
end
payload = jsondecode(read_output);

factors = {double(payload.x), double(payload.y), double(payload.z)};
factors{1} = factors{1} / data.signal_scale;
nrmse_history = double(payload.nrmse_history(:));
iterations = max(numel(nrmse_history) - 1, 0);
timing_history = double(payload.timing_history(:));
algorithm_runtime = double(payload.runtime);
process_startup = max((python_end - python_start) - algorithm_runtime, 0);
timing_history = python_start + process_startup + timing_history;
target_index = find(nrmse_history <= opts.target_nrmse, 1);

out = empty_algorithm_output('ok', '');
out.factors = factors;
out.tensor = cp_ramp_reconstruct(factors);
out.estimated_rank = data.rank_true;
out.estimated_noise_variance = data.noise_variance;
out.nrmse_history = nrmse_history;
out.timing_history = timing_history;
out.active_rank_history = data.rank_true * ones(size(nrmse_history));
out.runtime = toc(total_start);
out.algorithm_runtime = algorithm_runtime;
if ~isempty(target_index)
    out.time_to_target = timing_history(target_index);
end
out.iterations = iterations;
out.converged = iterations < opts.max_iters;
out.success = isfinite(nrmse_history(end)) && nrmse_history(end) < 1;
end

function write_binary(path, value)
file_id = fopen(path, 'w', 'ieee-le');
assert(file_id >= 0, 'Could not create Kadmon binary input.');
cleanup = onCleanup(@() fclose(file_id));
fwrite(file_id, double(value), 'double');
end
