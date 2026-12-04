function run_peak_memory_scalability_worker(job_path, result_path)
%RUN_PEAK_MEMORY_SCALABILITY_WORKER Execute one case in a fresh process.
%
% This function is launched by run_peak_memory_scalability. Running it
% directly is useful only when diagnosing a retained process artifact.

setup_experiments();
payload = load(job_path, 'job');
assert(isfield(payload, 'job'), 'Job file does not contain job: %s', ...
    job_path);
job = payload.job;
assert(job.schema_version == 1, 'Unsupported peak-memory job schema.');
configure_benchmark_environment(struct( ...
    'profile', job.config.profile, ...
    'algorithm_seed_offset', 100000, 'thread_count', 1));
[data, opts] = build_peak_memory_scalability_case(job);
try
    out = run_cp_ramp_sparse_observed(data, opts);
catch exception
    out = empty_algorithm_output('failed', exception.message);
    out.materialize_each_iteration = job.materialize_each_iteration;
    out.materialize_output = false;
end

temporary_path = [tempname(fileparts(result_path)), '.mat'];
save(temporary_path, 'out', '-v7.3');
[moved, message] = movefile(temporary_path, result_path, 'f');
assert(moved, 'Could not publish worker result: %s', message);
end
