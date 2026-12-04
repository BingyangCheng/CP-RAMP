function metadata = configure_benchmark_environment(cfg, output_dir)
%CONFIGURE_BENCHMARK_ENVIRONMENT Use a documented single-thread setting.

thread_count = 1;
if isfield(cfg, 'thread_count')
    thread_count = cfg.thread_count;
end
thread_value = num2str(thread_count);
setenv('OMP_NUM_THREADS', thread_value);
setenv('MKL_NUM_THREADS', thread_value);
setenv('OPENBLAS_NUM_THREADS', thread_value);
setenv('VECLIB_MAXIMUM_THREADS', thread_value);
maxNumCompThreads(thread_count);
warning('off', 'MATLAB:nearlySingularMatrix');
warning('off', 'MATLAB:singularMatrix');

metadata.profile = cfg.profile;
metadata.timestamp = char(datetime('now', 'TimeZone', 'local', ...
    'Format', 'yyyy-MM-dd''T''HH:mm:ssXXX'));
metadata.matlab_version = version;
metadata.computer = computer;
metadata.operating_system = system_dependent('getos');
metadata.thread_count = thread_count;
metadata.algorithm_seed_offset = cfg.algorithm_seed_offset;
if isfield(cfg, 'seeds')
    metadata.seeds = cfg.seeds;
end
if isfield(cfg, 'seed_set')
    metadata.seed_set = cfg.seed_set;
end
metadata.cpu_or_gpu = 'CPU';
metadata.runtime_label = 'reference implementation wall-clock time';
metadata.initialization_included = true;
metadata.preprocessing_included = true;
metadata.output_materialization_in_total_runtime = true;
metadata.numerical_condition_warnings_suppressed = true;

if nargin >= 2
    if ~exist(output_dir, 'dir')
        mkdir(output_dir);
    end
    file_id = fopen(fullfile(output_dir, 'environment.json'), 'w');
    assert(file_id >= 0, 'Could not create environment metadata.');
    cleanup = onCleanup(@() fclose(file_id));
    fprintf(file_id, '%s', jsonencode(metadata, PrettyPrint=true));
end
end
