function [raw_table, summary_table] = run_full_observed_benchmark(profile)
%RUN_FULL_OBSERVED_BENCHMARK CP-RAMP, PCPD-GH, and Bayes-AMP.

if nargin < 1
    profile = 'smoke';
end
cfg = default_experiment_config(profile);
output_dir = fullfile(cfg.results_root, 'full_observed');
configure_benchmark_environment(cfg, output_dir);
rows = struct([]);
histories = struct([]);
row_idx = 0;
history_idx = 0;

for shape_idx = 1:numel(cfg.full.shapes)
    dimensions = cfg.full.shapes{shape_idx};
    for seed = cfg.seeds
        % Kadmon's source normalization is used for the shared benchmark.
        data = make_synthetic_cp_data(dimensions, cfg.full.rank, ...
            cfg.snr_db, 1, seed, 'gaussian', true);
        initialization_seed = cfg.algorithm_seed_offset + seed;
        initial_rank = min(max(dimensions), cfg.full.initial_rank_cap);

        adaptive_opts = common_cp_ramp_options(cfg, data, initial_rank, ...
            initialization_seed);
        adaptive_opts.learn_rank = true;
        adaptive_opts.learn_noise = true;
        adaptive_opts.oracle_rank = false;
        adaptive_opts.oracle_noise = false;
        adaptive = run_cp_ramp_complete(data.noisy, adaptive_opts);
        [rows, histories, row_idx, history_idx] = append_result( ...
            rows, histories, row_idx, history_idx, ...
            'full_observed', 'CP-RAMP', 'adaptive', data, ...
            adaptive_opts, adaptive);

        oracle_opts = common_cp_ramp_options(cfg, data, ...
            data.rank_true, initialization_seed);
        oracle_opts.learn_rank = false;
        oracle_opts.learn_noise = false;
        oracle_opts.known_noise_variance = data.noise_variance;
        oracle_opts.oracle_rank = true;
        oracle_opts.oracle_noise = true;
        oracle = run_cp_ramp_complete(data.noisy, oracle_opts);
        [rows, histories, row_idx, history_idx] = append_result( ...
            rows, histories, row_idx, history_idx, ...
            'full_observed', 'CP-RAMP', 'oracle', data, ...
            oracle_opts, oracle);

        cheng_opts.max_iters = cfg.max_iters;
        cheng_opts.tol = sqrt(cfg.tol_sq);
        cheng_opts.initial_rank = 2 * max(dimensions);
        cheng_opts.init = cfg.init;
        cheng_opts.target_nrmse = cfg.target_nrmse;
        cheng_opts.truth_factors = data.tensor_factors;
        cheng_opts.cheng_root = cfg.paths.cheng;
        cheng_opts.seed = initialization_seed;
        cheng_opts.learn_rank = true;
        cheng_opts.learn_noise = true;
        cheng_opts.oracle_rank = false;
        cheng_opts.oracle_noise = false;
        cheng = run_cheng2022_adapter(data.noisy, cheng_opts);
        [rows, histories, row_idx, history_idx] = append_result( ...
            rows, histories, row_idx, history_idx, ...
            'full_observed', 'Cheng 2022 PCPD-GH', 'adaptive', ...
            data, cheng_opts, cheng);

        kadmon_opts.python_executable = cfg.python_executable;
        kadmon_opts.source_dir = cfg.paths.kadmon;
        kadmon_opts.max_iters = cfg.full.kadmon_max_iters;
        kadmon_opts.damping = 0.5;
        kadmon_opts.conv = 1e-12;
        kadmon_opts.init = 1;
        kadmon_opts.seed = initialization_seed;
        kadmon_opts.initial_rank = data.rank_true;
        kadmon_opts.target_nrmse = cfg.target_nrmse;
        kadmon_opts.learn_rank = false;
        kadmon_opts.learn_noise = false;
        kadmon_opts.oracle_rank = true;
        kadmon_opts.oracle_noise = true;
        kadmon = run_kadmon2018_adapter(data, kadmon_opts);
        [rows, histories, row_idx, history_idx] = append_result( ...
            rows, histories, row_idx, history_idx, ...
            'full_observed', 'Bayes-AMP', ...
            'oracle rank/noise', data, kadmon_opts, kadmon);
    end
end

[raw_table, summary_table] = write_experiment_results(rows, histories, ...
    output_dir, "full_observed", {'method', 'variant', 'shape'});
plot_full_observed_results(raw_table, output_dir);
end

function opts = common_cp_ramp_options(cfg, data, initial_rank, seed)
opts.initial_rank = initial_rank;
opts.max_iters = cfg.max_iters;
opts.min_iters = cfg.min_iters;
opts.tol_sq = cfg.tol_sq;
opts.init = cfg.init;
opts.seed = seed;
opts.learn_prior = true;
opts.prior_variance = 1;
opts.prune_ratio = cfg.prune_ratio;
opts.prune_start_iter = cfg.prune_start;
opts.onsager_mode = 'full';
opts.onsager_start_iter = cfg.onsager_start;
opts.noise_floor = cfg.noise_floor;
opts.target_nrmse = cfg.target_nrmse;
opts.truth_factors = data.tensor_factors;
opts.verbose = false;
end

function [rows, histories, row_idx, history_idx] = append_result( ...
        rows, histories, row_idx, history_idx, experiment, method, ...
        variant, data, opts, out)
row_idx = row_idx + 1;
rows = append_struct(rows, make_result_row(experiment, method, variant, ...
    data, opts, out));
history_idx = history_idx + 1;
history.experiment = experiment;
history.method = method;
history.variant = variant;
history.shape = shape_string(data.dimensions);
history.seed = data.seed;
history.nrmse = out.nrmse_history;
history.timing = out.timing_history;
history.active_rank = out.active_rank_history;
histories = append_struct(histories, history);
end
