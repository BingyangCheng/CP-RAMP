function [raw, summary] = run_cubic_sweeps(profile, experiment)
%RUN_CUBIC_SWEEPS Run the cubic baseline sweeps or the rank/noise ablation.

if nargin < 1
    profile = 'smoke';
end
if nargin < 2
    experiment = 'baselines';
end
experiment = validatestring(experiment, {'baselines', 'hyperparameters'});
cfg = default_experiment_config(profile);
cases = experiment_cases(cfg.profile, experiment);
output_dir = fullfile(cfg.results_root, ['cubic_', experiment]);
configure_benchmark_environment(cfg, output_dir);

rows = struct([]);
for case_index = 1:size(cases, 1)
    dimension = cases(case_index, 1);
    true_rank = cases(case_index, 2);
    observation_ratio = cases(case_index, 3);
    for seed = cfg.seeds
        data = make_synthetic_cp_data(repmat(dimension, 1, 3), ...
            true_rank, cfg.snr_db, observation_ratio, seed, 'gaussian');
        opts = solver_options(cfg, data);
        if strcmp(experiment, 'hyperparameters')
            rows = append_ablation(rows, data, opts);
        else
            rows = append_baselines(rows, data, opts, cfg);
        end
    end
end
[raw, summary] = write_experiment_results(rows, struct([]), output_dir, ...
    "cubic_" + string(experiment), ...
    {'shape', 'true_rank', 'observation_ratio', 'method', 'variant'});
end

function cases = experiment_cases(profile, experiment)
if strcmp(profile, 'smoke')
    cases = [8, 2, 0.3];
elseif strcmp(experiment, 'hyperparameters')
    cases = [repmat([100, 20], 5, 1), (0.1:0.05:0.3).'];
else
    cases = unique([ ...
        [60; 80; 100; 120], repmat([20, 0.2], 4, 1); ...
        repmat(100, 5, 1), (5:5:25).', repmat(0.2, 5, 1); ...
        repmat([100, 20], 5, 1), [0.1; 0.15; 0.2; 0.25; 0.3]], 'rows', 'stable');
end
end

function opts = solver_options(cfg, data)
opts.initial_rank = max(data.dimensions);
opts.seed = cfg.algorithm_seed_offset + data.seed;
opts.max_iters = cfg.max_iters;
opts.min_iters = cfg.min_iters;
opts.tol_sq = cfg.tol_sq;
opts.prune_ratio = cfg.prune_ratio;
opts.prune_start_iter = cfg.prune_start;
opts.onsager_mode = 'diagonal';
opts.onsager_start_iter = cfg.onsager_start;
opts.noise_floor = cfg.noise_floor;
opts.truth_factors = data.tensor_factors;
opts.learn_rank = true;
opts.learn_noise = true;
opts.learn_prior = true;
opts.oracle_rank = false;
opts.oracle_noise = false;
end

function rows = append_ablation(rows, data, opts)
adaptive_rank = opts.initial_rank;
variants = ["L/L", "F/L", "L/F", "F/F"];
for index = 1:numel(variants)
    opts.learn_noise = ismember(index, [1, 3]);
    opts.learn_rank = ismember(index, [1, 2]);
    opts.oracle_noise = ~opts.learn_noise;
    opts.oracle_rank = ~opts.learn_rank;
    opts.known_noise_variance = data.noise_variance;
    opts.initial_rank = adaptive_rank;
    if opts.oracle_rank
        opts.initial_rank = data.rank_true;
    end
    out = run_cp_ramp_masked(data.observed, data.mask, opts);
    rows = append_struct(rows, make_result_row('cubic_hyperparameters', ...
        'CP-RAMP', variants(index), data, opts, out));
end
end

function rows = append_baselines(rows, data, opts, cfg)
out = run_cp_ramp_masked(data.observed, data.mask, opts);
rows = append_struct(rows, make_result_row('cubic_baselines', ...
    'CP-RAMP', 'adaptive', data, opts, out));

fbcp = struct('bcpf_root', cfg.paths.bcpf, 'tol', 1e-6, ...
    'max_iters', cfg.max_iters, 'initial_rank', opts.initial_rank, ...
    'seed', opts.seed, 'truth_factors', {data.tensor_factors}, ...
    'learn_rank', true, 'learn_noise', true, 'learn_prior', true);
out = run_fbcp_adapter(data.observed, data.mask, fbcp);
rows = append_struct(rows, make_result_row('cubic_baselines', ...
    'FBCP', 'adaptive', data, fbcp, out));

tcamp = struct('rank', data.rank_true, 'initial_rank', data.rank_true, ...
    'seed', opts.seed, 'max_iters', cfg.max_iters, 'tol', 1e-4, ...
    'unfolding_mode', 1, ...
    'bigamp_root', cfg.bigamp_root, 'truth_tensor', data.clean, ...
    'oracle_rank', true, 'learn_noise', true);
out = run_tcamp_unfolding_adapter(data.observed, data.mask, tcamp);
rows = append_struct(rows, make_result_row('cubic_baselines', ...
    'TC-AMP', 'oracle rank', data, tcamp, out));
end
