function [raw_table, summary_table] = run_onsager_ablation_extended(profile, overrides)
%RUN_ONSAGER_ABLATION_EXTENDED Compare off, diagonal, and full reactions.

if nargin < 1
    profile = 'smoke';
end
cfg = default_experiment_config(profile);
defaults.shape = cfg.onsager.shape;
defaults.rank = cfg.onsager.rank;
defaults.initial_rank = cfg.onsager.initial_rank;
defaults.observation_ratio = cfg.onsager.observation_ratio;
defaults.output_name = 'onsager_ablation';
if nargin < 2
    overrides = struct();
end
experiment = merge_options(defaults, overrides);
cfg.onsager.shape = experiment.shape;
cfg.onsager.rank = experiment.rank;
cfg.onsager.initial_rank = experiment.initial_rank;
cfg.onsager.observation_ratio = experiment.observation_ratio;
output_dir = fullfile(cfg.results_root, experiment.output_name);
configure_benchmark_environment(cfg, output_dir);
rows = struct([]);
histories = struct([]);
row_idx = 0;
history_idx = 0;

% Diagonal and full reactions share the same fixed burn-in so that this
% experiment isolates reaction structure rather than activation timing.
variants = { ...
    struct('mode', 'off', 'start', inf, 'label', 'off'), ...
    struct('mode', 'diagonal', 'start', cfg.onsager.start_iter, ...
        'label', 'diagonal'), ...
    struct('mode', 'full', 'start', cfg.onsager.start_iter, ...
        'label', 'full')};

for seed = cfg.seeds
    data = make_synthetic_cp_data(cfg.onsager.shape, cfg.onsager.rank, ...
        cfg.snr_db, cfg.onsager.observation_ratio, seed, ...
        'gaussian', false);
    initialization_seed = cfg.algorithm_seed_offset + seed;
    for variant_idx = 1:numel(variants)
        variant = variants{variant_idx};
        opts = masked_options(cfg, data, initialization_seed, variant);
        out = run_cp_ramp_masked(data.observed, data.mask, opts);
        row_idx = row_idx + 1;
        rows = append_struct(rows, make_result_row('onsager_ablation', ...
            'CP-RAMP', variant.label, data, opts, out));
        history_idx = history_idx + 1;
        histories = append_struct(histories, ...
            make_history(variant.label, data, out));
    end
end

[raw_table, summary_table] = write_experiment_results(rows, histories, ...
    output_dir, "onsager_ablation", ...
    {'onsager_mode', 'onsager_start_iter', 'variant'});
plot_onsager_results(histories, output_dir);
end

function opts = masked_options(cfg, data, seed, variant)
opts.initial_rank = cfg.onsager.initial_rank;
opts.max_iters = cfg.max_iters;
opts.min_iters = cfg.min_iters;
opts.tol_sq = cfg.tol_sq;
opts.init = cfg.init;
opts.seed = seed;
opts.learn_rank = true;
opts.learn_noise = true;
opts.learn_prior = true;
opts.prior_variance = 1;
opts.prune_ratio = cfg.prune_ratio;
opts.prune_start_iter = cfg.prune_start;
opts.onsager_mode = variant.mode;
opts.onsager_start_iter = variant.start;
opts.noise_floor = cfg.noise_floor;
opts.target_nrmse = cfg.target_nrmse;
opts.truth_factors = data.tensor_factors;
opts.oracle_rank = false;
opts.oracle_noise = false;
opts.verbose = false;
end

function history = make_history(variant, data, out)
history.experiment = 'onsager_ablation';
history.method = 'CP-RAMP';
history.variant = variant;
history.seed = data.seed;
history.nrmse = out.nrmse_history;
history.timing = out.timing_history;
history.active_rank = out.active_rank_history;
end
