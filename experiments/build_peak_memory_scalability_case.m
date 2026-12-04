function [data, opts, label] = build_peak_memory_scalability_case(job)
%BUILD_PEAK_MEMORY_SCALABILITY_CASE Recreate one deterministic RSS case.

cfg = job.config;
dimensions = repmat(job.dimension, 1, 3);
data = make_synthetic_cp_observations(dimensions, cfg.rank, cfg.snr_db, ...
    cfg.observation_ratio, job.data_seed, 'gaussian');

opts.initial_rank = cfg.initial_rank;
opts.max_iters = cfg.max_iters;
opts.min_iters = cfg.min_iters;
opts.tol_sq = cfg.tol_sq;
opts.seed = job.initialization_seed;
opts.learn_rank = true;
opts.learn_noise = true;
opts.learn_prior = true;
opts.prior_variance = 1;
opts.prune_ratio = cfg.prune_ratio;
opts.prune_start_iter = cfg.prune_start_iter;
opts.prune_metric = 'prod';
opts.onsager_mode = 'diagonal_self_averaged';
opts.onsager_start_iter = cfg.onsager_start_iter;
opts.noise_floor = 1e-6;
opts.target_nrmse = cfg.target_nrmse;
opts.success_threshold_db = -10;
opts.truth_factors = data.tensor_factors;
opts.normalize_data = true;
opts.rescale_initialization = true;
opts.materialize_each_iteration = job.materialize_each_iteration;
opts.materialize_output = false;
opts.track_workspace_memory = true;
opts.case_name = shape_string(data.dimensions);
opts.oracle_rank = false;
opts.oracle_noise = false;
opts.verbose = false;
label = char(job.variant);
end
