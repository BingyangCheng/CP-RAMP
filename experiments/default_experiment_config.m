function cfg = default_experiment_config(profile)
%DEFAULT_EXPERIMENT_CONFIG Reproducible smoke and production settings.

if nargin < 1
    profile = 'smoke';
end
profile = validatestring(profile, {'smoke', 'production'});
paths = setup_experiments();

cfg.profile = profile;
cfg.paths = paths;
cfg.results_root = fullfile(paths.experiments, 'results', profile);
cfg.python_executable = getenv('CP_RAMP_PYTHON');
if isempty(cfg.python_executable)
    cfg.python_executable = 'python3';
end
cfg.bigamp_root = paths.gamp;
cfg.strict_dependencies = false;
cfg.thread_count = 1;
cfg.algorithm_seed_offset = 100000;

% The implementations monitor squared relative reconstruction change.
% A value of 1e-8 corresponds to a relative change of approximately 1e-4.
cfg.tol_sq = 1e-8;
cfg.target_nrmse = 1e-2;
cfg.snr_db = 10;
cfg.prune_start = 2;
cfg.onsager_start = 5;
cfg.prune_ratio = 0.1;
cfg.noise_floor = 1e-6;
cfg.init = 'rand';

if strcmp(profile, 'smoke')
    cfg.seeds = 1;
    cfg.max_iters = 6;
    cfg.min_iters = 2;

    cfg.full.shapes = {[8, 8, 8]};
    cfg.full.rank = 2;
    cfg.full.initial_rank_cap = 4;
    cfg.full.kadmon_max_iters = 4;

    cfg.fourth_order.primary_shape = [6, 7, 8, 9];
    cfg.fourth_order.second_shape = [5, 6, 7, 10];
    cfg.fourth_order.observation_ratios = 0.30;
    cfg.fourth_order.second_observation_ratio = 0.30;
    cfg.fourth_order.rank = 2;
    cfg.fourth_order.initial_rank_cap = 4;
    cfg.fourth_order.prune_ratio = cfg.prune_ratio;

    cfg.pruning.shape = [8, 8, 8];
    cfg.pruning.rank = 2;
    cfg.pruning.initial_rank = 4;
    cfg.pruning.observation_ratio = 0.35;
    cfg.pruning.thresholds = [0.03, 0.10];
    cfg.pruning.tol_sq = 1e-10;

    cfg.onsager.shape = [7, 7, 7];
    cfg.onsager.rank = 2;
    cfg.onsager.initial_rank = 3;
    cfg.onsager.observation_ratio = 0.40;
    cfg.onsager.start_iter = cfg.onsager_start;

    cfg.prior.shape = [8, 8, 8];
    cfg.prior.rank = 2;
    cfg.prior.initial_rank = 4;
    cfg.prior.observation_ratio = 0.35;
    cfg.prior.variances = [0.1, 10];
    cfg.prior.tol_sq = 1e-10;

    cfg.laplace.shape = [8, 8, 8];
    cfg.laplace.rank = 2;
    cfg.laplace.initial_rank = 4;
    cfg.laplace.observation_ratio = 0.35;
    cfg.laplace.snr_db = [5, 10];

    cfg.learning.shape = [8, 8, 8];
    cfg.learning.ranks = [2, 3];
    cfg.learning.initial_rank = 4;
    cfg.learning.observation_ratio = 0.35;
    cfg.learning.snr_db = [5, 10];
    cfg.learning.tol_sq = 1e-10;
else
    cfg.seeds = 1:10;
    cfg.max_iters = 1000;
    cfg.min_iters = 5;

    cfg.full.shapes = {[30, 30, 30], [40, 40, 40], ...
        [50, 50, 50], [60, 60, 60]};
    cfg.full.rank = 5;
    cfg.full.initial_rank_cap = inf;
    cfg.full.kadmon_max_iters = 100;

    cfg.fourth_order.primary_shape = [20, 30, 40, 50];
    cfg.fourth_order.second_shape = [16, 24, 32, 40];
    cfg.fourth_order.observation_ratios = [0.10, 0.20, 0.30, 0.50];
    cfg.fourth_order.second_observation_ratio = 0.20;
    cfg.fourth_order.rank = 5;
    cfg.fourth_order.initial_rank_cap = 50;
    cfg.fourth_order.prune_ratio = 0.05;

    cfg.pruning.shape = [50, 50, 50];
    cfg.pruning.rank = 5;
    cfg.pruning.initial_rank = 50;
    cfg.pruning.observation_ratio = 0.30;
    cfg.pruning.thresholds = [0, 0.01, 0.03, 0.10, 0.20, 0.30];
    cfg.pruning.tol_sq = 1e-10;

    % Main-text Onsager ablation and its supplementary aggregate table.
    cfg.onsager.shape = [60, 60, 60];
    cfg.onsager.rank = 10;
    cfg.onsager.initial_rank = 60;
    cfg.onsager.observation_ratio = 0.30;
    % Keep a common burn-in for both active reactions. The gate is not an
    % ablation variable because the reaction uses the learned noise scale.
    cfg.onsager.start_iter = cfg.onsager_start;

    cfg.prior.shape = [40, 40, 40];
    cfg.prior.rank = 5;
    cfg.prior.initial_rank = 20;
    cfg.prior.observation_ratio = 0.20;
    cfg.prior.variances = [0.01, 0.1, 1, 10, 100];
    cfg.prior.tol_sq = 1e-10;

    cfg.laplace.shape = [40, 40, 40];
    cfg.laplace.rank = 5;
    cfg.laplace.initial_rank = 20;
    cfg.laplace.observation_ratio = 0.20;
    cfg.laplace.snr_db = [0, 5, 10, 20];

    cfg.learning.shape = [50, 50, 50];
    cfg.learning.ranks = [3, 5, 8, 10];
    cfg.learning.initial_rank = 25;
    cfg.learning.observation_ratio = 0.20;
    cfg.learning.snr_db = [0, 5, 10, 20];
    cfg.learning.tol_sq = 1e-10;
end
end
