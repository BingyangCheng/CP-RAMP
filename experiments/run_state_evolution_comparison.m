function trajectories = run_state_evolution_comparison(profile)
%RUN_STATE_EVOLUTION_COMPARISON Compare trajectories with matched q0.

if nargin < 1
    profile = 'smoke';
end
cfg = default_experiment_config(profile);
if strcmp(cfg.profile, 'smoke')
    dimension = 10;
    true_rank = 2;
    iterations = 8;
else
    dimension = 100;
    true_rank = 5;
    iterations = 10;
end
ratios = [0.1, 0.3, 0.5];
dimensions = repmat(dimension, 1, 3);
q0 = 0.02;
output_dir = fullfile(cfg.results_root, 'state_evolution_comparison');
configure_benchmark_environment(cfg, output_dir);

blocks = cell(numel(ratios), numel(cfg.seeds));
for ratio_index = 1:numel(ratios)
    ratio = ratios(ratio_index);
    for seed_index = 1:numel(cfg.seeds)
        seed = cfg.seeds(seed_index);
        initialization_seed = cfg.algorithm_seed_offset + seed;
        data = make_synthetic_cp_observations(dimensions, true_rank, ...
            cfg.snr_db, ratio, seed, 'gaussian');
        se = run_CP_RAMP_SE(dimensions, true_rank, ones(true_rank, 1), ...
            data.noise_variance, ratio, iterations, 0, q0);
        initial = matched_gaussian_initialization( ...
            data.tensor_factors, q0, initialization_seed);
        opts.initial_rank = true_rank;
        opts.max_iters = iterations;
        opts.min_iters = iterations + 1;
        opts.seed = initialization_seed;
        opts.learn_rank = false;
        opts.learn_prior = false;
        opts.learn_noise = false;
        opts.known_noise_variance = data.noise_variance;
        opts.onsager_start_iter = 1;
        opts.initial_factor_means = initial.means;
        opts.initial_factor_covariances = initial.covariances;
        opts.normalize_data = false;
        opts.rescale_initialization = false;
        opts.materialize_output = false;
        opts.truth_factors = data.tensor_factors;
        empirical = nan(iterations, 1);
        try
            out = run_cp_ramp_sparse_observed(data, opts);
            empirical(1:out.iterations) = linear_to_db(out.nrmse_history);
            status = out.status;
            message = out.message;
        catch exception
            status = "failed";
            message = string(exception.message);
        end
        blocks{ratio_index, seed_index} = table((1:iterations).', ...
            repmat(ratio, iterations, 1), repmat(seed, iterations, 1), ...
            repmat(initialization_seed, iterations, 1), repmat(q0, iterations, 1), ...
            empirical, se.nrmse_db(:), repmat(status, iterations, 1), ...
            repmat(message, iterations, 1), 'VariableNames', ...
            {'iteration', 'observation_ratio', 'seed', 'initialization_seed', ...
            'q0', 'empirical_nrmse_db', 'se_nrmse_db', 'status', 'message'});
    end
end
trajectories = vertcat(blocks{:});
writetable(trajectories, fullfile(output_dir, 'se_trajectories.csv'));
plot_comparison(trajectories, ratios, output_dir);
end

function plot_comparison(trajectories, ratios, output_dir)
fig = figure('Visible', 'off', 'Color', 'w');
ax = axes(fig);
hold(ax, 'on');
colors = lines(numel(ratios));
for index = 1:numel(ratios)
    ratio = ratios(index);
    rows = trajectories(trajectories.observation_ratio == ratio & ...
        trajectories.status == "ok", :);
    if isempty(rows)
        continue;
    end
    averaged = groupsummary(rows, 'iteration', 'mean', ...
        {'empirical_nrmse_db', 'se_nrmse_db'});
    plot(ax, averaged.iteration, averaged.mean_empirical_nrmse_db, '-', ...
        'Color', colors(index, :), 'DisplayName', sprintf('CP-RAMP, \\rho = %.1f', ratio));
    plot(ax, averaged.iteration, averaged.mean_se_nrmse_db, '--', ...
        'Color', colors(index, :), 'DisplayName', sprintf('SE, \\rho = %.1f', ratio));
end
xlabel(ax, 'Iteration');
ylabel(ax, 'NRMSE (dB)');
legend(ax, 'Location', 'best');
grid(ax, 'on');
exportgraphics(fig, fullfile(output_dir, 'SE.pdf'), 'ContentType', 'vector');
close(fig);
end
