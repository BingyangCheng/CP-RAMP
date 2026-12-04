function [raw_table, summary_table] = ...
        run_rank_noise_learning_accuracy(profile, seed_set)
%RUN_RANK_NOISE_LEARNING_ACCURACY Joint rank and noise estimation.

if nargin < 1
    profile = 'smoke';
end
if nargin < 2
    seed_set = 'paper';
end
seed_set = validatestring(seed_set, {'paper', 'original'});
cfg = default_experiment_config(profile);
experiment_seeds = cfg.seeds;
if strcmp(cfg.profile, 'production') && strcmp(seed_set, 'paper')
    experiment_seeds = [1:6, 8:11];
end
directory = 'rank_noise_learning';
if strcmp(seed_set, 'original')
    directory = 'rank_noise_learning_original_seeds';
end
output_dir = fullfile(cfg.results_root, directory);
cfg.seeds = experiment_seeds;
cfg.seed_set = seed_set;
configure_benchmark_environment(cfg, output_dir);
rows = struct([]);
histories = struct([]);
row_idx = 0;

for true_rank = cfg.learning.ranks
    for snr_db = cfg.learning.snr_db
        for seed = experiment_seeds
            data = make_synthetic_cp_data(cfg.learning.shape, true_rank, ...
                snr_db, cfg.learning.observation_ratio, seed, ...
                'gaussian', false);
            initialization_seed = cfg.algorithm_seed_offset + seed;
            opts = masked_options(cfg, data, initialization_seed);
            try
                out = run_cp_ramp_masked(data.observed, data.mask, opts);
            catch exception
                out = empty_algorithm_output('failed', exception.message);
            end
            row_idx = row_idx + 1;
            rows = append_struct(rows, make_result_row( ...
                'rank_noise_learning', 'CP-RAMP', 'adaptive', ...
                data, opts, out));
        end
    end
end

[raw_table, summary_table] = write_experiment_results(rows, histories, ...
    output_dir, "rank_noise_learning", {'true_rank', 'snr_db'});
plot_learning(raw_table, output_dir);
end

function opts = masked_options(cfg, data, seed)
opts.initial_rank = max(cfg.learning.initial_rank, data.rank_true);
opts.max_iters = cfg.max_iters;
opts.min_iters = cfg.min_iters;
opts.tol_sq = cfg.learning.tol_sq;
opts.init = cfg.init;
opts.seed = seed;
opts.learn_rank = true;
opts.learn_noise = true;
opts.learn_prior = true;
opts.prior_variance = 1;
opts.prune_ratio = cfg.prune_ratio;
opts.prune_start_iter = cfg.prune_start;
opts.onsager_mode = 'diagonal';
opts.onsager_start_iter = cfg.onsager_start;
opts.noise_floor = cfg.noise_floor;
opts.target_nrmse = cfg.target_nrmse;
opts.truth_factors = data.tensor_factors;
opts.oracle_rank = false;
opts.oracle_noise = false;
opts.verbose = false;
end

function plot_learning(raw_table, output_dir)
valid = raw_table.status == "ok";
if ~any(valid)
    return;
end
style = experiment_plot_style();
figure_handle = figure('Visible', 'off');
tiledlayout(1, 3);
nexttile;
scatter(raw_table.true_rank(valid), raw_table.estimated_rank(valid), ...
    style.marker_size^2, raw_table.snr_db(valid), 'filled', ...
    'MarkerEdgeColor', 'none');
hold on;
limits = [min(raw_table.true_rank(valid)), max(raw_table.true_rank(valid))];
plot(limits, limits, 'k--', 'LineWidth', style.secondary_line_width);
xlabel('True rank');
ylabel('Estimated rank');
grid on;
set(gca, 'LineWidth', style.axes_line_width);
colorbar;
nexttile;
loglog(raw_table.noise_variance_true(valid), ...
    raw_table.noise_variance_est(valid), 'o', ...
    'Color', style.colors.blue, 'LineWidth', style.line_width, ...
    'MarkerSize', style.marker_size, 'MarkerFaceColor', 'w');
hold on;
noise_limits = [min(raw_table.noise_variance_true(valid)), ...
    max(raw_table.noise_variance_true(valid))];
plot(noise_limits, noise_limits, 'k--', ...
    'LineWidth', style.secondary_line_width);
xlabel('True noise variance');
ylabel('Estimated noise variance');
grid on;
set(gca, 'LineWidth', style.axes_line_width);
nexttile;
scatter(raw_table.snr_db(valid), raw_table.nrmse_full_db(valid), ...
    style.marker_size^2, raw_table.true_rank(valid), 'filled', ...
    'MarkerEdgeColor', 'none');
xlabel('SNR (dB)');
ylabel('NRMSE (dB)');
grid on;
set(gca, 'LineWidth', style.axes_line_width);
colorbar;
exportgraphics(figure_handle, fullfile(output_dir, ...
    'rank_noise_learning_accuracy.pdf'), 'ContentType', 'vector');
close(figure_handle);
end
