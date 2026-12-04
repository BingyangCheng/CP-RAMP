function [raw_table, summary_table] = run_prior_variance_mismatch(profile)
%RUN_PRIOR_VARIANCE_MISMATCH Fixed versus learned prior scale.

if nargin < 1
    profile = 'smoke';
end
cfg = default_experiment_config(profile);
output_dir = fullfile(cfg.results_root, 'prior_variance_mismatch');
configure_benchmark_environment(cfg, output_dir);
rows = struct([]);
histories = struct([]);
row_idx = 0;

for seed = cfg.seeds
    data = make_synthetic_cp_data(cfg.prior.shape, cfg.prior.rank, ...
        cfg.snr_db, cfg.prior.observation_ratio, seed, ...
        'gaussian', false);
    initialization_seed = cfg.algorithm_seed_offset + seed;
    for prior_variance = cfg.prior.variances
        for learn_prior = [false, true]
            opts = masked_options(cfg, data, initialization_seed, ...
                prior_variance, learn_prior);
            out = run_cp_ramp_masked(data.observed, data.mask, opts);
            if learn_prior
                variant = 'learned prior';
            else
                variant = 'fixed prior';
            end
            row_idx = row_idx + 1;
            rows = append_struct(rows, make_result_row( ...
                'prior_variance_mismatch', 'CP-RAMP', variant, ...
                data, opts, out));
        end
    end
end

[raw_table, summary_table] = write_experiment_results(rows, histories, ...
    output_dir, "prior_variance_mismatch", ...
    {'variant', 'prior_variance'});
plot_prior(raw_table, output_dir);
end

function opts = masked_options(cfg, data, seed, prior_variance, learn_prior)
opts.initial_rank = cfg.prior.initial_rank;
opts.max_iters = cfg.max_iters;
opts.min_iters = cfg.min_iters;
opts.tol_sq = cfg.prior.tol_sq;
opts.init = cfg.init;
opts.seed = seed;
opts.learn_rank = true;
opts.learn_noise = true;
opts.learn_prior = learn_prior;
opts.prior_variance = prior_variance;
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

function plot_prior(raw_table, output_dir)
valid = raw_table.status == "ok";
if ~any(valid)
    return;
end
labels = unique(raw_table.variant(valid), 'stable');
style = experiment_plot_style();
figure_handle = figure('Visible', 'off');
tiledlayout(1, 3);
for tile_idx = 1:3
    nexttile(tile_idx);
    hold on;
end
for idx = 1:numel(labels)
    selected = valid & raw_table.variant == labels(idx);
    selected_table = raw_table(selected, :);
    [prior_variances, ~, group] = unique(selected_table.prior_variance);
    mean_nrmse = splitapply(@mean, selected_table.nrmse_full_db, group);
    std_nrmse = splitapply(@std, selected_table.nrmse_full_db, group);
    mean_rank = splitapply(@mean, selected_table.estimated_rank, group);
    std_rank = splitapply(@std, selected_table.estimated_rank, group);
    mean_prior = splitapply(@mean, ...
        selected_table.prior_variance_est, group);
    std_prior = splitapply(@std, ...
        selected_table.prior_variance_est, group);
    if contains(lower(labels(idx)), "learned")
        color = style.colors.orange;
        marker = 's';
    else
        color = style.colors.blue;
        marker = 'o';
    end
    nexttile(1);
    errorbar(prior_variances, mean_nrmse, std_nrmse, ...
        'Color', color, 'Marker', marker, 'LineStyle', '-', ...
        'LineWidth', style.line_width, 'MarkerSize', style.marker_size, ...
        'MarkerFaceColor', 'w', 'DisplayName', labels(idx));
    nexttile(2);
    errorbar(prior_variances, mean_rank, std_rank, ...
        'Color', color, 'Marker', marker, 'LineStyle', '-', ...
        'LineWidth', style.line_width, 'MarkerSize', style.marker_size, ...
        'MarkerFaceColor', 'w', 'DisplayName', labels(idx));
    nexttile(3);
    errorbar(prior_variances, mean_prior, std_prior, ...
        'Color', color, 'Marker', marker, 'LineStyle', '-', ...
        'LineWidth', style.line_width, 'MarkerSize', style.marker_size, ...
        'MarkerFaceColor', 'w', 'DisplayName', labels(idx));
end
nexttile(1);
set(gca, 'XScale', 'log');
xlabel('Initial prior variance');
ylabel('NRMSE (dB)');
grid on;
set(gca, 'LineWidth', style.axes_line_width);
legend('Location', 'best', 'Box', 'off');
nexttile(2);
set(gca, 'XScale', 'log');
xlabel('Initial prior variance');
ylabel('Estimated rank');
grid on;
set(gca, 'LineWidth', style.axes_line_width);
legend('Location', 'best', 'Box', 'off');
nexttile(3);
set(gca, 'XScale', 'log');
xlabel('Initial prior variance');
ylabel('Final mean prior variance');
grid on;
set(gca, 'LineWidth', style.axes_line_width);
legend('Location', 'best', 'Box', 'off');
exportgraphics(figure_handle, fullfile(output_dir, ...
    'prior_variance_robustness.pdf'), 'ContentType', 'vector');
close(figure_handle);
end
