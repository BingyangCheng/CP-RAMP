function [raw_table, summary_table] = run_laplace_noise_mismatch(profile)
%RUN_LAPLACE_NOISE_MISMATCH Gaussian likelihood under heavy-tailed noise.

if nargin < 1
    profile = 'smoke';
end
cfg = default_experiment_config(profile);
output_dir = fullfile(cfg.results_root, 'laplace_noise_mismatch');
configure_benchmark_environment(cfg, output_dir);
rows = struct([]);
histories = struct([]);
row_idx = 0;

for snr_db = cfg.laplace.snr_db
    for seed = cfg.seeds
        for noise_type = ["gaussian", "laplace"]
            data = make_synthetic_cp_data(cfg.laplace.shape, ...
                cfg.laplace.rank, snr_db, ...
                cfg.laplace.observation_ratio, seed, ...
                char(noise_type), false);
            initialization_seed = cfg.algorithm_seed_offset + seed;
            opts = masked_options(cfg, data, initialization_seed);
            out = run_cp_ramp_masked(data.observed, data.mask, opts);
            row_idx = row_idx + 1;
            rows = append_struct(rows, make_result_row( ...
                'laplace_noise_mismatch', 'CP-RAMP', ...
                noise_type + " noise", data, opts, out));
        end
    end
end

[raw_table, summary_table] = write_experiment_results(rows, histories, ...
    output_dir, "laplace_noise_mismatch", ...
    {'noise_type', 'snr_db'});
write_relative_degradation(raw_table, output_dir);
plot_laplace(raw_table, output_dir);
end

function write_relative_degradation(raw_table, output_dir)
gaussian = raw_table(raw_table.noise_type == "gaussian", :);
laplace = raw_table(raw_table.noise_type == "laplace", :);
gaussian = sortrows(gaussian, {'snr_db', 'seed'});
laplace = sortrows(laplace, {'snr_db', 'seed'});
assert(isequal(gaussian.snr_db, laplace.snr_db) ...
    && isequal(gaussian.seed, laplace.seed));
degradation = gaussian(:, {'snr_db', 'seed'});
degradation.nrmse_degradation_db = laplace.nrmse_full_db ...
    - gaussian.nrmse_full_db;
degradation.rank_recovery_change = laplace.rank_exact ...
    - gaussian.rank_exact;
degradation.noise_error_change = laplace.noise_relative_error ...
    - gaussian.noise_relative_error;
writetable(degradation, fullfile(output_dir, ...
    'laplace_relative_degradation.csv'));
end

function opts = masked_options(cfg, data, seed)
opts.initial_rank = cfg.laplace.initial_rank;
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
opts.onsager_mode = 'diagonal';
opts.onsager_start_iter = cfg.onsager_start;
opts.noise_floor = cfg.noise_floor;
opts.target_nrmse = cfg.target_nrmse;
opts.truth_factors = data.tensor_factors;
opts.oracle_rank = false;
opts.oracle_noise = false;
opts.verbose = false;
end

function plot_laplace(raw_table, output_dir)
valid = raw_table.status == "ok";
if ~any(valid)
    return;
end
labels = unique(raw_table.noise_type(valid), 'stable');
style = experiment_plot_style();
figure_handle = figure('Visible', 'off');
tiledlayout(1, 3);
for tile_idx = 1:3
    nexttile(tile_idx);
    hold on;
end
for idx = 1:numel(labels)
    selected = valid & raw_table.noise_type == labels(idx);
    selected_table = raw_table(selected, :);
    [snr_values, ~, group] = unique(selected_table.snr_db);
    mean_nrmse = splitapply(@mean, selected_table.nrmse_full_db, group);
    std_nrmse = splitapply(@std, selected_table.nrmse_full_db, group);
    mean_rank = splitapply(@mean, selected_table.rank_exact, group);
    std_rank = splitapply(@std, selected_table.rank_exact, group);
    mean_noise = splitapply(@mean, ...
        selected_table.noise_relative_error, group);
    std_noise = splitapply(@std, ...
        selected_table.noise_relative_error, group);
    if contains(lower(labels(idx)), "laplace")
        color = style.colors.orange;
        marker = 's';
    else
        color = style.colors.blue;
        marker = 'o';
    end
    nexttile(1);
    errorbar(snr_values, mean_nrmse, std_nrmse, ...
        'Color', color, 'Marker', marker, 'LineStyle', '-', ...
        'LineWidth', style.line_width, 'MarkerSize', style.marker_size, ...
        'MarkerFaceColor', 'w', 'DisplayName', labels(idx));
    nexttile(2);
    errorbar(snr_values, mean_rank, std_rank, ...
        'Color', color, 'Marker', marker, 'LineStyle', '-', ...
        'LineWidth', style.line_width, 'MarkerSize', style.marker_size, ...
        'MarkerFaceColor', 'w', 'DisplayName', labels(idx));
    nexttile(3);
    errorbar(snr_values, mean_noise, std_noise, ...
        'Color', color, 'Marker', marker, 'LineStyle', '-', ...
        'LineWidth', style.line_width, 'MarkerSize', style.marker_size, ...
        'MarkerFaceColor', 'w', 'DisplayName', labels(idx));
end
nexttile(1);
xlabel('SNR (dB)');
ylabel('NRMSE (dB)');
grid on;
set(gca, 'LineWidth', style.axes_line_width);
legend('Location', 'best', 'Box', 'off');
nexttile(2);
xlabel('SNR (dB)');
ylabel('Exact rank recovery');
grid on;
set(gca, 'LineWidth', style.axes_line_width);
legend('Location', 'best', 'Box', 'off');
nexttile(3);
xlabel('SNR (dB)');
ylabel('Noise variance relative error');
grid on;
set(gca, 'LineWidth', style.axes_line_width);
legend('Location', 'best', 'Box', 'off');
exportgraphics(figure_handle, fullfile(output_dir, ...
    'laplace_mismatch.pdf'), 'ContentType', 'vector');
close(figure_handle);
end
