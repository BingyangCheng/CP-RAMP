function [raw_table, summary_table] = ...
        run_fourth_order_completion_benchmark(profile)
%RUN_FOURTH_ORDER_COMPLETION_BENCHMARK Non-cubic fourth-order comparison.

if nargin < 1
    profile = 'smoke';
end
cfg = default_experiment_config(profile);
output_dir = fullfile(cfg.results_root, 'fourth_order_completion');
configure_benchmark_environment(cfg, output_dir);
rows = struct([]);
histories = struct([]);
row_idx = 0;
history_idx = 0;

cases = cell(numel(cfg.fourth_order.observation_ratios) + 1, 2);
for ratio_idx = 1:numel(cfg.fourth_order.observation_ratios)
    cases{ratio_idx, 1} = cfg.fourth_order.primary_shape;
    cases{ratio_idx, 2} = cfg.fourth_order.observation_ratios(ratio_idx);
end
cases{end, 1} = cfg.fourth_order.second_shape;
cases{end, 2} = cfg.fourth_order.second_observation_ratio;

for case_idx = 1:size(cases, 1)
    dimensions = cases{case_idx, 1};
    observation_ratio = cases{case_idx, 2};
    for seed = cfg.seeds
        data = make_synthetic_cp_data(dimensions, ...
            cfg.fourth_order.rank, cfg.snr_db, observation_ratio, ...
            seed, 'gaussian', false);
        initialization_seed = cfg.algorithm_seed_offset + seed;
        initial_rank = min(max(dimensions), ...
            cfg.fourth_order.initial_rank_cap);

        ramp_opts = common_masked_options(cfg, data, initial_rank, ...
            initialization_seed);
        ramp = run_cp_ramp_masked(data.observed, data.mask, ramp_opts);
        [rows, histories, row_idx, history_idx] = append_result( ...
            rows, histories, row_idx, history_idx, ...
            'fourth_order_completion', 'CP-RAMP', 'adaptive', ...
            data, ramp_opts, ramp);

        fbcp_opts.max_iters = cfg.max_iters;
        fbcp_opts.tol = 1e-6;
        fbcp_opts.initial_rank = initial_rank;
        fbcp_opts.init = cfg.init;
        fbcp_opts.target_nrmse = cfg.target_nrmse;
        fbcp_opts.truth_factors = data.tensor_factors;
        fbcp_opts.bcpf_root = cfg.paths.bcpf;
        fbcp_opts.seed = initialization_seed;
        fbcp_opts.learn_rank = true;
        fbcp_opts.learn_noise = true;
        fbcp_opts.oracle_rank = false;
        fbcp_opts.oracle_noise = false;
        fbcp = run_fbcp_adapter(data.observed, data.mask, fbcp_opts);
        [rows, histories, row_idx, history_idx] = append_result( ...
            rows, histories, row_idx, history_idx, ...
            'fourth_order_completion', 'FBCP', 'adaptive', ...
            data, fbcp_opts, fbcp);

        als_opts.rank = data.rank_true;
        als_opts.max_iters = cfg.max_iters;
        als_opts.min_iters = cfg.min_iters;
        als_opts.tol_sq = cfg.tol_sq;
        als_opts.seed = initialization_seed;
        als_opts.target_nrmse = cfg.target_nrmse;
        als_opts.truth_factors = data.tensor_factors;
        als_opts.initial_rank = data.rank_true;
        als_opts.learn_rank = false;
        als_opts.learn_noise = false;
        als_opts.oracle_rank = true;
        als_opts.oracle_noise = false;
        als = run_cp_als_missing_adapter( ...
            data.observed, data.mask, als_opts);
        [rows, histories, row_idx, history_idx] = append_result( ...
            rows, histories, row_idx, history_idx, ...
            'fourth_order_completion', 'CP-ALS (missing data)', ...
            'oracle rank', data, als_opts, als);

        tcamp_opts.rank = data.rank_true;
        tcamp_opts.bigamp_root = cfg.bigamp_root;
        tcamp_opts.seed = initialization_seed;
        tcamp_opts.target_nrmse = cfg.target_nrmse;
        tcamp_opts.truth_tensor = data.clean;
        tcamp_opts.strict_dependencies = cfg.strict_dependencies;
        tcamp_opts.initial_rank = data.rank_true;
        tcamp_opts.learn_rank = false;
        tcamp_opts.learn_noise = true;
        tcamp_opts.oracle_rank = true;
        tcamp_opts.oracle_noise = false;
        tcamp = run_tcamp_unfolding_adapter( ...
            data.observed, data.mask, tcamp_opts);
        [rows, histories, row_idx, history_idx] = append_result( ...
            rows, histories, row_idx, history_idx, ...
            'fourth_order_completion', 'TC-AMP (unfolded BiG-AMP)', ...
            'oracle rank', data, tcamp_opts, tcamp);
    end
end

[raw_table, summary_table] = write_experiment_results(rows, histories, ...
    output_dir, "fourth_order_completion", ...
    {'method', 'variant', 'shape', 'observation_ratio'});
plot_fourth_order(raw_table, output_dir, cfg.fourth_order.primary_shape);
end

function opts = common_masked_options(cfg, data, initial_rank, seed)
opts.initial_rank = initial_rank;
opts.max_iters = cfg.max_iters;
opts.min_iters = cfg.min_iters;
opts.tol_sq = cfg.tol_sq;
opts.init = cfg.init;
opts.seed = seed;
opts.learn_rank = true;
opts.learn_noise = true;
opts.learn_prior = true;
opts.prior_variance = 1;
opts.prune_ratio = cfg.fourth_order.prune_ratio;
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
history.observation_ratio = data.observation_ratio;
history.seed = data.seed;
history.nrmse = out.nrmse_history;
history.timing = out.timing_history;
history.active_rank = out.active_rank_history;
histories = append_struct(histories, history);
end

function plot_fourth_order(raw_table, output_dir, primary_shape)
selected_shape = raw_table.shape == shape_string(primary_shape);
valid = selected_shape & raw_table.status == "ok";
if ~any(valid)
    return;
end
labels = unique(raw_table.method(valid), 'stable');
style = experiment_plot_style();
figure_handle = figure('Visible', 'off', 'Color', 'w', ...
    'Position', [80, 80, 920, 440]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for tile_idx = 1:2
    nexttile(tile_idx);
    hold on;
end
for idx = 1:numel(labels)
    selected = valid & raw_table.method == labels(idx);
    selected_table = raw_table(selected, :);
    [ratios, ~, group] = unique(selected_table.observation_ratio);
    missing_error = splitapply(@mean, ...
        selected_table.nrmse_missing_db, group);
    missing_std = splitapply(@std, ...
        selected_table.nrmse_missing_db, group);
    runtime = splitapply(@mean, selected_table.runtime_s, group);
    runtime_std = splitapply(@std, selected_table.runtime_s, group);
    series = experiment_series_style(labels(idx));
    nexttile(1);
    errorbar(ratios, missing_error, missing_std, ...
        'Color', series.color, 'LineStyle', series.line_style, ...
        'Marker', series.marker, ...
        'LineWidth', style.line_width, ...
        'MarkerSize', style.marker_size, 'MarkerFaceColor', 'w', ...
        'DisplayName', labels(idx));
    nexttile(2);
    errorbar(ratios, runtime, runtime_std, ...
        'Color', series.color, 'LineStyle', series.line_style, ...
        'Marker', series.marker, ...
        'LineWidth', style.line_width, ...
        'MarkerSize', style.marker_size, 'MarkerFaceColor', 'w', ...
        'DisplayName', labels(idx));
end
nexttile(1);
xlabel('Observation ratio');
ylabel('Missing-entry NRMSE (dB)');
grid on;
box on;
set(gca, 'FontSize', style.axes_font_size, ...
    'LineWidth', style.axes_line_width);
legend('Location', 'best', 'Box', 'off', ...
    'FontSize', style.legend_font_size, 'Interpreter', 'none');
nexttile(2);
xlabel('Observation ratio');
ylabel('Wall-clock time (s)');
grid on;
box on;
set(gca, 'FontSize', style.axes_font_size, ...
    'LineWidth', style.axes_line_width);
legend('Location', 'best', 'Box', 'off', ...
    'FontSize', style.legend_font_size, 'Interpreter', 'none');
exportgraphics(figure_handle, fullfile(output_dir, ...
    'fourth_order_performance_runtime.pdf'), 'ContentType', 'vector');
close(figure_handle);
end
