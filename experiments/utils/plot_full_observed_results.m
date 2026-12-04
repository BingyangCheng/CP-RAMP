function plot_full_observed_results(raw_table, output_dir)
%PLOT_FULL_OBSERVED_RESULTS Plot complete-observation benchmark results.

valid = raw_table.status == "ok";
if ~any(valid)
    return;
end

% Older saved results used an author-based method label. Keep those MAT
% files reusable while presenting the paper's algorithmic name.
method_names = string(raw_table.method);
method_names(contains(lower(method_names), "kadmon")) = "Bayes-AMP";
labels = method_names + " / " + string(raw_table.variant);
methods = unique(labels(valid), 'stable');
style = experiment_plot_style();

figure_handle = figure('Visible', 'off', 'Color', 'w', ...
    'Position', [80, 80, 920, 440]);
layout = tiledlayout(1, 2, 'TileSpacing', 'compact', ...
    'Padding', 'compact');
nexttile(layout, 1);
hold on;
nexttile(layout, 2);
hold on;
for idx = 1:numel(methods)
    label = methods(idx);
    selected = valid & labels == label;
    selected_table = raw_table(selected, :);
    sizes = cellfun(@(value) sscanf(value, '%dx', 1), ...
        cellstr(selected_table.shape));
    [unique_sizes, ~, group] = unique(sizes);
    mean_error = splitapply(@mean, selected_table.nrmse_full_db, group);
    std_error = splitapply(@std, selected_table.nrmse_full_db, group);
    mean_runtime = splitapply(@mean, selected_table.runtime_s, group);
    std_runtime = splitapply(@std, selected_table.runtime_s, group);
    series = experiment_series_style(label);
    nexttile(layout, 1);
    errorbar(unique_sizes, mean_error, std_error, ...
        'Color', series.color, 'LineStyle', series.line_style, ...
        'Marker', series.marker, ...
        'LineWidth', style.line_width, ...
        'MarkerSize', style.marker_size, 'MarkerFaceColor', 'w', ...
        'DisplayName', label);
    nexttile(layout, 2);
    errorbar(unique_sizes, mean_runtime, std_runtime, ...
        'Color', series.color, 'LineStyle', series.line_style, ...
        'Marker', series.marker, ...
        'LineWidth', style.line_width, ...
        'MarkerSize', style.marker_size, 'MarkerFaceColor', 'w', ...
        'DisplayName', label);
end
nexttile(layout, 1);
xlabel('Mode dimension');
ylabel('Full-tensor NRMSE (dB)');
grid on;
box on;
set(gca, 'FontSize', style.axes_font_size, ...
    'LineWidth', style.axes_line_width);
legend('Location', 'best', 'Box', 'off', ...
    'FontSize', style.legend_font_size, 'Interpreter', 'none');
nexttile(layout, 2);
xlabel('Mode dimension');
ylabel('Wall-clock time (s)');
grid on;
box on;
set(gca, 'FontSize', style.axes_font_size, ...
    'LineWidth', style.axes_line_width);
legend('Location', 'best', 'Box', 'off', ...
    'FontSize', style.legend_font_size, 'Interpreter', 'none');
exportgraphics(figure_handle, fullfile(output_dir, ...
    'full_observed_performance_runtime.pdf'), 'ContentType', 'vector');
close(figure_handle);
end
