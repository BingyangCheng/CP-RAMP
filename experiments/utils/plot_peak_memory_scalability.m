function plot_peak_memory_scalability(raw_table, histories, output_dir)
%PLOT_PEAK_MEMORY_SCALABILITY Plot process RSS and runtime scaling.

valid = raw_table.status == "ok";
if ~any(valid)
    return;
end
style = experiment_plot_style();
variants = unique(raw_table.variant(valid), 'stable');
palette = [style.colors.blue; style.colors.orange];

figure_handle = figure('Visible', 'off', 'Color', 'w', ...
    'Position', [80, 80, 1100, 430]);
layout = tiledlayout(1, 3, 'TileSpacing', 'compact', ...
    'Padding', 'compact');
assert(ismember('peak_rss_mb', raw_table.Properties.VariableNames), ...
    'Peak-RSS measurements are missing from the scalability table.');
panels = {'peak_rss_mb', 'runtime_s', 'nrmse_full_db'};
ylabels = {'Peak MATLAB process RSS (MiB)', ...
    'CP-RAMP wall-clock time (s)', 'Final NRMSE (dB)'};
for panel_idx = 1:3
    axes_handle = nexttile(layout, panel_idx);
    hold(axes_handle, 'on');
    for variant_idx = 1:numel(variants)
        selected = valid & raw_table.variant == variants(variant_idx);
        shapes = unique(raw_table.shape(selected), 'stable');
        dimensions = nan(size(shapes));
        means = nan(size(shapes));
        errors = nan(size(shapes));
        for shape_idx = 1:numel(shapes)
            shape_rows = selected & raw_table.shape == shapes(shape_idx);
            dimensions(shape_idx) = str2double(extractBefore( ...
                shapes(shape_idx), 'x'));
            values = raw_table.(panels{panel_idx})(shape_rows);
            means(shape_idx) = mean(values, 'omitnan');
            errors(shape_idx) = std(values, 'omitnan');
        end
        errorbar(axes_handle, dimensions, means, errors, ...
            'Color', palette(variant_idx, :), ...
            'LineStyle', '-', ...
            'Marker', ternary(variant_idx == 1, 'o', 's'), ...
            'LineWidth', style.line_width, ...
            'MarkerSize', style.marker_size, ...
            'MarkerFaceColor', 'w', ...
            'DisplayName', variants(variant_idx));
    end
    xlabel(axes_handle, 'Mode dimension');
    ylabel(axes_handle, ylabels{panel_idx});
    grid(axes_handle, 'on');
    box(axes_handle, 'on');
    set(axes_handle, 'FontSize', style.axes_font_size, ...
        'LineWidth', style.axes_line_width);
end
legend(nexttile(layout, 1), 'Location', 'best', 'Box', 'off', ...
    'FontSize', style.legend_font_size, 'Interpreter', 'none');
exportgraphics(figure_handle, fullfile(output_dir, ...
    'peak_memory_runtime_scaling.pdf'), 'ContentType', 'vector');
close(figure_handle);

figure_handle = figure('Visible', 'off', 'Color', 'w', ...
    'Position', [100, 100, 850, 560]);
axes_handle = axes(figure_handle);
hold(axes_handle, 'on');
history_variant = string({histories.variant});
dimensions = unique([histories.dimension]);
for dimension_idx = 1:numel(dimensions)
    for variant_idx = 1:numel(variants)
        selected = find([histories.dimension] == dimensions(dimension_idx) ...
            & history_variant == variants(variant_idx));
        selected = selected(arrayfun(@(idx) ...
            ~isempty(histories(idx).active_rank), selected));
        if isempty(selected)
            continue;
        end
        max_length = max(arrayfun(@(idx) ...
            numel(histories(idx).active_rank), selected));
        rank_matrix = nan(numel(selected), max_length);
        for trial_idx = 1:numel(selected)
            values = histories(selected(trial_idx)).active_rank;
            rank_matrix(trial_idx, 1:numel(values)) = values;
        end
        plot(axes_handle, 1:max_length, ...
            mean(rank_matrix, 1, 'omitnan'), ...
            'Color', palette(variant_idx, :), ...
            'LineStyle', ternary(dimension_idx == 1, '-', '--'), ...
            'LineWidth', style.secondary_line_width, ...
            'DisplayName', sprintf('%d / %s', ...
            dimensions(dimension_idx), variants(variant_idx)));
    end
end
xlabel(axes_handle, 'Iteration');
ylabel(axes_handle, 'Mean active rank');
grid(axes_handle, 'on');
box(axes_handle, 'on');
set(axes_handle, 'FontSize', style.axes_font_size, ...
    'LineWidth', style.axes_line_width);
legend(axes_handle, 'Location', 'best', 'Box', 'off', ...
    'FontSize', style.legend_font_size, 'Interpreter', 'none');
exportgraphics(figure_handle, fullfile(output_dir, ...
    'memory_scaling_active_rank.pdf'), 'ContentType', 'vector');
close(figure_handle);
end

function value = ternary(condition, if_true, if_false)
if condition
    value = if_true;
else
    value = if_false;
end
end
