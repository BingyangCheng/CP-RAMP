function plot_onsager_form_ablation(raw_table, histories, output_dir)
%PLOT_ONSAGER_FORM_ABLATION Plot finite-SNR reaction comparisons.

style = experiment_plot_style();
valid = raw_table.status ~= "skipped";
if ~any(valid)
    return;
end
variants = unique(raw_table.variant(valid), 'stable');
snr_values = unique(raw_table.snr_db(valid));
palette = [style.colors.gray; style.colors.blue; ...
    style.colors.orange; style.colors.green];
markers = {'o', 's', 'd', '^'};

figure_handle = figure('Visible', 'off', 'Color', 'w', ...
    'Position', [80, 80, 1100, 760]);
layout = tiledlayout(2, 2, 'TileSpacing', 'compact', ...
    'Padding', 'compact');
panels = {'nrmse_full_db', 'rank_exact', 'runtime_s', 'diverged'};
ylabels = {'Final NRMSE (dB)', 'Exact rank recovery rate', ...
    'Wall-clock time (s)', 'Divergence rate'};
for panel_idx = 1:numel(panels)
    axes_handle = nexttile(layout, panel_idx);
    hold(axes_handle, 'on');
    for variant_idx = 1:numel(variants)
        means = nan(size(snr_values));
        errors = nan(size(snr_values));
        for snr_idx = 1:numel(snr_values)
            selected = valid & raw_table.variant == variants(variant_idx) ...
                & raw_table.snr_db == snr_values(snr_idx);
            values = raw_table.(panels{panel_idx})(selected);
            means(snr_idx) = mean(values, 'omitnan');
            errors(snr_idx) = std(values, 'omitnan');
        end
        errorbar(axes_handle, snr_values, means, errors, '-o', ...
            'Color', palette(variant_idx, :), ...
            'Marker', markers{variant_idx}, ...
            'LineWidth', style.line_width, ...
            'MarkerSize', style.marker_size, ...
            'MarkerFaceColor', 'w', ...
            'DisplayName', variants(variant_idx));
    end
    xlabel(axes_handle, 'SNR (dB)');
    ylabel(axes_handle, ylabels{panel_idx});
    grid(axes_handle, 'on');
    box(axes_handle, 'on');
    set(axes_handle, 'FontSize', style.axes_font_size, ...
        'LineWidth', style.axes_line_width);
end
legend(nexttile(layout, 1), 'Location', 'best', 'Box', 'off', ...
    'FontSize', style.legend_font_size, 'Interpreter', 'none');
exportgraphics(figure_handle, fullfile(output_dir, ...
    'onsager_form_summary.pdf'), 'ContentType', 'vector');
close(figure_handle);

figure_handle = figure('Visible', 'off', 'Color', 'w', ...
    'Position', [50, 50, 560 * numel(snr_values), 820]);
layout = tiledlayout(2, numel(snr_values), 'TileSpacing', 'compact', ...
    'Padding', 'compact');
history_variant = string({histories.variant});
history_snr = [histories.snr_db];
for snr_idx = 1:numel(snr_values)
    iteration_axes = nexttile(layout, snr_idx);
    time_axes = nexttile(layout, numel(snr_values) + snr_idx);
    hold(iteration_axes, 'on');
    hold(time_axes, 'on');
    for variant_idx = 1:numel(variants)
        selected = find(history_variant == variants(variant_idx) ...
            & history_snr == snr_values(snr_idx));
        selected = selected(arrayfun(@(idx) ...
            ~isempty(histories(idx).nrmse) ...
            && all(isfinite(histories(idx).nrmse)), selected));
        if isempty(selected)
            continue;
        end
        final_error = arrayfun(@(idx) ...
            histories(idx).nrmse(end), selected);
        [~, order] = sort(final_error);
        chosen = selected(order(ceil(numel(order) / 2)));
        nrmse_db = linear_to_db(histories(chosen).nrmse);
        plot(iteration_axes, 1:numel(nrmse_db), nrmse_db, ...
            'Color', palette(variant_idx, :), ...
            'LineWidth', style.line_width, ...
            'DisplayName', variants(variant_idx));
        plot(time_axes, histories(chosen).timing, nrmse_db, ...
            'Color', palette(variant_idx, :), ...
            'LineWidth', style.line_width, ...
            'DisplayName', variants(variant_idx));
    end
    title(iteration_axes, sprintf('%g dB', snr_values(snr_idx)));
    xlabel(iteration_axes, 'Iteration');
    ylabel(iteration_axes, 'NRMSE (dB)');
    title(time_axes, sprintf('%g dB', snr_values(snr_idx)));
    xlabel(time_axes, 'Wall-clock time (s)');
    ylabel(time_axes, 'NRMSE (dB)');
    grid(iteration_axes, 'on');
    grid(time_axes, 'on');
    box(iteration_axes, 'on');
    box(time_axes, 'on');
    set([iteration_axes, time_axes], ...
        'FontSize', style.axes_font_size, ...
        'LineWidth', style.axes_line_width);
end
legend(nexttile(layout, 1), 'Location', 'best', 'Box', 'off', ...
    'FontSize', style.legend_font_size, 'Interpreter', 'none');
exportgraphics(figure_handle, fullfile(output_dir, ...
    'onsager_form_iteration_time.pdf'), 'ContentType', 'vector');
close(figure_handle);
end
