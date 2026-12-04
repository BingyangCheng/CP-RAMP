function plot_onsager_results(histories, output_dir)
%PLOT_ONSAGER_RESULTS Plot representative off/diagonal/full trajectories.

if isempty(histories)
    return;
end
style = experiment_plot_style();
variant_order = ["off", "diagonal", "full"];
display_names = ["Off", "Diagonal", "Full"];
colors = [style.colors.gray; style.colors.blue; style.colors.orange];
line_styles = {'--', '-', '-.'};

figure_handle = figure('Visible', 'off', 'Color', 'w', ...
    'Position', [100, 100, 940, 400]);
layout = tiledlayout(1, 2, 'TileSpacing', 'compact', ...
    'Padding', 'compact');
for tile_idx = 1:2
    axes_handle = nexttile(layout, tile_idx);
    hold(axes_handle, 'on');
    grid(axes_handle, 'on');
    box(axes_handle, 'on');
    set(axes_handle, 'FontSize', style.axes_font_size, ...
        'LineWidth', style.axes_line_width);
end

available = string({histories.variant});
for idx = 1:numel(variant_order)
    selected = find(available == variant_order(idx));
    if isempty(selected)
        continue;
    end
    representative = histories(selected(1));
    if numel(selected) > 1
        [~, representative_idx] = min(abs([histories(selected).seed] ...
            - median([histories(selected).seed])));
        representative = histories(selected(representative_idx));
    end
    nrmse_db = linear_to_db(representative.nrmse);
    plot(nexttile(layout, 1), 1:numel(nrmse_db), nrmse_db, ...
        'Color', colors(idx, :), 'LineStyle', line_styles{idx}, ...
        'LineWidth', style.line_width, ...
        'DisplayName', display_names(idx));
    plot(nexttile(layout, 2), representative.timing, nrmse_db, ...
        'Color', colors(idx, :), 'LineStyle', line_styles{idx}, ...
        'LineWidth', style.line_width, ...
        'DisplayName', display_names(idx));
end

xlabel(nexttile(layout, 1), 'Iteration');
ylabel(nexttile(layout, 1), 'NRMSE (dB)');
legend(nexttile(layout, 1), 'Location', 'best', 'Box', 'off', ...
    'FontSize', style.legend_font_size);

xlabel(nexttile(layout, 2), 'Wall-clock time (s)');
ylabel(nexttile(layout, 2), 'NRMSE (dB)');
legend(nexttile(layout, 2), 'Location', 'best', 'Box', 'off', ...
    'FontSize', style.legend_font_size);

exportgraphics(figure_handle, fullfile(output_dir, ...
    'onsager_nrmse_iteration_time.pdf'), 'ContentType', 'vector');
close(figure_handle);
end
