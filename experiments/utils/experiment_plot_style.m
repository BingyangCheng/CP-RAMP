function style = experiment_plot_style()
%EXPERIMENT_PLOT_STYLE Shared paper plotting style based on BCPF/plt.m.

style.colors.blue = [31, 119, 180] / 255;
style.colors.orange = [255, 127, 14] / 255;
style.colors.green = [44, 160, 44] / 255;
style.colors.purple = [148, 103, 189] / 255;
style.colors.red = [214, 39, 40] / 255;
style.colors.yellow = [188, 149, 12] / 255;
style.colors.gray = [89, 89, 89] / 255;
style.line_width = 3.0;
style.secondary_line_width = 2.5;
style.marker_size = 8;
% The ablation panels are reduced to half-page width in the main paper.
style.axes_font_size = 16;
style.legend_font_size = 14;
style.axes_line_width = 1.2;
end
