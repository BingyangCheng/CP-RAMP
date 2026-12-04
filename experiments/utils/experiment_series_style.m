function series = experiment_series_style(label)
%EXPERIMENT_SERIES_STYLE Stable colors and markers for paper methods.

style = experiment_plot_style();
name = lower(string(label));
series.line_style = '-';

if contains(name, "cp-ramp")
    series.color = style.colors.blue;
    series.marker = 'o';
    if contains(name, "oracle")
        series.line_style = '--';
        series.marker = 's';
    end
elseif contains(name, "fbcp")
    series.color = style.colors.orange;
    series.marker = 's';
elseif contains(name, "tc-amp") || contains(name, "big-amp")
    series.color = style.colors.green;
    series.marker = '^';
elseif contains(name, "cp-als")
    series.color = style.colors.purple;
    series.marker = 'd';
elseif contains(name, "pcpd") || contains(name, "generalized-hyperbolic")
    series.color = style.colors.yellow;
    series.marker = 'v';
elseif contains(name, "bayes-amp")
    series.color = style.colors.red;
    series.marker = '>';
else
    series.color = style.colors.gray;
    series.marker = 'o';
end
end
