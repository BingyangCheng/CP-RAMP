function [raw_table, threshold_table] = assemble_error_vs_time_results(profile)
%ASSEMBLE_ERROR_VS_TIME_RESULTS Validate phased runs and plot common curves.

if nargin < 1
    profile = 'smoke';
end
profile = validatestring(profile, {'smoke', 'production'});
paths = setup_experiments();
root = fullfile(paths.experiments, 'results', profile, 'error_vs_time');
cp_path = fullfile(root, 'cp_ramp', 'cp_ramp_results.mat');
baseline_path = fullfile(root, 'baselines', 'baselines_results.mat');
assert(isfile(cp_path), 'CP-RAMP phase results are missing.');
assert(isfile(baseline_path), 'Baseline phase results are missing.');
cp = load(cp_path, 'raw_table', 'histories', 'metadata');
baseline = load(baseline_path, 'raw_table', 'histories', 'metadata');
validate_loaded_phase(cp, 'CP-RAMP', cp_path);
validate_loaded_phase(baseline, 'baseline', baseline_path);
validate_shared_configuration(cp.metadata, baseline.metadata, profile);
validate_phase(cp.raw_table, cp.histories, cp.metadata, ...
    'cp_ramp', profile);
validate_phase(baseline.raw_table, baseline.histories, ...
    baseline.metadata, 'baselines', profile);

raw_table = [cp.raw_table; baseline.raw_table];
histories = [cp.histories(:).', baseline.histories(:).'];
valid_histories = select_valid_histories(raw_table, histories);
writetable(raw_table, fullfile(root, 'error_vs_time_raw.csv'));
threshold_table = make_threshold_table(valid_histories, ...
    [-10, -15, -20, -25]);
writetable(threshold_table, fullfile(root, ...
    'error_vs_time_fixed_thresholds.csv'));
save(fullfile(root, 'error_vs_time_results.mat'), ...
    'raw_table', 'threshold_table', 'histories', 'valid_histories', ...
    '-v7.3');
plot_error_vs_time(valid_histories, root);
end

function validate_loaded_phase(phase, label, source)
required = {'raw_table', 'histories', 'metadata'};
assert(all(isfield(phase, required)), ...
    '%s phase file is incomplete: %s', label, source);
assert(istable(phase.raw_table) && isstruct(phase.histories) ...
    && isstruct(phase.metadata), ...
    '%s phase file has invalid payload types: %s', label, source);
end

function validate_shared_configuration(cp_cfg, baseline_cfg, profile)
required = {'profile', 'snr_db', 'target_nrmse', 'seeds', ...
    'max_iters', 'min_iters', 'tol_sq', 'cases'};
assert(all(isfield(cp_cfg, required)) ...
    && all(isfield(baseline_cfg, required)), ...
    'Phase metadata is missing error-versus-time configuration fields.');
assert(strcmp(string(cp_cfg.profile), string(profile)) ...
    && strcmp(string(baseline_cfg.profile), string(profile)), ...
    'Saved phase profile does not match the requested profile.');
for field_idx = 2:numel(required)
    field = required{field_idx};
    assert(isequaln(cp_cfg.(field), baseline_cfg.(field)), ...
        'CP-RAMP and baseline configuration differ in field %s.', field);
end
if strcmp(profile, 'production')
    assert(numel(cp_cfg.seeds) * numel(cp_cfg.cases) == 20, ...
        'Production configuration must define 20 CP-RAMP runs.');
end
end

function validate_phase(raw_table, histories, cfg, phase, profile)
required = {'experiment', 'case_name', 'method', 'variant', 'shape', ...
    'true_rank', 'initial_rank', 'snr_db', 'observation_ratio', ...
    'seed', 'learn_rank', 'learn_noise', 'learn_prior', ...
    'oracle_rank', 'oracle_noise', 'status', 'failure', 'diverged'};
assert(all(ismember(required, raw_table.Properties.VariableNames)), ...
    'The %s phase raw table is missing required columns.', phase);

expected = expected_phase_keys(cfg, phase);
actual = table_keys(raw_table);
assert(height(raw_table) == numel(expected) ...
    && numel(unique(actual)) == numel(actual) ...
    && isequal(sort(actual), sort(expected)), ...
    'The %s phase is incomplete or contains duplicate/unexpected runs.', phase);
assert(all(string(raw_table.experiment) == "error_vs_time"), ...
    'The %s phase contains rows from another experiment.', phase);

status = string(raw_table.status);
assert(all(ismember(status, ["ok", "failed", "skipped"])), ...
    'The %s phase contains an unknown status.', phase);
assert(all(raw_table.failure == double(status ~= "ok")), ...
    'The %s phase has inconsistent status and failure fields.', phase);
if strcmp(profile, 'production')
    assert(~any(status == "skipped"), ...
        'Production %s results must not silently skip dependencies.', phase);
end
if strcmp(phase, 'cp_ramp') && strcmp(profile, 'production')
    assert(all(status == "ok") && all(raw_table.failure == 0) ...
        && all(raw_table.diverged == 0), ...
        'Production CP-RAMP phase did not pass its stability gate.');
end

validate_rows_against_configuration(raw_table, cfg);
validate_history_alignment(raw_table, histories, phase);
end

function validate_rows_against_configuration(raw_table, cfg)
for row_idx = 1:height(raw_table)
    case_idx = find(string({cfg.cases.name}) ...
        == string(raw_table.case_name(row_idx)), 1);
    assert(~isempty(case_idx), 'Unknown case in phased result table.');
    test_case = cfg.cases(case_idx);
    method = string(raw_table.method(row_idx));
    ratio_tolerance = 1 / prod(test_case.shape) + eps;
    assert(string(raw_table.shape(row_idx)) == shape_string(test_case.shape) ...
        && raw_table.true_rank(row_idx) == test_case.rank ...
        && abs(raw_table.snr_db(row_idx) - cfg.snr_db) <= eps(cfg.snr_db) ...
        && abs(raw_table.observation_ratio(row_idx) ...
        - test_case.observation_ratio) <= ratio_tolerance ...
        && ismember(raw_table.seed(row_idx), cfg.seeds), ...
        'Saved configuration mismatch for case %s, seed %d.', ...
        test_case.name, raw_table.seed(row_idx));

    switch method
        case "CP-RAMP"
            assert(raw_table.initial_rank(row_idx) == test_case.initial_rank ...
                && raw_table.learn_rank(row_idx) ...
                && raw_table.learn_noise(row_idx) ...
                && raw_table.learn_prior(row_idx) ...
                && ~raw_table.oracle_rank(row_idx) ...
                && ~raw_table.oracle_noise(row_idx), ...
                'CP-RAMP metadata mismatch for case %s.', test_case.name);
        case "FBCP"
            assert(raw_table.initial_rank(row_idx) == test_case.initial_rank ...
                && raw_table.learn_rank(row_idx) ...
                && raw_table.learn_noise(row_idx) ...
                && raw_table.learn_prior(row_idx) ...
                && ~raw_table.oracle_rank(row_idx) ...
                && ~raw_table.oracle_noise(row_idx), ...
                'FBCP metadata mismatch for case %s.', test_case.name);
        case "CP-ALS"
            assert(numel(test_case.shape) > 3 ...
                && raw_table.initial_rank(row_idx) == test_case.rank ...
                && ~raw_table.learn_rank(row_idx) ...
                && ~raw_table.learn_noise(row_idx) ...
                && ~raw_table.learn_prior(row_idx) ...
                && raw_table.oracle_rank(row_idx), ...
                'CP-ALS metadata or tensor-order mismatch for case %s.', ...
                test_case.name);
        case "TC-AMP"
            assert(raw_table.initial_rank(row_idx) == test_case.rank ...
                && ~raw_table.learn_rank(row_idx) ...
                && raw_table.learn_noise(row_idx) ...
                && ~raw_table.learn_prior(row_idx) ...
                && raw_table.oracle_rank(row_idx), ...
                'TC-AMP metadata mismatch for case %s.', test_case.name);
        otherwise
            error('Unexpected method in phased result table: %s', method);
    end
end
end

function validate_history_alignment(raw_table, histories, phase)
assert(numel(histories) == height(raw_table), ...
    'The %s phase row/history counts differ.', phase);
row_keys = table_keys(raw_table);
history_keys_value = history_keys(histories);
assert(numel(unique(history_keys_value)) == numel(history_keys_value) ...
    && isequal(sort(row_keys), sort(history_keys_value)), ...
    'The %s phase histories do not match its raw rows.', phase);
[present, row_indices] = ismember(history_keys_value, row_keys);
assert(all(present), 'The %s phase has an unmatched history.', phase);
history_status = strings(numel(histories), 1);
for history_idx = 1:numel(histories)
    history_status(history_idx) = string(histories(history_idx).status);
end
assert(all(history_status == string(raw_table.status(row_indices))), ...
    'The %s phase history status does not match its raw table.', phase);
end

function keys = expected_phase_keys(cfg, phase)
keys = strings(0, 1);
for case_idx = 1:numel(cfg.cases)
    test_case = cfg.cases(case_idx);
    if strcmp(phase, 'cp_ramp')
        methods = {struct('method', 'CP-RAMP', 'variant', 'CP-RAMP')};
    elseif numel(test_case.shape) > 3
        methods = {struct('method', 'FBCP', 'variant', 'adaptive'), ...
            struct('method', 'TC-AMP', 'variant', 'oracle rank'), ...
            struct('method', 'CP-ALS', 'variant', 'oracle rank')};
    else
        methods = {struct('method', 'FBCP', 'variant', 'adaptive'), ...
            struct('method', 'TC-AMP', 'variant', 'oracle rank')};
    end
    for method_idx = 1:numel(methods)
        for seed = cfg.seeds
            keys(end + 1, 1) = make_result_key(test_case.name, ...
                methods{method_idx}.method, methods{method_idx}.variant, ...
                seed); %#ok<AGROW>
        end
    end
end
end

function keys = table_keys(raw_table)
keys = string(raw_table.case_name) + "|" + string(raw_table.method) ...
    + "|" + string(raw_table.variant) + "|" + string(raw_table.seed);
end

function keys = history_keys(histories)
keys = strings(numel(histories), 1);
for history_idx = 1:numel(histories)
    history = histories(history_idx);
    keys(history_idx) = make_result_key(history.case_name, ...
        history.method, history.variant, history.seed);
end
end

function key = make_result_key(case_name, method, variant, seed)
key = string(case_name) + "|" + string(method) + "|" ...
    + string(variant) + "|" + string(seed);
end

function valid_histories = select_valid_histories(raw_table, histories)
row_keys = table_keys(raw_table);
history_keys_value = history_keys(histories);
[present, row_indices] = ismember(history_keys_value, row_keys);
assert(all(present), 'Cannot filter histories with unmatched raw rows.');
valid = string(raw_table.status(row_indices)) == "ok" ...
    & raw_table.failure(row_indices) == 0 ...
    & raw_table.diverged(row_indices) == 0;
has_trace = arrayfun(@(history) ~isempty(history.nrmse) ...
    && ~isempty(history.timing), histories(:));
valid_histories = histories(valid & has_trace);
assert(~isempty(valid_histories), ...
    'No successful, non-diverged histories remain for plotting.');
end

function threshold_table = make_threshold_table(histories, thresholds_db)
case_names = unique(string({histories.case_name}), 'stable');
records = struct([]);
for case_idx = 1:numel(case_names)
    selected_case = find(string({histories.case_name}) ...
        == case_names(case_idx));
    methods = unique(string({histories(selected_case).method}), 'stable');
    for method_idx = 1:numel(methods)
        selected_method = selected_case(string( ...
            {histories(selected_case).method}) == methods(method_idx));
        variants = unique(string( ...
            {histories(selected_method).variant}), 'stable');
        for variant_idx = 1:numel(variants)
            selected = selected_method(string( ...
                {histories(selected_method).variant}) ...
                == variants(variant_idx));
            for threshold_db = thresholds_db
                times = nan(numel(selected), 1);
                for trial_idx = 1:numel(selected)
                    history = histories(selected(trial_idx));
                    if isempty(history.nrmse) || isempty(history.timing)
                        continue;
                    end
                    reached = find(linear_to_db(history.nrmse) ...
                        <= threshold_db, 1);
                    if ~isempty(reached) && numel(history.timing) >= reached
                        times(trial_idx) = history.timing(reached);
                    end
                end
                record.case_name = case_names(case_idx);
                record.method = methods(method_idx);
                record.variant = variants(variant_idx);
                record.threshold_db = threshold_db;
                record.trial_count = numel(selected);
                record.reached_count = nnz(isfinite(times));
                record.reached_rate = mean(isfinite(times));
                record.mean_time_s = mean(times, 'omitnan');
                record.std_time_s = std(times, 'omitnan');
                records = append_struct(records, record);
            end
        end
    end
end
threshold_table = struct2table(records);
end

function plot_error_vs_time(histories, output_dir)
style = experiment_plot_style();
case_names = unique(string({histories.case_name}), 'stable');

figure_handle = figure('Visible', 'off', 'Color', 'w', ...
    'Position', [60, 80, 650 * numel(case_names), 560]);
layout = tiledlayout(1, numel(case_names), 'TileSpacing', 'compact', ...
    'Padding', 'compact');
for case_idx = 1:numel(case_names)
    axes_handle = nexttile(layout, case_idx);
    hold(axes_handle, 'on');
    selected_case = find(string({histories.case_name}) ...
        == case_names(case_idx));
    group_keys = string({histories(selected_case).method}) + "|" ...
        + string({histories(selected_case).variant});
    groups = unique(group_keys, 'stable');
    for group_idx = 1:numel(groups)
        selected = selected_case(group_keys == groups(group_idx));
        selected = selected(arrayfun(@(idx) ...
            ~isempty(histories(idx).nrmse) ...
            && ~isempty(histories(idx).timing), selected));
        if isempty(selected)
            continue;
        end
        time_cells = arrayfun(@(idx) histories(idx).timing(:), ...
            selected, 'UniformOutput', false);
        all_times = vertcat(time_cells{:});
        positive_times = all_times(isfinite(all_times) & all_times > 0);
        if isempty(positive_times)
            continue;
        end
        time_grid = linspace(min(positive_times), max(positive_times), 160);
        curves = nan(numel(selected), numel(time_grid));
        for trial_idx = 1:numel(selected)
            history = histories(selected(trial_idx));
            time = history.timing(:);
            error_db = linear_to_db(history.nrmse(:));
            usable = isfinite(time) & isfinite(error_db);
            time = time(usable);
            error_db = error_db(usable);
            [time, unique_idx] = unique(time, 'stable');
            error_db = error_db(unique_idx);
            if isempty(time)
                continue;
            elseif isscalar(time)
                curves(trial_idx, time_grid >= time) = error_db;
            else
                curves(trial_idx, :) = interp1(time, error_db, ...
                    time_grid, 'linear', NaN);
                curves(trial_idx, time_grid > time(end)) = error_db(end);
            end
        end
        mean_curve = mean(curves, 1, 'omitnan');
        std_curve = std(curves, 0, 1, 'omitnan');
        history = histories(selected(1));
        label = history_label(history.method, history.variant);
        series = experiment_series_style(label);
        color = series.color;
        fill(axes_handle, [time_grid, fliplr(time_grid)], ...
            [mean_curve - std_curve, fliplr(mean_curve + std_curve)], ...
            color, 'FaceAlpha', 0.12, 'EdgeColor', 'none', ...
            'HandleVisibility', 'off');
        plot(axes_handle, time_grid, mean_curve, ...
            'Color', color, 'LineStyle', series.line_style, ...
            'LineWidth', style.line_width, ...
            'DisplayName', label);
    end
    xlabel(axes_handle, 'Wall-clock time (s)');
    ylabel(axes_handle, 'Full-tensor NRMSE (dB)');
    title(axes_handle, case_title(case_names(case_idx)), ...
        'Interpreter', 'latex');
    grid(axes_handle, 'on');
    box(axes_handle, 'on');
    set(axes_handle, 'FontSize', style.axes_font_size, ...
        'LineWidth', style.axes_line_width);
    legend(axes_handle, 'Location', 'best', 'Box', 'off', ...
        'FontSize', style.legend_font_size, 'Interpreter', 'none');
end
exportgraphics(figure_handle, fullfile(output_dir, ...
    'error_vs_wall_clock_time.pdf'), 'ContentType', 'vector');
close(figure_handle);
end

function label = case_title(case_name)
if contains(case_name, "third-order")
    label = 'Third-order, $100^3$, $R=20$';
elseif contains(case_name, "fourth-order")
    label = 'Fourth-order, $20\times30\times40\times50$, $R=5$';
else
    label = strrep(case_name, '-', ' ');
end
end

function label = history_label(method, variant)
if string(method) == string(variant)
    label = string(method);
else
    label = string(method) + " (" + string(variant) + ")";
end
end
