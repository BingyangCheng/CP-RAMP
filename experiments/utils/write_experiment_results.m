function [raw_table, summary_table] = write_experiment_results( ...
        rows, histories, output_dir, base_name, group_variables)
%WRITE_EXPERIMENT_RESULTS Persist raw, summary, and convergence histories.

if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end
raw_table = struct2table(rows);
writetable(raw_table, fullfile(output_dir, base_name + "_raw.csv"));

metrics = {'nrmse_full_db', 'nrmse_observed_db', 'nrmse_missing_db', ...
    'factor_recovery_error', 'estimated_rank', 'rank_exact', ...
    'noise_relative_error', 'runtime_s', 'time_to_target_s', ...
    'iterations', 'converged', 'success'};
available_metrics = metrics(ismember(metrics, raw_table.Properties.VariableNames));
summary_input = raw_table(raw_table.status ~= "skipped", :);
summary_table = groupsummary(summary_input, group_variables, ...
    {'mean', 'std'}, available_metrics);
writetable(summary_table, fullfile(output_dir, base_name + "_summary.csv"));
save(fullfile(output_dir, base_name + "_results.mat"), ...
    'raw_table', 'summary_table', 'histories');
end
