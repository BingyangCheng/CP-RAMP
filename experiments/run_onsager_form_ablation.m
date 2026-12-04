function [raw_table, summary_table] = run_onsager_form_ablation(profile)
%RUN_ONSAGER_FORM_ABLATION Finite-SNR reaction-normalization experiment.

if nargin < 1
    profile = 'smoke';
end
profile = validatestring(profile, {'smoke', 'production'});
cfg = onsager_form_config(profile);
paths = setup_experiments();
output_dir = fullfile(paths.experiments, 'results', profile, ...
    'onsager_form_ablation');
configure_benchmark_environment(struct( ...
    'profile', profile, 'algorithm_seed_offset', 100000, ...
    'thread_count', 1), output_dir);

rows = struct([]);
histories = struct([]);
checkpoint_path = fullfile(output_dir, 'checkpoint.mat');
if isfile(checkpoint_path)
    [rows, histories] = load_checkpoint(checkpoint_path, cfg);
end

for snr_db = cfg.snr_db
    for seed = cfg.seeds
        pending = false(size(cfg.variants));
        for variant_idx = 1:numel(cfg.variants)
            variant = cfg.variants(variant_idx);
            pending(variant_idx) = ~has_checkpoint_run(rows, ...
                snr_db, seed, variant.label);
        end
        if ~any(pending)
            continue;
        end

        try
            data = make_synthetic_cp_observations(cfg.shape, cfg.rank, ...
                snr_db, cfg.observation_ratio, seed, 'gaussian');
            data_exception = [];
        catch exception
            data = failed_data(cfg, snr_db, seed);
            data_exception = exception;
        end

        for variant_idx = find(pending)
            variant = cfg.variants(variant_idx);
            opts = sparse_options(cfg, data, seed, variant);
            if isempty(data_exception)
                try
                    out = run_cp_ramp_sparse_observed(data, opts);
                catch exception
                    out = failed_output(exception);
                end
            else
                out = failed_output(data_exception);
            end
            rows = append_struct(rows, make_sparse_validation_row( ...
                'onsager_form_ablation', 'CP-RAMP', variant.label, ...
                data, opts, out));
            histories = append_struct(histories, make_history( ...
                variant.label, data, out));
            write_checkpoint(rows, histories, cfg, checkpoint_path);
        end
    end
end

metadata = make_metadata(cfg);
[raw_table, summary_table] = write_core_validation_results(rows, ...
    histories, output_dir, "onsager_form_ablation", ...
    {'snr_db', 'variant', 'onsager_mode'}, metadata);
write_semantics_metadata(output_dir, metadata);
plot_onsager_form_ablation(raw_table, histories, output_dir);
end

function cfg = onsager_form_config(profile)
cfg.profile = profile;
cfg.prune_ratio = 0.1;
cfg.prune_start_iter = 2;
cfg.onsager_start_iter = 5;
cfg.noise_floor = 1e-6;
cfg.target_nrmse = 0.1;
cfg.variants = [ ...
    struct('label', 'off', 'mode', 'off'), ...
    struct('label', 'self-averaged diagonal', ...
        'mode', 'diagonal_self_averaged'), ...
    struct('label', 'y^2-weighted diagonal', ...
        'mode', 'diagonal_y2'), ...
    struct('label', 'clipped y^2-weighted diagonal', ...
        'mode', 'diagonal_y2_clipped')];
if strcmp(profile, 'smoke')
    cfg.shape = [8, 9, 10];
    cfg.rank = 2;
    cfg.initial_rank = 4;
    cfg.observation_ratio = 0.4;
    cfg.snr_db = [0, 10];
    cfg.seeds = 1:2;
    cfg.max_iters = 20;
    cfg.min_iters = 3;
    cfg.tol_sq = 1e-8;
else
    cfg.shape = [40, 40, 40];
    cfg.rank = 5;
    cfg.initial_rank = 10;
    cfg.observation_ratio = 0.20;
    cfg.snr_db = [0, 10, 20];
    cfg.seeds = 1:10;
    cfg.max_iters = 1000;
    cfg.min_iters = 5;
    cfg.tol_sq = 1e-8;
end
end

function opts = sparse_options(cfg, data, seed, variant)
opts.initial_rank = cfg.initial_rank;
opts.max_iters = cfg.max_iters;
opts.min_iters = cfg.min_iters;
opts.tol_sq = cfg.tol_sq;
opts.seed = 100000 + seed;
opts.learn_rank = true;
opts.learn_noise = true;
opts.learn_prior = true;
opts.prior_variance = 1;
opts.prune_ratio = cfg.prune_ratio;
opts.prune_start_iter = cfg.prune_start_iter;
opts.prune_metric = 'sum';
opts.onsager_mode = variant.mode;
if strcmp(variant.mode, 'off')
    opts.onsager_start_iter = inf;
else
    opts.onsager_start_iter = cfg.onsager_start_iter;
end
opts.noise_floor = cfg.noise_floor;
opts.target_nrmse = cfg.target_nrmse;
opts.success_threshold_db = -10;
opts.truth_factors = data.tensor_factors;
opts.normalize_data = true;
opts.rescale_initialization = true;
opts.materialize_output = false;
opts.materialize_each_iteration = false;
opts.track_workspace_memory = false;
opts.case_name = 'finite_snr';
opts.oracle_rank = false;
opts.oracle_noise = false;
opts.verbose = false;
end

function history = make_history(variant, data, out)
history.experiment = 'onsager_form_ablation';
history.case_name = 'finite_snr';
history.method = 'CP-RAMP';
history.variant = variant;
history.snr_db = data.snr_db;
history.seed = data.seed;
history.status = string(output_or(out, 'status', 'failed'));
history.message = string(output_or(out, 'message', ''));
history.nrmse = output_or(out, 'nrmse_history', []);
history.timing = output_or(out, 'timing_history', []);
history.active_rank = output_or(out, 'active_rank_history', []);
history.relative_change = output_or(out, 'relative_change_history', []);
end

function out = failed_output(exception)
message = sprintf('%s: %s', exception.identifier, exception.message);
out = empty_algorithm_output('failed', message);
out.materialize_each_iteration = false;
out.materialize_output = false;
end

function data = failed_data(cfg, snr_db, seed)
data.dimensions = cfg.shape;
data.order = numel(cfg.shape);
data.rank_true = cfg.rank;
data.snr_db = snr_db;
data.observation_ratio = cfg.observation_ratio;
data.seed = seed;
data.noise_type = 'gaussian';
data.noise_variance = NaN;
data.tensor_factors = {};
end

function metadata = make_metadata(cfg)
metadata = cfg;
metadata.materialize_each_iteration = false;
metadata.materialize_output = false;
metadata.stopping_representation = ...
    'factor-Gram relative change; no full-tensor materialization';
metadata.onsager_activation_condition = ...
    'reaction is applied when iteration > onsager_start_iter';
metadata.onsager_first_active_iteration = cfg.onsager_start_iter + 1;
metadata.onsager_off_semantics = ...
    'off sets onsager_start_iter=Inf, so the reaction is never applied';
metadata.checkpoint_granularity = 'one SNR/seed/variant run';
end

function write_checkpoint(rows, histories, checkpoint_config, checkpoint_path)
temporary_path = [tempname(fileparts(checkpoint_path)), '.mat'];
save(temporary_path, 'rows', 'histories', ...
    'checkpoint_config', '-v7.3');
[moved, message] = movefile(temporary_path, checkpoint_path, 'f');
assert(moved, 'Could not update checkpoint: %s', message);
end

function [rows, histories] = load_checkpoint(checkpoint_path, expected_config)
checkpoint = load(checkpoint_path, ...
    'rows', 'histories', 'checkpoint_config');
assert(isfield(checkpoint, 'checkpoint_config'), ...
    ['Checkpoint does not contain its experiment configuration. ', ...
    'Archive it before starting this configuration.']);
assert(isequaln(checkpoint.checkpoint_config, expected_config), ...
    ['Checkpoint configuration differs from the requested experiment. ', ...
    'Archive it before starting this configuration.']);
rows = checkpoint.rows;
histories = checkpoint.histories;
end

function present = has_checkpoint_run(rows, snr_db, seed, variant)
present = false;
if isempty(rows)
    return;
end
for row_idx = 1:numel(rows)
    row = rows(row_idx);
    if row.snr_db == snr_db && row.seed == seed ...
            && string(row.variant) == string(variant)
        present = true;
        return;
    end
end
end

function write_semantics_metadata(output_dir, metadata)
file_id = fopen(fullfile(output_dir, 'experiment_semantics.txt'), 'w');
assert(file_id >= 0, 'Could not create Onsager experiment metadata.');
cleanup = onCleanup(@() fclose(file_id)); %#ok<NASGU>
fprintf(file_id, 'materialize_each_iteration = false\n');
fprintf(file_id, 'materialize_output = false\n');
fprintf(file_id, '%s\n', metadata.stopping_representation);
fprintf(file_id, '%s\n', metadata.onsager_activation_condition);
fprintf(file_id, 'enabled_variant_first_active_iteration = %d\n', ...
    metadata.onsager_first_active_iteration);
fprintf(file_id, '%s\n', metadata.onsager_off_semantics);
end

function value = output_or(output, field, fallback)
if isfield(output, field)
    value = output.(field);
else
    value = fallback;
end
end
