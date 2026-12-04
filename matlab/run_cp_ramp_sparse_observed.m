function out = run_cp_ramp_sparse_observed(data, options)
%RUN_CP_RAMP_SPARSE_OBSERVED CP-RAMP using only observed tensor entries.
%
% DATA contains dimensions, observed_values, and observed_subscripts.
% Each mode has one vector of 1-based coordinates, with one element
% per observation. Set OPTIONS.materialize_output to false for factors only.
% OPTIONS.iteration_callback receives the iteration, factors, and NRMSE
% history after each finite sweep when a function handle is supplied.

dimensions = double(data.dimensions(:).');
order = numel(dimensions);
observed_values_input = double(data.observed_values(:));
observed_subscripts = data.observed_subscripts;
n_observed = numel(observed_values_input);

defaults.initial_rank = max(dimensions);
defaults.max_iters = 1000;
defaults.min_iters = 5;
defaults.tol_sq = 1e-8;
defaults.seed = 1;
defaults.learn_rank = true;
defaults.learn_noise = true;
defaults.learn_prior = true;
defaults.known_noise_variance = NaN;
defaults.prior_variance = 1;
defaults.prune_ratio = 0.1;
defaults.prune_start_iter = 2;
defaults.prune_metric = 'sum';
defaults.onsager_mode = 'diagonal_self_averaged';
defaults.onsager_start_iter = 5;
defaults.noise_floor = 1e-6;
defaults.target_nrmse = 1e-2;
defaults.truth_factors = {};
defaults.initial_factor_means = {};
defaults.initial_factor_covariances = {};
defaults.normalize_data = true;
defaults.rescale_initialization = true;
defaults.materialize_each_iteration = false;
defaults.materialize_output = true;
defaults.return_factor_covariances = false;
defaults.track_workspace_memory = false;
defaults.iteration_callback = [];
defaults.verbose = false;
if nargin < 2
    options = struct();
end
opts = merge_options(defaults, options);

assert(n_observed > 0, 'At least one observation is required.');
assert(numel(observed_subscripts) == order, ...
    'One observed-subscript vector is required per tensor mode.');
assert(opts.initial_rank >= 1 ...
    && opts.initial_rank == floor(opts.initial_rank));

rng(opts.seed, 'twister');
total_start = tic;
if opts.normalize_data
    dscale = sqrt(norm(observed_values_input) / n_observed);
    if ~isfinite(dscale) || dscale <= eps
        dscale = 1;
    end
else
    dscale = 1;
end
observed_values = observed_values_input / dscale;

row_aggregators = cell(order, 1);
row_edges = cell(order, 1);
for mode = 1:order
    mode_rows = observed_subscripts{mode}(:);
    row_aggregators{mode} = sparse(mode_rows, 1:n_observed, 1, ...
        dimensions(mode), n_observed);
    row_edges{mode} = cell(dimensions(mode), 1);
    [sorted_rows, edge_order] = sort(mode_rows);
    group_start = [1; find(diff(sorted_rows)) + 1];
    group_stop = [group_start(2:end) - 1; n_observed];
    for group_idx = 1:numel(group_start)
        row_idx = sorted_rows(group_start(group_idx));
        row_edges{mode}{row_idx} = edge_order( ...
            group_start(group_idx):group_stop(group_idx));
    end
end

if opts.learn_noise
    noise_variance = min(max(var(observed_values), 0.1), 1e3);
else
    assert(isfinite(opts.known_noise_variance) ...
        && opts.known_noise_variance > 0, ...
        'A positive known noise variance is required when learning is off.');
    noise_variance = opts.known_noise_variance / dscale^2;
end

rank_active = opts.initial_rank;
prior_precision = ones(rank_active, 1) / opts.prior_variance;
factor_mean = initialize_factor_means(opts, dimensions, rank_active);
factor_covariance = initialize_factor_covariances( ...
    opts, dimensions, rank_active);
field = cell(order, 1);
for mode = 1:order
    field{mode} = zeros(dimensions(mode), rank_active);
end

if opts.rescale_initialization
    initial_power = cp_inner_product(factor_mean, factor_mean) ...
        / prod(dimensions);
    if initial_power > 0
        factor_scale = (mean(observed_values.^2) / initial_power) ...
            ^ (1 / (2 * order));
        for mode = 1:order
            factor_mean{mode} = factor_scale * factor_mean{mode};
        end
    end
end

previous_factor = factor_mean;
change_reference = factor_mean;
previous_materialized = [];
nrmse_history = nan(opts.max_iters, 1);
timing_history = nan(opts.max_iters, 1);
active_rank_history = nan(opts.max_iters, 1);
relative_change_history = nan(opts.max_iters, 1);
workspace_bytes_history = nan(opts.max_iters, 1);
converged = false;
status = "ok";
message = "";
initialization_offset = toc(total_start);
algorithm_start = tic;

for iteration = 1:opts.max_iters
    prior_matrix = diag(prior_precision);
    identity_rank = eye(rank_active);

    for mode = 1:order
        product_rows = observed_factor_products( ...
            factor_mean, observed_subscripts, mode, n_observed);
        data_edges = product_rows .* observed_values / noise_variance;
        data_term = row_aggregators{mode} * data_edges;

        onsager_term = zeros(dimensions(mode), rank_active);
        if iteration > opts.onsager_start_iter
            switch lower(opts.onsager_mode)
                case 'off'
                    % No reaction term.
                case 'full'
                    onsager_term = full_onsager_sparse(mode, ...
                        observed_subscripts, factor_mean, ...
                        previous_factor{mode}, factor_covariance, ...
                        noise_variance, row_aggregators{mode}, row_edges);
                case {'diagonal', 'diagonal_self_averaged'}
                    omega = diagonal_onsager_sparse(mode, ...
                        observed_subscripts, observed_values, ...
                        factor_mean, factor_covariance, noise_variance, ...
                        row_aggregators{mode}, 'self_averaged');
                    onsager_term = previous_factor{mode} .* omega;
                case 'diagonal_y2'
                    omega = diagonal_onsager_sparse(mode, ...
                        observed_subscripts, observed_values, ...
                        factor_mean, factor_covariance, noise_variance, ...
                        row_aggregators{mode}, 'y2');
                    onsager_term = previous_factor{mode} .* omega;
                case 'diagonal_y2_clipped'
                    omega = diagonal_onsager_sparse(mode, ...
                        observed_subscripts, observed_values, ...
                        factor_mean, factor_covariance, noise_variance, ...
                        row_aggregators{mode}, 'y2_clipped');
                    onsager_term = previous_factor{mode} .* omega;
                otherwise
                    error('Unsupported Onsager mode: %s', ...
                        opts.onsager_mode);
            end
        end
        field{mode} = data_term - onsager_term;

        for row = 1:dimensions(mode)
            edges = row_edges{mode}{row};
            if isempty(edges)
                local_precision = prior_matrix;
            else
                local_product = product_rows(edges, :);
                local_precision = local_product.' * local_product ...
                    / noise_variance + prior_matrix;
            end
            [precision_chol, chol_status] = chol( ...
                local_precision, 'lower');
            if chol_status == 0
                covariance = precision_chol.' ...
                    \ (precision_chol \ identity_rank);
            else
                covariance = pinv(local_precision);
            end
            factor_covariance{mode}(:, :, row) = covariance;
            factor_mean{mode}(row, :) = field{mode}(row, :) ...
                * covariance;
        end
    end

    if opts.learn_prior
        numerator = sum(dimensions) * ones(rank_active, 1);
        denominator = zeros(rank_active, 1);
        diagonal_indices = 1:(rank_active + 1):(rank_active^2);
        for mode = 1:order
            covariance_pages = reshape(factor_covariance{mode}, ...
                rank_active^2, dimensions(mode));
            denominator = denominator ...
                + sum(factor_mean{mode}.^2, 1).' ...
                + sum(covariance_pages(diagonal_indices, :), 2);
        end
        prior_precision = numerator ./ max(denominator, eps);
    end

    if opts.learn_noise && iteration > 2
        estimated_observations = predict_observed( ...
            factor_mean, observed_subscripts, n_observed);
        expected_signal_sq = expected_observed_signal_sq( ...
            factor_mean, factor_covariance, observed_subscripts, ...
            n_observed, rank_active);
        expected_residual = sum(observed_values.^2) ...
            - 2 * sum(observed_values .* estimated_observations) ...
            + expected_signal_sq;
        noise_variance = max(real(expected_residual / n_observed), ...
            opts.noise_floor);
    end

    if opts.learn_rank && iteration >= opts.prune_start_iter ...
            && opts.prune_ratio > 0
        component_score = pruning_score(factor_mean, opts.prune_metric);
        retained = component_score ...
            > opts.prune_ratio * max(component_score);
        if ~any(retained)
            [~, strongest] = max(component_score);
            retained(strongest) = true;
        end
        if nnz(retained) < rank_active
            prior_precision = prior_precision(retained);
            for mode = 1:order
                factor_mean{mode} = factor_mean{mode}(:, retained);
                previous_factor{mode} = previous_factor{mode}(:, retained);
                factor_covariance{mode} = factor_covariance{mode}( ...
                    retained, retained, :);
                field{mode} = field{mode}(:, retained);
            end
            rank_active = nnz(retained);
        end
    end

    output_factors = factor_mean;
    output_factors{1} = dscale * output_factors{1};
    if isempty(opts.truth_factors)
        current_nrmse = NaN;
    else
        current_nrmse = cp_nrmse(output_factors, opts.truth_factors);
    end
    nrmse_history(iteration) = current_nrmse;
    active_rank_history(iteration) = rank_active;

    if opts.materialize_each_iteration
        current_materialized = cp_ramp_reconstruct(factor_mean);
        if iteration == 1
            relative_change_sq = inf;
        else
            difference = current_materialized - previous_materialized;
            relative_change_sq = sum(difference(:).^2) ...
                / (sum(previous_materialized(:).^2) + 1e-10);
        end
        previous_materialized = current_materialized;
    elseif iteration == 1
        relative_change_sq = inf;
    else
        relative_change_sq = cp_relative_change_sq( ...
            factor_mean, change_reference);
    end
    relative_change_history(iteration) = relative_change_sq;
    timing_history(iteration) = initialization_offset + toc(algorithm_start);

    if opts.track_workspace_memory
        workspace_snapshot = whos;
        workspace_bytes_history(iteration) = ...
            sum([workspace_snapshot.bytes]);
        clear workspace_snapshot;
    end

    if opts.verbose
        fprintf(['sparse CP-RAMP iter=%d NRMSE=%.3f dB rank=%d ', ...
            'noise=%.3e change=%.3e\n'], iteration, ...
            linear_to_db(current_nrmse), rank_active, ...
            noise_variance * dscale^2, relative_change_sq);
    end

    finite_factors = all(cellfun( ...
        @(value) all(isfinite(value), 'all'), factor_mean));
    if ~finite_factors || ~isfinite(noise_variance) ...
            || (~isempty(opts.truth_factors) && ~isfinite(current_nrmse))
        status = "failed";
        message = "Non-finite iterate or reconstruction.";
        break;
    end
    if ~isempty(opts.iteration_callback)
        opts.iteration_callback(iteration, output_factors, ...
            nrmse_history(1:iteration));
    end
    if iteration >= opts.min_iters ...
            && relative_change_sq <= opts.tol_sq
        converged = true;
        break;
    end
    previous_factor = factor_mean;
    change_reference = factor_mean;
end

nrmse_history = nrmse_history(1:iteration);
timing_history = timing_history(1:iteration);
active_rank_history = active_rank_history(1:iteration);
relative_change_history = relative_change_history(1:iteration);
workspace_bytes_history = workspace_bytes_history(1:iteration);
output_factors = factor_mean;
output_factors{1} = dscale * output_factors{1};

target_index = find(nrmse_history <= opts.target_nrmse, 1);
if isempty(target_index)
    time_to_target = NaN;
else
    time_to_target = timing_history(target_index);
end

out.status = status;
out.message = message;
out.factors = output_factors;
if opts.return_factor_covariances
    output_covariances = factor_covariance;
    output_covariances{1} = dscale^2 * output_covariances{1};
    out.factor_covariances = output_covariances;
else
    out.factor_covariances = {};
end
out.factor_covariance_units = "physical";
out.data_scale = dscale;
if opts.materialize_output
    out.tensor = cp_ramp_reconstruct(output_factors);
else
    out.tensor = [];
end
out.estimated_rank = rank_active;
out.estimated_noise_variance = noise_variance * dscale^2;
out.estimated_prior_variance = mean(1 ./ prior_precision);
out.nrmse_history = nrmse_history;
out.timing_history = timing_history;
out.active_rank_history = active_rank_history;
out.relative_change_history = relative_change_history;
out.workspace_bytes_history = workspace_bytes_history;
finite_workspace = workspace_bytes_history(isfinite(workspace_bytes_history));
if isempty(finite_workspace)
    out.peak_workspace_bytes = NaN;
else
    out.peak_workspace_bytes = max(finite_workspace);
end
out.runtime = toc(total_start);
out.algorithm_runtime = timing_history(end);
out.time_to_target = time_to_target;
out.iterations = iteration;
out.converged = converged;
out.success = status == "ok" && isfinite(nrmse_history(end)) ...
    && nrmse_history(end) < 1;
out.prune_metric = string(opts.prune_metric);
out.onsager_mode = string(opts.onsager_mode);
out.materialize_each_iteration = logical(opts.materialize_each_iteration);
out.materialize_output = logical(opts.materialize_output);
end

function factor_mean = initialize_factor_means(opts, dimensions, rank_value)
order = numel(dimensions);
if ~isempty(opts.initial_factor_means)
    factor_mean = opts.initial_factor_means;
    assert(numel(factor_mean) == order, ...
        'Initial means must contain one matrix per mode.');
    for mode = 1:order
        assert(isequal(size(factor_mean{mode}), ...
            [dimensions(mode), rank_value]), ...
            'Initial factor-mean size does not match the requested rank.');
    end
else
    factor_mean = cell(order, 1);
    for mode = 1:order
        factor_mean{mode} = randn(dimensions(mode), rank_value);
    end
end
end

function covariance = initialize_factor_covariances( ...
        opts, dimensions, rank_value)
order = numel(dimensions);
covariance = cell(order, 1);
if isempty(opts.initial_factor_covariances)
    for mode = 1:order
        covariance{mode} = repmat(eye(rank_value), ...
            [1, 1, dimensions(mode)]);
    end
    return;
end

assert(numel(opts.initial_factor_covariances) == order, ...
    'Initial covariances must contain one array per mode.');
for mode = 1:order
    mode_covariance = opts.initial_factor_covariances{mode};
    if isequal(size(mode_covariance), [rank_value, rank_value])
        covariance{mode} = repmat(mode_covariance, ...
            [1, 1, dimensions(mode)]);
    else
        assert(isequal(size(mode_covariance), ...
            [rank_value, rank_value, dimensions(mode)]), ...
            'Initial covariance size is invalid.');
        covariance{mode} = mode_covariance;
    end
end
end

function product_rows = observed_factor_products( ...
        factors, observed_subscripts, excluded_mode, n_observed)
rank_value = size(factors{1}, 2);
product_rows = ones(n_observed, rank_value);
for mode = 1:numel(factors)
    if mode ~= excluded_mode
        product_rows = product_rows .* factors{mode}( ...
            observed_subscripts{mode}, :);
    end
end
end

function prediction = predict_observed( ...
        factors, observed_subscripts, n_observed)
rank_value = size(factors{1}, 2);
components = ones(n_observed, rank_value);
for mode = 1:numel(factors)
    components = components .* factors{mode}( ...
        observed_subscripts{mode}, :);
end
prediction = sum(components, 2);
end

function expected_signal_sq = expected_observed_signal_sq( ...
        factors, covariances, observed_subscripts, n_observed, rank_value)
order = numel(factors);
second_moments = cell(order, 1);
for mode = 1:order
    second_moments{mode} = reshape(covariances{mode}, ...
        rank_value^2, []).' ...
        + cp_ramp_khatri_rao({factors{mode}.', factors{mode}.'}).';
end

expected_signal_sq = 0;
chunk_size = max(1, floor(2e6 / rank_value^2));
for chunk_start = 1:chunk_size:n_observed
    chunk_stop = min(chunk_start + chunk_size - 1, n_observed);
    chunk = chunk_start:chunk_stop;
    moment_product = ones(numel(chunk), rank_value^2);
    for mode = 1:order
        moment_product = moment_product .* second_moments{mode}( ...
            observed_subscripts{mode}(chunk), :);
    end
    expected_signal_sq = expected_signal_sq ...
        + sum(moment_product, 'all');
end
end

function score = pruning_score(factors, metric)
rank_value = size(factors{1}, 2);
switch lower(metric)
    case 'sum'
        score = zeros(rank_value, 1);
        for mode = 1:numel(factors)
            score = score + sum(factors{mode}.^2, 1).';
        end
    case 'prod'
        log_score = zeros(rank_value, 1);
        for mode = 1:numel(factors)
            mode_norm = sqrt(sum(factors{mode}.^2, 1)).';
            log_score = log_score + log(max(mode_norm, realmin));
        end
        log_score = log_score - max(log_score);
        score = exp(log_score);
    otherwise
        error('Unsupported pruning metric: %s', metric);
end
end

function reaction = full_onsager_sparse(mode, observed_subscripts, ...
        factors, previous_mode_factor, covariances, noise_variance, ...
        row_aggregator, row_edges)
order = numel(factors);
rank_value = size(factors{1}, 2);
n_observed = numel(observed_subscripts{mode});
reaction = zeros(size(previous_mode_factor));
target_rows = observed_subscripts{mode};

for source_mode = 1:order
    if source_mode == mode
        continue;
    end
    product_factor = ones(n_observed, rank_value);
    for product_mode = 1:order
        if product_mode ~= mode && product_mode ~= source_mode
            product_factor = product_factor .* factors{product_mode}( ...
                observed_subscripts{product_mode}, :);
        end
    end
    weighted_previous = previous_mode_factor(target_rows, :) ...
        .* product_factor;
    local_reaction = zeros(n_observed, rank_value);
    for source_row = 1:numel(row_edges{source_mode})
        edges = row_edges{source_mode}{source_row};
        if ~isempty(edges)
            local_reaction(edges, :) = ...
                (weighted_previous(edges, :) ...
                * covariances{source_mode}(:, :, source_row)) ...
                .* product_factor(edges, :);
        end
    end
    reaction = reaction + row_aggregator * local_reaction ...
        / noise_variance;
end
end

function omega = diagonal_onsager_sparse(mode, observed_subscripts, ...
        observed_values, factors, covariances, noise_variance, ...
        row_aggregator, normalization)
order = numel(factors);
rank_value = size(factors{1}, 2);
n_observed = numel(observed_values);
omega = zeros(size(factors{mode}));
diagonal_indices = 1:(rank_value + 1):(rank_value^2);

switch normalization
    case 'self_averaged'
        edge_weight = ones(n_observed, 1) / noise_variance;
    case {'y2', 'y2_clipped'}
        edge_weight = observed_values.^2 / noise_variance^2;
        if strcmp(normalization, 'y2_clipped')
            sorted_weight = sort(edge_weight);
            clip_index = max(1, ceil(0.99 * n_observed));
            edge_weight = min(edge_weight, sorted_weight(clip_index));
        end
    otherwise
        error('Unsupported Onsager normalization: %s', normalization);
end

for source_mode = 1:order
    if source_mode == mode
        continue;
    end
    product_factor_sq = ones(n_observed, rank_value);
    for product_mode = 1:order
        if product_mode ~= mode && product_mode ~= source_mode
            product_factor_sq = product_factor_sq ...
                .* factors{product_mode}( ...
                observed_subscripts{product_mode}, :).^2;
        end
    end
    covariance_pages = reshape(covariances{source_mode}, ...
        rank_value^2, []);
    covariance_diagonal = covariance_pages(diagonal_indices, :).';
    local_term = covariance_diagonal( ...
        observed_subscripts{source_mode}, :) ...
        .* product_factor_sq .* edge_weight;
    omega = omega + row_aggregator * local_term;
end
end
