function out = run_cp_ramp_masked(Y, mask, options)
%RUN_CP_RAMP_MASKED CP-RAMP for a dense, zero-filled observation array.
% MASK has the same shape as Y. Entries outside MASK must be zero.

dimensions = size(Y);
order = ndims(Y);
defaults.initial_rank = max(dimensions);
defaults.max_iters = 1000;
defaults.min_iters = 5;
defaults.tol_sq = 1e-8;
defaults.init = 'rand';
defaults.seed = 1;
defaults.learn_rank = true;
defaults.learn_noise = true;
defaults.learn_prior = true;
defaults.known_noise_variance = NaN;
defaults.prior_variance = 1;
defaults.prune_ratio = 0.1;
defaults.prune_start_iter = 2;
defaults.onsager_mode = 'diagonal';
defaults.onsager_start_iter = 5;
defaults.noise_floor = 1e-6;
defaults.target_nrmse = 1e-2;
defaults.truth_factors = {};
defaults.verbose = false;
if nargin < 3
    options = struct();
end
opts = merge_options(defaults, options);

rng(opts.seed, 'twister');
total_start = tic;
observed_indices = find(mask);
n_observed = numel(observed_indices);
assert(n_observed > 0, 'The observation mask must be nonempty.');

dscale = sqrt(norm(Y(:)) / n_observed);
if ~isfinite(dscale) || dscale <= eps
    dscale = 1;
end
scaled_Y = Y / dscale;
observed_subscripts = cell(order, 1);
[observed_subscripts{:}] = ind2sub(dimensions, observed_indices);
observed_values = scaled_Y(observed_indices);

mode_data = cell(order, 1);
mode_mask = cell(order, 1);
row_aggregators = cell(order, 1);
row_edges = cell(order, 1);
for mode = 1:order
    mode_data{mode} = cp_ramp_unfold(scaled_Y, mode);
    mode_mask{mode} = logical(cp_ramp_unfold(mask, mode));
    row_aggregators{mode} = sparse(observed_subscripts{mode}, ...
        1:n_observed, 1, dimensions(mode), n_observed);
    row_edges{mode} = cell(dimensions(mode), 1);
    [sorted_rows, edge_order] = sort(observed_subscripts{mode});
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
    assert(isfinite(opts.known_noise_variance));
    noise_variance = opts.known_noise_variance / dscale^2;
end

rank_active = opts.initial_rank;
prior_precision = ones(rank_active, 1) / opts.prior_variance;
factor_mean = cell(order, 1);
factor_covariance = cell(order, 1);
field = cell(order, 1);

switch opts.init
    case 'ml'
        initialization = scaled_Y;
        initialization(~mask) = mean(observed_values);
        for mode = 1:order
            [left_vectors, singular_values, ~] = svd( ...
                cp_ramp_unfold(initialization, mode), 'econ');
            available_rank = min(rank_active, size(left_vectors, 2));
            factor_mean{mode} = left_vectors(:, 1:available_rank) ...
                * sqrt(singular_values(1:available_rank, ...
                1:available_rank));
            if available_rank < rank_active
                factor_mean{mode} = [factor_mean{mode}, ...
                    randn(dimensions(mode), rank_active - available_rank)];
            end
        end
    case 'rand'
        for mode = 1:order
            factor_mean{mode} = randn(dimensions(mode), rank_active);
        end
    otherwise
        error('Unsupported initialization: %s', opts.init);
end

for mode = 1:order
    factor_covariance{mode} = repmat(eye(rank_active), ...
        [1, 1, dimensions(mode)]);
    field{mode} = zeros(dimensions(mode), rank_active);
end

initial_power = cp_inner_product(factor_mean, factor_mean) ...
    / prod(dimensions);
if initial_power > 0
    factor_scale = (mean(observed_values.^2) / initial_power) ...
        ^ (1 / (2 * order));
    for mode = 1:order
        factor_mean{mode} = factor_scale * factor_mean{mode};
    end
end

previous_factor = factor_mean;
change_reference = factor_mean;
nrmse_history = nan(opts.max_iters, 1);
timing_history = nan(opts.max_iters, 1);
active_rank_history = nan(opts.max_iters, 1);
converged = false;
status = "ok";
message = "";
initialization_offset = toc(total_start);
start_time = tic;

for iteration = 1:opts.max_iters
    prior_matrix = diag(prior_precision);
    identity_rank = eye(rank_active);
    % Freeze readiness at the sweep boundary so that a mixed-time
    % reaction is never activated partway through a context-rebuild sweep.

    for mode = 1:order
        other_modes = [1:mode-1, mode+1:order];
        product_rows = cp_ramp_khatri_rao(factor_mean(other_modes)).';
        data_term = (product_rows * mode_data{mode}.').' ...
            / noise_variance;

        onsager_term = zeros(dimensions(mode), rank_active);
        if iteration > opts.onsager_start_iter
            switch opts.onsager_mode
                case 'full'
                    onsager_term = full_onsager_masked(mode, ...
                        observed_subscripts, factor_mean, ...
                        previous_factor{mode}, factor_covariance, ...
                        noise_variance, row_aggregators{mode}, row_edges);
                case 'diagonal'
                    omega = diagonal_onsager_masked(mode, ...
                        observed_subscripts, factor_mean, ...
                        factor_covariance, noise_variance, ...
                        row_aggregators{mode});
                    onsager_term = previous_factor{mode} .* omega;
                case 'off'
                    % No reaction term.
                otherwise
                    error('Unsupported Onsager mode: %s', ...
                        opts.onsager_mode);
            end
        end
        field{mode} = data_term - onsager_term;

        for row = 1:dimensions(mode)
            local_product = product_rows(:, mode_mask{mode}(row, :));
            if isempty(local_product)
                local_precision = prior_matrix;
            else
                local_precision = local_product * local_product.' ...
                    / noise_variance + prior_matrix;
            end
            [precision_chol, chol_status] = chol( ...
                local_precision, 'lower');
            if chol_status == 0
                factor_covariance{mode}(:, :, row) = ...
                    precision_chol.' \ (precision_chol \ identity_rank);
            else
                factor_covariance{mode}(:, :, row) = ...
                    pinv(local_precision);
            end
            factor_mean{mode}(row, :) = field{mode}(row, :) ...
                * factor_covariance{mode}(:, :, row);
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
        second_moments = cell(order, 1);
        for mode = 1:order
            second_moments{mode} = (reshape(factor_covariance{mode}, ...
                rank_active^2, dimensions(mode)) ...
                + cp_ramp_khatri_rao({factor_mean{mode}.', ...
                factor_mean{mode}.'})).';
        end
        estimated_observations = ones(n_observed, rank_active);
        for mode = 1:order
            estimated_observations = estimated_observations ...
                .* factor_mean{mode}(observed_subscripts{mode}, :);
        end
        estimated_observations = sum(estimated_observations, 2);

        expected_signal_sq = 0;
        chunk_size = max(1, floor(2e6 / rank_active^2));
        for chunk_start = 1:chunk_size:n_observed
            chunk_stop = min(chunk_start + chunk_size - 1, n_observed);
            chunk = chunk_start:chunk_stop;
            moment_product = ones(numel(chunk), rank_active^2);
            for mode = 1:order
                moment_product = moment_product .* second_moments{mode}( ...
                    observed_subscripts{mode}(chunk), :);
            end
            expected_signal_sq = expected_signal_sq ...
                + sum(moment_product, 'all');
        end
        expected_residual = sum(observed_values.^2) ...
            - 2 * sum(observed_values .* estimated_observations) ...
            + expected_signal_sq;
        noise_variance = max(real(expected_residual / n_observed), ...
            opts.noise_floor);
    end

    if opts.learn_rank && iteration >= opts.prune_start_iter
        component_power = zeros(rank_active, 1);
        for mode = 1:order
            component_power = component_power ...
                + sum(factor_mean{mode}.^2, 1).';
        end
        retained = component_power ...
            > opts.prune_ratio * max(component_power);
        if ~any(retained)
            [~, strongest] = max(component_power);
            retained(strongest) = true;
        end
        if nnz(retained) < rank_active
            prior_precision = prior_precision(retained);
            for mode = 1:order
                factor_mean{mode} = factor_mean{mode}(:, retained);
                previous_factor{mode} = previous_factor{mode}(:, retained);
                change_reference{mode} = change_reference{mode}(:, retained);
                factor_covariance{mode} = ...
                    factor_covariance{mode}(retained, retained, :);
                field{mode} = field{mode}(:, retained);
            end
            rank_active = nnz(retained);
        end
    end

    estimate_norm_sq = cp_inner_product(factor_mean, factor_mean);
    if isempty(opts.truth_factors)
        current_nrmse = NaN;
    else
        output_factors = factor_mean;
        output_factors{1} = dscale * output_factors{1};
        current_nrmse = cp_nrmse(output_factors, opts.truth_factors);
    end
    nrmse_history(iteration) = current_nrmse;
    active_rank_history(iteration) = rank_active;

    if iteration == 1
        relative_change_sq = inf;
    else
        previous_norm_sq = cp_inner_product( ...
            change_reference, change_reference);
        cross_term = cp_inner_product(factor_mean, change_reference);
        change_norm_sq = max(estimate_norm_sq + previous_norm_sq ...
            - 2 * cross_term, 0);
        relative_change_sq = change_norm_sq ...
            / (previous_norm_sq + 1e-10);
    end
    timing_history(iteration) = initialization_offset + toc(start_time);

    if opts.verbose
        fprintf(['masked iter=%d NRMSE=%.3f dB rank=%d ', ...
            'noise=%.3e change=%.3e\n'], iteration, ...
            linear_to_db(current_nrmse), rank_active, ...
            noise_variance * dscale^2, relative_change_sq);
    end

    if ~all(cellfun(@(value) all(isfinite(value), 'all'), factor_mean)) ...
            || ~isfinite(noise_variance)
        status = "failed";
        message = "Non-finite iterate.";
        break;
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
out.tensor = cp_ramp_reconstruct(output_factors);
out.estimated_rank = rank_active;
out.estimated_noise_variance = noise_variance * dscale^2;
out.estimated_prior_variance = mean(1 ./ prior_precision);
out.nrmse_history = nrmse_history;
out.timing_history = timing_history;
out.active_rank_history = active_rank_history;
out.runtime = toc(total_start);
out.algorithm_runtime = timing_history(end);
out.time_to_target = time_to_target;
out.iterations = iteration;
out.converged = converged;
out.success = status == "ok" && isfinite(nrmse_history(end)) ...
    && nrmse_history(end) < 1;
out.unfolding_mode = NaN;
end

function reaction = full_onsager_masked(mode, observed_subscripts, ...
        factors, previous_mode_factor, covariances, noise_variance, ...
        row_aggregator, row_edges)
order = numel(factors);
rank_active = size(factors{1}, 2);
n_observed = numel(observed_subscripts{mode});
reaction = zeros(size(previous_mode_factor));
target_rows = observed_subscripts{mode};

for source_mode = 1:order
    if source_mode == mode
        continue;
    end
    product_factor = ones(n_observed, rank_active);
    for product_mode = 1:order
        if product_mode ~= mode && product_mode ~= source_mode
            product_factor = product_factor .* factors{product_mode}( ...
                observed_subscripts{product_mode}, :);
        end
    end
    weighted_previous = previous_mode_factor(target_rows, :) ...
        .* product_factor;
    local_reaction = zeros(n_observed, rank_active);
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

function omega = diagonal_onsager_masked(mode, observed_subscripts, ...
        factors, covariances, noise_variance, row_aggregator)
order = numel(factors);
rank_active = size(factors{1}, 2);
n_observed = numel(observed_subscripts{mode});
omega = zeros(size(factors{mode}));
diagonal_indices = 1:(rank_active + 1):(rank_active^2);

for source_mode = 1:order
    if source_mode == mode
        continue;
    end
    product_factor_sq = ones(n_observed, rank_active);
    for product_mode = 1:order
        if product_mode ~= mode && product_mode ~= source_mode
            product_factor_sq = product_factor_sq ...
                .* (factors{product_mode}( ...
                observed_subscripts{product_mode}, :) .^ 2);
        end
    end
    covariance_pages = reshape(covariances{source_mode}, ...
        rank_active^2, []);
    covariance_diagonal = covariance_pages(diagonal_indices, :).';
    local_term = covariance_diagonal( ...
        observed_subscripts{source_mode}, :) ...
        .* product_factor_sq / noise_variance;
    omega = omega + row_aggregator * local_term;
end
end
