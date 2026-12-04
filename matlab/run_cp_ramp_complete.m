function out = run_cp_ramp_complete(Y, options)
%RUN_CP_RAMP_COMPLETE CP-RAMP for complete observations.

dimensions = size(Y);
order = ndims(Y);
defaults.initial_rank = max(dimensions);
defaults.max_iters = 1000;
defaults.min_iters = 1;
defaults.tol_sq = 1e-8;
defaults.shared_stopping = false;
defaults.stopping_floor = 1e-10;
defaults.init = 'rand';
defaults.seed = 1;
defaults.learn_rank = true;
defaults.learn_noise = true;
defaults.learn_prior = true;
defaults.known_noise_variance = NaN;
defaults.prior_variance = 1;
defaults.prune_ratio = 0.1;
defaults.prune_start_iter = 2;
defaults.onsager_mode = 'full';
defaults.onsager_start_iter = 5;
defaults.noise_floor = 1e-6;
defaults.target_nrmse = 1e-2;
defaults.truth_factors = {};
defaults.verbose = false;
if nargin < 2
    options = struct();
end
opts = merge_options(defaults, options);

assert(opts.initial_rank >= 1 && opts.initial_rank == floor(opts.initial_rank));
rng(opts.seed, 'twister');
total_start = tic;

n_entries = numel(Y);
dscale = sqrt(norm(Y(:)) / n_entries);
if ~isfinite(dscale) || dscale <= eps
    dscale = 1;
end
scaled_Y = Y / dscale;
mode_matrices = cell(order, 1);
for mode = 1:order
    mode_matrices{mode} = cp_ramp_unfold(scaled_Y, mode);
end

if opts.learn_noise
    noise_variance = min(max(var(scaled_Y(:)), 0.1), 1e3);
else
    assert(isfinite(opts.known_noise_variance));
    noise_variance = opts.known_noise_variance / dscale^2;
end

rank_active = opts.initial_rank;
prior_precision = ones(rank_active, 1) / opts.prior_variance;
factor_mean = cell(order, 1);
factor_covariance = cell(order, 1);
field = cell(order, 1);
for mode = 1:order
    field{mode} = zeros(dimensions(mode), rank_active);
    factor_covariance{mode} = eye(rank_active);
end

switch opts.init
    case 'ml'
        for mode = 1:order
            [left_vectors, singular_values, ~] = svd( ...
                mode_matrices{mode}, 'econ');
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

initial_power = cp_inner_product(factor_mean, factor_mean) ...
    / prod(dimensions);
if initial_power > 0
    factor_scale = (mean(scaled_Y(:).^2) / initial_power) ...
        ^ (1 / (2 * order));
    for mode = 1:order
        factor_mean{mode} = factor_scale * factor_mean{mode};
    end
end

previous_factor = factor_mean;
change_reference = factor_mean;
scaled_data_norm_sq = sum(scaled_Y(:).^2);
nrmse_history = nan(opts.max_iters, 1);
timing_history = nan(opts.max_iters, 1);
active_rank_history = nan(opts.max_iters, 1);
relative_change_sq_history = nan(opts.max_iters, 1);
converged = false;
status = "ok";
message = "";
initialization_offset = toc(total_start);
start_time = tic;

for iteration = 1:opts.max_iters
    prior_matrix = diag(prior_precision);
    identity_rank = eye(rank_active);

    for mode = 1:order
        other_modes = [1:mode-1, mode+1:order];
        product_rows = cp_ramp_khatri_rao(factor_mean(other_modes)).';
        data_mttkrp = (product_rows * mode_matrices{mode}.').';
        data_term = data_mttkrp / noise_variance;

        onsager_term = zeros(dimensions(mode), rank_active);
        if iteration > opts.onsager_start_iter
            switch opts.onsager_mode
                case 'full'
                    onsager_term = full_onsager_complete(mode, ...
                        dimensions, factor_mean, previous_factor{mode}, ...
                        factor_covariance, noise_variance);
                case 'diagonal'
                    omega = diagonal_onsager_complete(mode, dimensions, ...
                        factor_mean, factor_covariance, noise_variance);
                    onsager_term = previous_factor{mode} .* omega;
                case 'off'
                    % No reaction term.
                otherwise
                    error('Unsupported Onsager mode: %s', ...
                        opts.onsager_mode);
            end
        end
        field{mode} = data_term - onsager_term;

        local_precision = product_rows * product_rows.' ...
            / noise_variance + prior_matrix;
        [precision_chol, chol_status] = chol( ...
            local_precision, 'lower');
        if chol_status == 0
            factor_covariance{mode} = precision_chol.' ...
                \ (precision_chol \ identity_rank);
        else
            factor_covariance{mode} = pinv(local_precision);
        end
        factor_mean{mode} = field{mode} ...
            * factor_covariance{mode};
    end

    if opts.learn_prior
        numerator = sum(dimensions) * ones(rank_active, 1);
        denominator = zeros(rank_active, 1);
        for mode = 1:order
            denominator = denominator ...
                + sum(factor_mean{mode}.^2, 1).' ...
                + dimensions(mode) * diag(factor_covariance{mode});
        end
        prior_precision = numerator ./ max(denominator, eps);
    end

    if opts.learn_noise && iteration > 2
        second_moment_product = ones(rank_active, rank_active);
        for mode = 1:order
            mode_second_moment = factor_mean{mode}.' ...
                * factor_mean{mode} ...
                + dimensions(mode) * factor_covariance{mode};
            second_moment_product = second_moment_product ...
                .* mode_second_moment;
        end
        expected_signal_norm_sq = sum(second_moment_product, 'all');
        data_signal_cross = sum( ...
            factor_mean{order} .* data_mttkrp, 'all');
        expected_residual = scaled_data_norm_sq ...
            - 2 * data_signal_cross + expected_signal_norm_sq;
        noise_variance = max(real(expected_residual / n_entries), ...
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
                    factor_covariance{mode}(retained, retained);
                field{mode} = field{mode}(:, retained);
            end
            rank_active = nnz(retained);
        end
    end

    estimate_norm_sq = cp_inner_product(factor_mean, factor_mean);
    if isempty(opts.truth_factors)
        current_nrmse = NaN;
    else
        scaled_output = factor_mean;
        scaled_output{1} = dscale * scaled_output{1};
        current_nrmse = cp_nrmse(scaled_output, opts.truth_factors);
    end
    nrmse_history(iteration) = current_nrmse;
    active_rank_history(iteration) = rank_active;

    if iteration == 1
        relative_change_sq = inf;
    elseif opts.shared_stopping
        relative_change_sq = cp_relative_reconstruction_change( ...
            factor_mean, change_reference, dscale, opts.stopping_floor);
    else
        previous_norm_sq = cp_inner_product( ...
            change_reference, change_reference);
        cross_term = cp_inner_product(factor_mean, change_reference);
        change_norm_sq = max(estimate_norm_sq + previous_norm_sq ...
            - 2 * cross_term, 0);
        relative_change_sq = change_norm_sq ...
            / (previous_norm_sq + 1e-10);
    end
    relative_change_sq_history(iteration) = relative_change_sq;
    timing_history(iteration) = initialization_offset + toc(start_time);

    if opts.verbose
        fprintf(['complete iter=%d NRMSE=%.3f dB rank=%d ', ...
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
    if iteration < opts.max_iters
        change_reference = factor_mean;
    end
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
out.relative_change_sq_history = relative_change_sq_history(1:iteration);
out.previous_factors = change_reference;
out.previous_factors{1} = dscale * out.previous_factors{1};
out.success = status == "ok" && isfinite(nrmse_history(end)) ...
    && nrmse_history(end) < 1;
out.unfolding_mode = NaN;
end

function reaction = full_onsager_complete(mode, dimensions, factors, ...
        previous_mode_factor, covariances, noise_variance)
order = numel(factors);
rank_active = size(factors{1}, 2);
reaction_matrix = zeros(rank_active, rank_active);
for source_mode = 1:order
    if source_mode == mode
        continue;
    end
    gram_product = ones(rank_active, rank_active);
    for product_mode = 1:order
        if product_mode ~= mode && product_mode ~= source_mode
            gram_product = gram_product ...
                .* (factors{product_mode}.' * factors{product_mode});
        end
    end
    reaction_matrix = reaction_matrix + dimensions(source_mode) ...
        * (covariances{source_mode} .* gram_product) / noise_variance;
end
reaction = previous_mode_factor * reaction_matrix;
end

function omega = diagonal_onsager_complete(mode, dimensions, factors, ...
        covariances, noise_variance)
order = numel(factors);
rank_active = size(factors{1}, 2);
omega = zeros(1, rank_active);
for source_mode = 1:order
    if source_mode == mode
        continue;
    end
    squared_norm_product = ones(1, rank_active);
    for product_mode = 1:order
        if product_mode ~= mode && product_mode ~= source_mode
            squared_norm_product = squared_norm_product ...
                .* sum(factors{product_mode}.^2, 1);
        end
    end
    omega = omega + dimensions(source_mode) ...
        * diag(covariances{source_mode}).' ...
        .* squared_norm_product / noise_variance;
end
end
