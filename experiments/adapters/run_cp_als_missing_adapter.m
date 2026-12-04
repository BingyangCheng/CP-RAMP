function out = run_cp_als_missing_adapter(Y, mask, options)
%RUN_CP_ALS_MISSING_ADAPTER Functional form of BCPF/CP_ALS.m.

dimensions = size(Y);
order = ndims(Y);
defaults.rank = 1;
defaults.max_iters = 1000;
defaults.min_iters = 1;
defaults.tol_sq = 1e-8;
defaults.seed = 1;
defaults.target_nrmse = 1e-2;
defaults.truth_factors = {};
defaults.verbose = false;
opts = merge_options(defaults, options);

rng(opts.seed, 'twister');
total_start = tic;
factors = cell(1, order);
for mode = 1:order
    factors{mode} = randn(dimensions(mode), opts.rank);
end
if isempty(opts.truth_factors)
    truth_tensor = [];
    truth_norm = NaN;
else
    truth_tensor = cp_ramp_reconstruct(opts.truth_factors);
    truth_norm = max(norm(truth_tensor(:)), eps);
end

nrmse_history = nan(opts.max_iters, 1);
timing_history = nan(opts.max_iters, 1);
converged = false;
status = "ok";
message = "";
initialization_offset = toc(total_start);
algorithm_start = tic;

for iteration = 1:opts.max_iters
    previous_estimate = cp_ramp_reconstruct(factors);
    imputed = Y;
    imputed(~mask) = previous_estimate(~mask);

    for mode = 1:order
        gram_product = ones(opts.rank, opts.rank);
        for other_mode = [1:mode-1, mode+1:order]
            gram_product = gram_product .* ...
                (factors{other_mode}.' * factors{other_mode});
        end
        other_modes = [1:mode-1, mode+1:order];
        design = cp_ramp_khatri_rao(factors(other_modes));
        data_mttkrp = cp_ramp_unfold(imputed, mode) * design;
        factors{mode} = data_mttkrp / gram_product;
    end

    current_estimate = cp_ramp_reconstruct(factors);
    timing_history(iteration) = initialization_offset ...
        + toc(algorithm_start);
    if any(~isfinite(current_estimate(:)))
        status = "failed";
        message = "Non-finite iterate.";
        break;
    end
    if isempty(truth_tensor)
        nrmse_history(iteration) = NaN;
    else
        nrmse_history(iteration) = ...
            norm(current_estimate(:) - truth_tensor(:)) / truth_norm;
    end
    change_sq = norm(current_estimate(:) - previous_estimate(:))^2 ...
        / max(norm(previous_estimate(:))^2, eps);

    if opts.verbose
        fprintf('CP-ALS iter=%d NRMSE=%.3f dB change=%.3e\n', ...
            iteration, linear_to_db(nrmse_history(iteration)), ...
            sqrt(change_sq));
    end
    if iteration >= opts.min_iters && change_sq <= opts.tol_sq
        converged = true;
        break;
    end
end

algorithm_runtime = toc(algorithm_start);
nrmse_history = nrmse_history(1:iteration);
timing_history = timing_history(1:iteration);
target_index = find(nrmse_history <= opts.target_nrmse, 1);

out = empty_algorithm_output(status, message);
out.factors = factors;
out.tensor = cp_ramp_reconstruct(factors);
out.estimated_rank = opts.rank;
out.nrmse_history = nrmse_history;
out.timing_history = timing_history;
out.active_rank_history = opts.rank * ones(iteration, 1);
out.runtime = toc(total_start);
out.algorithm_runtime = algorithm_runtime;
if ~isempty(target_index)
    out.time_to_target = timing_history(target_index);
end
out.iterations = iteration;
out.converged = converged;
out.success = status == "ok" && ~isempty(nrmse_history) ...
    && isfinite(nrmse_history(end)) && nrmse_history(end) < 1;
end
