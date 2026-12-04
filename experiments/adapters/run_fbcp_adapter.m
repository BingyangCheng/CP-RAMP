function out = run_fbcp_adapter(Y, mask, options)
%RUN_FBCP_ADAPTER Run public or instrumented FBCP for tensor completion.

defaults.max_iters = 1000;
defaults.tol = 1e-6;
defaults.initial_rank = max(size(Y));
defaults.init = 'rand';
defaults.target_nrmse = 1e-2;
defaults.truth_factors = {};
defaults.bcpf_root = '';
defaults.seed = 1;
opts = merge_options(defaults, options);

if ~isempty(opts.bcpf_root) && isfolder(fullfile(opts.bcpf_root, 'Algorithms'))
    previous_path = path;
    restore_path = onCleanup(@() path(previous_path));
    addpath(fullfile(opts.bcpf_root, 'Algorithms'));
end
if isempty(which('BCPF_TC')) || isempty(which('ktensor'))
    out = empty_algorithm_output('skipped', ...
        'Install FBCP and Tensor Toolbox, or set FBCP_ROOT and TENSOR_TOOLBOX_ROOT.');
    return;
end

rng(opts.seed, 'twister');
total_start = tic;
algorithm_start = tic;
try
    solver_arguments = {'obs', double(mask), 'init', opts.init, ...
        'maxRank', opts.initial_rank, 'dimRed', 1, ...
        'maxiters', opts.max_iters, 'tol', opts.tol, 'verbose', 1};
    if isempty(opts.truth_factors)
        truth_tensor = [];
    else
        truth_tensor = cp_ramp_reconstruct(opts.truth_factors);
    end
    [console, model] = fit_fbcp(Y, solver_arguments, truth_tensor);
catch exception
    out = empty_algorithm_output('failed', exception.message);
    out.runtime = toc(total_start);
    return;
end
algorithm_runtime = toc(algorithm_start);

factors = tocell(model.X);
estimated_tensor = double(model.X);
out = empty_algorithm_output('ok', '');
out.factors = factors;
out.tensor = estimated_tensor;
out.estimated_rank = model.TrueRank;
out.estimated_noise_variance = var(estimated_tensor(:)) ...
    / (10^(model.SNR / 10));
out.runtime = toc(total_start);
out.algorithm_runtime = algorithm_runtime;
if isfield(model, 'iter')
    out.iterations = model.iter;
    out.converged = model.iter < opts.max_iters;
else
    iteration_tokens = regexp(console, '(?m)^Iter\.\s+(\d+):', 'tokens');
    if ~isempty(iteration_tokens)
        out.iterations = str2double(iteration_tokens{end}{1});
    end
    out.converged = contains(console, 'Converged');
end
if isempty(opts.truth_factors)
    final_nrmse = NaN;
else
    final_nrmse = cp_nrmse(factors, opts.truth_factors);
end
if ~isempty(truth_tensor) && isfield(model, 'rmse') && isfield(model, 'timing')
    out.nrmse_history = 10.^(model.rmse(:) / 20);
    out.timing_history = model.timing(:);
    out.active_rank_history = model.TrueRank * ones(size(out.nrmse_history));
    target_index = find(out.nrmse_history <= opts.target_nrmse, 1);
    if ~isempty(target_index)
        out.time_to_target = out.timing_history(target_index);
    end
elseif ~isempty(truth_tensor)
    out.message = "FBCP returned final metrics without a per-iteration timing trace.";
end
out.success = isfinite(final_nrmse) && final_nrmse < 1;
end

function [console, model] = fit_fbcp(Y, solver_arguments, truth_tensor)
if ~isempty(truth_tensor)
    % The instrumented reference accepts ground truth to record NRMSE.
    try
        [console, model] = evalc('BCPF_TC(Y, solver_arguments{:}, ''X'', truth_tensor)');
        return;
    catch exception
        if ~strcmp(exception.identifier, 'MATLAB:InputParser:UnmatchedParameter')
            rethrow(exception);
        end
    end
end
[console, model] = evalc('BCPF_TC(Y, solver_arguments{:})');
end
