function out = run_cheng2022_adapter(Y, options)
%RUN_CHENG2022_ADAPTER Call the unchanged PCPD-GH reference implementation.

defaults.max_iters = 200;
defaults.tol = 1e-10;
defaults.initial_rank = 2 * max(size(Y));
defaults.init = 'ml';
defaults.target_nrmse = 1e-2;
defaults.truth_factors = {};
defaults.cheng_root = '';
defaults.seed = 1;
opts = merge_options(defaults, options);

if ~isempty(opts.cheng_root) && isfolder(fullfile(opts.cheng_root, 'Algorithms'))
    previous_path = path;
    restore_path = onCleanup(@() path(previous_path));
    addpath(fullfile(opts.cheng_root, 'Algorithms'));
end
if isempty(which('BCPF_ghd')) || isempty(which('ktensor'))
    out = empty_algorithm_output('skipped', ...
        'Install PCPD-GH and Tensor Toolbox, or set PCPD_GH_ROOT and TENSOR_TOOLBOX_ROOT.');
    return;
end

rng(opts.seed, 'twister');
total_start = tic;
algorithm_start = tic;
try
    model = BCPF_ghd(Y, 'init', opts.init, ...
        'maxRank', opts.initial_rank, 'dimRed', 1, ...
        'tol', opts.tol, 'maxiters', opts.max_iters, 'verbose', 0);
catch exception
    out = empty_algorithm_output('failed', exception.message);
    out.runtime = toc(total_start);
    return;
end
algorithm_runtime = toc(algorithm_start);
estimated_tensor = double(model.X);
factors = tocell(model.X);

out = empty_algorithm_output('ok', '');
out.factors = factors;
out.tensor = estimated_tensor;
out.estimated_rank = model.TrueRank;
out.estimated_noise_variance = var(estimated_tensor(:)) ...
    / (10^(model.SNR / 10));
out.runtime = toc(total_start);
out.algorithm_runtime = algorithm_runtime;
out.iterations = model.iternum;
out.converged = model.iternum < opts.max_iters;
if isempty(opts.truth_factors)
    final_nrmse = NaN;
else
    final_nrmse = cp_nrmse(factors, opts.truth_factors);
end
out.nrmse_history = final_nrmse;
out.timing_history = algorithm_runtime;
out.active_rank_history = model.TrueRank;
if final_nrmse <= opts.target_nrmse
    out.time_to_target = out.runtime;
end
out.success = isfinite(final_nrmse) && final_nrmse < 1;
end
