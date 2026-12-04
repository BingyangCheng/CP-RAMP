function out = run_tcamp_unfolding_adapter(Y, mask, options)
%RUN_TCAMP_UNFOLDING_ADAPTER Tensor unfolding followed by oracle-rank BiG-AMP.
%
% The same adapter supports rank learning for the MovieLens matrix.

defaults.rank = 1;
defaults.learn_rank = false;
defaults.unfolding_mode = [];
defaults.bigamp_root = '';
defaults.seed = 1;
defaults.target_nrmse = 1e-2;
defaults.truth_tensor = [];
defaults.strict_dependencies = false;
defaults.max_iters = [];
defaults.min_iters = [];
defaults.tol = [];
defaults.em_max_iters = [];
defaults.em_max_iters_inner = [];
defaults.em_tmax = [];
defaults.verbose = false;
opts = merge_options(defaults, options);

dimensions = size(Y);
order = ndims(Y);
if isempty(opts.unfolding_mode)
    % A single-mode unfolding has min(I_n, prod(I)/I_n) as its smaller
    % dimension. Maximizing it gives the most balanced available unfolding.
    balance = min(dimensions, prod(dimensions) ./ dimensions);
    [~, unfolding_mode] = max(balance);
else
    unfolding_mode = opts.unfolding_mode;
end

previous_path = path;
restore_path = onCleanup(@() path(previous_path));
if ~isempty(opts.bigamp_root) && isfolder(opts.bigamp_root)
    setup_files = dir(fullfile(opts.bigamp_root, '**', 'setup_MC.m'));
    if ~isempty(setup_files)
        addpath(setup_files(1).folder);
    end
end
if exist('setup_MC', 'file') == 0
    message = sprintf(['GAMPmatlab dependency missing (%s). ', ...
        'Set cfg.bigamp_root or BIGAMP_ROOT.'], ...
        'setup_MC');
    if opts.strict_dependencies
        error('%s', message);
    end
    out = empty_algorithm_output('skipped', message);
    out.unfolding_mode = unfolding_mode;
    return;
end

try
    evalc('setup_MC');
catch exception
    out = empty_algorithm_output('failed', ...
        "GAMPmatlab setup_MC failed: " + string(exception.message));
    out.unfolding_mode = unfolding_mode;
    return;
end
required_symbols = {'BiGAMPOpt', 'BiGAMPProblem', 'EMBiGAMP_MC'};
missing_symbols = required_symbols(cellfun( ...
    @(name) exist(name, 'file') == 0 && exist(name, 'class') == 0, ...
    required_symbols));
if ~isempty(missing_symbols)
    message = sprintf(['GAMPmatlab dependency missing after setup_MC ', ...
        '(%s). Set cfg.bigamp_root or BIGAMP_ROOT.'], ...
        strjoin(missing_symbols, ', '));
    if opts.strict_dependencies
        error('%s', message);
    end
    out = empty_algorithm_output('skipped', message);
    out.unfolding_mode = unfolding_mode;
    return;
end

total_start = tic;
try
    observed_matrix = cp_ramp_unfold(Y, unfolding_mode);
    mask_matrix = logical(cp_ramp_unfold(mask, unfolding_mode));
    if isempty(opts.truth_tensor)
        truth_matrix = [];
    else
        truth_matrix = cp_ramp_unfold(opts.truth_tensor, unfolding_mode);
    end

    problem = BiGAMPProblem();
    problem.M = size(observed_matrix, 1);
    problem.N = opts.rank;
    problem.L = size(observed_matrix, 2);
    [problem.rowLocations, problem.columnLocations] = find(mask_matrix);

    algorithm_options = BiGAMPOpt;
    if ~isempty(opts.max_iters)
        algorithm_options.nit = opts.max_iters;
    end
    if ~isempty(opts.min_iters)
        algorithm_options.nitMin = opts.min_iters;
    end
    if ~isempty(opts.tol)
        algorithm_options.tol = opts.tol;
    end
    algorithm_options.verbose = logical(opts.verbose);
    sparse_requested = nnz(mask_matrix) / numel(mask_matrix) <= 0.2;
    sparse_mex_available = can_use_sparse_mult();
    if sparse_requested && sparse_mex_available
        algorithm_options.sparseMode = 1;
    end
    if ~isempty(truth_matrix)
        algorithm_options.error_function = @(estimate) ...
            20 * log10(norm(estimate(:) - truth_matrix(:)) ...
            / max(norm(truth_matrix(:)), eps));
    end

    rng(opts.seed, 'twister');
    algorithm_offset = toc(total_start);
    algorithm_start = tic;
    em_options = struct();
    if opts.learn_rank
        em_options.learnRank = 1;
    end
    if ~isempty(opts.em_max_iters)
        em_options.maxEMiter = opts.em_max_iters;
    end
    if ~isempty(opts.em_max_iters_inner)
        em_options.maxEMiterInner = opts.em_max_iters_inner;
    end
    if ~isempty(opts.em_tmax)
        em_options.tmax = opts.em_tmax;
    end
    callable = @() EMBiGAMP_MC(observed_matrix, problem, ...
        algorithm_options, em_options);
    [~, estimate, ~, ~, history] = evalc('callable()');
    algorithm_runtime = toc(algorithm_start);
    estimated_matrix = estimate.Ahat * estimate.xhat;
    column_modes = setdiff(1:order, unfolding_mode);
    estimated_tensor = ipermute(reshape(estimated_matrix, ...
        [dimensions(unfolding_mode), dimensions(column_modes)]), ...
        [unfolding_mode, column_modes]);
catch exception
    out = empty_algorithm_output('failed', exception.message);
    out.runtime = toc(total_start);
    out.unfolding_mode = unfolding_mode;
    if exist('sparse_requested', 'var')
        out.sparse_mode_requested = sparse_requested;
    end
    return;
end

fallback_message = '';
if sparse_requested && ~sparse_mex_available
    fallback_message = ...
        'sparseMult2 MEX unavailable; used dense BiG-AMP mode.';
end
out = empty_algorithm_output('ok', fallback_message);
out.tensor = estimated_tensor;
out.estimated_rank = size(estimate.Ahat, 2);
out.estimated_noise_variance = NaN;
out.runtime = toc(total_start);
out.algorithm_runtime = algorithm_runtime;
out.unfolding_mode = unfolding_mode;
out.sparse_mode_requested = sparse_requested;
out.sparse_mode = logical(algorithm_options.sparseMode);
if exist('history', 'var') && isfield(history, 'errZ') ...
        && ~isempty(history.errZ)
    out.nrmse_history = 10.^(history.errZ(:) / 20);
    out.iterations = numel(history.errZ);
    if isfield(history, 'timing')
        out.timing_history = algorithm_offset + history.timing(:);
    else
        out.timing_history = algorithm_offset + linspace(0, ...
            algorithm_runtime, ...
            out.iterations).';
    end
elseif exist('history', 'var') && isfield(history, 'timing') ...
        && ~isempty(history.timing)
    out.iterations = numel(history.timing);
    out.timing_history = algorithm_offset + history.timing(:);
else
    out.iterations = NaN;
end
if ~isempty(out.nrmse_history)
    target_index = find(out.nrmse_history <= opts.target_nrmse, 1);
    if ~isempty(target_index) && numel(out.timing_history) >= target_index
        out.time_to_target = out.timing_history(target_index);
    end
end
out.converged = true;
if isempty(opts.truth_tensor)
    out.success = true;
else
    residual = estimated_tensor - opts.truth_tensor;
    out.success = norm(residual(:)) / max(norm(opts.truth_tensor(:)), eps) ...
        < 1;
end
end

function available = can_use_sparse_mult()
% EXIST can report a MEX that is present but incompatible with this host.
available = exist('sparseMult2', 'file') == 3;
if ~available
    return;
end
try
    left = [1, 2; 3, 4];
    right = [5, 6; 7, 8];
    rows = [1; 2];
    columns = [1; 2];
    actual = sparseMult2(left.', right, rows, columns);
    expected_matrix = left * right;
    expected = [expected_matrix(1, 1), expected_matrix(2, 2)];
    available = isequal(size(actual), size(expected)) ...
        && all(isfinite(actual)) ...
        && all(abs(actual - expected) <= 10 * eps(max(abs(expected))));
catch
    available = false;
end
end
