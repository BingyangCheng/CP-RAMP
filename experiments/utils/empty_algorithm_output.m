function out = empty_algorithm_output(status, message)
%EMPTY_ALGORITHM_OUTPUT Standard result for skipped or failed baselines.

if nargin < 1
    status = 'skipped';
end
if nargin < 2
    message = '';
end
out.status = string(status);
out.message = string(message);
out.factors = {};
out.tensor = [];
out.estimated_rank = NaN;
out.estimated_noise_variance = NaN;
out.estimated_prior_variance = NaN;
out.nrmse_history = [];
out.timing_history = [];
out.active_rank_history = [];
out.runtime = NaN;
out.algorithm_runtime = NaN;
out.time_to_target = NaN;
out.iterations = NaN;
out.converged = false;
out.success = false;
out.unfolding_mode = NaN;
out.sparse_mode_requested = NaN;
out.sparse_mode = NaN;
end
