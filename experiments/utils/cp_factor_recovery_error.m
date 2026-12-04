function error_value = cp_factor_recovery_error(estimated_factors, truth_factors)
%CP_FACTOR_RECOVERY_ERROR Greedy scale/sign/permutation-invariant error.
%
% The reported value is one minus the mean product of absolute column
% correlations across modes. It lies in [0, 1] when all columns are finite.

rank_est = size(estimated_factors{1}, 2);
rank_true = size(truth_factors{1}, 2);
if rank_est < rank_true || rank_true == 0
    error_value = NaN;
    return;
end

scores = ones(rank_est, rank_true);
for mode = 1:numel(truth_factors)
    left = estimated_factors{mode};
    right = truth_factors{mode};
    left = left ./ max(vecnorm(left, 2, 1), eps);
    right = right ./ max(vecnorm(right, 2, 1), eps);
    scores = scores .* abs(left.' * right);
end

selected = zeros(rank_true, 1);
available_est = true(rank_est, 1);
available_true = true(rank_true, 1);
for match_idx = 1:rank_true
    candidate = scores;
    candidate(~available_est, :) = -inf;
    candidate(:, ~available_true) = -inf;
    [best_score, linear_idx] = max(candidate, [], 'all', 'linear');
    if ~isfinite(best_score)
        error_value = NaN;
        return;
    end
    [est_idx, true_idx] = ind2sub(size(scores), linear_idx);
    selected(match_idx) = best_score;
    available_est(est_idx) = false;
    available_true(true_idx) = false;
end
error_value = 1 - mean(selected);
end
