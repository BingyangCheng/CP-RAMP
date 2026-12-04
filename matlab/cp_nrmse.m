function value = cp_nrmse(estimated_factors, truth_factors)
%CP_NRMSE Tensor-level NRMSE with a stable cancellation fallback.

[error_sq, truth_sq] = cp_frobenius_difference_sq( ...
    estimated_factors, truth_factors);
if ~isfinite(error_sq) || ~isfinite(truth_sq)
    value = NaN;
else
    value = sqrt(error_sq / max(truth_sq, eps));
end
end
