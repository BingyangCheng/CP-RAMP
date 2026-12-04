function value = cp_relative_change_sq(current_factors, previous_factors)
%CP_RELATIVE_CHANGE_SQ Relative CP reconstruction change with fallback.

[difference_sq, reference_sq] = cp_frobenius_difference_sq( ...
    current_factors, previous_factors);
if ~isfinite(difference_sq) || ~isfinite(reference_sq)
    value = inf;
else
    value = difference_sq / max(reference_sq, 1e-10);
end
end
