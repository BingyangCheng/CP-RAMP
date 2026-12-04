function [difference_sq, reference_sq, used_entrywise] = ...
        cp_frobenius_difference_sq(left_factors, right_factors)
%CP_FROBENIUS_DIFFERENCE_SQ Stable squared distance between CP models.

left_norm_sq = cp_inner_product(left_factors, left_factors);
reference_sq = cp_inner_product(right_factors, right_factors);
cross_term = cp_inner_product(left_factors, right_factors);
raw_difference_sq = real(left_norm_sq + reference_sq - 2 * cross_term);
scale = abs(left_norm_sq) + abs(reference_sq) + 2 * abs(cross_term);
needs_entrywise = ~isfinite(raw_difference_sq) || ~isfinite(scale) ...
    || raw_difference_sq < 0 ...
    || raw_difference_sq <= 256 * eps(max(scale, 1));

if needs_entrywise
    metrics = cp_entrywise_error_metrics(left_factors, right_factors);
    difference_sq = metrics.full_error_sq;
    reference_sq = metrics.full_truth_sq;
    used_entrywise = true;
else
    difference_sq = raw_difference_sq;
    reference_sq = real(reference_sq);
    used_entrywise = false;
end
end
