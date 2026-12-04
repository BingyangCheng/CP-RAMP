function value = cp_relative_reconstruction_change(current, previous, ...
        tensor_scale, denominator_floor)
%CP_RELATIVE_RECONSTRUCTION_CHANGE Common stopping statistic in data units.
% current/previous represent tensors before multiplication by tensor_scale.
assert(isfinite(tensor_scale) && tensor_scale > 0);
assert(isfinite(denominator_floor) && denominator_floor > 0);
[change_sq, previous_sq] = cp_frobenius_difference_sq(current, previous);
value = change_sq / (previous_sq + denominator_floor / tensor_scale^2);
end
