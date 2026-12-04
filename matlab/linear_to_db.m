function value = linear_to_db(value)
%LINEAR_TO_DB Convert a nonnegative relative error to decibels.

finite_values = isfinite(value);
value(finite_values) = 20 * log10(max(value(finite_values), realmin));
end
