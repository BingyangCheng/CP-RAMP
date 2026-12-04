function metrics = evaluate_tensor_estimate(estimate, data)
%EVALUATE_TENSOR_ESTIMATE Full, observed, and missing-entry NRMSE.

residual = estimate - data.clean;
metrics.nrmse_full = norm(residual(:)) / max(norm(data.clean(:)), eps);

observed = data.mask;
missing = ~observed;
if any(observed(:))
    metrics.nrmse_observed = norm(residual(observed)) ...
        / max(norm(data.clean(observed)), eps);
else
    metrics.nrmse_observed = NaN;
end
if any(missing(:))
    metrics.nrmse_missing = norm(residual(missing)) ...
        / max(norm(data.clean(missing)), eps);
else
    metrics.nrmse_missing = NaN;
end
end
