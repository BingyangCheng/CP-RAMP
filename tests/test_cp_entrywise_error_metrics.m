function test_cp_entrywise_error_metrics()
%TEST_CP_ENTRYWISE_ERROR_METRICS Regression checks for stable CP metrics.

setup_experiments();
rng(17, 'twister');
dimensions = [4, 5, 6];
truth = {randn(dimensions(1), 2), randn(dimensions(2), 2), ...
    randn(dimensions(3), 2)};
estimate = truth;
estimate{1} = estimate{1} + 0.02 * randn(size(estimate{1}));
observed = sort(randperm(prod(dimensions), 37)).';

metrics = cp_entrywise_error_metrics(estimate, truth, observed);
estimated_tensor = cp_ramp_reconstruct(estimate);
truth_tensor = cp_ramp_reconstruct(truth);
residual = estimated_tensor(:) - truth_tensor(:);
observed_mask = false(numel(residual), 1);
observed_mask(observed) = true;
assert_close(metrics.nrmse_full, ...
    sqrt(sum(residual.^2) / sum(truth_tensor(:).^2)));
assert_close(metrics.nrmse_observed, ...
    sqrt(sum(residual(observed_mask).^2) ...
    / sum(truth_tensor(observed_mask).^2)));
assert_close(metrics.nrmse_missing, ...
    sqrt(sum(residual(~observed_mask).^2) ...
    / sum(truth_tensor(~observed_mask).^2)));

base = {randn(dimensions(1), 1), randn(dimensions(2), 1), ...
    randn(dimensions(3), 1)};
scale = 1e8;
cancelled = { [scale * base{1}, -(scale - 1) * base{1}], ...
    [base{2}, base{2}], [base{3}, base{3}] };
metrics = cp_entrywise_error_metrics(cancelled, base);
assert(isfinite(metrics.nrmse_full) && metrics.nrmse_full < 1e-6, ...
    'Entrywise evaluation must retain a cancelling CP reconstruction.');
assert(isfinite(cp_nrmse(cancelled, base)) ...
    && cp_nrmse(cancelled, base) < 1e-6, ...
    'CP NRMSE fallback must retain a cancelling CP reconstruction.');

overflow = base;
overflow{1} = realmax * overflow{1};
metrics = cp_entrywise_error_metrics(overflow, base);
assert(~isfinite(metrics.nrmse_full), ...
    'Overflowing entrywise predictions must not be reported as finite.');
end

function assert_close(actual, expected)
assert(abs(actual - expected) <= 1e-11 * max(1, abs(expected)), ...
    'Entrywise metric does not match dense reference.');
end
