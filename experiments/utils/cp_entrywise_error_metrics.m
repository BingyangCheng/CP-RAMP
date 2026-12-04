function metrics = cp_entrywise_error_metrics(estimated_factors, ...
        truth_factors, observed_indices)
%CP_ENTRYWISE_ERROR_METRICS Stable chunked CP reconstruction metrics.
%
% This evaluates CP models directly on chunks of linear tensor indices.
% It avoids the cancellation in ||Xhat||^2 + ||X||^2 - 2<Xhat,X> when
% large CP components nearly cancel. No full tensor is materialized.

if nargin < 3
    observed_indices = [];
end

[dimensions, order] = validate_factor_shapes(estimated_factors, ...
    truth_factors);
n_entries = prod(dimensions);
has_observed_split = ~isempty(observed_indices);
if has_observed_split
    observed_indices = double(observed_indices(:));
    assert(all(isfinite(observed_indices)) ...
        && all(observed_indices == floor(observed_indices)) ...
        && all(observed_indices >= 1 & observed_indices <= n_entries), ...
        'Observed indices must be valid linear tensor indices.');
    observed_indices = unique(sort(observed_indices));
end

metrics = empty_metrics(has_observed_split);
metrics.full_error_sq = 0;
metrics.full_truth_sq = 0;
if has_observed_split
    metrics.observed_error_sq = 0;
    metrics.observed_truth_sq = 0;
    metrics.missing_error_sq = 0;
    metrics.missing_truth_sq = 0;
end
estimated_factors = balance_component_scales(estimated_factors);
truth_factors = balance_component_scales(truth_factors);
rank_total = size(estimated_factors{1}, 2) ...
    + size(truth_factors{1}, 2);
chunk_size = max(1, floor(2e6 / max(rank_total + 2, 1)));

for first_index = 1:chunk_size:n_entries
    last_index = min(first_index + chunk_size - 1, n_entries);
    linear_indices = (first_index:last_index).';
    subscripts = cell(order, 1);
    [subscripts{:}] = ind2sub(dimensions, linear_indices);

    estimated_values = predict_entries(estimated_factors, subscripts);
    truth_values = predict_entries(truth_factors, subscripts);
    if ~all(isfinite(estimated_values)) || ~all(isfinite(truth_values))
        metrics = empty_metrics(has_observed_split);
        return;
    end

    squared_error = (estimated_values - truth_values).^2;
    squared_truth = truth_values.^2;
    if ~all(isfinite(squared_error)) || ~all(isfinite(squared_truth))
        metrics = empty_metrics(has_observed_split);
        return;
    end
    metrics.full_error_sq = metrics.full_error_sq + sum(squared_error);
    metrics.full_truth_sq = metrics.full_truth_sq + sum(squared_truth);

    if has_observed_split
        is_observed = false(numel(linear_indices), 1);
        first_observed = find(observed_indices >= first_index, 1, 'first');
        last_observed = find(observed_indices <= last_index, 1, 'last');
        if ~isempty(first_observed) && ~isempty(last_observed) ...
                && first_observed <= last_observed
            is_observed(observed_indices(first_observed:last_observed) ...
                - first_index + 1) = true;
        end
        metrics.observed_error_sq = metrics.observed_error_sq ...
            + sum(squared_error(is_observed));
        metrics.observed_truth_sq = metrics.observed_truth_sq ...
            + sum(squared_truth(is_observed));
        metrics.missing_error_sq = metrics.missing_error_sq ...
            + sum(squared_error(~is_observed));
        metrics.missing_truth_sq = metrics.missing_truth_sq ...
            + sum(squared_truth(~is_observed));
    end
end

metrics.nrmse_full = relative_error(metrics.full_error_sq, ...
    metrics.full_truth_sq);
if has_observed_split
    metrics.nrmse_observed = relative_error(metrics.observed_error_sq, ...
        metrics.observed_truth_sq);
    metrics.nrmse_missing = relative_error(metrics.missing_error_sq, ...
        metrics.missing_truth_sq);
end
end

function values = predict_entries(factors, subscripts)
n_entries = numel(subscripts{1});
rank_value = size(factors{1}, 2);
components = ones(n_entries, rank_value);
for mode = 1:numel(factors)
    components = components .* factors{mode}(subscripts{mode}, :);
end
values = sum(components, 2);
end

function value = relative_error(error_sq, truth_sq)
if ~isfinite(error_sq) || ~isfinite(truth_sq) || truth_sq <= 0
    value = NaN;
else
    value = sqrt(error_sq / truth_sq);
end
end

function factors = balance_component_scales(factors)
% Distribute each CP component magnitude across modes before multiplication.
order = numel(factors);
rank_value = size(factors{1}, 2);
for component = 1:rank_value
    norms = zeros(order, 1);
    for mode = 1:order
        norms(mode) = norm(factors{mode}(:, component));
    end
    if ~all(isfinite(norms)) || any(norms == 0)
        continue;
    end
    target_log_norm = mean(log(norms));
    for mode = 1:order
        scale = exp(target_log_norm - log(norms(mode)));
        if ~isfinite(scale)
            continue;
        end
        factors{mode}(:, component) = factors{mode}(:, component) * scale;
    end
end
end

function metrics = empty_metrics(has_observed_split)
metrics.full_error_sq = NaN;
metrics.full_truth_sq = NaN;
metrics.observed_error_sq = NaN;
metrics.observed_truth_sq = NaN;
metrics.missing_error_sq = NaN;
metrics.missing_truth_sq = NaN;
metrics.nrmse_full = NaN;
metrics.nrmse_observed = NaN;
metrics.nrmse_missing = NaN;
if ~has_observed_split
    return;
end
end

function [dimensions, order] = validate_factor_shapes( ...
        estimated_factors, truth_factors)
order = numel(estimated_factors);
assert(order >= 1 && numel(truth_factors) == order, ...
    'CP models must have the same positive tensor order.');
dimensions = zeros(1, order);
for mode = 1:order
    estimated = estimated_factors{mode};
    truth = truth_factors{mode};
    assert(isnumeric(estimated) && isnumeric(truth) ...
        && size(estimated, 1) == size(truth, 1) ...
        && size(estimated, 2) >= 1 && size(truth, 2) >= 1, ...
        'CP factor shapes are incompatible.');
    dimensions(mode) = size(estimated, 1);
end
end
