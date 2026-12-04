function data = make_synthetic_cp_observations(dimensions, rank_true, ...
        snr_db, observation_ratio, seed, noise_type)
%MAKE_SYNTHETIC_CP_OBSERVATIONS Generate a CP model without a dense tensor.

if nargin < 6
    noise_type = 'gaussian';
end

rng(seed, 'twister');
dimensions = double(dimensions(:).');
order = numel(dimensions);
n_entries = prod(dimensions);

tensor_factors = cell(order, 1);
for mode = 1:order
    tensor_factors{mode} = randn(dimensions(mode), rank_true);
end

signal_sum_sq = cp_inner_product(tensor_factors, tensor_factors);
component_sums = ones(1, rank_true);
for mode = 1:order
    component_sums = component_sums .* sum(tensor_factors{mode}, 1);
end
signal_sum = sum(component_sums);
if n_entries > 1
    signal_variance = max(real(signal_sum_sq ...
        - signal_sum^2 / n_entries) / (n_entries - 1), eps);
else
    signal_variance = eps;
end
noise_variance = signal_variance / (10^(snr_db / 10));

n_observed = min(n_entries, max(1, ...
    round(observation_ratio * n_entries)));
if n_observed == n_entries
    observed_indices = (1:n_entries).';
else
    observed_indices = randperm(n_entries, n_observed).';
end

observed_subscripts = cell(order, 1);
[observed_subscripts{:}] = ind2sub(dimensions, observed_indices);
clean_observed = ones(n_observed, rank_true);
for mode = 1:order
    clean_observed = clean_observed .* tensor_factors{mode}( ...
        observed_subscripts{mode}, :);
end
clean_observed = sum(clean_observed, 2);

switch lower(noise_type)
    case 'gaussian'
        noise = sqrt(noise_variance) * randn(n_observed, 1);
    case 'laplace'
        laplace_scale = sqrt(noise_variance / 2);
        uniform_draw = rand(n_observed, 1) - 0.5;
        noise = -laplace_scale * sign(uniform_draw) ...
            .* log(max(1 - 2 * abs(uniform_draw), realmin));
    otherwise
        error('Unsupported noise type: %s', noise_type);
end

data.dimensions = dimensions;
data.order = order;
data.rank_true = rank_true;
data.snr_db = snr_db;
data.observation_ratio = n_observed / n_entries;
data.seed = seed;
data.noise_type = char(noise_type);
data.noise_variance = noise_variance;
data.signal_variance = signal_variance;
data.tensor_factors = tensor_factors;
data.observed_indices = observed_indices;
data.observed_subscripts = observed_subscripts;
data.clean_observed = clean_observed;
data.observed_values = clean_observed + noise;
end
