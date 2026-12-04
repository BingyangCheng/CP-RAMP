function sparse_data = dense_data_to_sparse_observations(data)
%DENSE_DATA_TO_SPARSE_OBSERVATIONS Extract a coordinate-list data view.

observed_indices = find(data.mask);
observed_subscripts = cell(data.order, 1);
[observed_subscripts{:}] = ind2sub(data.dimensions, observed_indices);

sparse_data.dimensions = data.dimensions;
sparse_data.order = data.order;
sparse_data.rank_true = data.rank_true;
sparse_data.snr_db = data.snr_db;
sparse_data.observation_ratio = numel(observed_indices) ...
    / prod(data.dimensions);
sparse_data.seed = data.seed;
sparse_data.noise_type = data.noise_type;
sparse_data.noise_variance = data.noise_variance;
sparse_data.signal_variance = var(data.clean(:));
sparse_data.tensor_factors = data.tensor_factors;
sparse_data.observed_indices = observed_indices;
sparse_data.observed_subscripts = observed_subscripts;
sparse_data.clean_observed = data.clean(observed_indices);
sparse_data.observed_values = data.noisy(observed_indices);
sparse_data.clean = data.clean;
sparse_data.noisy = data.noisy;
sparse_data.mask = data.mask;
end
