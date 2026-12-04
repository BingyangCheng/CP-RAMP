function result = demo_completion()
%DEMO_COMPLETION Recover a noisy, partially observed low-rank tensor.

rng(7, 'twister');
dimensions = [24, 25, 26];
true_rank = 3;
truth = arrayfun(@(n) randn(n, true_rank), dimensions, ...
    'UniformOutput', false);
clean = cp_ramp_reconstruct(truth);
variance = var(clean(:)) / 100;
noisy = clean + sqrt(variance) * randn(dimensions);
observed = find(rand(dimensions) < 0.5);

data.dimensions = dimensions;
data.observed_subscripts = cell(size(dimensions));
[data.observed_subscripts{:}] = ind2sub(dimensions, observed);
data.observed_values = noisy(observed);

options.initial_rank = 6;
options.max_iters = 100;
options.seed = 11;
result = run_cp_ramp_sparse_observed(data, options);
assert(result.status == "ok", '%s', result.message);

held_out = true(dimensions);
held_out(observed) = false;
error_db = 20 * log10(norm(result.tensor(held_out) - clean(held_out)) ...
    / norm(clean(held_out)));
fprintf('Estimated rank %d (true rank %d)\n', result.estimated_rank, true_rank);
fprintf('Held-out NRMSE %.2f dB\n', error_db);
end
