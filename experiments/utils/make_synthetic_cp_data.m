function data = make_synthetic_cp_data(dimensions, rank_true, snr_db, ...
        observation_ratio, seed, noise_type, use_kadmon_scaling)
%MAKE_SYNTHETIC_CP_DATA Generate one shared tensor, noise draw, and mask.

if nargin < 7
    use_kadmon_scaling = false;
end
if nargin < 6
    noise_type = 'gaussian';
end

rng(seed, 'twister');
order = numel(dimensions);
latent_factors = cell(order, 1);
for mode = 1:order
    latent_factors{mode} = randn(dimensions(mode), rank_true);
end

signal_scale = 1;
if use_kadmon_scaling
    assert(order == 3, 'Kadmon scaling is defined for third-order tensors.');
    relative_y = dimensions(2) / dimensions(1);
    relative_z = dimensions(3) / dimensions(1);
    signal_scale = dimensions(1) * sqrt(relative_y * relative_z);
end

tensor_factors = latent_factors;
tensor_factors{1} = tensor_factors{1} / signal_scale;
clean = cp_ramp_reconstruct(tensor_factors);
noise_variance = var(clean(:)) / (10^(snr_db / 10));

if observation_ratio >= 1
    mask = true(dimensions);
else
    mask = false(dimensions);
    indices = randperm(prod(dimensions), ...
        round(observation_ratio * prod(dimensions)));
    mask(indices) = true;
end

switch lower(noise_type)
    case 'gaussian'
        noise = sqrt(noise_variance) * randn(dimensions);
    case 'laplace'
        laplace_scale = sqrt(noise_variance / 2);
        uniform_draw = rand(dimensions) - 0.5;
        noise = -laplace_scale * sign(uniform_draw) ...
            .* log(max(1 - 2 * abs(uniform_draw), realmin));
    otherwise
        error('Unsupported noise type: %s', noise_type);
end

noisy = clean + noise;
data.dimensions = dimensions;
data.order = order;
data.rank_true = rank_true;
data.snr_db = snr_db;
data.observation_ratio = observation_ratio;
data.seed = seed;
data.noise_type = noise_type;
data.noise_variance = noise_variance;
data.signal_scale = signal_scale;
data.latent_factors = latent_factors;
data.tensor_factors = tensor_factors;
data.clean = clean;
data.noisy = noisy;
data.mask = mask;
data.observed = double(mask) .* noisy;
end
