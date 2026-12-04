function [raw, summary] = run_real_data_benchmark(dataset, profile, data_path)
%RUN_REAL_DATA_BENCHMARK Traffic, image inpainting, or movie recommendation.

if nargin < 2
    profile = 'smoke';
end
dataset = validatestring(dataset, {'traffic', 'images', 'movielens'});
cfg = default_experiment_config(profile);
profile = cfg.profile;
if nargin < 3 || isempty(data_path)
    data_path = default_data_path(cfg.paths, dataset);
end
[instances, ratios, snr_db] = load_instances(dataset, data_path, profile);
if strcmp(profile, 'smoke')
    cfg.seeds = 1;
    initial_rank = 3;
    ratios = ratios(1);
else
    initial_rank = 50;
    if strcmp(dataset, 'images') || strcmp(dataset, 'movielens')
        cfg.seeds = 1;
    end
end
output_dir = fullfile(cfg.results_root, dataset);
configure_benchmark_environment(cfg, output_dir);

rows = struct([]);
for instance_index = 1:numel(instances)
    instance = instances(instance_index);
    clean = instance.values;
    valid = isfinite(clean);
    if ~strcmp(dataset, 'images')
        valid = valid & clean ~= 0;
    end
    for ratio = ratios
        for seed = cfg.seeds
            [Y, mask] = sample_observations(clean, valid, ratio, snr_db, seed, dataset);
            initialization_seed = cfg.algorithm_seed_offset + seed;
            options.initial_rank = initial_rank;
            options.seed = initialization_seed;
            options.max_iters = cfg.max_iters;
            options.min_iters = cfg.min_iters;
            options.tol_sq = cfg.tol_sq;
            options.prune_ratio = cfg.prune_ratio;

            ramp = run_cp_ramp_masked(Y, mask, options);
            fbcp_options = struct('bcpf_root', cfg.paths.bcpf, ...
                'initial_rank', initial_rank, 'max_iters', cfg.max_iters, ...
                'seed', initialization_seed);
            fbcp = run_fbcp_adapter(Y, mask, fbcp_options);
            tcamp_opts = tcamp_options(cfg, dataset, initial_rank, initialization_seed);
            tcamp = run_tcamp_unfolding_adapter(Y, mask, tcamp_opts);

            methods = ["CP-RAMP", "FBCP", "TC-AMP"];
            outputs = {ramp, fbcp, tcamp};
            for method_index = 1:numel(methods)
                out = outputs{method_index};
                row.dataset = string(dataset);
                row.instance = string(instance.name);
                row.method = methods(method_index);
                row.training_ratio = ratio;
                row.observation_ratio = nnz(mask) / numel(clean);
                row.seed = seed;
                row.initialization_seed = initialization_seed;
                row.snr_db = snr_db;
                row.status = string(out.status);
                row.message = string(out.message);
                row.iterations = out.iterations;
                row.estimated_rank = out.estimated_rank;
                row.runtime_s = out.runtime;
                row.nrmse_all_db = NaN;
                row.nrmse_observed_db = NaN;
                row.nrmse_missing_db = NaN;
                if row.status == "ok"
                    estimate = out.tensor;
                    if strcmp(dataset, 'movielens')
                        estimate = min(max(estimate, 1), 5);
                    end
                    row.nrmse_all_db = masked_nrmse(estimate, clean, valid);
                    row.nrmse_observed_db = masked_nrmse(estimate, clean, mask);
                    row.nrmse_missing_db = masked_nrmse(estimate, clean, valid & ~mask);
                end
                rows = append_struct(rows, row);
            end
        end
    end
end
raw = struct2table(rows);
summary = groupsummary(raw, {'instance', 'method', 'training_ratio'}, ...
    {'mean', 'std'}, {'nrmse_all_db', 'nrmse_observed_db', 'nrmse_missing_db', 'runtime_s'});
writetable(raw, fullfile(output_dir, [dataset, '_raw.csv']));
writetable(summary, fullfile(output_dir, [dataset, '_summary.csv']));
end

function data_path = default_data_path(paths, dataset)
switch dataset
    case 'traffic'
        data_path = fullfile(paths.data, 'traffic', 'tensor.mat');
    case 'images'
        data_path = fullfile(paths.bcpf, 'TestImages');
    case 'movielens'
        data_path = fullfile(paths.data, 'ml-100k', 'u.data');
end
end

function [instances, ratios, snr_db] = load_instances(dataset, data_path, profile)
snr_db = 10;
switch dataset
    case 'traffic'
        assert(isfile(data_path), 'Traffic MAT file not found. See data/README.md.');
        data = load(data_path);
        if isfield(data, 'tensor')
            values = data.tensor;
        else
            assert(isfield(data, 'ten_gt'), 'Expected the tensor or ten_gt MAT variable.');
            values = data.ten_gt;
        end
        assert(isequal(size(values), [214, 61, 144]), 'Unexpected Guangzhou tensor size.');
        instances = struct('name', 'Guangzhou', 'values', double(values));
        ratios = [0.5, 0.4, 0.3, 0.2, 0.1];
    case 'images'
        names = {'airplane', 'baboon', 'barbara', 'facade', 'house', 'peppers', 'sailboat'};
        if strcmp(profile, 'smoke')
            names = names(1);
        end
        for index = 1:numel(names)
            filename = fullfile(data_path, [names{index}, '.bmp']);
            assert(isfile(filename), 'Image not found: %s. See data/README.md.', filename);
            instances(index).name = names{index}; %#ok<AGROW>
            instances(index).values = double(imread(filename)); %#ok<AGROW>
        end
        ratios = 0.3;
    case 'movielens'
        assert(isfile(data_path), 'MovieLens u.data not found. See data/README.md.');
        ratings = readmatrix(data_path, 'FileType', 'text', 'Delimiter', '\t');
        assert(isequal(size(ratings), [100000, 4]), 'Expected the original MovieLens 100K u.data.');
        values = accumarray(ratings(:, 1:2), ratings(:, 3), [943, 1682], @sum);
        instances = struct('name', 'MovieLens 100K', 'values', values);
        ratios = [0.9, 0.8, 0.7, 0.6, 0.5];
        snr_db = Inf;
end
if strcmp(profile, 'smoke')
    values = instances(1).values;
    if strcmp(dataset, 'movielens')
        instances(1).values = values(1:40, 1:60);
    else
        instances(1).values = values(1:8, 1:9, 1:min(10, size(values, 3)));
    end
end
end

function [Y, mask] = sample_observations(clean, valid, ratio, snr_db, seed, dataset)
rng(seed, 'twister');
if strcmp(dataset, 'movielens')
    population = find(valid);
else
    population = 1:numel(clean);
end
observed = population(randperm(numel(population), round(ratio * numel(population))));
mask = false(size(clean));
mask(observed) = true;
mask = mask & valid;
assert(any(mask(:)), 'The sample contains no observed entries.');
Y = zeros(size(clean));
Y(mask) = clean(mask);
if isfinite(snr_db)
    variance = var(clean(isfinite(clean))) / (10^(snr_db / 10));
    Y(mask) = Y(mask) + sqrt(variance) * randn(nnz(mask), 1);
end
end

function opts = tcamp_options(cfg, dataset, initial_rank, seed)
opts = struct('rank', initial_rank, 'unfolding_mode', 1, ...
    'bigamp_root', cfg.bigamp_root, 'seed', seed, ...
    'tol', 1e-4, 'max_iters', cfg.max_iters, 'learn_rank', false);
if strcmp(dataset, 'images')
    opts.rank = min(30, initial_rank);
elseif strcmp(dataset, 'movielens')
    opts.learn_rank = true;
    opts.em_max_iters = min(cfg.max_iters, 200);
    opts.em_max_iters_inner = 5;
end
end

function error_db = masked_nrmse(estimate, truth, mask)
denominator = norm(truth(mask));
if denominator == 0
    error_db = NaN;
else
    error_db = 20 * log10(norm(estimate(mask) - truth(mask)) / denominator);
end
end
