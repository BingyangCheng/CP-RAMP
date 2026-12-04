function result = run_toy_example_video(output_file)
%RUN_TOY_EXAMPLE_VIDEO Visualize rank adaptation on the paper's toy setting.

repo = fileparts(fileparts(mfilename('fullpath')));
if nargin < 1
    output_file = fullfile(repo, 'results', 'toy_example_video.mp4');
end
output_dir = fileparts(output_file);
if ~isempty(output_dir) && ~isfolder(output_dir)
    mkdir(output_dir);
end

dimensions = [30, 30, 30];
true_rank = 5;
rng(7, 'twister');
truth = arrayfun(@(n) randn(n, true_rank), dimensions, ...
    'UniformOutput', false);
clean = cp_ramp_reconstruct(truth);
observed = sort(randperm(numel(clean), round(0.2 * numel(clean))));
noise = sqrt(var(clean(:)) / 10) * randn(dimensions);
Y = zeros(dimensions);
Y(observed) = clean(observed) + noise(observed);

data.dimensions = dimensions;
data.observed_subscripts = cell(size(dimensions));
[data.observed_subscripts{:}] = ind2sub(dimensions, observed);
data.observed_values = Y(observed);

writer = VideoWriter(output_file, 'MPEG-4');
writer.FrameRate = 2;
open(writer);
writer_cleanup = onCleanup(@() close(writer));
fig = figure('Color', 'w', 'Position', [100, 100, 960, 540]);
figure_cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig, 2, 4, 'TileSpacing', 'compact');
tile = gobjects(8, 1);
for index = 1:numel(tile)
    tile(index) = nexttile(layout);
end
slice = ceil(dimensions(3) / 2);
range = max(abs(clean), [], 'all');
show_slice(tile(1), clean(:, :, slice), range, 'Ground truth');
show_slice(tile(3), noise(:, :, slice), range, 'Noise');
show_slice(tile(4), Y(:, :, slice), range, 'Observations');

options.initial_rank = max(dimensions);
options.seed = 100007;
options.truth_factors = truth;
options.iteration_callback = @write_iteration;
result = run_cp_ramp_sparse_observed(data, options);
assert(result.status == "ok", '%s', result.message);
fprintf('Video saved to %s (%d iterations, rank %d, NRMSE %.2f dB)\n', ...
    output_file, result.iterations, result.estimated_rank, ...
    linear_to_db(result.nrmse_history(end)));

    function write_iteration(iteration, factors, history)
        estimate = cp_ramp_reconstruct(factors);
        show_slice(tile(2), estimate(:, :, slice), range, 'Reconstruction');
        for mode = 1:numel(factors)
            ax = tile(4 + mode);
            imagesc(ax, factors{mode});
            xlabel(ax, 'Component');
            ylabel(ax, 'Row');
            title(ax, sprintf('Mode %d factors', mode));
        end
        plot(tile(8), 1:iteration, history, '-o', 'MarkerSize', 3);
        xlabel(tile(8), 'Iteration');
        ylabel(tile(8), 'Linear NRMSE');
        grid(tile(8), 'on');
        title(layout, sprintf('CP-RAMP  |  Iteration %d  |  Rank %d', ...
            iteration, size(factors{1}, 2)));
        drawnow;
        writeVideo(writer, getframe(fig));
    end
end

function show_slice(ax, values, range, label)
imagesc(ax, values, [-range, range]);
axis(ax, 'image');
axis(ax, 'off');
title(ax, label);
end
