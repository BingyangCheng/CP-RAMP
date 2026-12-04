function paths = setup_experiments()
%SETUP_EXPERIMENTS Add the experiment paths and locate optional dependencies.

paths.experiments = fileparts(mfilename('fullpath'));
paths.repo = fileparts(paths.experiments);
paths.data = fullfile(paths.repo, 'data');
third_party = fullfile(paths.repo, 'third_party');
paths.bcpf = dependency_root('FBCP_ROOT', fullfile(third_party, 'BCPF'));
paths.cheng = dependency_root('PCPD_GH_ROOT', fullfile(third_party, 'pcpd_gh'));
paths.kadmon = dependency_root('BAYES_AMP_ROOT', fullfile(third_party, 'bayes_amp'));
paths.gamp = dependency_root('BIGAMP_ROOT', fullfile(third_party, 'GAMP'));

addpath(fullfile(paths.repo, 'matlab'), paths.experiments, ...
    fullfile(paths.experiments, 'adapters'), fullfile(paths.experiments, 'utils'));

toolbox_root = getenv('TENSOR_TOOLBOX_ROOT');
if ~isempty(toolbox_root)
    assert(isfolder(fullfile(toolbox_root, '@ktensor')), ...
        'TENSOR_TOOLBOX_ROOT must point to the Tensor Toolbox directory.');
    addpath(toolbox_root);
elseif isempty(which('ktensor'))
    candidates = {fullfile(third_party, 'tensor_toolbox'), ...
        fullfile(paths.bcpf, 'SupportTools', 'tensor_toolbox_2.5'), ...
        fullfile(paths.cheng, 'SupportTools', 'tensor_toolbox_2.5')};
    for candidate = candidates
        if isfolder(fullfile(candidate{1}, '@ktensor'))
            addpath(candidate{1});
            break;
        end
    end
end
end

function root = dependency_root(variable, default_root)
root = getenv(variable);
if isempty(root)
    root = default_root;
end
end
