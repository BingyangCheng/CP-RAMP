function initialization = matched_gaussian_initialization(truth_factors, q0, seed)
%MATCHED_GAUSSIAN_INITIALIZATION Draw means and covariances with M(0)=Q(0)=q0 I in expectation.
rng(seed, 'twister');
initialization.means = cell(size(truth_factors));
initialization.covariances = cell(size(truth_factors));
for mode = 1:numel(truth_factors)
    truth = truth_factors{mode};
    initialization.means{mode} = q0 * truth ...
        + sqrt(q0 * (1 - q0)) * randn(size(truth));
    initialization.covariances{mode} = (1 - q0) ...
        * eye(size(truth, 2));
end
end
