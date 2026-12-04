function Y = cp_ramp_reconstruct(factors)
%CP_RAMP_RECONSTRUCT Materialize a CP tensor from its factor matrices.

dimensions = cellfun(@(factor) size(factor, 1), factors(:).');
products = cp_ramp_khatri_rao(factors);
Y = reshape(products * ones(size(products, 2), 1), dimensions);
end
