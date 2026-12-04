function product = cp_ramp_khatri_rao(factors)
%CP_RAMP_KHATRI_RAO Column products in MATLAB tensor index order.
% For two factors, column r is kron(factors{2}(:,r), factors{1}(:,r)).

product = factors{1};
rank_value = size(product, 2);
for mode = 2:numel(factors)
    factor = factors{mode};
    row_count = size(product, 1) * size(factor, 1);
    left = reshape(product, size(product, 1), 1, rank_value);
    right = reshape(factor, 1, size(factor, 1), rank_value);
    product = reshape(left .* right, row_count, rank_value);
end
end
