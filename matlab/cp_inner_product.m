function value = cp_inner_product(left_factors, right_factors)
%CP_INNER_PRODUCT Inner product between two unit-weight CP models.

gram_product = left_factors{1}.' * right_factors{1};
for mode = 2:numel(left_factors)
    gram_product = gram_product ...
        .* (left_factors{mode}.' * right_factors{mode});
end
value = sum(gram_product, 'all');
end
