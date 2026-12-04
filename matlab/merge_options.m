function out = merge_options(defaults, overrides)
%MERGE_OPTIONS Replace fields in a defaults structure.

out = defaults;
if nargin < 2 || isempty(overrides)
    return;
end
names = fieldnames(overrides);
for idx = 1:numel(names)
    out.(names{idx}) = overrides.(names{idx});
end
end
