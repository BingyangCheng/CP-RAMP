function matrix = cp_ramp_unfold(Y, mode)
%CP_RAMP_UNFOLD Put the selected mode in rows and the others in columns.

column_modes = [1:mode-1, mode+1:ndims(Y)];
matrix = reshape(permute(Y, [mode, column_modes]), size(Y, mode), []);
end
