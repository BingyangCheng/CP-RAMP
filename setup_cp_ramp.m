function setup_cp_ramp()
%SETUP_CP_RAMP Make the MATLAB solvers and examples available.

root = fileparts(mfilename('fullpath'));
addpath(fullfile(root, 'matlab'), fullfile(root, 'examples'));
end
