% rerun_solver_uniform_floor.m
%
% Reruns the BRDF-Solver gait used for the MuJoCo model with ONE floor height
% for all six legs, instead of the per-leg-pair heights tuned for the physical
% robot (hind -0.165, mid -0.190, front -0.180 m). Per C. Goldsmith
% (2026-10-31): for simulation, set all legs to the middle-leg value, -0.19 m.
%
% Every other setting is taken unchanged from the original run's allVars.mat.
% Results go to a NEW folder, so the original run is not touched:
%   BRDF-Solver/Drosophibot 2 Alt Hind Legs Uniform Floor/Flat/k_spring = 0/
%       T_swing = 0.8/phi_I = 0.5/phi_C = 0.5/allVars.mat
%
% Uses design_drosophibot_mac.m (same folder as this script): a copy of the
% solver's design_drosophibot.m with Windows path separators fixed for macOS.
%
% USAGE: in MATLAB, run this file (F5, or type its name with this folder on
% the path). Then run export_solver_results.m with version = 'uniform_floor'.

solverDir = '/Users/shirleylin/Downloads/BRDF-Solver';   % your clone
oldRun = 'Drosophibot 2 Alt Hind Legs/Flat/k_spring = 0/T_swing = 0.8/phi_I = 0.5/phi_C = 0.5/allVars.mat';
newSaveName = 'Drosophibot 2 Alt Hind Legs Uniform Floor';
uniformFloor = -0.19;                                    % m, middle-leg value

addpath(fileparts(mfilename('fullpath')));               % for design_drosophibot_mac
cd(solverDir)                                            % kinematicOrganism.m must be visible

% settings of the original run (only the plain variables, not the robot object)
args = {'configName','swingDuration','stanceDuty','stepHeight','floorLevel', ...
        'springK','maxJointVelocity','bodyTranslation','bodyRotation', ...
        'IMatrixFunName','actuatorName','terrainShape','contralateralPhase', ...
        'ipsalateralPhase'};
old = load(oldRun, args{:});
missing = setdiff(args, fieldnames(old));
if ~isempty(missing)
    error('Not found in the original allVars.mat: %s', strjoin(missing, ', '));
end
fprintf('Original floorLevel: %s\n', mat2str(old.floorLevel(:)', 3));
floorLevel = uniformFloor * ones(size(old.floorLevel));
fprintf('New floorLevel:      %s\n', mat2str(floorLevel(:)', 3));

design_drosophibot_mac(solverDir, old.configName, newSaveName, ...
    old.swingDuration, old.stanceDuty, old.stepHeight, floorLevel, ...
    old.springK, old.maxJointVelocity, old.bodyTranslation, old.bodyRotation, ...
    old.IMatrixFunName, old.actuatorName, old.terrainShape, ...
    old.contralateralPhase, old.ipsalateralPhase, 'No');

fprintf('\nDone. New results are in:\n  %s\n', fullfile(solverDir, newSaveName));
