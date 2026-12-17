% export_solver_results.m
%
% Exports everything the MuJoCo pipeline needs from one BRDF-Solver result
% (allVars.mat), replication guide Step 2. Writes into
% flygym/shirley-testing/part_a_model/solver_runs/<version>/:
%   gait_angles.mat, gait_angles/   gait joint angles + time, per leg
%   solver_kinematics.mat           solver forward kinematics per frame
%   solver_rest_pose.mat            resting posture and floor heights
% and into flygym/shirley-testing/part_a_model/:
%   drosophibot_plastic_props.csv   leg plastic masses and COMs (same for both)
% Existing files with these names are overwritten.
%
% USAGE: set version below, then run this file in MATLAB. Run it once per version:
%   'uniform_floor'  the rerun with every leg's floor at -0.19 m, for simulation
%                    (made by rerun_solver_uniform_floor.m)
%   'per_leg_floor'  the original run, floor pre-compensated per leg pair for
%                    the physical robot

version = 'uniform_floor';                                        % or 'per_leg_floor'
solverDir = '/Users/shirleylin/Downloads/BRDF-Solver';            % your clone
pipelineDir = fileparts(fileparts(mfilename('fullpath')));   % part_a_model/ (this script is in part_a_model/matlab/)
runFolder = 'Flat/k_spring = 0/T_swing = 0.8/phi_I = 0.5/phi_C = 0.5/allVars.mat';
switch version
    case 'uniform_floor', runFile = ['Drosophibot 2 Alt Hind Legs Uniform Floor/' runFolder];
    case 'per_leg_floor', runFile = ['Drosophibot 2 Alt Hind Legs/' runFolder];
    otherwise, error('version must be ''uniform_floor'' or ''per_leg_floor''');
end
outDir = fullfile(pipelineDir, 'solver_runs', version);
if ~exist(outDir, 'dir'), mkdir(outDir); end

cd(solverDir)                      % kinematicOrganism.m must be visible to load robot
S0 = load(runFile, 'robot', 'thetaPlot', 'timeVecPlot', ...
          'anglesRest', 'footPointsRest', 'floorLevel');
robot = S0.robot; thetaPlot = S0.thetaPlot; timeVecPlot = S0.timeVecPlot;
anglesRest = S0.anglesRest; footPointsRest = S0.footPointsRest; floorLevel = S0.floorLevel;
if ~isa(robot, 'kinematicOrganism')
    error('robot did not load as a kinematicOrganism: check the cd above.');
end
legNames = {'LH','RH','LM','RM','LF','RF'};
fprintf('Exporting %s\nfloorLevel = %s\n', runFile, mat2str(floorLevel(:)', 3));

% 2b. leg plastic masses (mid/hind: drop the immobile AnimatLab coxa)
rows = {};
for i = 1:6
    leg = robot.legObj{i};
    m = leg.plasticMass;
    c = leg.plasticCOM;
    if i <= 4
        m = m(2:end);
        c = c(:, 2:end);
    end
    for s = 1:numel(m)
        rows(end+1,:) = {legNames{i}, s, m(s), c(1,s), c(2,s), c(3,s)}; %#ok<SAGROW>
    end
end
T = cell2table(rows, 'VariableNames', ...
    {'leg','segment_idx','plastic_mass','com_x','com_y','com_z'});
writetable(T, fullfile(pipelineDir, 'drosophibot_plastic_props.csv'));

% 2c. gait joint angles: one CSV per leg, [time, angles...], no header
save(fullfile(outDir, 'gait_angles.mat'), 'thetaPlot', 'timeVecPlot', '-v7')
gaitDir = fullfile(outDir, 'gait_angles');
if ~exist(gaitDir, 'dir'), mkdir(gaitDir); end
t = timeVecPlot(:);
for i = 1:6
    th = thetaPlot{i};
    if size(th,1) ~= numel(t), th = th.'; end
    writematrix([t th], fullfile(gaitDir, [legNames{i} '.csv']))
end

% 2d. solver forward kinematics for every gait frame
S = struct();
for i = 1:6
    L  = robot.legObj{i};
    th = thetaPlot{i};
    if size(th,1) ~= numel(t), th = th.'; end
    nT = size(th,1);
    [~, f0, jp0, ~, om0] = L.computeJacobian(zeros(size(th,2),1), []);
    foot   = zeros(nT, 3);
    joints = zeros(nT, 3, size(jp0,2));
    for n = 1:nT
        [~, f, jp] = L.computeJacobian(th(n,:)', []);
        foot(n,:)     = f(:)';
        joints(n,:,:) = reshape(jp, 1, 3, []);
    end
    S.(legNames{i}) = struct('jointNames', {L.joints}, 'zeroJointPts', jp0, ...
        'zeroAxes', om0, 'zeroFoot', f0, 'foot', foot, 'jointPts', joints);
end
save(fullfile(outDir, 'solver_kinematics.mat'), 'S', '-v7')

% 2f. resting posture
save(fullfile(outDir, 'solver_rest_pose.mat'), 'anglesRest', 'footPointsRest', 'floorLevel', '-v7')

fprintf('Done: wrote gait_angles, solver_kinematics, solver_rest_pose to\n  %s\nand drosophibot_plastic_props.csv to\n  %s\n', outDir, pipelineDir);
