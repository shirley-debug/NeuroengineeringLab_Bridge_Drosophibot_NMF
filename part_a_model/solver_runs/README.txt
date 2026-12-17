Two BRDF-Solver gaits for the same robot (Drosophibot 2 Alt Hind Legs, flat ground,
T_swing 0.8 s, phi_I = phi_C = 0.5). They differ only in the floor height the solver
plans each leg pair's feet at (floorLevel):

  per_leg_floor/   hind -0.165, mid -0.190, front -0.180 m. The original run, tuned
                   by C. Goldsmith for the PHYSICAL robot: its weight (much of it on
                   the abdomen) makes the legs sag and its gears have play, so each leg
                   pair is pre-compensated. Use this gait on the real robot.
                   Source: Drosophibot 2 Alt Hind Legs/Flat/.../allVars.mat
  uniform_floor/   all legs -0.19 m (the middle-leg value). For SIMULATION, which has
                   no gear play or flexing parts, so no pre-compensation is needed
                   (C. Goldsmith, 2026-10-31). Made by rerunning the solver in MATLAB:
                   matlab/rerun_solver_uniform_floor.m, then matlab/export_solver_results.m.
                   Source: Drosophibot 2 Alt Hind Legs Uniform Floor/Flat/.../allVars.mat

Each folder holds the same four exports: gait_angles/ (+ gait_angles.mat),
solver_kinematics.mat, solver_rest_pose.mat. The scripts pick one with --gait
uniform (default) or --gait per_leg.
