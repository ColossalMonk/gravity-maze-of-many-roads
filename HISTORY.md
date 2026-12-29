# Historical context
Earlier test descriptions below refer to the original private local project. This public repository excludes the vendor export, generated scene XML and archived failed prototype scripts. Use the current README for the supported setup; test records are included where available.
# GRAVITY | THE LABYRINTH MASTER

A closed-loop physical maze task using the exact SO-101 twin exported from Cyberwave. 
The robot moves a passive two-axis gimbal through a pre-installed spherical mechanical linkage at its wrist. There are **no direct gimbal actuators**, scripted ball positions, or ball teleportation during the simulation. The marble rolls and collides with the maze under simulated gravity. The linkage is modeled as a MuJoCo site-to-site connect constraint; it is an engineered mount, not an autonomous physical grasp.

## Reproduction
1. Install Python 3.12+; `pip install -r requirements.txt`. FFmpeg must be available on PATH for showcase generation.
2. The bundled `cyberwave_so101.zip` is the original Cyberwave scene export; do not unzip it. Its manifest records the catalog registry ID `the-robot-studio/so101`; `gravity.py` loads the vendor XML/assets and augments the environment locally with the maze, gimbal, passive linkage, sphere and tracker.
3. `python gravity.py --mode rgb --seed 42 --record`
4. `python gravity.py --mode rgb --seed 7 --record`
5. `python gravity.py --mode rgb --seed 91 --record`
6. `python gravity.py --mode replay --seed 91 --record --disturb --replay run_rgb_91.npz`
7. `python gravity.py --mode rgb --seed 91 --record --disturb`
8. `python showcase.py` creates a video from recorded actual qpos states, with a camera overlay and results. CPU/GPU rendering depends on the host. On headless Linux, set an appropriate MUJOCO_GL backend.

## Experiment
Unperturbed RGB seeds 42, 7, 91: 5/5 checkpoints in 18.66, 18.90, 21.42 simulated seconds respectively. The perception system estimates the red ball's centroid from actual rendered RGB camera frames, using orthographic calibration. Simulator ground truth is used for evaluation only (and --mode gt is a separate engineering baseline). A PD velocity controller sends tilt goals to an IK solver which drives the robot's six native position actuators; the passive coupling moves the board.

Matched initial seed 91, lateral force 0.018 N applied for 120ms at simulation t=5.0 seconds. Fixed baseline repeats the successful nominal robot command sequence and then holds its final command. It reached only 2/5 checkpoints within 35 seconds, finishing 44.98mm away from the goal. Closed-loop vision completed 5/5 in 26.34s and finished 4.69mm from the goal. Mean RGB error was 0.105mm in the perturbed run. One matched disturbance test; this is not a generalized robustness claim.

## Limitations
The maze lives in an augmented local MuJoCo simulation built from the actual Cyberwave export, not in the hosted editor; no hardware test. The gripper is pre-coupled to a purpose-built pivoting handle. The camera is attached to the maze board with its ideal orientation and light, so real-world deployment requires camera calibration and robust tracking. This is feedback-based control, not a trained ML model. The fixed replay baseline is intentionally unable to adapt. 
The replay mode uses ground truth only to score checkpoint completion, not to choose commands. Recorded pose files are only used to render the showcase, not manufacture physics.

Cyberwave base environment: [private Cyberwave workspace; export your own robot]
Public docs: https://docs.cyberwave.com/overview/features/simulation
The export is bundled privately for reproducibility; before publishing review redistribution terms and remove workspace-specific identifiers as necessary.


## Level 02 / Slalom
The advanced maze adds four lanes, three baffles, two physical slalom posts, and 11 sequential checkpoints. From the project root:

`python expert/gravity_expert.py --mode rgb --seed 42 --duration 65 --record`
`python expert/gravity_expert.py --mode rgb --seed 7 --duration 65 --record`
`python expert/gravity_expert.py --mode rgb --seed 91 --duration 65 --record --disturb`
`python expert/showcase_expert.py`

Results: 11/11 in all three, 26.64s, 26.94s, and 27.84s; disturbed run goal error 3.94mm. Both slalom posts and the baffles collide physically with the sphere. This is the same native SO-101 actuation and passive linkage, with a different course and waypoint list. No general claim of success under every disturbance. The fixed-vs-RGB matched comparison is Level 01.


## Level 03 / The Gauntlet
The upgraded game has five stages: physical slalom posts, an actual 65x25mm floor opening, a 26mm-wide bridge across a cutout, a purple sliding gate driven by an independent environmental actuator, and a gold pocket/vault. Robot movement: native Cyberwave SO-101 position actuators drive the passive gimbal through the installed spherical mechanical coupler. The gimbal remains unactuated. The ball rolls under gravity. Camera estimates both the red ball position and purple gate position; the controller follows the known course waypoints, deliberately waits until it observes an early safe gate window, then crosses. This is not a global A* path planner or a trained policy.

From project root:
`python gauntlet/gravity_gauntlet.py --mode rgb --seed 42 --duration 65 --record`
`python gauntlet/gravity_gauntlet.py --mode rgb --seed 7 --duration 80 --record`
`python gauntlet/gravity_gauntlet.py --mode rgb --seed 91 --duration 80 --record --disturb`
`python gauntlet/gravity_gauntlet.py --mode rgb --seed 123 --duration 80 --record`
`python gauntlet/gravity_gauntlet.py --mode replay --seed 42 --duration 55 --record --phase-offset 6 --replay gauntlet/run_rgb_42.npz`
`python gauntlet/gravity_gauntlet.py --mode rgb --seed 42 --duration 55 --record --phase-offset 6`
`python gauntlet/validate_gauntlet.py`
`python gauntlet/arcade.py --seed 42 --lives 3 --duration 65`
`python gauntlet/showcase_gauntlet.py`

Results: 5 of 5 evaluated feedback runs completed 17/17 checkpoints in 32.58 to 41.16 real simulated physics seconds, with 0 ball-gate contact samples. All final recorded marble positions independently satisfy the physical vault bounds. One run received the same 120ms lateral disturbance as Level 01. The randomized gate phase varies between trials. In the half-cycle-shifted gate test (seed 42, +6 seconds), replaying the nominal joint commands reaches 8/17 at 55s timeout, while vision reaches 17/17 in 36.42s. The fixed replay stalls before reaching the gate because movement of the gate also changes the physical gimbal load. Do not claim collision with gate in that replay. The deliberate pit test initializes a separate ball over the real void and steps it physically into the lower tray, yielding 35.29mm drop. Actual goal-pocket occupancy verified in validation.json. No object pose is changed after a trial begins. The optional arcade wrapper starts a separate fresh simulation per life, awards 100 points/checkpoint and a time bonus on success. Rendering replays recorded qpos; not a scripted simulation. The polished HUD contains computed scores, course state and RGB detection overlays.


## Level 04 / Cosmic Links
Miniature golf-inspired six-zone continuous elevated fairway: round tee and pine grove, sand switchback with physical bumpers, water canyon and 34mm-wide bridge, castle turn, continuously rotating windmill blade, recessed cup and flag. The 0.836m centerline is folded into a 316x228mm park; terrain elevation varies 20–25mm above the gimbal plane and the cup is 26mm deep. The fairway is a mitered ribbon of contiguous convex collision meshes, with exact shared endpoints; ramps are actual slopes, not visual textures. Guardrails and the putting-green perimeter have collision geometry; trees, decorative water, paint and flag are visual only. The windmill motor drives the hazard, not the board. The SO-101 alone actuates the board through the pre-installed spherical linkage. The camera detects both red ball and purple blade. Joint-angle feedback corrects the passive gimbal tilt; calibrated terrain grade provides limited feed-forward compensation. The route is known; there is no claim of unknown-maze path planning. Success is independently evaluated by the ball's physical position below the cup surface; the marble is never snapped to the goal. The code uses explicit initial conditions only before each run.

Reproduce (from project root):
`python links/gravity_links.py --seed 42 --duration 65 --record`
`python links/gravity_links.py --seed 7 --duration 65 --record`
`python links/gravity_links.py --seed 91 --duration 65 --record --disturb`
`python links/gravity_links.py --seed 42 --duration 65 --record --phase-shift 3.141593 --replay links/run_42.npz`
`python links/gravity_links.py --seed 42 --duration 65 --record --phase-shift 3.141593`
`python links/validate_links.py`
`python links/showcase_links.py`

Final tests (final geometry/controller): seeds 42,7,91 all 16/16 in 19.02s,16.32s,20.10s respectively; seed 91 received a 0.008N lateral force for 90ms at t=7.0s. In the matched half-turn rotor shift, fixed nominal joint replay stalls at 7/16 after 65s, adaptive feedback completes 16/16 in 18.18s. The rotor physically alters board load and may make contact with the ball; the fixed result is not solely a gate-decision test. Two adaptive runs have measured windmill contact samples, but recover and finish. All four final ball positions independently verified in cup: local z ~2.49mm vs cup top at 21mm. The earlier design iterations also exhibited real falls, ramp ledges, and stalled turns; they were corrected before the final evaluation. Results are for these particular trials, not guaranteed for all starting positions. No hardware or cloud simulation claim. Cinematic video uses actual logged poses, with camera changes and HUD only. The exact Cyberwave-native base scene is packaged privately; review terms and workspace identifiers before a public repository.


## Level 05 / Cosmic Expedition
The final adventure variant keeps the original 0.836m fairway route but introduces four collision-enabled stone arches, five actual removed floor regions across four segments (one internal opening, two open-edge notches, two side cutouts forming a narrow secondary bridge), two narrow suspended bridges, a gap in one skybridge rail, six extra physical staggered pegs, moving windmill, and 28mm-wide recessed cup. There is no hidden supporting floor at the cutouts; the lower board is a catch tray. Some cutouts have low physical safety lips and the bridge has one continuous rail. The windmill's separate environment motor is unchanged in function; it does not actuate the gimbal. The arm still moves the passive fixture via its mechanical coupling. The camera tracks the ball and purple blade, and the board encoders provide tilt feedback. Edge-aware lookahead adjusts the desired position around the notches; it uses known course geometry, not unconstrained route discovery. When the ball is stationary, a camera-based back-off/recenter routine resets the position integrator and moves the marble toward the safe centerline using the robot alone. The ball is never teleported during a run.

Run from root:
`python expedition/gravity_expedition.py --seed 42 --duration 70 --record`
`python expedition/gravity_expedition.py --seed 7 --duration 70 --record`
`python expedition/gravity_expedition.py --seed 91 --duration 70 --record --disturb`
`python expedition/gravity_expedition.py --seed 123 --duration 70 --record`
`python expedition/validate_expedition.py`
`python expedition/showcase_expedition.py`

Final trials: all four 16/16, physically captured in the cup; 27.42s (seed42), 22.74s (7), 21.84s (91 with lateral force), 17.52s (123). Four recenter episodes across the four runs; the equivalent same-geometry controller without this recovery stalled at checkpoint 10 of 16 for seed7 (80s timeout; saved in before_recovery). Earlier iterations exhibited actual falls. In isolated drop tests initialized above the cutouts, the Dune and Castle notches yielded 42.96mm and 42.51mm falls into the lower tray; the exposed bridge-edge test rolled back onto the fairway instead of falling. These are separate initial-condition physics tests, not fabricated normal runs. No claim of universal robustness or hardware validation. Video is a cinematic playback of actual recorded states. The previous four levels remain intact. The backup scripts in before_recovery and initial_trial are archived variants; to rerun one, make a copy in the expedition directory with a new filename so relative imports/export paths resolve. The original exported Cyberwave scene is private; review sharing terms and workspace identifiers before publication.


## Level 06 / Living Labyrinth
The two-level alternative to Expedition uses a physical known route graph. The upper route retains Expedition obstacles; a blue moving-bridge body creates the lower shortcut from the fork. When aligned, the SO-101 rolls the marble across it and off the elevated launch into a lower catch path, passes under the existing upper bridge, then takes a lower entrance into the same recessed cup. When withdrawn, the collision-enabled interlock blocks entry. The robot detects bridge availability from a blue marker in actual RGB; if the bridge moves while approaching it, the controller reverses to the fork and selects the upper route. Candidate routes are known geometry, not an unknown-maze exploration claim. A distinct opaque roof causes primary RGB loss on the upper route. On both routes the camera-based prediction propagates motion through an occlusion, with a simulated below-obstacle inspection camera as a fallback after long occlusions. The lower camera is used for the lower path's exit. The board encoder provides tilt feedback as in prior levels. Flush collision-enabled pressure contact panels on either route latch open two physical shutters. This uses physical contact data to trigger the environment, not ball ground truth to steer. The pressure switch is a contact panel, not a measured mechanical spring displacement.

Run from root (all three scenarios independently start at the same seeded position):
`python living/gravity_living.py --seed 42 --scenario open --duration 55 --record`
`python living/gravity_living.py --seed 42 --scenario closed --duration 55 --record`
`python living/gravity_living.py --seed 42 --scenario change --close-at 7.72 --duration 55 --record`
`python living/validate_living.py`
`python living/showcase_living.py`

Final results on the same geometry: open shortcut 11/11 checkpoints in 15.60s, lower contact plate unlock, 28.32mm measured physical drop and actual underpass; initially closed 16/16 in 21.54s, upper pressure plate unlock; change 16/16 in 27.48s, bridge visibly withdraws 47mm nominal, detected at 7.80s, route returns toward the fork (actual northward motion reversed) then travels the upper path. All three converge to the same cup and independently verify physical final positions below the cup surface, real shutter travel, and contact latch. Maximum contiguous prediction gaps 0.48s, 0.60s and 0.24s respectively. One replan and one backtrack in the changing scenario. No claim of random-maze generalization; three tested environment conditions, same start seed. The environmental motors actuate the bridge, interlock, windmill and vault gates; only the six SO-101 motors actuate the gimbal via installed mechanical linkage. The local native-export simulation does not claim a physical hardware demonstration or hosted Cyberwave run. All ball motion is simulated gravity and contact; no pose reassignment during a run, and recorded poses are used only for replay. Original Cyberwave export is packaged privately; review redistribution terms and workspace-specific IDs before making a public GitHub repository.


## Level 7 — GRAVITY: Maze of Many Roads
A connected maze replaces the previous one-way shortcut drop. The native Cyberwave SO-101 export drives the passive two-axis gimbal via the mechanical coupling, using six native position actuators. The red marble is a free rigid body. No direct ball forces or teleportation are used during the recorded runs. The scene is simulated locally in MuJoCo, not in the hosted Cyberwave editor.

- 16 nodes, 19 physical road edges, four independent graph cycles. Two elevated, continuous ramps cross a lower route (no intentional drop between levels). The ghosted lines in the map are an explanatory known graph, not a reconstructed map.
- Five physical contact objectives: Amber station, Azure station, rebound wall inside a cul-de-sac, Jade station, exit pad. The Dijkstra itinerary includes ordered intermediate waypoints to require traversal of both overpasses, both underpasses and the cul-de-sac. The target order is predefined, not autonomous discovery; the closed-loop controller uses the RGB observations.
- Two independently driven windmill sweepers and multiple fixed pegs, an opaque tunnel and blind underpasses, with prediction and an under-deck camera fallback.
- The dead-end elastic bumper produces an actual horizontal rebound. The robot then reverses back to the fork; the ball is not launched through a drop.
- Exit completion requires all five contact targets plus five consecutive observations on the finish tile at measured speed under 55 mm/s; it does not require the exact center.
- Verified three different initial seeds and windmill phases: 42 = 41.16 s, 7 = 41.58 s, 91 = 37.26 s. All 18 itinerary edges and all five targets in each test. Independent saved-trajectory validation verifies both level crossings, goal position and rebound for all three. Seed 42 shows 38 primary blind frames, 30 under-camera frames, two reacquisitions. Rebound board-frame x velocity +74.7 to -25.2 mm/s. Median ball center separation about 20.5 mm at both crossings. Rotor contact steps are not collision counts or avoided hazards.
- This build uses the existing local export and its assets. Before publishing, review rights to redistribute vendor assets; don't publish private workspace metadata.

Run (from project root with NumPy, MuJoCo, OpenCV installed):
```sh
python maze/gravity_maze.py --seed 42 --duration 90
python maze/gravity_maze.py --seed 7 --duration 90
python maze/gravity_maze.py --seed 91 --duration 90
python maze/validate_maze.py
python maze/showcase_maze.py
```
The showcase uses seed 42's recorded qpos; it needs FFmpeg, and the controller needs a rendering-capable MuJoCo installation. Saved JSON metrics, NPZ trajectories and scene XML are included, with original native asset export kept private. No official submission has been made.


