# GRAVITY | Maze of Many Roads

**Physical AI through gravity • Cyberwave Builders Cohort 3 • Simulation Track**

![GRAVITY maze showcase](media/cover.jpg)

[Watch the simulation](media/showcase.mp4) · [Companion project: ONE TAKE](https://github.com/ColossalMonk/one-take-celestial-circuit)

## The problem

Can a robotic arm control a free marble indirectly, by manipulating the world around it? The controller must solve route selection, rolling contact dynamics, obstacles and temporary camera blindness, without puppeteering the ball.

## The solution

An **SO-101** from Cyberwave's robot catalog actuates a passive two-axis gimbal through a mechanical coupling. A free rigid-body marble rolls through a multilevel maze designed around a connected graph.

- 16 vertices, 19 edges, four independent loops; five contact objectives.
- Two elevated continuous overbridges, each crossed from above and below. No intentional shortcut drop between levels in this final version.
- Two independently rotating windmill obstacles, fixed pins, an opaque tunnel, blind underpasses and an elastic rebound cul-de-sac.
- Dijkstra routing through a predefined ordered itinerary on a known graph. RGB camera tracking and board-angle feedback continuously adjust the six SO-101 motors; prediction and an under-deck RGB camera handle occlusion.
- A physical elastic bumper at a dead end reverses ball velocity; the controller then backs out toward the fork. The marble's pose is never directly rewritten during a run.

```mermaid
flowchart LR
    A[Ordered contact targets] --> B[Dijkstra on known route graph]
    B --> C[RGB position and velocity estimate]
    C --> D[Tilt feedback and inverse kinematics]
    D --> E[SO-101 position actuators]
    E --> F[Passive gimbal and rolling marble]
    F --> C
    F --> G[Contact objectives and recorded tests]
```

## Results: Maze of Many Roads

Three different initial seeds and windmill phases; each completed all five targets and all 18 edges of its itinerary.

| Seed | Simulated completion | Objectives | Route edges |
|---:|---:|---:|---:|
| 42 | 41.16 s | 5/5 | 18/18 |
| 7 | 41.58 s | 5/5 | 18/18 |
| 91 | 37.26 s | 5/5 | 18/18 |

All three saved traces were independently validated for physical goal-tile position, traversals at both elevations and horizontal rebound. In the showcased seed-42 run, the primary camera missed 38 frames (30 seen by the under-deck camera), and board-frame x velocity reversed from **+74.7 to -25.2 mm/s** at the physical bumper. The two crossings had about 20.5 mm separation between median marble-center heights. The finish is a contact-scored target tile, not a claim of precise center capture.

[Metrics and independent validation](maze/) · [Evolution through earlier levels](HISTORY.md)

## Reproduce locally

Tested on Windows with Python 3.13.1, MuJoCo 4.2.0, NumPy 2.5.5, and OpenCV 5.1. FFmpeg is only needed for video rendering.

1. In Cyberwave, create a base scene with **The Robot Studio SO-101** (`the-robot-studio/so101`) and standard ground plane, as the robot used for this project. Export the MuJoCo ZIP. Save it at the root of your checkout as `cyberwave_so101.zip`. The source finds the exported gripper by name suffix and uses the export's meshes and native actuator order. Vendor assets and private workspace manifests are intentionally not redistributed; obtain your own local export. A different export revision may require adjustment.
2. Install the dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

3. Run the final simulation and independent validation:

```bash
python maze/gravity_maze.py --seed 42 --duration 90
python maze/gravity_maze.py --seed 7 --duration 90
python maze/gravity_maze.py --seed 91 --duration 90
python maze/validate_maze.py
python maze/showcase_maze.py
```

The simulator builds the augmented scene from your local export and writes XML, metrics JSON and recorded NPZ trajectories. The showcase is a replay of recorded joint/ball states, not a prescribed trajectory. On a rendering-capable computer, use the recorded logs for independent inspection or regenerate the logs. Output scene files are excluded from Git because they embed the locally obtained robot export.

## Repository tour

| Directory | Purpose |
|---|---|
| `maze/` | Final interconnected, two-level five-target maze, controller, validated results and renderer |
| `living/` | Level 6: changing bridge, alternate routes, pressure latch and occlusion |
| `expedition/` | Level 5: arches, cutouts and suspended bridges |
| `links/` | Level 4: six-zone miniature golf |
| `gauntlet/` | Level 3: multi-zone challenge, moving gate and arcade rules |
| `expert/` | Level 2: slalom |
| root | First closed-loop proof of concept, dependencies and history |

## Limitations and credits

This is a local MuJoCo contact-physics simulation built around the exported Cyberwave SO-101 asset. The board is mechanically coupled in simulation; the coupling is preinstalled (not an autonomous grasp). Environmental obstacle motors are independent of robot actuation. The controller uses known route geometry and a fixed target order, not unknown-map discovery, and only the reported trials were validated. No real hardware or hosted augmented Cyberwave environment is claimed. Robot catalog model provided by Cyberwave / The Robot Studio; bring your own export under the applicable terms.

Built by ColossalMonk for Cyberwave Builders Cohort 3.

