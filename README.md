# Warp Rigid Body Solver

A simple, self-contained 3D rigid body physics solver written directly with **NVIDIA Warp** kernels (`@wp.kernel` / `@wp.func`), with real-time OpenGL visualization, headless storyboard/GIF export, and three demo scenes.

## Features

- **Custom Warp physics kernels** (`warp_solver/solver.py`)
  - Semi-implicit Euler integration for linear velocity, position, and quaternion orientation (`wp.quat_from_axis_angle`).
  - Analytic inertia tensors for solid spheres and oriented boxes (OBBs).
  - Parallel narrowphase collision detection on GPU/CPU with bounding-sphere broadphase reject:
    - Sphere vs ground plane
    - Box (8 corners) vs ground plane
    - Sphere vs Sphere
    - Sphere vs Box (closest point + interior fallback)
    - Box vs Box (SAT across 6 face normals + 9 edge-edge axes with **Sutherland-Hodgman face clipping** for multi-point stacking manifolds)
  - **Sequential Impulse / Projected Gauss-Seidel (PGS)** velocity solver with:
    - Clamped accumulated normal impulses and precomputed restitution bias (with resting threshold so stacks don't jitter).
    - Isotropic 2D Coulomb friction disk on an orthonormal tangent plane.
  - Nonlinear positional correction (slop + percent) to prevent sinking without adding artificial bounce energy.
- **Visualization** (`warp_solver/visualizer.py`)
  - Real-time interactive 3D viewer via `warp.render.OpenGLRenderer` (with optional contact point & normal markers).
  - Headless Matplotlib 3D storyboard PNG and animated GIF export.
- **Demo Scenes** (`warp_solver/demos.py`)
  - `stack` — 4-level box pyramid smashed by a heavy wrecking sphere.
  - `dominoes` — S-curve of 12 dominoes toppled by a cue sphere into a goal cube.
  - `rain` — Mixed tumbling boxes and spheres falling onto an angled static ramp and backstop wall.

## Project Structure

```text
warp-solver/
├── pyproject.toml
├── run_demo.py                 # CLI entry point (interactive & headless)
├── warp_solver/
│   ├── __init__.py
│   ├── scene.py                # BodyDesc, SceneBuilder, SceneState, Warp buffers
│   ├── solver.py               # Warp kernels & RigidBodySolver
│   ├── demos.py                # Built-in demo scenes (stack, dominoes, rain)
│   └── visualizer.py           # OpenGLRenderer viewer + PNG/GIF exporter
└── tests/
    └── test_solver.py          # Physics sanity tests
```

## Quick Start

Using the included `.venv` (or `uv`):

```powershell
# Run the interactive OpenGL viewer (default: stack)
.venv\Scripts\python.exe run_demo.py --scene stack
.venv\Scripts\python.exe run_demo.py --scene dominoes
.venv\Scripts\python.exe run_demo.py --scene rain

# Show contact points and normals
.venv\Scripts\python.exe run_demo.py --scene stack --contacts

# Headless export (storyboard PNG + optional animated GIF)
.venv\Scripts\python.exe run_demo.py --scene stack --headless --duration 3.0 --output stack.png --gif stack.gif

# Choose compute device explicitly (auto | cuda | cpu)
.venv\Scripts\python.exe run_demo.py --scene rain --device cuda
```

## Running Tests

```powershell
.venv\Scripts\python.exe -m tests.test_solver
```

Verifies:
- Free-fall gravity integration
- Sphere bounce restitution height
- Head-on elastic sphere-sphere momentum conservation
- 4-box tower stacking stability over 4 seconds
- Off-center sphere-box impulse and angular torque
- Finite, grounded simulation across all 3 demo scenes
