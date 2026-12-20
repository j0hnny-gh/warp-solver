from __future__ import annotations

import argparse
import time
import warp as wp

from warp_solver import DEMOS, RigidBodySolver, SolverConfig, create_demo_scene
from warp_solver.visualizer import WarpOpenGLVisualizer, save_gif, save_storyboard_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NVIDIA Warp rigid body physics demos.")
    parser.add_argument(
        "--scene",
        choices=sorted(DEMOS.keys()),
        default="stack",
        help="Demo scene to run (default: stack).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Warp compute device (default: auto).",
    )
    parser.add_argument("--dt", type=float, default=1.0 / 60.0, help="Frame timestep in seconds.")
    parser.add_argument("--substeps", type=int, default=4, help="Physics substeps per frame.")
    parser.add_argument("--iterations", type=int, default=20, help="PGS velocity iterations per substep.")
    parser.add_argument("--duration", type=float, default=5.0, help="Simulation duration for headless mode (s).")
    parser.add_argument("--contacts", action="store_true", help="Visualize contact points and normals.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening a window and export a storyboard PNG / optional GIF.",
    )
    parser.add_argument(
        "--output",
        default="demo_storyboard.png",
        help="Output PNG storyboard path in headless mode.",
    )
    parser.add_argument(
        "--gif",
        default=None,
        help="Optional output GIF path in headless mode (e.g. demo.gif).",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if wp.is_cuda_available() else "cpu"
    return requested


def run_headless(args: argparse.Namespace, solver: RigidBodySolver, state) -> None:
    total_frames = max(1, int(round(args.duration / args.dt)))
    keyframe_times = [0.0, args.duration * 0.2, args.duration * 0.45, args.duration * 0.85]
    keyframe_indices = sorted({min(total_frames - 1, int(round(t / args.dt))) for t in keyframe_times})

    snapshots = []
    gif_frames = []
    gif_stride = max(1, int(round((1.0 / 20.0) / args.dt)))

    t_start = time.perf_counter()
    for frame in range(total_frames):
        sim_time = frame * args.dt
        if frame in keyframe_indices or (args.gif and frame % gif_stride == 0):
            pos, quat = state.get_poses_numpy()
            if frame in keyframe_indices:
                cdata = None
                if args.contacts:
                    raw = state.get_contacts_numpy()
                    cdata = {
                        "count": raw["count"],
                        "point": raw["point"].copy(),
                        "normal": raw["normal"].copy(),
                    }
                snapshots.append((sim_time, pos.copy(), quat.copy(), cdata))
            if args.gif and frame % gif_stride == 0:
                gif_frames.append((sim_time, pos.copy(), quat.copy()))

        solver.step(state, args.dt)

    wp.synchronize()
    elapsed = time.perf_counter() - t_start
    print(
        f"Simulated {total_frames} frames ({args.duration:.2f}s) of '{args.scene}' "
        f"on {state.device} in {elapsed:.3f}s ({total_frames / max(elapsed, 1e-9):.1f} FPS, "
        f"incl. first-run JIT)."
    )

    save_storyboard_png(state, snapshots, args.output)
    print(f"Saved storyboard to {args.output}")

    if args.gif:
        save_gif(state, gif_frames, args.gif, fps=20)
        print(f"Saved animation to {args.gif}")


def run_interactive(args: argparse.Namespace, solver: RigidBodySolver, state) -> None:
    viz = WarpOpenGLVisualizer(
        title=f"Warp Rigid Body Solver — {args.scene}",
        fps=int(round(1.0 / args.dt)),
        show_contacts=args.contacts,
        device=state.device,
    )
    sim_time = 0.0
    try:
        while viz.is_running():
            if not viz.is_paused():
                solver.step(state, args.dt)
                sim_time += args.dt
            viz.render(state, sim_time)
    finally:
        viz.close()


def main() -> None:
    args = parse_args()
    wp.init()
    device = resolve_device(args.device)

    config = SolverConfig(
        substeps=args.substeps,
        velocity_iterations=args.iterations,
    )
    solver = RigidBodySolver(config=config)
    state = create_demo_scene(args.scene, device=device)

    if args.headless:
        run_headless(args, solver, state)
    else:
        run_interactive(args, solver, state)


if __name__ == "__main__":
    main()
