from __future__ import annotations

import math
import numpy as np
import warp as wp

from warp_solver import RigidBodySolver, SceneBuilder, SolverConfig, create_demo_scene


def test_free_fall() -> None:
    builder = SceneBuilder(name="free_fall", ground_y=None)
    builder.add_sphere(radius=0.5, pos=(0.0, 10.0, 0.0), mass=2.0)
    state = builder.finalize(device="cuda")
    solver = RigidBodySolver(SolverConfig(linear_damping=0.0, angular_damping=0.0, substeps=4))

    dt = 1.0 / 60.0
    steps = 60  # 1.0 second
    for _ in range(steps):
        solver.step(state, dt)

    pos, _ = state.get_poses_numpy()
    vel, _ = state.get_velocities_numpy()
    expected_y = 10.0 - 0.5 * 9.81 * 1.0**2
    expected_vy = -9.81

    assert abs(vel[0, 1] - expected_vy) < 1e-2, f"Expected vy={expected_vy}, got {vel[0, 1]}"
    # Semi-implicit Euler shifts position slightly ahead of exact analytic curve by O(dt_sub)
    assert abs(pos[0, 1] - expected_y) < 0.05, f"Expected y~{expected_y}, got {pos[0, 1]}"
    print(f"[PASS] free_fall: y={pos[0, 1]:.4f} (exact {expected_y:.4f}), vy={vel[0, 1]:.4f}")


def test_sphere_bounce_restitution() -> None:
    e = 0.8
    h0 = 3.0
    r = 0.3
    builder = SceneBuilder(name="bounce", ground_y=0.0, ground_restitution=0.0, ground_friction=0.5)
    builder.add_sphere(radius=r, pos=(0.0, h0 + r, 0.0), mass=1.0, restitution=e)
    state = builder.finalize(device="cuda")
    solver = RigidBodySolver(SolverConfig(linear_damping=0.0, angular_damping=0.0, substeps=4))

    dt = 1.0 / 120.0
    peak_after_bounce = 0.0
    bounced = False
    for _ in range(300):
        solver.step(state, dt)
        pos, _ = state.get_poses_numpy()
        vel, _ = state.get_velocities_numpy()
        if vel[0, 1] > 0.5:
            bounced = True
        if bounced:
            peak_after_bounce = max(peak_after_bounce, float(pos[0, 1] - r))

    expected_peak = e * e * h0
    assert bounced, "Sphere never bounced!"
    assert abs(peak_after_bounce - expected_peak) < 0.25, (
        f"Expected bounce peak ~{expected_peak:.3f}, got {peak_after_bounce:.3f}"
    )
    print(f"[PASS] bounce_restitution: peak={peak_after_bounce:.3f} (expected ~{expected_peak:.3f})")


def test_sphere_sphere_momentum_conservation() -> None:
    builder = SceneBuilder(name="collision", ground_y=None)
    builder.add_sphere(radius=0.5, pos=(-2.0, 0.0, 0.0), lin_vel=(4.0, 0.0, 0.0), mass=1.0, restitution=1.0, friction=0.0)
    builder.add_sphere(radius=0.5, pos=(2.0, 0.0, 0.0), lin_vel=(0.0, 0.0, 0.0), mass=1.0, restitution=1.0, friction=0.0)
    state = builder.finalize(device="cuda")
    solver = RigidBodySolver(
        SolverConfig(gravity=(0.0, 0.0, 0.0), linear_damping=0.0, angular_damping=0.0, substeps=4)
    )

    dt = 1.0 / 60.0
    for _ in range(90):
        solver.step(state, dt)

    vel, _ = state.get_velocities_numpy()
    p_total_x = float(vel[0, 0] + vel[1, 0])
    assert abs(p_total_x - 4.0) < 1e-2, f"Momentum not conserved: {p_total_x}"
    assert abs(vel[0, 0]) < 0.05 and abs(vel[1, 0] - 4.0) < 0.05, (
        f"Expected velocity swap (0, 4), got ({vel[0, 0]:.3f}, {vel[1, 0]:.3f})"
    )
    print(f"[PASS] sphere_sphere_collision: v0={vel[0, 0]:.4f}, v1={vel[1, 0]:.4f}, p={p_total_x:.4f}")


def test_box_stack_stability() -> None:
    builder = SceneBuilder(name="quiet_stack", ground_y=0.0, ground_restitution=0.05, ground_friction=0.8)
    hx, hy, hz = 0.5, 0.5, 0.5
    for i in range(4):
        builder.add_box(
            half_extents=(hx, hy, hz),
            pos=(0.0, hy + i * 2.0 * hy, 0.0),
            mass=1.0,
            restitution=0.05,
            friction=0.8,
        )
    state = builder.finalize(device="cuda")
    solver = RigidBodySolver(SolverConfig(substeps=4, velocity_iterations=24))

    dt = 1.0 / 60.0
    for _ in range(240):  # 4 seconds
        solver.step(state, dt)

    pos, _ = state.get_poses_numpy()
    vel, _ = state.get_velocities_numpy()
    max_drift_xz = float(np.max(np.abs(pos[:, [0, 2]])))
    max_speed = float(np.max(np.linalg.norm(vel, axis=1)))
    expected_top_y = hy + 3 * 2.0 * hy

    assert np.all(np.isfinite(pos)), "NaN/Inf in positions!"
    assert max_drift_xz < 0.05, f"Stack drifted horizontally: {max_drift_xz:.4f}"
    assert abs(pos[3, 1] - expected_top_y) < 0.05, (
        f"Top box sank/rose: y={pos[3, 1]:.4f}, expected {expected_top_y:.4f}"
    )
    assert max_speed < 0.08, f"Stack still jittering: max_speed={max_speed:.4f}"
    print(
        f"[PASS] box_stack_stability: top_y={pos[3, 1]:.4f} (expected {expected_top_y:.4f}), "
        f"max_drift_xz={max_drift_xz:.5f}, max_speed={max_speed:.5f}"
    )


def test_sphere_box_offcenter_torque() -> None:
    builder = SceneBuilder(name="sphere_box", ground_y=0.0, ground_restitution=0.2, ground_friction=0.6)
    builder.add_box(half_extents=(0.5, 0.5, 0.5), pos=(0.0, 0.5, 0.0), mass=1.0, restitution=0.2, friction=0.6)
    builder.add_sphere(
        radius=0.3,
        pos=(-1.8, 0.85, 0.25),
        lin_vel=(8.0, 0.0, 0.0),
        mass=2.0,
        restitution=0.3,
        friction=0.5,
    )
    state = builder.finalize(device="cuda")
    solver = RigidBodySolver()

    dt = 1.0 / 60.0
    max_ang_speed = 0.0
    for _ in range(60):
        solver.step(state, dt)
        _, w = state.get_velocities_numpy()
        max_ang_speed = max(max_ang_speed, float(np.linalg.norm(w[0])))

    pos, _ = state.get_poses_numpy()
    assert np.all(np.isfinite(pos))
    assert pos[0, 0] > 0.3, f"Box should be pushed +X, got x={pos[0, 0]:.3f}"
    assert max_ang_speed > 0.5, f"Off-center hit should spin box, got max_w={max_ang_speed:.3f}"
    print(f"[PASS] sphere_box_offcenter: box_x={pos[0, 0]:.3f}, max_ang_speed={max_ang_speed:.3f}")


def test_all_demos_finite() -> None:
    solver = RigidBodySolver()
    dt = 1.0 / 60.0
    for name in ("stack", "dominoes", "rain"):
        state = create_demo_scene(name, device="cuda")
        for _ in range(180):
            solver.step(state, dt)
        pos, quat = state.get_poses_numpy()
        vel, ang = state.get_velocities_numpy()
        assert np.all(np.isfinite(pos)), f"NaN in {name} pos"
        assert np.all(np.isfinite(quat)), f"NaN in {name} quat"
        assert np.all(np.isfinite(vel)), f"NaN in {name} vel"
        assert np.all(np.isfinite(ang)), f"NaN in {name} ang"
        # Nothing should fall far below ground plane
        min_y = float(np.min(pos[:, 1]))
        assert min_y > -0.25, f"Body fell through ground in {name}: min_y={min_y:.3f}"
        print(f"[PASS] demo '{name}': min_y={min_y:.3f}, max_speed={float(np.max(np.linalg.norm(vel, axis=1))):.2f}")


if __name__ == "__main__":
    wp.init()
    test_free_fall()
    test_sphere_bounce_restitution()
    test_sphere_sphere_momentum_conservation()
    test_box_stack_stability()
    test_sphere_box_offcenter_torque()
    test_all_demos_finite()
    print("\nAll physics tests passed!")
