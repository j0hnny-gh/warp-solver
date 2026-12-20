from __future__ import annotations

import math
import numpy as np

from .scene import SceneBuilder, SceneState, euler_xyz_to_quat


PALETTE = [
    (0.88, 0.34, 0.27),  # coral red
    (0.24, 0.56, 0.86),  # steel blue
    (0.95, 0.67, 0.22),  # amber
    (0.28, 0.72, 0.49),  # emerald
    (0.62, 0.40, 0.80),  # violet
    (0.22, 0.73, 0.76),  # teal
]


def build_stack_scene(device: str = "cuda") -> SceneState:
    """A 4-level pyramid of boxes struck by a heavy rolling/flying sphere."""
    builder = SceneBuilder(name="stack", ground_y=0.0, ground_restitution=0.2, ground_friction=0.7)

    hx, hy, hz = 0.45, 0.45, 0.45
    gap_x = 0.06
    layers = 4
    color_rows = [
        (0.24, 0.56, 0.86),
        (0.28, 0.72, 0.49),
        (0.95, 0.67, 0.22),
        (0.62, 0.40, 0.80),
    ]

    for row in range(layers):
        count = layers - row
        y = hy + row * (2.0 * hy)
        total_w = count * (2.0 * hx) + (count - 1) * gap_x
        x_start = -0.5 * total_w + hx
        for col in range(count):
            x = x_start + col * (2.0 * hx + gap_x)
            builder.add_box(
                half_extents=(hx, hy, hz),
                pos=(x, y, 0.0),
                mass=1.0,
                restitution=0.12,
                friction=0.55,
                color=color_rows[row % len(color_rows)],
                name=f"block_r{row}_c{col}",
            )

    # Heavy wrecking sphere launched cleanly into the heart of the pyramid
    builder.add_sphere(
        radius=0.58,
        pos=(-5.2, 1.95, 0.04),
        lin_vel=(13.5, 0.35, -0.05),
        ang_vel=(0.0, 0.0, -5.0),
        mass=12.0,
        restitution=0.35,
        friction=0.35,
        color=(0.88, 0.30, 0.24),
        name="wrecking_ball",
    )

    # Lighter bouncy accent sphere dropping from above
    builder.add_sphere(
        radius=0.36,
        pos=(2.8, 4.6, 0.35),
        lin_vel=(-1.8, 0.0, -0.2),
        mass=1.2,
        restitution=0.68,
        friction=0.35,
        color=(0.22, 0.73, 0.76),
        name="bouncer_1",
    )

    return builder.finalize(device=device)


def build_dominoes_scene(device: str = "cuda") -> SceneState:
    """A gentle S-curve of dominoes toppled by a fast cue sphere."""
    builder = SceneBuilder(name="dominoes", ground_y=0.0, ground_restitution=0.18, ground_friction=0.72)

    hx, hy, hz = 0.09, 0.75, 0.38
    num_dominoes = 12

    for i in range(num_dominoes):
        t = i / (num_dominoes - 1)
        x = -3.8 + t * 7.6
        z = 0.55 * math.sin(t * math.pi * 1.4)
        dz_dx = (0.55 * math.pi * 1.4 / 7.6) * math.cos(t * math.pi * 1.4)
        yaw = -math.atan(dz_dx)
        q = euler_xyz_to_quat(0.0, yaw, 0.0)
        color = PALETTE[i % len(PALETTE)]
        builder.add_box(
            half_extents=(hx, hy, hz),
            pos=(x, hy, z),
            quat=q,
            mass=0.8,
            restitution=0.12,
            friction=0.65,
            color=color,
            name=f"domino_{i:02d}",
        )

    # Cue sphere aimed cleanly at the upper half of domino_00
    builder.add_sphere(
        radius=0.34,
        pos=(-5.4, 0.95, 0.0),
        lin_vel=(6.2, 0.0, 0.0),
        mass=2.2,
        restitution=0.35,
        friction=0.5,
        color=(0.95, 0.85, 0.25),
        name="cue_sphere",
    )

    # Small target cube waiting at the end
    builder.add_box(
        half_extents=(0.45, 0.45, 0.45),
        pos=(4.65, 0.45, -0.55 * math.sin(0.4 * math.pi)),
        mass=0.6,
        restitution=0.25,
        friction=0.55,
        color=(0.82, 0.84, 0.88),
        name="goal_cube",
    )

    return builder.finalize(device=device)


def build_rain_scene(device: str = "cuda", seed: int = 42) -> SceneState:
    """Mixed spheres and boxes dropping onto an angled static ramp and ground plane."""
    rng = np.random.default_rng(seed)
    builder = SceneBuilder(name="rain", ground_y=0.0, ground_restitution=0.3, ground_friction=0.6)

    # Dynamic spheres and boxes spawned in staggered layers above the ramp
    for i in range(22):
        x = float(rng.uniform(-2.6, 1.8))
        y = 3.0 + i * 0.48 + float(rng.uniform(-0.08, 0.08))
        z = float(rng.uniform(-1.1, 1.1))
        color = PALETTE[i % len(PALETTE)]
        spin = tuple(float(v) for v in rng.uniform(-2.5, 2.5, size=3))

        if i % 2 == 0:
            r = float(rng.uniform(0.24, 0.38))
            builder.add_sphere(
                radius=r,
                pos=(x, y, z),
                ang_vel=spin,
                mass=float(max(0.5, 2.5 * (r / 0.3) ** 3)),
                restitution=float(rng.uniform(0.35, 0.7)),
                friction=0.45,
                color=color,
                name=f"drop_sphere_{i:02d}",
            )
        else:
            he = (
                float(rng.uniform(0.22, 0.38)),
                float(rng.uniform(0.18, 0.34)),
                float(rng.uniform(0.22, 0.38)),
            )
            rx, ry, rz = rng.uniform(0.0, math.pi, size=3)
            builder.add_box(
                half_extents=he,
                pos=(x, y, z),
                quat=euler_xyz_to_quat(float(rx), float(ry), float(rz)),
                ang_vel=spin,
                mass=float(max(0.6, 8.0 * he[0] * he[1] * he[2])),
                restitution=0.18,
                friction=0.6,
                color=color,
                name=f"drop_box_{i:02d}",
            )

    # Static angled ramp box
    builder.add_box(
        half_extents=(2.6, 0.18, 1.8),
        pos=(0.0, 1.35, 0.0),
        quat=euler_xyz_to_quat(0.0, 0.0, math.radians(-18.0)),
        mass=0.0,
        restitution=0.3,
        friction=0.45,
        color=(0.42, 0.46, 0.52),
        name="ramp",
    )

    # Static low stopper wall on the right
    builder.add_box(
        half_extents=(0.22, 0.65, 2.2),
        pos=(4.2, 0.65, 0.0),
        mass=0.0,
        restitution=0.4,
        friction=0.5,
        color=(0.35, 0.39, 0.45),
        name="backstop",
    )

    return builder.finalize(device=device)


DEMOS = {
    "stack": build_stack_scene,
    "dominoes": build_dominoes_scene,
    "rain": build_rain_scene,
}


def create_demo_scene(name: str, device: str = "cuda") -> SceneState:
    if name not in DEMOS:
        valid = ", ".join(sorted(DEMOS))
        raise ValueError(f"Unknown demo scene '{name}'. Choose from: {valid}")
    return DEMOS[name](device=device)
