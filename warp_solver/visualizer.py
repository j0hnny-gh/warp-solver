from __future__ import annotations

import math
import numpy as np
import warp as wp
import warp.render

from .scene import SHAPE_BOX, SHAPE_SPHERE, SceneState


def _quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


class WarpOpenGLVisualizer:
    """Interactive real-time 3D visualizer backed by warp.render.OpenGLRenderer."""

    def __init__(
        self,
        title: str = "Warp Rigid Body Solver",
        fps: int = 60,
        width: int = 1280,
        height: int = 720,
        camera_pos: tuple[float, float, float] = (0.0, 4.2, 12.5),
        camera_front: tuple[float, float, float] = (0.0, -0.22, -0.97),
        show_contacts: bool = False,
        device: str | None = None,
    ) -> None:
        norm = math.sqrt(sum(c * c for c in camera_front))
        front = tuple(c / norm for c in camera_front)
        self.renderer = wp.render.OpenGLRenderer(
            title=title,
            fps=fps,
            up_axis="Y",
            screen_width=width,
            screen_height=height,
            camera_pos=camera_pos,
            camera_front=front,
            draw_grid=True,
            draw_axis=True,
            draw_sky=True,
            show_info=True,
            vsync=True,
            device=device,
        )
        self.show_contacts = show_contacts
        self._shape_types: np.ndarray | None = None
        self._half_extents: np.ndarray | None = None
        self._plane_added = False

    def is_running(self) -> bool:
        return self.renderer.is_running()

    def is_paused(self) -> bool:
        return self.renderer.paused

    def render(self, state: SceneState, sim_time: float) -> None:
        if self._shape_types is None:
            self._shape_types = state.shape_type.numpy()
            self._half_extents = state.half_extents.numpy()

        positions, quaternions = state.get_poses_numpy()

        self.renderer.begin_frame(sim_time)

        if state.ground_y is not None and not self._plane_added:
            self.renderer.render_plane(
                name="ground_plane",
                pos=(0.0, float(state.ground_y), 0.0),
                rot=(0.0, 0.0, 0.0, 1.0),
                width=40.0,
                length=40.0,
                color=(0.76, 0.78, 0.80),
                color2=(0.68, 0.70, 0.73),
            )
            self._plane_added = True

        for i in range(state.num_bodies):
            name = state.names[i]
            pos = tuple(float(v) for v in positions[i])
            rot = tuple(float(v) for v in quaternions[i])
            color = tuple(float(c) for c in state.colors[i])
            stype = int(self._shape_types[i])
            he = self._half_extents[i]

            if stype == SHAPE_SPHERE:
                self.renderer.render_sphere(
                    name=name,
                    pos=pos,
                    rot=rot,
                    radius=float(he[0]),
                    color=color,
                )
            elif stype == SHAPE_BOX:
                self.renderer.render_box(
                    name=name,
                    pos=pos,
                    rot=rot,
                    extents=(float(he[0]), float(he[1]), float(he[2])),
                    color=color,
                )

        if self.show_contacts:
            cdata = state.get_contacts_numpy()
            n_c = cdata["count"]
            if n_c > 0:
                pts = cdata["point"]
                nrms = cdata["normal"]
                self.renderer.render_points(
                    name="contact_points",
                    points=pts,
                    radius=0.055,
                    colors=np.tile(np.array([[1.0, 0.9, 0.1]], dtype=np.float32), (n_c, 1)),
                    as_spheres=True,
                )
                line_verts = np.zeros((n_c * 2, 3), dtype=np.float32)
                line_verts[0::2] = pts
                line_verts[1::2] = pts + nrms * 0.35
                line_idx = np.arange(n_c * 2, dtype=np.int32)
                self.renderer.render_line_list(
                    name="contact_normals",
                    vertices=line_verts,
                    indices=line_idx,
                    color=(1.0, 0.15, 0.15),
                    radius=0.015,
                )

        self.renderer.end_frame()

    def close(self) -> None:
        self.renderer.close()


def _world_to_mpl(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map Y-up world coordinates (x, y, z) to matplotlib Z-up (x, -z, y)."""
    return p[..., 0], -p[..., 2], p[..., 1]


def _draw_scene_on_axes(
    ax,
    state: SceneState,
    positions: np.ndarray,
    quaternions: np.ndarray,
    shape_types: np.ndarray,
    half_extents: np.ndarray,
    sphere_template: tuple[np.ndarray, np.ndarray, np.ndarray],
    title: str,
    elev: float = 20.0,
    azim: float = -65.0,
    xlim: tuple[float, float] = (-6.5, 6.5),
    zlim: tuple[float, float] = (-4.0, 4.0),
    ylim: tuple[float, float] = (0.0, 5.5),
    contacts: dict[str, np.ndarray] | None = None,
) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    ax.cla()
    ax.set_facecolor((0.94, 0.96, 0.98))

    # Ground plane
    if state.ground_y is not None:
        gy = float(state.ground_y)
        gx, gz = np.meshgrid(np.linspace(xlim[0], xlim[1], 10), np.linspace(zlim[0], zlim[1], 8))
        gy_arr = np.full_like(gx, gy)
        ax.plot_surface(gx, -gz, gy_arr, color=(0.82, 0.84, 0.86), alpha=0.65, shade=False)
        ax.plot_wireframe(gx, -gz, gy_arr, color=(0.68, 0.71, 0.75), linewidth=0.5, alpha=0.5)

    sx_u, sy_u, sz_u = sphere_template
    box_corners_unit = np.array(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float32,
    )
    box_faces = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 3, 7, 4],
        [1, 2, 6, 5],
    ]

    for i in range(state.num_bodies):
        pos = positions[i]
        rot = _quat_to_rotmat_np(quaternions[i])
        color = state.colors[i]
        he = half_extents[i]

        if int(shape_types[i]) == SHAPE_SPHERE:
            r = float(he[0])
            pts = np.stack([sx_u * r, sy_u * r, sz_u * r], axis=-1)
            pts_w = pts @ rot.T + pos
            mx, my, mz = _world_to_mpl(pts_w)
            ax.plot_surface(mx, my, mz, color=color, linewidth=0, antialiased=True, shade=True)
        elif int(shape_types[i]) == SHAPE_BOX:
            corners_w = (box_corners_unit * he) @ rot.T + pos
            mx, my, mz = _world_to_mpl(corners_w)
            verts_mpl = np.stack([mx, my, mz], axis=-1)
            faces = [[verts_mpl[idx] for idx in f] for f in box_faces]
            poly = Poly3DCollection(
                faces,
                facecolors=[color],
                edgecolors=(0.15, 0.15, 0.18),
                linewidths=0.6,
                alpha=0.96,
            )
            poly.set_sort_zpos(mz[0])
            ax.add_collection3d(poly)

    if contacts is not None and contacts["count"] > 0:
        pts = contacts["point"]
        nrms = contacts["normal"]
        cx, cy, cz = _world_to_mpl(pts)
        ax.scatter(cx, cy, cz, color="yellow", edgecolors="black", s=16, depthshade=False, zorder=10)
        ends = pts + nrms * 0.35
        ex, ey, ez = _world_to_mpl(ends)
        for k in range(contacts["count"]):
            ax.plot([cx[k], ex[k]], [cy[k], ey[k]], [cz[k], ez[k]], color="red", linewidth=1.0)

    ax.set_xlim(xlim[0], xlim[1])
    ax.set_ylim(-zlim[1], -zlim[0])
    ax.set_zlim(ylim[0], ylim[1])
    ax.set_box_aspect((xlim[1] - xlim[0], zlim[1] - zlim[0], ylim[1] - ylim[0]))
    ax.set_xlabel("X")
    ax.set_ylabel("-Z")
    ax.set_zlabel("Y (up)")
    ax.set_title(title, fontsize=11)
    ax.view_init(elev=elev, azim=azim)


def _make_sphere_mesh(res: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(0, 2 * np.pi, res, dtype=np.float32)
    v = np.linspace(0, np.pi, max(6, res // 2), dtype=np.float32)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


def save_storyboard_png(
    state: SceneState,
    snapshots: list[tuple[float, np.ndarray, np.ndarray, dict[str, np.ndarray] | None]],
    output_path: str,
) -> None:
    """Save a multi-panel PNG storyboard of simulation keyframes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(snapshots)
    cols = min(n, 2) if n <= 4 else 3
    rows = math.ceil(n / cols)
    fig = plt.figure(figsize=(6.2 * cols, 4.6 * rows))

    shape_types = state.shape_type.numpy()
    half_extents = state.half_extents.numpy()
    sphere_template = _make_sphere_mesh(14)

    for idx, (t, pos, quat, cdata) in enumerate(snapshots):
        ax = fig.add_subplot(rows, cols, idx + 1, projection="3d")
        _draw_scene_on_axes(
            ax,
            state,
            pos,
            quat,
            shape_types,
            half_extents,
            sphere_template,
            title=f"{state.name}  |  t = {t:.2f} s",
            contacts=cdata,
        )

    fig.suptitle(f"NVIDIA Warp Rigid Body Solver — '{state.name}' demo", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def save_gif(
    state: SceneState,
    frames: list[tuple[float, np.ndarray, np.ndarray]],
    output_path: str,
    fps: int = 20,
) -> None:
    """Save an animated GIF of the recorded simulation trajectory."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig = plt.figure(figsize=(8, 5.4))
    ax = fig.add_subplot(111, projection="3d")

    shape_types = state.shape_type.numpy()
    half_extents = state.half_extents.numpy()
    sphere_template = _make_sphere_mesh(12)

    def update(frame_idx: int):
        t, pos, quat = frames[frame_idx]
        _draw_scene_on_axes(
            ax,
            state,
            pos,
            quat,
            shape_types,
            half_extents,
            sphere_template,
            title=f"Warp Solver — {state.name}  (t = {t:.2f} s)",
        )
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps, blit=False)
    anim.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
