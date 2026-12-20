from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np
import warp as wp

SHAPE_SPHERE = 0
SHAPE_BOX = 1


def euler_xyz_to_quat(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    """Convert XYZ Euler angles (radians) to a unit quaternion (x, y, z, w)."""
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    # q = qz * qy * qx
    w = cz * cy * cx + sz * sy * sx
    x = cz * cy * sx - sz * sy * cx
    y = cz * sy * cx + sz * cy * sx
    z = sz * cy * cx - cz * sy * sx
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    return (x / norm, y / norm, z / norm, w / norm)


@dataclass
class BodyDesc:
    """Description of a single rigid body in the scene."""

    name: str
    shape_type: int
    # For sphere: (radius, radius, radius)
    # For box:    (hx, hy, hz) half-extents along local X, Y, Z
    half_extents: tuple[float, float, float]
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # (x, y, z, w)
    lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ang_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mass: float = 1.0  # <= 0 means static (infinite mass)
    restitution: float = 0.35
    friction: float = 0.55
    color: tuple[float, float, float] = (0.75, 0.75, 0.78)

    @property
    def is_static(self) -> bool:
        return self.mass <= 0.0


@dataclass
class ContactArrays:
    """Pre-allocated Warp buffers for contact detection and solving."""

    max_contacts: int
    count: wp.array
    body_a: wp.array  # int32; -1 means ground plane
    body_b: wp.array  # int32
    point: wp.array  # vec3 (world space contact point on/between surfaces)
    normal: wp.array  # vec3 (unit normal pointing from A toward B)
    penetration: wp.array  # float32 (>= 0)
    bias: wp.array  # float32 (precomputed target restitution velocity per contact)
    jn_accum: wp.array  # float32 (accumulated normal impulse for clamped PGS)
    jt1_accum: wp.array  # float32 (accumulated tangent-1 impulse)
    jt2_accum: wp.array  # float32 (accumulated tangent-2 impulse)

    @classmethod
    def allocate(cls, max_contacts: int, device: str) -> "ContactArrays":
        return cls(
            max_contacts=max_contacts,
            count=wp.zeros(1, dtype=wp.int32, device=device),
            body_a=wp.zeros(max_contacts, dtype=wp.int32, device=device),
            body_b=wp.zeros(max_contacts, dtype=wp.int32, device=device),
            point=wp.zeros(max_contacts, dtype=wp.vec3, device=device),
            normal=wp.zeros(max_contacts, dtype=wp.vec3, device=device),
            penetration=wp.zeros(max_contacts, dtype=wp.float32, device=device),
            bias=wp.zeros(max_contacts, dtype=wp.float32, device=device),
            jn_accum=wp.zeros(max_contacts, dtype=wp.float32, device=device),
            jt1_accum=wp.zeros(max_contacts, dtype=wp.float32, device=device),
            jt2_accum=wp.zeros(max_contacts, dtype=wp.float32, device=device),
        )


@dataclass
class SceneState:
    """GPU/CPU Warp array storage for a rigid body scene."""

    name: str
    num_bodies: int
    device: str
    ground_y: float | None
    ground_restitution: float
    ground_friction: float

    # Per-body dynamic state
    pos: wp.array  # vec3
    quat: wp.array  # quat (x, y, z, w)
    lin_vel: wp.array  # vec3
    ang_vel: wp.array  # vec3

    # Per-body physical parameters
    inv_mass: wp.array  # float32 (0 for static)
    inv_inertia_local: wp.array  # vec3 (diagonal inverse inertia in local frame)
    shape_type: wp.array  # int32 (SHAPE_SPHERE / SHAPE_BOX)
    half_extents: wp.array  # vec3 (sphere: (r,r,r), box: (hx,hy,hz))
    restitution: wp.array  # float32
    friction: wp.array  # float32

    # Metadata for rendering / debugging (CPU side)
    names: list[str]
    colors: np.ndarray  # (N, 3) float32 in [0, 1]
    initial_pos: np.ndarray
    initial_quat: np.ndarray
    initial_lin_vel: np.ndarray
    initial_ang_vel: np.ndarray

    contacts: ContactArrays

    def reset(self) -> None:
        """Reset all bodies back to their initial poses and velocities."""
        wp.copy(self.pos, wp.array(self.initial_pos, dtype=wp.vec3, device=self.device))
        wp.copy(self.quat, wp.array(self.initial_quat, dtype=wp.quat, device=self.device))
        wp.copy(self.lin_vel, wp.array(self.initial_lin_vel, dtype=wp.vec3, device=self.device))
        wp.copy(self.ang_vel, wp.array(self.initial_ang_vel, dtype=wp.vec3, device=self.device))
        self.contacts.count.zero_()

    def get_poses_numpy(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (positions [N, 3], quaternions [N, 4] xyzw) as NumPy arrays."""
        return self.pos.numpy(), self.quat.numpy()

    def get_velocities_numpy(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (linear_vel [N, 3], angular_vel [N, 3]) as NumPy arrays."""
        return self.lin_vel.numpy(), self.ang_vel.numpy()

    def get_contacts_numpy(self) -> dict[str, np.ndarray]:
        """Return active contacts detected during the last step."""
        n = int(self.contacts.count.numpy()[0])
        n = min(n, self.contacts.max_contacts)
        return {
            "count": n,
            "body_a": self.contacts.body_a.numpy()[:n],
            "body_b": self.contacts.body_b.numpy()[:n],
            "point": self.contacts.point.numpy()[:n],
            "normal": self.contacts.normal.numpy()[:n],
            "penetration": self.contacts.penetration.numpy()[:n],
        }


class SceneBuilder:
    """Ergonomic builder for assembling rigid body scenes."""

    def __init__(
        self,
        name: str = "scene",
        ground_y: float | None = 0.0,
        ground_restitution: float = 0.25,
        ground_friction: float = 0.65,
    ) -> None:
        self.name = name
        self.ground_y = ground_y
        self.ground_restitution = ground_restitution
        self.ground_friction = ground_friction
        self.bodies: list[BodyDesc] = []

    def add_sphere(
        self,
        radius: float,
        pos: tuple[float, float, float],
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
        ang_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
        mass: float = 1.0,
        restitution: float = 0.45,
        friction: float = 0.5,
        color: tuple[float, float, float] = (0.85, 0.35, 0.25),
        name: str | None = None,
    ) -> int:
        idx = len(self.bodies)
        self.bodies.append(
            BodyDesc(
                name=name or f"sphere_{idx}",
                shape_type=SHAPE_SPHERE,
                half_extents=(radius, radius, radius),
                pos=pos,
                quat=quat,
                lin_vel=lin_vel,
                ang_vel=ang_vel,
                mass=mass,
                restitution=restitution,
                friction=friction,
                color=color,
            )
        )
        return idx

    def add_box(
        self,
        half_extents: tuple[float, float, float],
        pos: tuple[float, float, float],
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
        ang_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
        mass: float = 1.0,
        restitution: float = 0.15,
        friction: float = 0.65,
        color: tuple[float, float, float] = (0.28, 0.56, 0.85),
        name: str | None = None,
    ) -> int:
        idx = len(self.bodies)
        self.bodies.append(
            BodyDesc(
                name=name or f"box_{idx}",
                shape_type=SHAPE_BOX,
                half_extents=half_extents,
                pos=pos,
                quat=quat,
                lin_vel=lin_vel,
                ang_vel=ang_vel,
                mass=mass,
                restitution=restitution,
                friction=friction,
                color=color,
            )
        )
        return idx

    def finalize(self, device: str = "cuda", max_contacts: int | None = None) -> SceneState:
        """Allocate Warp arrays and upload the scene description to the chosen device."""
        n = len(self.bodies)
        if n == 0:
            raise ValueError("Cannot finalize an empty scene.")

        pos = np.zeros((n, 3), dtype=np.float32)
        quat = np.zeros((n, 4), dtype=np.float32)
        lin_vel = np.zeros((n, 3), dtype=np.float32)
        ang_vel = np.zeros((n, 3), dtype=np.float32)
        inv_mass = np.zeros(n, dtype=np.float32)
        inv_inertia_local = np.zeros((n, 3), dtype=np.float32)
        shape_type = np.zeros(n, dtype=np.int32)
        half_extents = np.zeros((n, 3), dtype=np.float32)
        restitution = np.zeros(n, dtype=np.float32)
        friction = np.zeros(n, dtype=np.float32)
        colors = np.zeros((n, 3), dtype=np.float32)
        names: list[str] = []

        for i, b in enumerate(self.bodies):
            pos[i] = b.pos
            q = np.array(b.quat, dtype=np.float32)
            q_norm = np.linalg.norm(q)
            quat[i] = q / q_norm if q_norm > 0 else np.array([0, 0, 0, 1], dtype=np.float32)
            lin_vel[i] = b.lin_vel
            ang_vel[i] = b.ang_vel
            shape_type[i] = b.shape_type
            half_extents[i] = b.half_extents
            restitution[i] = b.restitution
            friction[i] = b.friction
            colors[i] = b.color
            names.append(b.name)

            if b.mass > 0.0:
                inv_mass[i] = 1.0 / b.mass
                if b.shape_type == SHAPE_SPHERE:
                    r = b.half_extents[0]
                    inertia = 0.4 * b.mass * r * r
                    inv_i = 1.0 / max(inertia, 1e-8)
                    inv_inertia_local[i] = (inv_i, inv_i, inv_i)
                elif b.shape_type == SHAPE_BOX:
                    wx, wy, wz = 2.0 * b.half_extents[0], 2.0 * b.half_extents[1], 2.0 * b.half_extents[2]
                    ix = (b.mass / 12.0) * (wy * wy + wz * wz)
                    iy = (b.mass / 12.0) * (wx * wx + wz * wz)
                    iz = (b.mass / 12.0) * (wx * wx + wy * wy)
                    inv_inertia_local[i] = (
                        1.0 / max(ix, 1e-8),
                        1.0 / max(iy, 1e-8),
                        1.0 / max(iz, 1e-8),
                    )
                else:
                    raise ValueError(f"Unsupported shape type: {b.shape_type}")

        if max_contacts is None:
            # Up to 8 contacts per body vs plane + generous allowance for pair manifolds (up to 4 pts/pair)
            max_contacts = max(256, n * 8 + min(n * (n - 1) * 2, 4096))

        contacts = ContactArrays.allocate(max_contacts=max_contacts, device=device)

        return SceneState(
            name=self.name,
            num_bodies=n,
            device=device,
            ground_y=self.ground_y,
            ground_restitution=self.ground_restitution,
            ground_friction=self.ground_friction,
            pos=wp.array(pos, dtype=wp.vec3, device=device),
            quat=wp.array(quat, dtype=wp.quat, device=device),
            lin_vel=wp.array(lin_vel, dtype=wp.vec3, device=device),
            ang_vel=wp.array(ang_vel, dtype=wp.vec3, device=device),
            inv_mass=wp.array(inv_mass, dtype=wp.float32, device=device),
            inv_inertia_local=wp.array(inv_inertia_local, dtype=wp.vec3, device=device),
            shape_type=wp.array(shape_type, dtype=wp.int32, device=device),
            half_extents=wp.array(half_extents, dtype=wp.vec3, device=device),
            restitution=wp.array(restitution, dtype=wp.float32, device=device),
            friction=wp.array(friction, dtype=wp.float32, device=device),
            names=names,
            colors=colors,
            initial_pos=pos.copy(),
            initial_quat=quat.copy(),
            initial_lin_vel=lin_vel.copy(),
            initial_ang_vel=ang_vel.copy(),
            contacts=contacts,
        )
