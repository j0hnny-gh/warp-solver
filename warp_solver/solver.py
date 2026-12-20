from __future__ import annotations

from dataclasses import dataclass
import warp as wp

from .scene import SHAPE_BOX, SHAPE_SPHERE, SceneState

EPS = 1.0e-6


@wp.struct
class Poly8:
    """Fixed-capacity polygon (up to 8 vertices) for register-friendly clipping."""

    count: wp.int32
    v0: wp.vec3
    v1: wp.vec3
    v2: wp.vec3
    v3: wp.vec3
    v4: wp.vec3
    v5: wp.vec3
    v6: wp.vec3
    v7: wp.vec3


@wp.func
def poly8_get(p: Poly8, idx: wp.int32) -> wp.vec3:
    if idx == 0:
        return p.v0
    if idx == 1:
        return p.v1
    if idx == 2:
        return p.v2
    if idx == 3:
        return p.v3
    if idx == 4:
        return p.v4
    if idx == 5:
        return p.v5
    if idx == 6:
        return p.v6
    return p.v7


@wp.func
def poly8_set(p: Poly8, idx: wp.int32, v: wp.vec3) -> Poly8:
    if idx == 0:
        p.v0 = v
    elif idx == 1:
        p.v1 = v
    elif idx == 2:
        p.v2 = v
    elif idx == 3:
        p.v3 = v
    elif idx == 4:
        p.v4 = v
    elif idx == 5:
        p.v5 = v
    elif idx == 6:
        p.v6 = v
    else:
        p.v7 = v
    return p


@wp.func
def clip_poly_against_plane(
    poly: Poly8,
    plane_normal: wp.vec3,
    plane_offset: wp.float32,
) -> Poly8:
    """Clip a convex polygon to the half-space dot(plane_normal, v) <= plane_offset."""
    out = Poly8()
    out.count = 0
    if poly.count == 0:
        return out

    prev = poly8_get(poly, poly.count - 1)
    prev_dist = wp.dot(plane_normal, prev) - plane_offset

    for i in range(poly.count):
        curr = poly8_get(poly, i)
        curr_dist = wp.dot(plane_normal, curr) - plane_offset

        prev_in = prev_dist <= 0.0
        curr_in = curr_dist <= 0.0

        if curr_in:
            if not prev_in:
                denom = prev_dist - curr_dist
                t = wp.float32(0.0)
                if wp.abs(denom) > 1.0e-7:
                    t = wp.clamp(prev_dist / denom, 0.0, 1.0)
                inter = prev + (curr - prev) * t
                if out.count < 8:
                    out = poly8_set(out, out.count, inter)
                    out.count = out.count + 1
            if out.count < 8:
                out = poly8_set(out, out.count, curr)
                out.count = out.count + 1
        elif prev_in:
            denom = prev_dist - curr_dist
            t = wp.float32(0.0)
            if wp.abs(denom) > 1.0e-7:
                t = wp.clamp(prev_dist / denom, 0.0, 1.0)
            inter = prev + (curr - prev) * t
            if out.count < 8:
                out = poly8_set(out, out.count, inter)
                out.count = out.count + 1

        prev = curr
        prev_dist = curr_dist

    return out


@wp.func
def world_inv_inertia(q: wp.quat, inv_i_local: wp.vec3) -> wp.mat33:
    """Compute world-space inverse inertia tensor R * diag(inv_i_local) * R^T."""
    R = wp.quat_to_matrix(q)
    D = wp.diag(inv_i_local)
    return R * D * wp.transpose(R)


@wp.func
def box_axis(q: wp.quat, axis_idx: wp.int32) -> wp.vec3:
    if axis_idx == 0:
        return wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    if axis_idx == 1:
        return wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))
    return wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))


@wp.func
def vec3_component(v: wp.vec3, idx: wp.int32) -> wp.float32:
    if idx == 0:
        return v[0]
    if idx == 1:
        return v[1]
    return v[2]


@wp.func
def box_support_radius(
    ax0: wp.vec3,
    ax1: wp.vec3,
    ax2: wp.vec3,
    h: wp.vec3,
    axis: wp.vec3,
) -> wp.float32:
    """Projected half-extent of an OBB onto a unit (or arbitrary) axis."""
    return (
        h[0] * wp.abs(wp.dot(ax0, axis))
        + h[1] * wp.abs(wp.dot(ax1, axis))
        + h[2] * wp.abs(wp.dot(ax2, axis))
    )


@wp.func
def compute_tangent_basis(n: wp.vec3) -> wp.mat33:
    """Build two orthonormal tangent vectors perpendicular to unit normal n.

    Returns a mat33 whose columns are (t1, t2, n).
    """
    ref = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(n[0]) > 0.7:
        ref = wp.vec3(0.0, 0.0, 1.0)
    t1 = wp.normalize(wp.cross(ref, n))
    t2 = wp.normalize(wp.cross(n, t1))
    return wp.mat33(
        t1[0], t2[0], n[0],
        t1[1], t2[1], n[1],
        t1[2], t2[2], n[2],
    )


@wp.func
def emit_contact(
    count_arr: wp.array(dtype=wp.int32),
    max_contacts: wp.int32,
    body_a_arr: wp.array(dtype=wp.int32),
    body_b_arr: wp.array(dtype=wp.int32),
    point_arr: wp.array(dtype=wp.vec3),
    normal_arr: wp.array(dtype=wp.vec3),
    pen_arr: wp.array(dtype=wp.float32),
    a: wp.int32,
    b: wp.int32,
    point: wp.vec3,
    normal: wp.vec3,
    pen: wp.float32,
):
    idx = wp.atomic_add(count_arr, 0, 1)
    if idx < max_contacts:
        body_a_arr[idx] = a
        body_b_arr[idx] = b
        point_arr[idx] = point
        normal_arr[idx] = normal
        pen_arr[idx] = pen


@wp.func
def decode_pair(pair_idx: wp.int32, n: wp.int32) -> wp.vec2i:
    """Map linear upper-triangular index k in [0, n*(n-1)/2) to (i, j) with 0 <= i < j < n."""
    nf = wp.float64(n)
    kf = wp.float64(pair_idx)
    b = wp.float64(2.0) * nf - wp.float64(1.0)
    disc = b * b - wp.float64(8.0) * kf
    i = wp.int32(wp.floor((b - wp.sqrt(wp.max(disc, wp.float64(0.0)))) * wp.float64(0.5)))
    # Guard against floating-point rounding boundary errors
    row_start = i * n - (i * (i + 1)) // 2
    while i > 0 and row_start > pair_idx:
        i = i - 1
        row_start = i * n - (i * (i + 1)) // 2
    row_len = n - 1 - i
    while i < n - 1 and pair_idx >= row_start + row_len:
        i = i + 1
        row_start = i * n - (i * (i + 1)) // 2
        row_len = n - 1 - i
    j = i + 1 + (pair_idx - row_start)
    return wp.vec2i(i, j)


@wp.func
def closest_points_segments(
    p1: wp.vec3,
    q1: wp.vec3,
    p2: wp.vec3,
    q2: wp.vec3,
) -> wp.vec3:
    """Return the midpoint of the closest points between segments [p1, q1] and [p2, q2]."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = wp.dot(d1, d1)
    e = wp.dot(d2, d2)
    f = wp.dot(d2, r)

    s = wp.float32(0.0)
    t = wp.float32(0.0)

    if a <= 1.0e-8 and e <= 1.0e-8:
        return (p1 + p2) * 0.5

    if a <= 1.0e-8:
        s = 0.0
        t = wp.clamp(f / e, 0.0, 1.0)
    else:
        c = wp.dot(d1, r)
        if e <= 1.0e-8:
            t = 0.0
            s = wp.clamp(-c / a, 0.0, 1.0)
        else:
            b = wp.dot(d1, d2)
            denom = a * e - b * b
            if denom > 1.0e-8:
                s = wp.clamp((b * f - c * e) / denom, 0.0, 1.0)
            else:
                s = 0.5
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = wp.clamp(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t = 1.0
                s = wp.clamp((b - c) / a, 0.0, 1.0)

    c1 = p1 + d1 * s
    c2 = p2 + d2 * t
    return (c1 + c2) * 0.5


@wp.func
def box_face_quad(
    pos: wp.vec3,
    ax0: wp.vec3,
    ax1: wp.vec3,
    ax2: wp.vec3,
    h: wp.vec3,
    face_axis: wp.int32,
    face_sign: wp.float32,
) -> Poly8:
    """Build the 4 world-space corner vertices of a box face (CCW when viewed from outside)."""
    u_idx = (face_axis + 1) % 3
    v_idx = (face_axis + 2) % 3

    n_ax = ax0
    if face_axis == 1:
        n_ax = ax1
    elif face_axis == 2:
        n_ax = ax2

    u_ax = ax0
    if u_idx == 1:
        u_ax = ax1
    elif u_idx == 2:
        u_ax = ax2

    v_ax = ax0
    if v_idx == 1:
        v_ax = ax1
    elif v_idx == 2:
        v_ax = ax2

    hn = vec3_component(h, face_axis)
    hu = vec3_component(h, u_idx)
    hv = vec3_component(h, v_idx)

    center = pos + n_ax * (face_sign * hn)
    p = Poly8()
    p.count = 4
    p.v0 = center - u_ax * hu - v_ax * hv
    p.v1 = center + u_ax * hu - v_ax * hv
    p.v2 = center + u_ax * hu + v_ax * hv
    p.v3 = center - u_ax * hu + v_ax * hv
    return p


@wp.func
def emit_box_box_contacts(
    idx_a: wp.int32,
    idx_b: wp.int32,
    pos_a: wp.vec3,
    quat_a: wp.quat,
    ha: wp.vec3,
    pos_b: wp.vec3,
    quat_b: wp.quat,
    hb: wp.vec3,
    count_arr: wp.array(dtype=wp.int32),
    max_contacts: wp.int32,
    body_a_arr: wp.array(dtype=wp.int32),
    body_b_arr: wp.array(dtype=wp.int32),
    point_arr: wp.array(dtype=wp.vec3),
    normal_arr: wp.array(dtype=wp.vec3),
    pen_arr: wp.array(dtype=wp.float32),
):
    """OBB vs OBB Separating Axis Theorem (SAT) with face-clipping manifold."""
    a0 = wp.quat_rotate(quat_a, wp.vec3(1.0, 0.0, 0.0))
    a1 = wp.quat_rotate(quat_a, wp.vec3(0.0, 1.0, 0.0))
    a2 = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))

    b0 = wp.quat_rotate(quat_b, wp.vec3(1.0, 0.0, 0.0))
    b1 = wp.quat_rotate(quat_b, wp.vec3(0.0, 1.0, 0.0))
    b2 = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))

    d = pos_b - pos_a

    best_overlap = wp.float32(1.0e30)
    best_axis = wp.vec3(0.0, 1.0, 0.0)
    best_code = wp.int32(-1)  # 0..2: face A, 3..5: face B, 6..14: edge A x edge B

    # 1. Test face normals of A
    for i in range(3):
        axis = a0
        if i == 1:
            axis = a1
        elif i == 2:
            axis = a2
        ra = vec3_component(ha, i)
        rb = box_support_radius(b0, b1, b2, hb, axis)
        dist = wp.abs(wp.dot(d, axis))
        overlap = ra + rb - dist
        if overlap < 0.0:
            return
        if overlap < best_overlap:
            best_overlap = overlap
            best_axis = axis
            best_code = i

    # 2. Test face normals of B (slight bias avoids frame-to-frame flipping)
    face_b_bias = wp.float32(0.99)
    for j in range(3):
        axis = b0
        if j == 1:
            axis = b1
        elif j == 2:
            axis = b2
        ra = box_support_radius(a0, a1, a2, ha, axis)
        rb = vec3_component(hb, j)
        dist = wp.abs(wp.dot(d, axis))
        overlap = ra + rb - dist
        if overlap < 0.0:
            return
        if overlap < best_overlap * face_b_bias:
            best_overlap = overlap
            best_axis = axis
            best_code = 3 + j

    # 3. Test 9 edge-edge cross axes (prefer face contacts when overlap is close)
    edge_bias = wp.float32(0.95)
    for i in range(3):
        ai = a0
        if i == 1:
            ai = a1
        elif i == 2:
            ai = a2
        for j in range(3):
            bj = b0
            if j == 1:
                bj = b1
            elif j == 2:
                bj = b2
            cross_ax = wp.cross(ai, bj)
            length = wp.length(cross_ax)
            if length < 1.0e-3:
                continue
            axis = cross_ax / length
            ra = box_support_radius(a0, a1, a2, ha, axis)
            rb = box_support_radius(b0, b1, b2, hb, axis)
            dist = wp.abs(wp.dot(d, axis))
            overlap = ra + rb - dist
            if overlap < 0.0:
                return
            if overlap < best_overlap * edge_bias - 1.0e-3:
                best_overlap = overlap
                best_axis = axis
                best_code = 6 + i * 3 + j

    if best_code < 0:
        return

    # Orient separating normal from A toward B
    if wp.dot(best_axis, d) < 0.0:
        best_axis = -best_axis

    # Edge-edge contact
    if best_code >= 6:
        edge_idx = best_code - 6
        ea = edge_idx // 3
        eb = edge_idx % 3

        # Support point on A along +best_axis
        pa = pos_a
        if ea != 0:
            s = wp.float32(1.0) if wp.dot(a0, best_axis) >= 0.0 else wp.float32(-1.0)
            pa = pa + a0 * (s * ha[0])
        if ea != 1:
            s = wp.float32(1.0) if wp.dot(a1, best_axis) >= 0.0 else wp.float32(-1.0)
            pa = pa + a1 * (s * ha[1])
        if ea != 2:
            s = wp.float32(1.0) if wp.dot(a2, best_axis) >= 0.0 else wp.float32(-1.0)
            pa = pa + a2 * (s * ha[2])

        dir_a = a0
        len_a = ha[0]
        if ea == 1:
            dir_a = a1
            len_a = ha[1]
        elif ea == 2:
            dir_a = a2
            len_a = ha[2]

        # Support point on B along -best_axis
        pb = pos_b
        if eb != 0:
            s = wp.float32(1.0) if wp.dot(b0, -best_axis) >= 0.0 else wp.float32(-1.0)
            pb = pb + b0 * (s * hb[0])
        if eb != 1:
            s = wp.float32(1.0) if wp.dot(b1, -best_axis) >= 0.0 else wp.float32(-1.0)
            pb = pb + b1 * (s * hb[1])
        if eb != 2:
            s = wp.float32(1.0) if wp.dot(b2, -best_axis) >= 0.0 else wp.float32(-1.0)
            pb = pb + b2 * (s * hb[2])

        dir_b = b0
        len_b = hb[0]
        if eb == 1:
            dir_b = b1
            len_b = hb[1]
        elif eb == 2:
            dir_b = b2
            len_b = hb[2]

        pt = closest_points_segments(
            pa - dir_a * len_a,
            pa + dir_a * len_a,
            pb - dir_b * len_b,
            pb + dir_b * len_b,
        )
        emit_contact(
            count_arr, max_contacts, body_a_arr, body_b_arr, point_arr, normal_arr, pen_arr,
            idx_a, idx_b, pt, best_axis, best_overlap,
        )
        return

    # Face-face contact: pick reference & incident box
    ref_is_a = best_code < 3
    ref_axis_idx = best_code if ref_is_a else (best_code - 3)

    if ref_is_a:
        ref_pos = pos_a
        ref_0, ref_1, ref_2 = a0, a1, a2
        ref_h = ha
        inc_pos = pos_b
        inc_0, inc_1, inc_2 = b0, b1, b2
        inc_h = hb
        ref_n = best_axis  # points outward from A toward B
    else:
        ref_pos = pos_b
        ref_0, ref_1, ref_2 = b0, b1, b2
        ref_h = hb
        inc_pos = pos_a
        inc_0, inc_1, inc_2 = a0, a1, a2
        inc_h = ha
        ref_n = -best_axis  # points outward from B toward A

    # Find incident face most anti-parallel to ref_n
    inc_face_axis = wp.int32(0)
    inc_face_sign = wp.float32(1.0)
    min_dot = wp.float32(1.0e30)
    for k in range(3):
        ax = inc_0
        if k == 1:
            ax = inc_1
        elif k == 2:
            ax = inc_2
        dp = wp.dot(ax, ref_n)
        if dp < min_dot:
            min_dot = dp
            inc_face_axis = k
            inc_face_sign = 1.0
        if -dp < min_dot:
            min_dot = -dp
            inc_face_axis = k
            inc_face_sign = -1.0

    poly = box_face_quad(inc_pos, inc_0, inc_1, inc_2, inc_h, inc_face_axis, inc_face_sign)

    # Clip incident quad against the 4 side planes of the reference face
    u_idx = (ref_axis_idx + 1) % 3
    v_idx = (ref_axis_idx + 2) % 3

    u_ax = ref_0
    if u_idx == 1:
        u_ax = ref_1
    elif u_idx == 2:
        u_ax = ref_2

    v_ax = ref_0
    if v_idx == 1:
        v_ax = ref_1
    elif v_idx == 2:
        v_ax = ref_2

    hu = vec3_component(ref_h, u_idx)
    hv = vec3_component(ref_h, v_idx)
    hn = vec3_component(ref_h, ref_axis_idx)

    ref_u = wp.dot(u_ax, ref_pos)
    ref_v = wp.dot(v_ax, ref_pos)

    poly = clip_poly_against_plane(poly, u_ax, ref_u + hu)
    poly = clip_poly_against_plane(poly, -u_ax, -ref_u + hu)
    poly = clip_poly_against_plane(poly, v_ax, ref_v + hv)
    poly = clip_poly_against_plane(poly, -v_ax, -ref_v + hv)

    ref_face_center = ref_pos + ref_n * hn
    emitted = wp.int32(0)
    for k in range(poly.count):
        v = poly8_get(poly, k)
        # Signed penetration behind the reference face
        pen = wp.dot(ref_n, ref_face_center - v)
        if pen >= -1.0e-4:
            clamped_pen = wp.max(pen, 0.0)
            # Project halfway back toward reference plane for cleaner torque arm
            pt = v + ref_n * (0.5 * clamped_pen)
            emit_contact(
                count_arr, max_contacts, body_a_arr, body_b_arr, point_arr, normal_arr, pen_arr,
                idx_a, idx_b, pt, best_axis, clamped_pen,
            )
            emitted = emitted + 1
            if emitted >= 4:
                break

    if emitted == 0:
        # Fallback midpoint contact (should rarely happen)
        pt = (pos_a + pos_b) * 0.5
        emit_contact(
            count_arr, max_contacts, body_a_arr, body_b_arr, point_arr, normal_arr, pen_arr,
            idx_a, idx_b, pt, best_axis, best_overlap,
        )


@wp.func
def emit_sphere_box_contacts(
    idx_sphere: wp.int32,
    idx_box: wp.int32,
    pos_s: wp.vec3,
    radius: wp.float32,
    pos_b: wp.vec3,
    quat_b: wp.quat,
    hb: wp.vec3,
    count_arr: wp.array(dtype=wp.int32),
    max_contacts: wp.int32,
    body_a_arr: wp.array(dtype=wp.int32),
    body_b_arr: wp.array(dtype=wp.int32),
    point_arr: wp.array(dtype=wp.vec3),
    normal_arr: wp.array(dtype=wp.vec3),
    pen_arr: wp.array(dtype=wp.float32),
):
    """Emit sphere-vs-OBB contact with normal pointing from box (A) to sphere (B)."""
    p_local = wp.quat_rotate_inv(quat_b, pos_s - pos_b)
    closest = wp.vec3(
        wp.clamp(p_local[0], -hb[0], hb[0]),
        wp.clamp(p_local[1], -hb[1], hb[1]),
        wp.clamp(p_local[2], -hb[2], hb[2]),
    )
    delta = p_local - closest
    dist_sq = wp.dot(delta, delta)

    if dist_sq > 1.0e-12:
        if dist_sq >= radius * radius:
            return
        dist = wp.sqrt(dist_sq)
        n_local = delta / dist
        pen = radius - dist
        pt_local = closest
    else:
        # Sphere center is inside box: push out along nearest face
        dx = hb[0] - wp.abs(p_local[0])
        dy = hb[1] - wp.abs(p_local[1])
        dz = hb[2] - wp.abs(p_local[2])

        n_local = wp.vec3(0.0, 1.0, 0.0)
        pt_local = p_local
        pen = wp.float32(0.0)

        if dx <= dy and dx <= dz:
            s = wp.float32(1.0) if p_local[0] >= 0.0 else wp.float32(-1.0)
            n_local = wp.vec3(s, 0.0, 0.0)
            pt_local = wp.vec3(s * hb[0], p_local[1], p_local[2])
            pen = dx + radius
        elif dy <= dz:
            s = wp.float32(1.0) if p_local[1] >= 0.0 else wp.float32(-1.0)
            n_local = wp.vec3(0.0, s, 0.0)
            pt_local = wp.vec3(p_local[0], s * hb[1], p_local[2])
            pen = dy + radius
        else:
            s = wp.float32(1.0) if p_local[2] >= 0.0 else wp.float32(-1.0)
            n_local = wp.vec3(0.0, 0.0, s)
            pt_local = wp.vec3(p_local[0], p_local[1], s * hb[2])
            pen = dz + radius

    n_world = wp.quat_rotate(quat_b, n_local)
    pt_world = pos_b + wp.quat_rotate(quat_b, pt_local)
    emit_contact(
        count_arr, max_contacts, body_a_arr, body_b_arr, point_arr, normal_arr, pen_arr,
        idx_box, idx_sphere, pt_world, n_world, pen,
    )


@wp.kernel
def integrate_velocities_kernel(
    lin_vel: wp.array(dtype=wp.vec3),
    ang_vel: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    gravity: wp.vec3,
    lin_damp_factor: wp.float32,
    ang_damp_factor: wp.float32,
    dt: wp.float32,
):
    tid = wp.tid()
    if inv_mass[tid] <= 0.0:
        return
    v = (lin_vel[tid] + gravity * dt) * lin_damp_factor
    w = ang_vel[tid] * ang_damp_factor
    lin_vel[tid] = v
    ang_vel[tid] = w


@wp.kernel
def detect_plane_contacts_kernel(
    pos: wp.array(dtype=wp.vec3),
    quat: wp.array(dtype=wp.quat),
    inv_mass: wp.array(dtype=wp.float32),
    shape_type: wp.array(dtype=wp.int32),
    half_extents: wp.array(dtype=wp.vec3),
    ground_y: wp.float32,
    count_arr: wp.array(dtype=wp.int32),
    max_contacts: wp.int32,
    body_a_arr: wp.array(dtype=wp.int32),
    body_b_arr: wp.array(dtype=wp.int32),
    point_arr: wp.array(dtype=wp.vec3),
    normal_arr: wp.array(dtype=wp.vec3),
    pen_arr: wp.array(dtype=wp.float32),
):
    tid = wp.tid()
    if inv_mass[tid] <= 0.0:
        return

    p = pos[tid]
    q = quat[tid]
    h = half_extents[tid]
    stype = shape_type[tid]
    n_up = wp.vec3(0.0, 1.0, 0.0)

    if stype == SHAPE_SPHERE:
        r = h[0]
        pen = ground_y - (p[1] - r)
        if pen >= 0.0:
            pt = wp.vec3(p[0], ground_y, p[2])
            emit_contact(
                count_arr, max_contacts, body_a_arr, body_b_arr, point_arr, normal_arr, pen_arr,
                -1, tid, pt, n_up, pen,
            )
    elif stype == SHAPE_BOX:
        for sx in range(2):
            cx = h[0] if sx == 1 else -h[0]
            for sy in range(2):
                cy = h[1] if sy == 1 else -h[1]
                for sz in range(2):
                    cz = h[2] if sz == 1 else -h[2]
                    corner_w = p + wp.quat_rotate(q, wp.vec3(cx, cy, cz))
                    pen = ground_y - corner_w[1]
                    if pen >= 0.0:
                        pt = wp.vec3(corner_w[0], ground_y, corner_w[2])
                        emit_contact(
                            count_arr, max_contacts, body_a_arr, body_b_arr, point_arr, normal_arr, pen_arr,
                            -1, tid, pt, n_up, pen,
                        )


@wp.kernel
def detect_pair_contacts_kernel(
    num_bodies: wp.int32,
    pos: wp.array(dtype=wp.vec3),
    quat: wp.array(dtype=wp.quat),
    inv_mass: wp.array(dtype=wp.float32),
    shape_type: wp.array(dtype=wp.int32),
    half_extents: wp.array(dtype=wp.vec3),
    count_arr: wp.array(dtype=wp.int32),
    max_contacts: wp.int32,
    body_a_arr: wp.array(dtype=wp.int32),
    body_b_arr: wp.array(dtype=wp.int32),
    point_arr: wp.array(dtype=wp.vec3),
    normal_arr: wp.array(dtype=wp.vec3),
    pen_arr: wp.array(dtype=wp.float32),
):
    pair_idx = wp.tid()
    ij = decode_pair(pair_idx, num_bodies)
    i = ij[0]
    j = ij[1]

    if inv_mass[i] <= 0.0 and inv_mass[j] <= 0.0:
        return

    pa = pos[i]
    pb = pos[j]
    ha = half_extents[i]
    hb = half_extents[j]
    ta = shape_type[i]
    tb = shape_type[j]

    # Bounding-sphere broadphase reject
    ra_bound = ha[0] if ta == SHAPE_SPHERE else wp.length(ha)
    rb_bound = hb[0] if tb == SHAPE_SPHERE else wp.length(hb)
    diff = pb - pa
    r_sum = ra_bound + rb_bound
    if wp.dot(diff, diff) > r_sum * r_sum:
        return

    if ta == SHAPE_SPHERE and tb == SHAPE_SPHERE:
        dist = wp.length(diff)
        pen = (ha[0] + hb[0]) - dist
        if pen >= 0.0:
            n = wp.vec3(0.0, 1.0, 0.0)
            if dist > EPS:
                n = diff / dist
            pt = pa + n * (ha[0] - 0.5 * pen)
            emit_contact(
                count_arr, max_contacts, body_a_arr, body_b_arr, point_arr, normal_arr, pen_arr,
                i, j, pt, n, pen,
            )
    elif ta == SHAPE_SPHERE and tb == SHAPE_BOX:
        emit_sphere_box_contacts(
            i, j, pa, ha[0], pb, quat[j], hb,
            count_arr, max_contacts, body_a_arr, body_b_arr, point_arr, normal_arr, pen_arr,
        )
    elif ta == SHAPE_BOX and tb == SHAPE_SPHERE:
        emit_sphere_box_contacts(
            j, i, pb, hb[0], pa, quat[i], ha,
            count_arr, max_contacts, body_a_arr, body_b_arr, point_arr, normal_arr, pen_arr,
        )
    elif ta == SHAPE_BOX and tb == SHAPE_BOX:
        emit_box_box_contacts(
            i, j, pa, quat[i], ha, pb, quat[j], hb,
            count_arr, max_contacts, body_a_arr, body_b_arr, point_arr, normal_arr, pen_arr,
        )


@wp.kernel
def solve_velocities_pgs_kernel(
    pos: wp.array(dtype=wp.vec3),
    quat: wp.array(dtype=wp.quat),
    lin_vel: wp.array(dtype=wp.vec3),
    ang_vel: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    inv_inertia_local: wp.array(dtype=wp.vec3),
    restitution: wp.array(dtype=wp.float32),
    friction: wp.array(dtype=wp.float32),
    ground_restitution: wp.float32,
    ground_friction: wp.float32,
    count_arr: wp.array(dtype=wp.int32),
    max_contacts: wp.int32,
    body_a_arr: wp.array(dtype=wp.int32),
    body_b_arr: wp.array(dtype=wp.int32),
    point_arr: wp.array(dtype=wp.vec3),
    normal_arr: wp.array(dtype=wp.vec3),
    bias_arr: wp.array(dtype=wp.float32),
    jn_accum: wp.array(dtype=wp.float32),
    jt1_accum: wp.array(dtype=wp.float32),
    jt2_accum: wp.array(dtype=wp.float32),
    velocity_iterations: wp.int32,
    restitution_threshold: wp.float32,
):
    """Sequential Impulse / Projected Gauss-Seidel (PGS) velocity constraint solver.

    Runs on a single thread (dim=1) for deterministic, race-free Gauss-Seidel convergence.
    """
    n_contacts = wp.min(count_arr[0], max_contacts)
    if n_contacts <= 0:
        return

    # Reset accumulated impulses and compute constant restitution target bias once
    # from the pre-solve relative normal velocity so iterations converge to +e*|vn0|
    # instead of clamping bounce back to 0.
    for c in range(n_contacts):
        jn_accum[c] = 0.0
        jt1_accum[c] = 0.0
        jt2_accum[c] = 0.0

        a = body_a_arr[c]
        b = body_b_arr[c]
        pt = point_arr[c]
        n = normal_arr[c]

        va = wp.vec3(0.0, 0.0, 0.0)
        wa = wp.vec3(0.0, 0.0, 0.0)
        ra = wp.vec3(0.0, 0.0, 0.0)
        ea = ground_restitution
        if a >= 0:
            va = lin_vel[a]
            wa = ang_vel[a]
            ra = pt - pos[a]
            ea = restitution[a]

        vb = lin_vel[b]
        wb = ang_vel[b]
        rb = pt - pos[b]
        eb = restitution[b]

        rel_v = (vb + wp.cross(wb, rb)) - (va + wp.cross(wa, ra))
        vn0 = wp.dot(rel_v, n)
        e = wp.max(ea, eb)
        if vn0 < -restitution_threshold:
            bias_arr[c] = -e * vn0
        else:
            bias_arr[c] = 0.0

    for _it in range(velocity_iterations):
        for c in range(n_contacts):
            a = body_a_arr[c]
            b = body_b_arr[c]
            pt = point_arr[c]
            n = normal_arr[c]

            inv_ma = wp.float32(0.0)
            va = wp.vec3(0.0, 0.0, 0.0)
            wa = wp.vec3(0.0, 0.0, 0.0)
            ra = wp.vec3(0.0, 0.0, 0.0)
            inv_ia = wp.mat33(0.0)
            fa = ground_friction

            if a >= 0:
                inv_ma = inv_mass[a]
                va = lin_vel[a]
                wa = ang_vel[a]
                ra = pt - pos[a]
                if inv_ma > 0.0:
                    inv_ia = world_inv_inertia(quat[a], inv_inertia_local[a])
                fa = friction[a]

            inv_mb = inv_mass[b]
            vb = lin_vel[b]
            wb = ang_vel[b]
            rb = pt - pos[b]
            inv_ib = wp.mat33(0.0)
            if inv_mb > 0.0:
                inv_ib = world_inv_inertia(quat[b], inv_inertia_local[b])
            fb = friction[b]

            if inv_ma + inv_mb <= 0.0:
                continue

            mu = wp.sqrt(wp.max(fa * fb, 0.0))

            # Relative velocity at contact point (B relative to A)
            rel_v = (vb + wp.cross(wb, rb)) - (va + wp.cross(wa, ra))
            vn = wp.dot(rel_v, n)

            # Effective mass along normal
            ra_cn = wp.cross(ra, n)
            rb_cn = wp.cross(rb, n)
            kn = (
                inv_ma
                + inv_mb
                + wp.dot(wp.cross(inv_ia * ra_cn, ra), n)
                + wp.dot(wp.cross(inv_ib * rb_cn, rb), n)
            )
            if kn <= 1.0e-8:
                continue

            djn = -(vn - bias_arr[c]) / kn
            old_jn = jn_accum[c]
            new_jn = wp.max(old_jn + djn, 0.0)
            djn = new_jn - old_jn
            jn_accum[c] = new_jn

            impulse_n = n * djn
            if a >= 0 and inv_ma > 0.0:
                va = va - impulse_n * inv_ma
                wa = wa - inv_ia * wp.cross(ra, impulse_n)
            if inv_mb > 0.0:
                vb = vb + impulse_n * inv_mb
                wb = wb + inv_ib * wp.cross(rb, impulse_n)

            # Isotropic 2D Coulomb friction disk on orthonormal tangent plane (t1, t2)
            basis = compute_tangent_basis(n)
            t1 = wp.vec3(basis[0, 0], basis[1, 0], basis[2, 0])
            t2 = wp.vec3(basis[0, 1], basis[1, 1], basis[2, 1])

            rel_v = (vb + wp.cross(wb, rb)) - (va + wp.cross(wa, ra))
            vt1 = wp.dot(rel_v, t1)
            vt2 = wp.dot(rel_v, t2)

            ra_ct1 = wp.cross(ra, t1)
            rb_ct1 = wp.cross(rb, t1)
            kt1 = (
                inv_ma
                + inv_mb
                + wp.dot(wp.cross(inv_ia * ra_ct1, ra), t1)
                + wp.dot(wp.cross(inv_ib * rb_ct1, rb), t1)
            )

            ra_ct2 = wp.cross(ra, t2)
            rb_ct2 = wp.cross(rb, t2)
            kt2 = (
                inv_ma
                + inv_mb
                + wp.dot(wp.cross(inv_ia * ra_ct2, ra), t2)
                + wp.dot(wp.cross(inv_ib * rb_ct2, rb), t2)
            )

            djt1 = -vt1 / kt1 if kt1 > 1.0e-8 else wp.float32(0.0)
            djt2 = -vt2 / kt2 if kt2 > 1.0e-8 else wp.float32(0.0)

            old_t1 = jt1_accum[c]
            old_t2 = jt2_accum[c]
            new_t1 = old_t1 + djt1
            new_t2 = old_t2 + djt2

            max_jt = mu * new_jn
            jt_len = wp.sqrt(new_t1 * new_t1 + new_t2 * new_t2)
            if jt_len > max_jt and jt_len > 1.0e-8:
                scale = max_jt / jt_len
                new_t1 = new_t1 * scale
                new_t2 = new_t2 * scale

            djt1 = new_t1 - old_t1
            djt2 = new_t2 - old_t2
            jt1_accum[c] = new_t1
            jt2_accum[c] = new_t2

            impulse_t = t1 * djt1 + t2 * djt2
            if a >= 0 and inv_ma > 0.0:
                va = va - impulse_t * inv_ma
                wa = wa - inv_ia * wp.cross(ra, impulse_t)
                lin_vel[a] = va
                ang_vel[a] = wa
            if inv_mb > 0.0:
                vb = vb + impulse_t * inv_mb
                wb = wb + inv_ib * wp.cross(rb, impulse_t)
                lin_vel[b] = vb
                ang_vel[b] = wb


@wp.kernel
def solve_positions_pgs_kernel(
    pos: wp.array(dtype=wp.vec3),
    quat: wp.array(dtype=wp.quat),
    inv_mass: wp.array(dtype=wp.float32),
    inv_inertia_local: wp.array(dtype=wp.vec3),
    count_arr: wp.array(dtype=wp.int32),
    max_contacts: wp.int32,
    body_a_arr: wp.array(dtype=wp.int32),
    body_b_arr: wp.array(dtype=wp.int32),
    point_arr: wp.array(dtype=wp.vec3),
    normal_arr: wp.array(dtype=wp.vec3),
    pen_arr: wp.array(dtype=wp.float32),
    slop: wp.float32,
    percent: wp.float32,
    max_correction: wp.float32,
):
    """Nonlinear positional correction (prevents sinking without injecting bounce energy)."""
    n_contacts = wp.min(count_arr[0], max_contacts)
    if n_contacts <= 0:
        return

    for c in range(n_contacts):
        pen = pen_arr[c]
        if pen <= slop:
            continue

        a = body_a_arr[c]
        b = body_b_arr[c]
        n = normal_arr[c]

        inv_ma = wp.float32(0.0)
        if a >= 0:
            inv_ma = inv_mass[a]
        inv_mb = inv_mass[b]
        w_sum = inv_ma + inv_mb
        if w_sum <= 0.0:
            continue

        corr_mag = wp.clamp((pen - slop) * percent, 0.0, max_correction)
        corr = n * (corr_mag / w_sum)

        if a >= 0 and inv_ma > 0.0:
            pos[a] = pos[a] - corr * inv_ma
        if inv_mb > 0.0:
            pos[b] = pos[b] + corr * inv_mb


@wp.kernel
def integrate_positions_kernel(
    pos: wp.array(dtype=wp.vec3),
    quat: wp.array(dtype=wp.quat),
    lin_vel: wp.array(dtype=wp.vec3),
    ang_vel: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    dt: wp.float32,
):
    tid = wp.tid()
    if inv_mass[tid] <= 0.0:
        return

    pos[tid] = pos[tid] + lin_vel[tid] * dt

    w = ang_vel[tid]
    speed = wp.length(w)
    if speed > 1.0e-7:
        dq = wp.quat_from_axis_angle(w / speed, speed * dt)
        quat[tid] = wp.normalize(dq * quat[tid])


@dataclass
class SolverConfig:
    """Tunable parameters for the rigid body physics solver."""

    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    substeps: int = 4
    velocity_iterations: int = 20
    linear_damping: float = 0.05
    angular_damping: float = 0.12
    restitution_threshold: float = 0.8
    position_slop: float = 0.002
    position_percent: float = 0.35
    max_position_correction: float = 0.08


class RigidBodySolver:
    """Sequential Impulse / PGS rigid body solver implemented with NVIDIA Warp kernels."""

    def __init__(self, config: SolverConfig | None = None) -> None:
        self.config = config or SolverConfig()

    def step(self, state: SceneState, dt: float) -> None:
        """Advance the simulation state by dt seconds."""
        cfg = self.config
        sub_dt = dt / cfg.substeps
        gravity = wp.vec3(*cfg.gravity)
        lin_damp = float(pow(max(1.0 - cfg.linear_damping, 0.0), sub_dt))
        ang_damp = float(pow(max(1.0 - cfg.angular_damping, 0.0), sub_dt))
        num_bodies = state.num_bodies
        num_pairs = (num_bodies * (num_bodies - 1)) // 2
        contacts = state.contacts
        device = state.device

        for _ in range(cfg.substeps):
            # 1. External forces & damping
            wp.launch(
                integrate_velocities_kernel,
                dim=num_bodies,
                inputs=[
                    state.lin_vel,
                    state.ang_vel,
                    state.inv_mass,
                    gravity,
                    lin_damp,
                    ang_damp,
                    sub_dt,
                ],
                device=device,
            )

            # 2. Collision detection
            contacts.count.zero_()

            if state.ground_y is not None:
                wp.launch(
                    detect_plane_contacts_kernel,
                    dim=num_bodies,
                    inputs=[
                        state.pos,
                        state.quat,
                        state.inv_mass,
                        state.shape_type,
                        state.half_extents,
                        float(state.ground_y),
                        contacts.count,
                        contacts.max_contacts,
                        contacts.body_a,
                        contacts.body_b,
                        contacts.point,
                        contacts.normal,
                        contacts.penetration,
                    ],
                    device=device,
                )

            if num_pairs > 0:
                wp.launch(
                    detect_pair_contacts_kernel,
                    dim=num_pairs,
                    inputs=[
                        num_bodies,
                        state.pos,
                        state.quat,
                        state.inv_mass,
                        state.shape_type,
                        state.half_extents,
                        contacts.count,
                        contacts.max_contacts,
                        contacts.body_a,
                        contacts.body_b,
                        contacts.point,
                        contacts.normal,
                        contacts.penetration,
                    ],
                    device=device,
                )

            # 3. Sequential impulse velocity solver (PGS with isotropic Coulomb friction)
            wp.launch(
                solve_velocities_pgs_kernel,
                dim=1,
                inputs=[
                    state.pos,
                    state.quat,
                    state.lin_vel,
                    state.ang_vel,
                    state.inv_mass,
                    state.inv_inertia_local,
                    state.restitution,
                    state.friction,
                    float(state.ground_restitution),
                    float(state.ground_friction),
                    contacts.count,
                    contacts.max_contacts,
                    contacts.body_a,
                    contacts.body_b,
                    contacts.point,
                    contacts.normal,
                    contacts.bias,
                    contacts.jn_accum,
                    contacts.jt1_accum,
                    contacts.jt2_accum,
                    cfg.velocity_iterations,
                    cfg.restitution_threshold,
                ],
                device=device,
            )

            # 4. Integrate poses
            wp.launch(
                integrate_positions_kernel,
                dim=num_bodies,
                inputs=[
                    state.pos,
                    state.quat,
                    state.lin_vel,
                    state.ang_vel,
                    state.inv_mass,
                    sub_dt,
                ],
                device=device,
            )

            # 5. Nonlinear positional correction to prevent sinking without adding energy
            wp.launch(
                solve_positions_pgs_kernel,
                dim=1,
                inputs=[
                    state.pos,
                    state.quat,
                    state.inv_mass,
                    state.inv_inertia_local,
                    contacts.count,
                    contacts.max_contacts,
                    contacts.body_a,
                    contacts.body_b,
                    contacts.point,
                    contacts.normal,
                    contacts.penetration,
                    cfg.position_slop,
                    cfg.position_percent,
                    cfg.max_position_correction,
                ],
                device=device,
            )
