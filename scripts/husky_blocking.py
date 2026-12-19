"""
Phase 2: Primary Blocking & Silhouette Verification for 103_PU Husky Mascot.

Coordinate Convention:
- Built in native Blender Z-up (+Z up, -Y forward toward camera, +X viewer's right / character's left)
  so Blender imports (`source_suit_cc0.glb`) and `io_scene_gltf2` (`export_yup=True`) convert
  1:1 to glTF Y-up (+Y up, +Z forward, +X right).
- Helper `to_blender(x, y_up, z_fwd)` converts canonical glTF Y-up coordinates into Blender Z-up `(x, -z_fwd, y_up)`.
- `SPECS["Y_NECK"] = 0.48` corresponds to `(0.0, 0.0, 0.48)` in Blender Z-up and `(0.0, 0.48, 0.0)` in glTF Y-up.

Standalone CLI test:
  "D:/Funtional Apps/Blender/blender.exe" -b -P scripts/husky_blocking.py -- --render-dir <output_dir>
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import math
from pathlib import Path
from typing import Dict, Tuple

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector


# ============================================================================
# SHARED PROPORTION & INTERFACE SPECS (canonical glTF Y-up metrics)
# ============================================================================

SPECS: Dict[str, object] = {
    "BLENDER_UP": "Z",
    "GLTF_UP": "Y",
    "Y_NECK": 0.48,
    "TOTAL_HEIGHT": 2.22,
    "FEET_Y": -1.14,
    "EAR_TIP_Y": 1.08,
    "HEAD_CRANIUM_CENTER": (0.0, 0.70, 0.00),  # (X, Y_up, Z_fwd)
    "HEAD_DIMS": {
        "cranium_width": 0.402,      # Compact plush lower cheeks matching avatar.jpg (<= 0.440)
        "temple_width": 0.326,       # Broad plush forehead/temples (no narrow bowling-pin dome)
        "cranium_height": 0.422,     # Full sturdy chin-to-crown height (H/W ~ 0.92, not squashed UFO)
        "cranium_depth": 0.336,      # Z_fwd occiput (-0.152) to brow overhang (+0.184)
        "total_head_depth": 0.484,   # Z_fwd occiput (-0.152) to nose tip (+0.332) -> Z/X ~ 1.18
        "occiput_z": -0.152,
        "brow_z": 0.184,
        "chin_y": 0.520,
        "crown_y": 0.902,
    },
    "MUZZLE_DIMS": {
        "muzzle_length": 0.148,      # brow_z (+0.184) to nose tip (+0.332) -> ratio 0.440 in [0.40, 0.55]
        "muzzle_base_width": 0.244,  # Broad plush Husky muzzle base
        "muzzle_tip_width": 0.164,   # Full blunt-fronted Husky snout (no pointy anteater/fox beak)
        "muzzle_height": 0.194,      # Deep vertical muzzle + plump whisker pillows & rounded chin
        "nasal_stop_deg": 19.0,
        "bridge_y": 0.706,
        "nose_tip_y": 0.666,         # Seated cleanly below bridge so HeadFace NEVER pokes through nose
        "nose_tip_z": 0.332,
        "nose_seat_z": 0.304,        # Snug in recessed muzzle pocket with zero air gap
        "whisker_pad_x": 0.056,
        "whisker_pad_sigma": 0.052,
        "mouth_y_rel": 0.128,        # Crisp inverted-V (︵) grumpy peak under philtrum
        "mouth_curve_k": 9.0,
        "mouth_slope_v": 0.42,
    },
    "EAR_DIMS": {
        "ear_height": 0.174,         # Stocky plush Husky triangles matching avatar.jpg
        "ear_base_width": 0.156,
        "ear_depth": 0.094,
        "cant_outward_deg": 9.0,
        "tilt_forward_deg": 5.0,
        "seat_x": 0.104,
        "seat_y": 0.844,             # Broadly integrated onto sturdy plush upper cranium
        "seat_z": -0.012,
        "pinna_recess_ratio": 0.36,
    },
    "EYE_DIMS": {
        "eye_x": 0.070,              # Balanced stoic gaze matching avatar.jpg
        "eye_y": 0.742,              # Y_NECK + 0.262
        "eye_z": 0.146,              # Deep-set orbital floor <= 0.115, brow overhang >= 0.194
        "eyeball_radius": 0.032,
        "cornea_radius": 0.034,
        "cornea_apex_radius": 0.0360,
        "lid_inner_radius": 0.0376,
        "yaw_deg": 0.0,
        "aperture_tilt_deg": -7.5,   # Straight inward-downward furrowed brow slope matching avatar.jpg
        "orbital_recess": 0.076,
        "brow_overhang_z": 0.194,
    },
    "NECK_DIMS": {
        "radius_x": 0.088,           # Slim inner neck plug <= 0.095 up to y_rel = +0.038
        "radius_z": 0.087,           # Slim inner neck plug <= 0.094 up to y_rel = +0.038
        "radius_x_bot": 0.085,
        "radius_z_bot": 0.084,
        "col_top_y_rel": 0.038,
        "collar_radius_x": 0.112,    # Snug flush shirt collar stand inside jacket collar
        "collar_radius_z": 0.110,
        "collar_outer_rx": 0.118,    # Jacket collar inner seat wrapping outside shirt collar
        "collar_outer_rz": 0.115,
        "mid_y_rel": 0.068,          # Smooth diagonal throat/ruff flare above collar clearance zone
        "mid_rx": 0.130,
        "mid_rz": 0.122,
        "upper_y_rel": 0.105,
        "upper_rx": 0.172,
        "upper_rz": 0.148,
        "y_bottom": 0.435,
        "y_top": 0.53,
        "center_z_fwd": 0.008,
    },
    "BODY_DIMS": {
        "SHOULDER_WIDTH": 0.585,     # W_shoulder / W_head = 0.585 / 0.402 = 1.455 in [1.35, 1.60]
        "CHEST_WIDTH": 0.43,
        "CHEST_DEPTH": 0.25,
        "WAIST_WIDTH": 0.38,         # Authentic masculine V-taper (no corset wasp-waist!)
        "WAIST_DEPTH": 0.23,
        "HIP_WIDTH": 0.405,          # Clean straight-draping blazer skirt covering hip/seat
        "HIP_DEPTH": 0.245,
        "SHOULDER_Y": 0.38,
        "WAIST_Y": 0.06,             # z_local = -0.42
        "HIP_Y": -0.24,              # z_local = -0.72 (blazer hem covering hips/seat)
        "ARM_OUTWARD_DEG": 9.0,
        "ELBOW_BEND_DEG": 10.0,
    },
}

# Convenience top-level constants
Y_NECK: float = float(SPECS["Y_NECK"])  # type: ignore[arg-type]
SHOULDER_WIDTH: float = float(SPECS["BODY_DIMS"]["SHOULDER_WIDTH"])  # type: ignore[index]
WAIST_WIDTH: float = float(SPECS["BODY_DIMS"]["WAIST_WIDTH"])  # type: ignore[index]


def to_blender(x: float, y_up: float, z_fwd: float) -> Vector:
    """Convert canonical glTF Y-up (X right, Y up, Z forward) -> Blender Z-up (X right, -Z_fwd, Y_up)."""
    return Vector((x, -z_fwd, y_up))


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _ensure_collection(name: str) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def _make_clay_material(name: str, rgba: Tuple[float, float, float, float], roughness: float = 0.65) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _create_mesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    parent: bpy.types.Object | None,
    collection: bpy.types.Collection,
    material: bpy.types.Material | None = None,
    smooth: bool = False,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    for poly in mesh.polygons:
        poly.use_smooth = smooth

    uv_layer = mesh.uv_layers.get("UVMap")
    if uv_layer is None:
        mesh.uv_layers.new(name="UVMap")

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    if material is not None:
        obj.data.materials.append(material)
    return obj


def _build_loft_rings_bmesh(
    rings: list[list[Vector]],
    cap_start: bool = True,
    cap_end: bool = True,
) -> bmesh.types.BMesh:
    """Loft a sequence of equal-length 3D rings into a clean quad manifold bmesh."""
    bm = bmesh.new()
    n_seg = len(rings[0])
    vert_rings: list[list[bmesh.types.BMVert]] = []
    for ring in rings:
        assert len(ring) == n_seg, "All loft rings must have identical vertex counts"
        vert_rings.append([bm.verts.new(p) for p in ring])

    for r_idx in range(len(vert_rings) - 1):
        r0 = vert_rings[r_idx]
        r1 = vert_rings[r_idx + 1]
        for i in range(n_seg):
            inext = (i + 1) % n_seg
            bm.faces.new((r0[i], r0[inext], r1[inext], r1[i]))

    if cap_start:
        c0 = bm.verts.new(sum(rings[0], Vector()) / float(n_seg))
        r0 = vert_rings[0]
        for i in range(n_seg):
            inext = (i + 1) % n_seg
            bm.faces.new((c0, r0[inext], r0[i]))

    if cap_end:
        c1 = bm.verts.new(sum(rings[-1], Vector()) / float(n_seg))
        r1 = vert_rings[-1]
        for i in range(n_seg):
            inext = (i + 1) % n_seg
            bm.faces.new((c1, r1[i], r1[inext]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def _make_octagonal_ring(
    cx: float,
    cy_up: float,
    cz_fwd: float,
    rx: float,
    rz_fwd: float,
    front_flat: float = 0.0,
    cheek_flare: float = 0.0,
) -> list[Vector]:
    """8-vertex planar canine skull cross-section in Blender Z-up coordinates."""
    # Angles starting from front (+Z_fwd) going counter-clockwise
    pts = []
    n = 12
    for i in range(n):
        ang = (2.0 * math.pi * i) / n
        sx = math.sin(ang)
        cz = math.cos(ang)
        # Square off planar corners slightly (superellipse p ~ 2.4) + optionally flatten front orbital plane
        x_val = math.copysign(abs(sx) ** 0.85, sx) * rx
        if abs(sx) > 0.55:
            x_val += math.copysign(cheek_flare * (abs(sx) - 0.55), sx)
        z_val = math.copysign(abs(cz) ** 0.88, cz) * rz_fwd
        if cz > 0.25 and front_flat > 0.0:
            z_val *= (1.0 - front_flat * (cz - 0.25))
        pts.append(to_blender(cx + x_val, cy_up, cz_fwd + z_val))
    return pts


def _build_block_cranium(head_parent: bpy.types.Object, col: bpy.types.Collection, mat: bpy.types.Material) -> bpy.types.Object:
    """Planar canine cranium + zygomatic cheek planes + neck column (NOT a sphere)."""
    # Local coords inside HeadGroup (origin at Y_NECK = 0.48)
    # Cross-section rings from neck bottom (Y_up_rel = -0.06 -> world 0.42) up to crown (Y_up_rel = +0.465 -> world 0.945)
    ring_specs = [
        # (y_rel, z_fwd_c, rx,    rz,    front_flat, cheek_flare)
        (-0.045,  0.005, 0.100, 0.105, 0.00, 0.000),  # Hidden inner neck column bottom
        ( 0.036,  0.005, 0.104, 0.109, 0.00, 0.000),  # Slim neck column top (full ±13.8°/±20.6° clearance)
        ( 0.055,  0.006, 0.125, 0.122, 0.04, 0.000),  # Organic lower throat flare
        ( 0.085,  0.008, 0.148, 0.140, 0.08, 0.000),  # Smooth jaw/cheek transition
        ( 0.125,  0.010, 0.200, 0.175, 0.18, 0.012),  # Widest cheek ruff & zygomatic flare (X <= 0.440)
        ( 0.205,  0.008, 0.190, 0.182, 0.24, 0.010),  # Malar / lower orbital rim
        ( 0.275,  0.006, 0.172, 0.181, 0.28, 0.000),  # Brow overhang (+0.198) / occiput (-0.175)
        ( 0.345, -0.004, 0.158, 0.168, 0.22, 0.000),  # Forehead / parietal
        ( 0.415, -0.020, 0.132, 0.140, 0.15, 0.000),  # Upper parietal ridge (ear seats)
        ( 0.458, -0.032, 0.078, 0.092, 0.10, 0.000),  # Crown plateau
    ]
    rings = [_make_octagonal_ring(0.0, y_r, z_c, rx, rz, ff, cf) for (y_r, z_c, rx, rz, ff, cf) in ring_specs]
    bm = _build_loft_rings_bmesh(rings, cap_start=True, cap_end=True)

    # Recess front orbital socket vertices slightly behind brow ridge
    for v in bm.verts:
        # In Blender Z-up local space: v.co.z is y_rel, v.co.y is -z_fwd
        if 0.225 < v.co.z < 0.295 and v.co.y < -0.10 and 0.05 < abs(v.co.x) < 0.145:
            v.co.y += 0.026  # push back (+Y in Blender = -Z_fwd)

    return _create_mesh_object("Block_HeadCranium", bm, head_parent, col, mat, smooth=False)


def _build_block_muzzle(head_parent: bpy.types.Object, col: bpy.types.Collection, mat: bpy.types.Material) -> bpy.types.Object:
    """Planar canine snout wedge with 20° nasal stop, flat bridge, tapered walls, and lower jaw."""
    # Loft along Z_fwd from face junction (+0.115) out to nose tip (+0.370) in HeadGroup local space
    # Muzzle spans Y_rel ~ +0.06 to +0.27 (world 0.54 to 0.75)
    # 8-point trapezoidal snout cross-section per Z_fwd slice
    def snout_ring(z_fwd: float, half_w_top: float, half_w_mid: float, half_w_bot: float, y_top: float, y_bot: float) -> list[Vector]:
        y_mid_up = y_top - 0.28 * (y_top - y_bot)
        y_mid_lo = y_bot + 0.24 * (y_top - y_bot)
        pts_yz = [
            (0.0, y_top),
            (half_w_top, y_top - 0.008),
            (half_w_mid, y_mid_up),
            (half_w_mid * 0.92, y_mid_lo),
            (half_w_bot, y_bot + 0.008),
            (0.0, y_bot),
            (-half_w_bot, y_bot + 0.008),
            (-half_w_mid * 0.92, y_mid_lo),
            (-half_w_mid, y_mid_up),
            (-half_w_top, y_top - 0.008),
        ]
        return [to_blender(x, y, z_fwd) for (x, y) in pts_yz]

    # Stop angle: from brow (z=0.185, y=0.285) down 20° into bridge (z=0.225, y=0.250), then gentle slope to tip (z=0.370, y=0.212)
    slices = [
        # (z_fwd, hw_top, hw_mid, hw_bot, y_top, y_bot)
        (0.115, 0.072, 0.115, 0.092, 0.282, 0.068),  # Embedded root inside cranium
        (0.198, 0.062, 0.108, 0.084, 0.272, 0.074),  # Brow / orbital plane
        (0.235, 0.048, 0.092, 0.072, 0.246, 0.082),  # 20° nasal stop dip onto flat bridge
        (0.305, 0.038, 0.078, 0.058, 0.230, 0.098),  # Mid-muzzle + deeper mandible & whisker pad breadth
        (0.345, 0.028, 0.056, 0.042, 0.218, 0.118),  # Whisker pad taper & lower jaw
        (0.365, 0.020, 0.038, 0.024, 0.205, 0.146),  # Nose rhinarium tip (Z_fwd = +0.365)
    ]
    rings = [snout_ring(*s) for s in slices]
    bm = _build_loft_rings_bmesh(rings, cap_start=True, cap_end=True)
    return _create_mesh_object("Block_Muzzle", bm, head_parent, col, mat, smooth=False)


def _build_block_ears(head_parent: bpy.types.Object, col: bpy.types.Collection, mat: bpy.types.Material) -> bpy.types.Object:
    """Triangular pointed Husky ear blocks canted 12° outward / 8° forward with concave front dish."""
    ear_d = SPECS["EAR_DIMS"]
    h = float(ear_d["ear_height"])       # type: ignore[index]
    bw = float(ear_d["ear_base_width"])  # type: ignore[index]
    dp = float(ear_d["ear_depth"])       # type: ignore[index]
    cant = math.radians(float(ear_d["cant_outward_deg"]))  # type: ignore[index]
    tilt = math.radians(float(ear_d["tilt_forward_deg"]))  # type: ignore[index]
    sx = float(ear_d["seat_x"])          # type: ignore[index]
    sy_rel = float(ear_d["seat_y"]) - Y_NECK  # type: ignore[index]
    sz = float(ear_d["seat_z"])          # type: ignore[index]

    bm_all = bmesh.new()
    for side in (-1.0, 1.0):
        # Build local ear centered at (0,0,0), Z_up from 0..h, then transform & merge
        rot = Euler((tilt, side * cant, side * math.radians(-10.0)), "XYZ").to_matrix()
        pivot = to_blender(side * sx, sy_rel, sz)

        t_vals = [0.0, 0.25, 0.58, 0.85, 1.0]
        rings_local: list[list[Vector]] = []
        n_seg = 8
        for t in t_vals:
            env = max(1.0 - (t ** 1.25), 0.05)
            rx = (bw * 0.5) * env
            ry_f = (dp * 0.5) * env
            z_loc = h * t
            ring = []
            for i in range(n_seg):
                ang = (2.0 * math.pi * i) / n_seg
                lx = math.cos(ang) * rx
                ly = -math.sin(ang) * ry_f  # -Y is front
                # Pinna concavity on front face
                if math.sin(ang) > 0.15 and 0.15 < t < 0.88:
                    ly += 0.40 * dp * env * math.sin(ang) * 0.65
                p_world = pivot + (rot @ Vector((lx, ly, z_loc)))
                ring.append(p_world)
            rings_local.append(ring)

        bm_ear = _build_loft_rings_bmesh(rings_local, cap_start=True, cap_end=True)
        # Merge into bm_all
        v_map = {}
        for v in bm_ear.verts:
            v_map[v.index] = bm_all.verts.new(v.co)
        for f in bm_ear.faces:
            bm_all.faces.new([v_map[v.index] for v in f.verts])
        bm_ear.free()

    return _create_mesh_object("Block_Ears", bm_all, head_parent, col, mat, smooth=False)


def _build_limb_tube(
    bm: bmesh.types.BMesh,
    pts_gltf: list[Tuple[float, float, float]],
    radii_xz: list[Tuple[float, float]],
    n_seg: int = 10,
) -> None:
    """Append a lofted limb segment (in world glTF coords -> Blender coords) into bm."""
    rings: list[list[Vector]] = []
    centers = [to_blender(*p) for p in pts_gltf]
    for idx, c in enumerate(centers):
        if idx == 0:
            tang = (centers[1] - centers[0]).normalized()
        elif idx == len(centers) - 1:
            tang = (centers[-1] - centers[-2]).normalized()
        else:
            tang = (centers[idx + 1] - centers[idx - 1]).normalized()
        ref = Vector((0.0, -1.0, 0.0)) if abs(tang.y) < 0.9 else Vector((1.0, 0.0, 0.0))
        right = tang.cross(ref).normalized()
        fwd = right.cross(tang).normalized()
        rx, rf = radii_xz[idx]
        ring = []
        for i in range(n_seg):
            ang = (2.0 * math.pi * i) / n_seg
            ring.append(c + right * (math.cos(ang) * rx) + fwd * (math.sin(ang) * rf))
        rings.append(ring)

    bm_tmp = _build_loft_rings_bmesh(rings, cap_start=True, cap_end=True)
    v_map = {v.index: bm.verts.new(v.co) for v in bm_tmp.verts}
    for f in bm_tmp.faces:
        bm.faces.new([v_map[v.index] for v in f.verts])
    bm_tmp.free()


def _build_block_body(body_parent: bpy.types.Object, col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> dict[str, bpy.types.Object]:
    """Build Phase 2 blocking meshes for Torso, Shoulders, Arms, Legs in BodyGroup local space."""
    bd = SPECS["BODY_DIMS"]
    w_sh = float(bd["SHOULDER_WIDTH"])  # type: ignore[index]
    w_ch = float(bd["CHEST_WIDTH"])     # type: ignore[index]
    d_ch = float(bd["CHEST_DEPTH"])     # type: ignore[index]
    w_wa = float(bd["WAIST_WIDTH"])     # type: ignore[index]
    d_wa = float(bd["WAIST_DEPTH"])     # type: ignore[index]
    w_hi = float(bd["HIP_WIDTH"])       # type: ignore[index]
    d_hi = float(bd["HIP_DEPTH"])       # type: ignore[index]

    # BodyGroup pivot is at (0, 0, Y_NECK=0.48), so world Y_up maps to local y_rel = Y_up - Y_NECK
    # 1. Block_Torso (neck collar -> chest -> waist V-taper -> hip -> blazer hem)
    torso_specs = [
        # (y_up,       rx,          rz_fwd)
        (0.49, 0.118,       0.125),        # Collar opening seat
        (0.42, 0.215,       0.135),        # Upper trapezius slope
        (0.28, w_ch * 0.5,  d_ch * 0.5),   # Chest breadth
        (0.08, 0.260,       0.128),        # Ribcage taper
        (-0.04, w_wa * 0.5, d_wa * 0.5),   # Tailored waist (0.48 wide -> W_sh/W_wa = 1.333)
        (-0.22, w_hi * 0.5, d_hi * 0.5),   # Blazer hip / hem
    ]
    rings_t = [_make_octagonal_ring(0.0, y_u - Y_NECK, 0.0, rx, rz, front_flat=0.12) for (y_u, rx, rz) in torso_specs]
    bm_torso = _build_loft_rings_bmesh(rings_t, cap_start=True, cap_end=True)
    obj_torso = _create_mesh_object("Block_Torso", bm_torso, body_parent, col, mats["torso"], smooth=False)

    # 2. Block_Shoulders (structured tailored acromion shoulder bar spanning W_shoulder = 0.64)
    sh_rings = []
    half_sh = w_sh * 0.5
    x_stations = [-half_sh, -half_sh * 0.90, -half_sh * 0.72, -half_sh * 0.38, 0.0, half_sh * 0.38, half_sh * 0.72, half_sh * 0.90, half_sh]
    for xs in x_stations:
        t = abs(xs) / half_sh
        ry_h = 0.068 * (1.0 - 0.36 * (t ** 2))
        rz_d = 0.128 * (1.0 - 0.22 * (t ** 2))
        y_c = (0.39 - 0.040 * (t ** 1.4)) - Y_NECK
        ring = []
        for i in range(10):
            ang = (2.0 * math.pi * i) / 10
            ring.append(to_blender(xs, y_c + math.sin(ang) * ry_h, math.cos(ang) * rz_d))
        sh_rings.append(ring)
    bm_sh = _build_loft_rings_bmesh(sh_rings, cap_start=True, cap_end=True)
    obj_sh = _create_mesh_object("Block_Shoulders", bm_sh, body_parent, col, mats["shoulders"], smooth=False)

    # 3. Block_Arms (11° outward hang + 10° forward elbow bend + cuffed hand blocks clearing hips)
    bm_arms = bmesh.new()
    arm_out = math.radians(float(bd["ARM_OUTWARD_DEG"]))  # type: ignore[index]
    elb_fwd = math.radians(float(bd["ELBOW_BEND_DEG"]))   # type: ignore[index]
    upper_len = 0.31
    fore_len = 0.29
    hand_len = 0.14
    for side in (-1.0, 1.0):
        sh_pt = (side * (half_sh - 0.04), 0.36 - Y_NECK, 0.0)
        elb_pt = (
            sh_pt[0] + side * math.sin(arm_out) * upper_len,
            sh_pt[1] - math.cos(arm_out) * upper_len,
            sh_pt[2] - 0.015,
        )
        wr_pt = (
            elb_pt[0] + side * math.sin(arm_out * 0.65) * fore_len,
            elb_pt[1] - math.cos(elb_fwd) * fore_len,
            elb_pt[2] + math.sin(elb_fwd) * fore_len,
        )
        hand_pt = (
            wr_pt[0] - side * 0.012,
            wr_pt[1] - hand_len,
            wr_pt[2] + 0.032,
        )
        _build_limb_tube(
            bm_arms,
            [sh_pt, elb_pt, wr_pt, hand_pt],
            [(0.068, 0.068), (0.058, 0.058), (0.046, 0.042), (0.040, 0.028)],
            n_seg=10,
        )
    obj_arms = _create_mesh_object("Block_Arms", bm_arms, body_parent, col, mats["arms"], smooth=False)

    # 4. Block_Legs (trousers + ankles + shoes down to feet Y = -1.14)
    bm_legs = bmesh.new()
    for side in (-1.0, 1.0):
        hip_pt = (side * 0.135, -0.16 - Y_NECK, 0.0)
        knee_pt = (side * 0.140, -0.60 - Y_NECK, 0.015)
        ank_pt = (side * 0.145, -1.02 - Y_NECK, -0.010)
        heel_pt = (side * 0.148, -1.14 - Y_NECK, 0.040)
        _build_limb_tube(
            bm_legs,
            [hip_pt, knee_pt, ank_pt, heel_pt],
            [(0.105, 0.115), (0.084, 0.092), (0.068, 0.074), (0.064, 0.118)],
            n_seg=10,
        )
    obj_legs = _create_mesh_object("Block_Legs", bm_legs, body_parent, col, mats["legs"], smooth=False)

    return {
        "Block_Torso": obj_torso,
        "Block_Shoulders": obj_sh,
        "Block_Arms": obj_arms,
        "Block_Legs": obj_legs,
    }


def _world_bounds(objs: list[bpy.types.Object]) -> Tuple[Vector, Vector]:
    bpy.context.view_layer.update()
    pts = []
    for obj in objs:
        mw = obj.matrix_world
        for v in obj.data.vertices:
            pts.append(mw @ v.co)
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]  # Blender Y = -glTF Z_fwd
    zs = [p.z for p in pts]  # Blender Z = glTF Y_up
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def assert_blocking_proportions(objs: Dict[str, bpy.types.Object]) -> Dict[str, float]:
    """Verify Phase 2 proportion invariants directly on generated mesh vertices."""
    c_min, c_max = _world_bounds([objs["Block_HeadCranium"]])
    m_min, m_max = _world_bounds([objs["Block_Muzzle"]])
    hm_min, hm_max = _world_bounds([objs["Block_HeadCranium"], objs["Block_Muzzle"]])
    all_min, all_max = _world_bounds(list(objs.values()))
    sh_min, sh_max = _world_bounds([objs["Block_Shoulders"]])
    to_min, to_max = _world_bounds([objs["Block_Torso"]])

    x_head = hm_max.x - hm_min.x
    # Forward depth in Blender is Y span (-Y is forward -> +Z in glTF)
    z_head = hm_max.y - hm_min.y
    z_to_x_head = z_head / x_head

    # Cranium depth (occiput to brow plane) vs muzzle projection ahead of brow plane
    # Note: In Blender Z-up, -Y is forward (+Z_gltf), so max(-y) = -min(y) is nose tip!
    occiput_z_gltf = -c_max.y
    brow_z_gltf = float(SPECS["HEAD_DIMS"]["brow_z"])  # type: ignore[index]
    nose_z_gltf = -m_min.y
    d_cranium = brow_z_gltf - occiput_z_gltf
    l_muzzle = nose_z_gltf - brow_z_gltf
    muzzle_ratio = l_muzzle / d_cranium

    w_shoulder = sh_max.x - sh_min.x
    shoulder_to_head = w_shoulder / x_head

    # Waist width from torso vertices near Y_up = -0.04 (Blender Z = -0.04)
    torso = objs["Block_Torso"]
    mw_t = torso.matrix_world
    waist_xs = [(mw_t @ v.co).x for v in torso.data.vertices if -0.10 <= (mw_t @ v.co).z <= 0.02]
    w_waist = max(waist_xs) - min(waist_xs)
    shoulder_to_waist = w_shoulder / w_waist

    total_height = all_max.z - all_min.z

    metrics = {
        "x_head": round(x_head, 4),
        "z_head": round(z_head, 4),
        "z_head_over_x_head": round(z_to_x_head, 4),
        "d_cranium": round(d_cranium, 4),
        "l_muzzle": round(l_muzzle, 4),
        "l_muzzle_over_d_cranium": round(muzzle_ratio, 4),
        "w_shoulder": round(w_shoulder, 4),
        "w_waist": round(w_waist, 4),
        "w_shoulder_over_w_head": round(shoulder_to_head, 4),
        "w_shoulder_over_w_waist": round(shoulder_to_waist, 4),
        "total_height": round(total_height, 4),
        "feet_y_gltf": round(all_min.z, 4),
        "ear_tip_y_gltf": round(all_max.z, 4),
    }

    assert z_to_x_head >= 1.15, f"Head depth/width {z_to_x_head:.3f} < 1.15 (too oblate!)"
    assert x_head <= 0.440, f"Head width {x_head:.3f} > 0.440"
    assert z_head >= 0.505, f"Head depth {z_head:.3f} < 0.505"
    assert 0.40 <= muzzle_ratio <= 0.55, f"Muzzle/cranium ratio {muzzle_ratio:.3f} outside [0.40, 0.55]"
    assert 1.35 <= shoulder_to_head <= 1.60, f"Shoulder/head ratio {shoulder_to_head:.3f} outside [1.35, 1.60]"
    assert shoulder_to_waist >= 1.22, f"Shoulder/waist taper {shoulder_to_waist:.3f} < 1.22"
    assert 2.12 <= total_height <= 2.28, f"Total height {total_height:.3f} outside [2.12, 2.28]"
    return metrics


def build_blocking_scene() -> Tuple[bpy.types.Object, Dict[str, bpy.types.Object], Dict[str, float]]:
    """Build complete Phase 2 primary blocking scene and assert all anatomical/tailoring ratios."""
    _clear_scene()
    col = _ensure_collection("Phase2_Blocking")

    root = bpy.data.objects.new("MascotRoot", None)
    col.objects.link(root)

    head_group = bpy.data.objects.new("HeadGroup", None)
    head_group.location = (0.0, 0.0, Y_NECK)
    col.objects.link(head_group)
    head_group.parent = root

    body_group = bpy.data.objects.new("BodyGroup", None)
    body_group.location = (0.0, 0.0, Y_NECK)
    col.objects.link(body_group)
    body_group.parent = root

    mats = {
        "cranium": _make_clay_material("Mat_Block_Cranium", (0.58, 0.60, 0.64, 1.0), 0.72),
        "muzzle": _make_clay_material("Mat_Block_Muzzle", (0.86, 0.85, 0.84, 1.0), 0.70),
        "ears": _make_clay_material("Mat_Block_Ears", (0.36, 0.39, 0.46, 1.0), 0.74),
        "torso": _make_clay_material("Mat_Block_Torso", (0.16, 0.21, 0.32, 1.0), 0.76),
        "shoulders": _make_clay_material("Mat_Block_Shoulders", (0.20, 0.26, 0.38, 1.0), 0.72),
        "arms": _make_clay_material("Mat_Block_Arms", (0.22, 0.27, 0.37, 1.0), 0.74),
        "legs": _make_clay_material("Mat_Block_Legs", (0.13, 0.16, 0.24, 1.0), 0.76),
    }

    objs: Dict[str, bpy.types.Object] = {}
    objs["Block_HeadCranium"] = _build_block_cranium(head_group, col, mats["cranium"])
    objs["Block_Muzzle"] = _build_block_muzzle(head_group, col, mats["muzzle"])
    objs["Block_Ears"] = _build_block_ears(head_group, col, mats["ears"])
    objs.update(_build_block_body(body_group, col, mats))

    metrics = assert_blocking_proportions(objs)
    return root, objs, metrics


def _setup_studio_render(render_dir: Path, target_center: Vector, cam_dist: float) -> None:
    """Configure Blender EEVEE studio lighting + multi-angle turntable renders."""
    render_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 800
    scene.render.resolution_y = 960
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX" if "AgX" in [e.identifier for e in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Standard"

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.045, 0.055, 0.085, 1.0)
        bg.inputs["Strength"].default_value = 0.65

    def add_area(name: str, loc: Tuple[float, float, float], energy: float, color: Tuple[float, float, float], size: float) -> None:
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.size = size
        lobj = bpy.data.objects.new(name, ldata)
        scene.collection.objects.link(lobj)
        lobj.location = loc
        direction = target_center - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    add_area("KeyLight", (2.4, -3.2, 2.2), 260.0, (1.0, 0.96, 0.92), 2.2)
    add_area("FillLight", (-2.6, -2.8, 0.8), 90.0, (0.78, 0.88, 1.0), 2.6)
    add_area("RimCyan", (1.8, 3.0, 1.8), 210.0, (0.35, 0.90, 1.0), 1.8)
    add_area("RimViolet", (-1.8, 3.0, 1.4), 130.0, (0.65, 0.55, 1.0), 1.8)

    cam_data = bpy.data.cameras.new("RenderCam")
    cam_data.lens = 55.0
    cam_obj = bpy.data.objects.new("RenderCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    views = {
        "blocking_front.png": Vector((0.0, -cam_dist, target_center.z + 0.05)),
        "blocking_3q_left.png": Vector((-cam_dist * 0.68, -cam_dist * 0.73, target_center.z + 0.08)),
        "blocking_side_profile.png": Vector((-cam_dist, 0.0, target_center.z + 0.05)),
    }
    for fname, pos in views.items():
        cam_obj.location = pos
        cam_obj.rotation_euler = (target_center - pos).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(render_dir / fname)
        bpy.ops.render.render(write_still=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Phase 2 Primary Blocking & Silhouette Verification")
    parser.add_argument("--render-dir", type=str, default="", help="Optional directory for silhouette renders")
    args = parser.parse_args(argv)

    _, objs, metrics = build_blocking_scene()
    print("Phase 2 Blocking Metrics:", metrics)
    for name, obj in objs.items():
        bmin, bmax = _world_bounds([obj])
        print(
            f"  {name:18s} verts={len(obj.data.vertices):4d} tris={sum(len(p.vertices)-2 for p in obj.data.polygons):4d} "
            f"X=[{bmin.x:+.3f},{bmax.x:+.3f}] Y_up=[{bmin.z:+.3f},{bmax.z:+.3f}] Z_fwd=[{-bmax.y:+.3f},{-bmin.y:+.3f}]"
        )

    if args.render_dir:
        _setup_studio_render(Path(args.render_dir), Vector((0.0, 0.0, 0.02)), cam_dist=4.5)
        print(f"Rendered Phase 2 silhouettes to {args.render_dir}")


if __name__ == "__main__":
    main()
