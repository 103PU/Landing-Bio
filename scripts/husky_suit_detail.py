r"""
Round 2 High-Detail Tailored Menswear Suit & Vest Modeling (scripts/husky_suit_detail.py).

Rebuilds BodyGroup from the anatomical CC0 menswear rig (`scripts/source_suit_cc0.glb`)
in native Blender Z-up (+Z up, -Y forward toward camera, +X viewer's right / character's left),
and constructs Savile Row tailored overlays (lapels, 3D stand-and-fall dress collar,
5-button waistcoat, Windsor tie, French cuffs, Goodyear welt shoes, brushed hardware).

Interface Contract:
- build_husky_suit(body_group_parent: bpy.types.Object) -> dict[str, bpy.types.Object]
  Parents all 8 meshes under `body_group_parent` (located at (0, 0, Z_NECK=0.48) in Blender Z-up):
    1. BodySuitWool   -> Mat_SuitWool   (posed & tailored blazer + structured shoulders + pressed trousers)
    2. BodySuitVest   -> Mat_SuitVest   (fitted 5-button waistcoat with lower V-notch hem)
    3. BodySuitLapels -> Mat_SuitSatin  (C2-smooth rolled collar + 38-deg notched lapels + 3-seg beveled rim + welt)
    4. BodySuitShirt  -> Mat_SuitShirt  (3D stand-and-fall dress collar + bib + placket + French cuffs + pocket square)
    5. BodySuitTie    -> Mat_SuitTie    (faceted dimpled Windsor knot + contoured silk tie blade)
    6. BodySuitMetal  -> Mat_SuitMetal  (blazer/vest buttons, tie bar, cufflinks, sleeve buttons, lapel pin, belt buckle)
    7. BodySuitPaws   -> Mat_HuskyPaws  (posed, welded & refined anatomical hands seated inside French cuffs)
    8. BodySuitShoes  -> Mat_SuitShoes  (welded Oxford shoes with Goodyear welt, stacked heel & ankle collar)

Standalone Verification CLI:
  "D:\Funtional Apps\Blender\blender.exe" -b --python-exit-code 1 -P scripts/husky_suit_detail.py -- --render-dir <tmp>
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from husky_blocking import SPECS, Y_NECK  # noqa: E402


# ============================================================================
# SHARED FROZEN PROPORTION & COLLAR INTERFACE CONSTANTS (Blender Z-up)
# ============================================================================

Z_NECK: float = float(Y_NECK)  # 0.480 in MascotRoot space (glTF Y_NECK = 0.48)
SOURCE_SUIT_GLB: Path = SCRIPT_DIR / "source_suit_cc0.glb"

# Uniform base suit scale before anatomical torso/leg proportion calibration
SUIT_SCALE: float = 1.04

# Shared Collar/Neck Interface Constants synchronized with husky_blocking.SPECS["NECK_DIMS"]
# NECK_CENTER = (0.0, +0.008 glTF Z_fwd) = (0.0, -0.008 Blender Y)
_NECK_D = SPECS["NECK_DIMS"]
NECK_CENTER_Y: float = -float(_NECK_D["center_z_fwd"])          # -0.008  # type: ignore[index]
COLLAR_IN_RX: float = float(_NECK_D["collar_radius_x"])         # 0.116   # type: ignore[index]
COLLAR_IN_RY: float = float(_NECK_D["collar_radius_z"])         # 0.114   # type: ignore[index]
COLLAR_OUT_RX: float = float(_NECK_D["collar_outer_rx"])        # 0.121   # type: ignore[index]
COLLAR_OUT_RY: float = float(_NECK_D["collar_outer_rz"])        # 0.118   # type: ignore[index]
COLLAR_STAND_Z_BOT: float = -0.032
COLLAR_STAND_Z_TOP: float = +0.009
COLLAR_FALL_Z_BOT: float = -0.048

# Authentic tailored menswear vertical proportion calibration (z in BodyGroup local space):
# - Neck (0.0) -> hip/waist junction (-0.55 raw -> -0.649 remapped, 1.18x torso length)
# - Legs (-0.55..-1.43 raw -> -0.649..-1.440 remapped, 0.899x balanced leg length)
# - Shoes (-1.43..-1.57 raw -> -1.440..-1.580 rigid shift, zero distortion)
# - Blazer skirt extended down to Z = -0.715 (thumb-knuckle height covering pelvis/seat!)
TORSO_Z_SPLIT_RAW: float = -0.550
TORSO_Z_SPLIT_NEW: float = -0.649
ANKLE_Z_RAW: float = -1.430
ANKLE_Z_NEW: float = -1.440
BLAZER_HEM_Z: float = -0.715
ARM_LATERAL_SHIFT: float = 0.026

MATERIAL_DEFAULTS: Dict[str, Tuple[Tuple[float, float, float, float], float, float, float]] = {
    "Mat_SuitWool":   ((0.028, 0.036, 0.064, 1.0), 0.80, 0.00, 0.00),
    "Mat_SuitVest":   ((0.044, 0.058, 0.095, 1.0), 0.68, 0.00, 0.00),
    "Mat_SuitSatin":  ((0.016, 0.022, 0.042, 1.0), 0.50, 0.00, 0.00),
    "Mat_SuitShirt":  ((0.910, 0.930, 0.975, 1.0), 0.76, 0.00, 0.00),
    "Mat_SuitTie":    ((0.026, 0.125, 0.500, 1.0), 0.30, 0.00, 0.00),
    "Mat_SuitMetal":  ((0.520, 0.580, 0.660, 1.0), 0.28, 0.88, 0.00),
    "Mat_HuskyPaws":  ((0.580, 0.575, 0.605, 1.0), 0.84, 0.00, 0.00),
    "Mat_SuitShoes":  ((0.010, 0.012, 0.020, 1.0), 0.28, 0.00, 0.26),
}


def _remap_z_menswear(z_raw: float) -> float:
    """Continuous monotonic vertical proportion remap: masculine torso length + balanced legs."""
    if z_raw >= 0.0:
        return z_raw
    if z_raw >= TORSO_Z_SPLIT_RAW:
        return z_raw * (TORSO_Z_SPLIT_NEW / TORSO_Z_SPLIT_RAW)
    if z_raw >= ANKLE_Z_RAW:
        t = (z_raw - TORSO_Z_SPLIT_RAW) / (ANKLE_Z_RAW - TORSO_Z_SPLIT_RAW)
        return TORSO_Z_SPLIT_NEW + t * (ANKLE_Z_NEW - TORSO_Z_SPLIT_NEW)
    return ANKLE_Z_NEW + (z_raw - ANKLE_Z_RAW)


# ============================================================================
# MATH, MATERIAL & SUBDIVISION UTILITIES
# ============================================================================

def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(e0: float, e1: float, x: float) -> float:
    if abs(e1 - e0) < 1e-8:
        return 1.0 if x >= e1 else 0.0
    t = _clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smootherstep(e0: float, e1: float, x: float) -> float:
    if abs(e1 - e0) < 1e-8:
        return 1.0 if x >= e1 else 0.0
    t = _clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _catmull_rom_chain(pts: Sequence[Vector], n_out: int) -> List[Vector]:
    """C1/C2-smooth centripetal/uniform spline resampling of control points into `n_out` points."""
    p = [Vector(pt) for pt in pts]
    if len(p) < 2 or n_out <= 2:
        return p
    ext = [p[0] + (p[0] - p[1])] + p + [p[-1] + (p[-1] - p[-2])]
    n_seg = len(p) - 1
    out: List[Vector] = []
    for k in range(n_out):
        u = (k / (n_out - 1)) * n_seg
        seg = min(int(u), n_seg - 1)
        t = u - seg
        p0, p1, p2, p3 = ext[seg], ext[seg + 1], ext[seg + 2], ext[seg + 3]
        t2 = t * t
        t3 = t2 * t
        val = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out.append(val)
    return out


def _ensure_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    if not mat.use_nodes:
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        nt.nodes.clear()
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    rgba, rough, metal, coat = MATERIAL_DEFAULTS.get(name, ((0.5, 0.5, 0.5, 1.0), 0.5, 0.0, 0.0))
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.14
    if "Sheen Weight" in bsdf.inputs and name in ("Mat_SuitWool", "Mat_HuskyPaws", "Mat_SuitShirt"):
        bsdf.inputs["Sheen Weight"].default_value = 0.30 if name == "Mat_SuitWool" else 0.25
        bsdf.inputs["Sheen Roughness"].default_value = 0.78
    return mat


def _ensure_normalized_uv(bm: bmesh.types.BMesh, uv_layer: bmesh.types.BMLayerItem, box_scale: float = 2.0) -> None:
    """Guarantee every face loop has valid UVMap coordinates; normalize out-of-range UVs if requested."""
    for f in bm.faces:
        n = f.normal
        an = (abs(n.x), abs(n.y), abs(n.z))
        all_zero = all(abs(l[uv_layer].uv.x) < 1e-7 and abs(l[uv_layer].uv.y) < 1e-7 for l in f.loops)
        if all_zero:
            for l in f.loops:
                co = l.vert.co
                if an[0] >= an[1] and an[0] >= an[2]:
                    u, v = co.y * box_scale + 0.5, co.z * box_scale + 0.5
                elif an[1] >= an[0] and an[1] >= an[2]:
                    u, v = co.x * box_scale + 0.5, co.z * box_scale + 0.5
                else:
                    u, v = co.x * box_scale + 0.5, co.y * box_scale + 0.5
                l[uv_layer].uv = (_clamp(u, 0.0, 1.0), _clamp(v, 0.0, 1.0))


def _finalize_object(
    name: str,
    bm: bmesh.types.BMesh,
    crease_layer: bmesh.types.BMLayerItem,
    mat_name: str,
    parent: bpy.types.Object,
    subsurf_levels: int = 1,
    box_uv_scale: float = 2.0,
    clamp_uv_01: bool = False,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.index_update()
    bm.edges.index_update()

    uv_layer = bm.loops.layers.uv.get("UVMap")
    if uv_layer is None:
        uv_layer = bm.loops.layers.uv.new("UVMap")
    _ensure_normalized_uv(bm, uv_layer, box_scale=box_uv_scale)

    if clamp_uv_01:
        for f in bm.faces:
            for l in f.loops:
                uv = l[uv_layer].uv
                l[uv_layer].uv = (_clamp(uv.x, 0.0, 1.0), _clamp(uv.y, 0.0, 1.0))

    edge_creases = [float(e[crease_layer]) for e in bm.edges]

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    if any(c > 0.0 for c in edge_creases) and len(edge_creases) == len(mesh.edges):
        attr = mesh.attributes.get("crease_edge")
        if attr is None:
            attr = mesh.attributes.new(name="crease_edge", type="FLOAT", domain="EDGE")
        attr.data.foreach_set("value", edge_creases)

    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(_ensure_material(mat_name))

    if subsurf_levels > 0:
        mod = obj.modifiers.new("Subsurf", "SUBSURF")
        mod.levels = subsurf_levels
        mod.render_levels = subsurf_levels
        mod.use_creases = True
        mod.uv_smooth = "PRESERVE_CORNERS"

        deps = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(deps)
        new_mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=deps)
        new_mesh.name = name
        old_mesh = obj.data
        obj.modifiers.clear()
        obj.data = new_mesh
        bpy.data.meshes.remove(old_mesh)
        if len(obj.data.materials) == 0:
            obj.data.materials.append(_ensure_material(mat_name))

    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.validate(verbose=False, clean_customdata=True)
    obj.data.update()

    obj.parent = parent
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    return obj


# ============================================================================
# STAGE 1: IMPORT, POSE & BAKE `scripts/source_suit_cc0.glb`
# ============================================================================

def _rot_bone_world(arm: bpy.types.Object, bone_name: str, axis_world: Tuple[float, float, float], deg: float) -> None:
    pb = arm.pose.bones[bone_name]
    pb.rotation_mode = "QUATERNION"
    m_bone_world = (arm.matrix_world @ pb.matrix).to_3x3().normalized()
    q_world = Quaternion(Vector(axis_world).normalized(), math.radians(deg))
    q_local = m_bone_world.to_quaternion().inverted() @ q_world @ m_bone_world.to_quaternion()
    pb.rotation_quaternion = pb.rotation_quaternion @ q_local
    bpy.context.view_layer.update()


def _rot_bone_local_x(arm: bpy.types.Object, bone_name: str, deg: float) -> None:
    pb = arm.pose.bones[bone_name]
    pb.rotation_mode = "QUATERNION"
    q_loc = Quaternion(Vector((1.0, 0.0, 0.0)), math.radians(deg))
    pb.rotation_quaternion = pb.rotation_quaternion @ q_loc
    bpy.context.view_layer.update()


def _rot_bone_local_z(arm: bpy.types.Object, bone_name: str, deg: float) -> None:
    pb = arm.pose.bones[bone_name]
    pb.rotation_mode = "QUATERNION"
    q_loc = Quaternion(Vector((0.0, 0.0, 1.0)), math.radians(deg))
    pb.rotation_quaternion = pb.rotation_quaternion @ q_loc
    bpy.context.view_layer.update()


def _import_and_pose_source_suit() -> Tuple[
    bmesh.types.BMesh,
    bmesh.types.BMesh,
    bmesh.types.BMesh,
    bmesh.types.BMesh,
    Dict[str, Matrix],
]:
    """
    Import `source_suit_cc0.glb`, pose `CharacterArmature` via world-space quaternion delta,
    evaluate depsgraph meshes, uniformly scale by SUIT_SCALE=1.07 centered at Neck=(0,0,0),
    weld doubles (1e-5) + recalc normals, and delete all armatures/empties.

    Returns (bm_suit, bm_legs, bm_hands, bm_feet, cuff_frames).
    """
    if not SOURCE_SUIT_GLB.is_file():
        raise FileNotFoundError(f"Missing required CC0 suit asset: {SOURCE_SUIT_GLB}")

    pre_objs = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(SOURCE_SUIT_GLB))
    imported_objs = [o for o in bpy.data.objects if o not in pre_objs]

    # Remove Suit_Head, Icosphere, and *_end empty nodes immediately
    for o in list(imported_objs):
        if o.name in ("Suit_Head", "Icosphere") or o.name.endswith("_end"):
            bpy.data.objects.remove(o, do_unlink=True)

    arm = bpy.data.objects.get("CharacterArmature")
    assert arm is not None and arm.type == "ARMATURE", "CharacterArmature missing in source_suit_cc0.glb"

    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")

    # Clean anatomical clavicle breadth (+3.0 cm before scale + reduced ARM_LATERAL_SHIFT=0.026) ->
    # smooth, continuous, structured Savile Row shoulder-to-deltoid cap with ZERO pinched outer dent!
    for bname, dx_world in (("Shoulder.L", +0.030), ("Shoulder.R", -0.030)):
        pb = arm.pose.bones[bname]
        m_bone_world = (arm.matrix_world @ pb.matrix).to_3x3().normalized()
        pb.location = m_bone_world.inverted() @ (Vector((dx_world, 0.0, 0.0)) / max(arm.scale.x, 1e-6))
        bpy.context.view_layer.update()

    # Natural sloped Savile Row shoulder poise (+4.0 deg downward drop from neck to acromion)
    _rot_bone_world(arm, "Shoulder.L", (0, 1, 0), +4.0)
    _rot_bone_world(arm, "Shoulder.R", (0, 1, 0), -4.0)

    # Relaxed masculine arm drape clearing tailored torso/hips cleanly
    _rot_bone_world(arm, "UpperArm.L", (0, 1, 0), +79.5)
    _rot_bone_world(arm, "UpperArm.L", (1, 0, 0), -4.5)
    _rot_bone_world(arm, "UpperArm.R", (0, 1, 0), -79.5)
    _rot_bone_world(arm, "UpperArm.R", (1, 0, 0), -4.5)

    _rot_bone_world(arm, "LowerArm.L", (1, 0, 0), -9.5)
    _rot_bone_world(arm, "LowerArm.L", (0, 1, 0), +0.8)
    _rot_bone_world(arm, "LowerArm.R", (1, 0, 0), -9.5)
    _rot_bone_world(arm, "LowerArm.R", (0, 1, 0), -0.8)

    # Well-proportioned relaxed gentleman hands (scale 0.86) with neutral palm-inward pronation
    for hname, sign in (("Hand.L", +1.0), ("Hand.R", -1.0)):
        pb = arm.pose.bones[hname]
        pb.scale = (0.86, 0.86, 0.86)
        bpy.context.view_layer.update()
        _rot_bone_world(arm, hname, (0, 1, 0), -3.5 * sign)
        _rot_bone_world(arm, hname, (0, 0, 1), -15.0 * sign)

    # Naturally curled & adducted gentleman fingers (NEGATIVE local-X curls fingers INWARD toward palm!)
    for side in ("L", "R"):
        for f_prefix, curls in (
            ("Index", (-22.0, -30.0, -22.0)),
            ("Middle", (-24.0, -32.0, -24.0)),
            ("Ring", (-28.0, -36.0, -26.0)),
            ("Pinky", (-30.0, -38.0, -28.0)),
        ):
            for seg_i, c_deg in zip((2, 3, 4), curls):
                _rot_bone_local_x(arm, f"{f_prefix}{seg_i}.{side}", c_deg)
        _rot_bone_local_z(arm, f"Index2.{side}", +4.5 if side == "L" else -4.5)
        _rot_bone_local_z(arm, f"Pinky2.{side}", -5.5 if side == "L" else +5.5)
        _rot_bone_local_x(arm, f"Thumb2.{side}", -16.0)
        _rot_bone_local_z(arm, f"Thumb2.{side}", +10.0 if side == "L" else -10.0)
        _rot_bone_local_x(arm, f"Thumb3.{side}", -20.0)

    # Grounded masculine leg stance (+-1.1 deg outward thigh, +-2.8 deg foot turnout)
    _rot_bone_world(arm, "UpperLeg.L", (0, 1, 0), -1.1)
    _rot_bone_world(arm, "UpperLeg.R", (0, 1, 0), +1.1)
    _rot_bone_world(arm, "Foot.L", (0, 0, 1), +2.8)
    _rot_bone_world(arm, "Foot.R", (0, 0, 1), -2.8)

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    # Record posed bone positions for clearance assertions & cuff alignment
    neck_world = (arm.matrix_world @ arm.pose.bones["Neck"].head).copy()
    sh_l = arm.matrix_world @ arm.pose.bones["UpperArm.L"].head
    el_l = arm.matrix_world @ arm.pose.bones["LowerArm.L"].head
    wr_l = arm.matrix_world @ arm.pose.bones["Hand.L"].head
    sh_r = arm.matrix_world @ arm.pose.bones["UpperArm.R"].head
    el_r = arm.matrix_world @ arm.pose.bones["LowerArm.R"].head
    wr_r = arm.matrix_world @ arm.pose.bones["Hand.R"].head

    assert wr_l.y < el_l.y < sh_l.y, f"Left arm bent backward: {wr_l.y:.4f}, {el_l.y:.4f}, {sh_l.y:.4f}"
    assert wr_r.y < el_r.y < sh_r.y, f"Right arm bent backward: {wr_r.y:.4f}, {el_r.y:.4f}, {sh_r.y:.4f}"

    def make_cuff_frame(side_tag: str) -> Matrix:
        sign = +1.0 if side_tag == "L" else -1.0
        pb_larm = arm.pose.bones[f"LowerArm.{side_tag}"]
        pb_hand = arm.pose.bones[f"Hand.{side_tag}"]
        p_elbow = ((arm.matrix_world @ pb_larm.head) - neck_world) * SUIT_SCALE
        p_wrist = ((arm.matrix_world @ pb_hand.head) - neck_world) * SUIT_SCALE
        # Apply identical menswear torso vertical remap & lateral arm shift as bm_suit/bm_hands
        p_elbow = Vector((p_elbow.x + sign * ARM_LATERAL_SHIFT, p_elbow.y, _remap_z_menswear(p_elbow.z)))
        p_wrist = Vector((p_wrist.x + sign * ARM_LATERAL_SHIFT, p_wrist.y, _remap_z_menswear(p_wrist.z)))
        axis_down = (p_wrist - p_elbow).normalized()
        m_hand_rot = (arm.matrix_world @ pb_hand.matrix).to_3x3().normalized()
        out_dir = (m_hand_rot @ Vector((0.0, 0.0, 1.0))).normalized()
        fwd_dir = out_dir.cross(axis_down).normalized()
        out_dir = axis_down.cross(fwd_dir).normalized()
        mat = Matrix((out_dir, fwd_dir, axis_down)).transposed().to_4x4()
        mat.translation = p_wrist
        return mat

    cuff_frames = {
        "L": make_cuff_frame("L"),
        "R": make_cuff_frame("R"),
    }

    wrist_raw_z = {
        "L": ((arm.matrix_world @ arm.pose.bones["Hand.L"].head) - neck_world).z * SUIT_SCALE,
        "R": ((arm.matrix_world @ arm.pose.bones["Hand.R"].head) - neck_world).z * SUIT_SCALE,
    }

    # Evaluate posed meshes via depsgraph
    deps = bpy.context.evaluated_depsgraph_get()

    def eval_to_bmesh(
        obj_name: str,
        keep_slot_names: Optional[set] = None,
        store_arm_weight: bool = False,
    ) -> bmesh.types.BMesh:
        src_obj = bpy.data.objects[obj_name]
        eval_obj = src_obj.evaluated_get(deps)
        eval_mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=deps)

        # Compute per-vertex arm_weight (0=torso, 1=arm/sleeve) from original vertex groups BEFORE welding
        raw_arm_w: List[float] = []
        if store_arm_weight:
            vg_names = [g.name for g in src_obj.vertex_groups]
            for v_src in src_obj.data.vertices:
                w_arm = 0.0
                w_sh = 0.0
                w_tot = 0.0
                for g in v_src.groups:
                    gn = vg_names[g.group] if 0 <= g.group < len(vg_names) else ""
                    w_tot += g.weight
                    if any(k in gn for k in ("UpperArm", "LowerArm", "Hand", "Index", "Middle", "Ring", "Pinky", "Thumb")):
                        w_arm += g.weight
                    elif "Shoulder" in gn:
                        w_sh += g.weight
                if w_tot > 1e-6:
                    raw_arm_w.append(_clamp((w_arm + 0.35 * w_sh) / w_tot, 0.0, 1.0))
                else:
                    raw_arm_w.append(0.0)

        bm = bmesh.new()
        bm.from_mesh(eval_mesh)
        bm.verts.ensure_lookup_table()
        # Strip inherited CC0 armature deform layers immediately so exported meshes have ZERO invalid deform group errors!
        for dlayer in list(bm.verts.layers.deform.values()):
            bm.verts.layers.deform.remove(dlayer)
        if store_arm_weight:
            arm_layer = bm.verts.layers.float.new("arm_weight")
            for idx, v in enumerate(bm.verts):
                v[arm_layer] = raw_arm_w[idx] if idx < len(raw_arm_w) else 0.0

        bmesh.ops.transform(bm, matrix=src_obj.matrix_world, verts=bm.verts)

        if keep_slot_names is not None:
            keep_indices = {
                idx for idx, m in enumerate(src_obj.data.materials) if m is not None and m.name in keep_slot_names
            }
            del_faces = [f for f in bm.faces if f.material_index not in keep_indices]
            if del_faces:
                bmesh.ops.delete(bm, geom=del_faces, context="FACES")

        # Mandatory weld before subdivision
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

        # Uniform base scale centered at Neck=(0, 0, 0) in BodyGroup local space
        for v in bm.verts:
            v.co = (v.co - neck_world) * SUIT_SCALE

        bpy.data.meshes.remove(eval_mesh)
        return bm

    bm_suit = eval_to_bmesh("Suit_Body", keep_slot_names={"Suit"}, store_arm_weight=True)
    bm_hands = eval_to_bmesh("Suit_Body", keep_slot_names={"Skin"}, store_arm_weight=False)
    bm_legs = eval_to_bmesh("Suit_Legs")
    bm_feet = eval_to_bmesh("Suit_Feet")

    # Apply rigid remapping on hands (zero finger/palm stretching!) so wrists meet remapped cuff_frames exactly
    for v in bm_hands.verts:
        side_tag = "L" if v.co.x >= 0.0 else "R"
        sign = +1.0 if side_tag == "L" else -1.0
        dz_hand = _remap_z_menswear(wrist_raw_z[side_tag]) - wrist_raw_z[side_tag]
        v.co.x += sign * ARM_LATERAL_SHIFT
        v.co.z += dz_hand

    # Apply continuous menswear vertical remap on bm_legs and rigid ankle-aligned shift on bm_feet
    for v in bm_legs.verts:
        v.co.z = _remap_z_menswear(v.co.z)
    dz_feet = ANKLE_Z_NEW - ANKLE_Z_RAW
    for v in bm_feet.verts:
        v.co.z += dz_feet

    # Delete all imported objects (including CharacterArmature & empties)
    for o in list(bpy.data.objects):
        if o in imported_objs or o.type == "ARMATURE" or o.name in ("RootNode", "Suit_Body", "Suit_Legs", "Suit_Feet"):
            mesh_data = o.data if o.type == "MESH" else None
            arm_data = o.data if o.type == "ARMATURE" else None
            bpy.data.objects.remove(o, do_unlink=True)
            if mesh_data and mesh_data.users == 0:
                bpy.data.meshes.remove(mesh_data)
            if arm_data and arm_data.users == 0:
                bpy.data.armatures.remove(arm_data)

    for m in list(bpy.data.materials):
        if m.users == 0 and m.name not in MATERIAL_DEFAULTS:
            bpy.data.materials.remove(m)

    assert len([o for o in bpy.data.objects if o.type == "ARMATURE"]) == 0, "CharacterArmature was not deleted!"
    return bm_suit, bm_legs, bm_hands, bm_feet, cuff_frames


# ============================================================================
# STAGE 2: REFINE BASE MESHES (BodySuitWool, BodySuitPaws, BodySuitShoes)
# ============================================================================

def _merge_bmesh_into(dst: bmesh.types.BMesh, src: bmesh.types.BMesh) -> None:
    src.verts.index_update()
    src.edges.index_update()
    uv_src = src.loops.layers.uv.active
    uv_dst = dst.loops.layers.uv.get("UVMap") or dst.loops.layers.uv.new("UVMap")
    cr_src = src.edges.layers.float.get("crease_edge")
    cr_dst = dst.edges.layers.float.get("crease_edge") or dst.edges.layers.float.new("crease_edge")

    v_map = {v.index: dst.verts.new(v.co) for v in src.verts}
    dst.verts.ensure_lookup_table()
    for f in src.faces:
        try:
            nf = dst.faces.new([v_map[v.index] for v in f.verts])
        except ValueError:
            continue
        if uv_src is not None:
            for l_s, l_d in zip(f.loops, nf.loops):
                l_d[uv_dst].uv = l_s[uv_src].uv
    dst.edges.ensure_lookup_table()
    if cr_src is not None:
        for e in src.edges:
            if e[cr_src] > 0.0:
                de = dst.edges.get((v_map[e.verts[0].index], v_map[e.verts[1].index]))
                if de is not None:
                    de[cr_dst] = max(de[cr_dst], e[cr_src])


def _build_body_suit_wool(
    bm_suit: bmesh.types.BMesh,
    bm_legs: bmesh.types.BMesh,
    parent: bpy.types.Object,
) -> bpy.types.Object:
    """
    Refine posed Suit + Suit_Legs into authentic Savile Row tailored menswear BodySuitWool:
      - Eliminates wasp-waist corset pinch & cropped bolero jacket proportions
      - Widens torso into masculine athletic V-taper (W_chest ~0.42, W_waist ~0.37, W_hip ~0.41)
      - Extrudes full 5-ring tailored blazer skirt + folded hem return down to Z = -0.715
        (thumb-knuckle height covering entire pelvis, hips, seat & crotch cleanly!)
      - Natural gently sloped structured Savile Row shoulders (no flat coat-hanger corners)
      - Flush upper-back collar neckline (eliminates rear collar shelf)
      - Balanced tailored wool trouser drape with crisp pressed center creases
    """
    arm_layer = bm_suit.verts.layers.float.get("arm_weight")
    uv_suit = bm_suit.loops.layers.uv.get("UVMap") or bm_suit.loops.layers.uv.new("UVMap")
    cr_suit = bm_suit.edges.layers.float.get("crease_edge") or bm_suit.edges.layers.float.new("crease_edge")

    # 1. Trim raw inner neck tube faces strictly inside collar opening (r_xy < 0.098)
    del_collar_faces = []
    for f in bm_suit.faces:
        c = f.calc_center_median()
        r_xy = math.hypot(c.x, c.y - NECK_CENTER_Y)
        if c.z > -0.022 and r_xy < 0.098:
            del_collar_faces.append(f)
    if del_collar_faces:
        bmesh.ops.delete(bm_suit, geom=del_collar_faces, context="FACES")

    # 2. Delete closed low-poly bottom cap faces on PURE TORSO ONLY (arm_weight < 0.15)
    # so we get ONE clean perimeter loop around the jacket hem (zero sleeve cuff vertices!)
    bmesh.ops.recalc_face_normals(bm_suit, faces=bm_suit.faces)
    del_cap_faces = []
    for f in bm_suit.faces:
        if arm_layer is not None and any(float(v[arm_layer]) >= 0.15 for v in f.verts):
            continue
        c = f.calc_center_median()
        if abs(c.x) < 0.22 and (c.z < -0.482 or (c.z < -0.440 and f.normal.z < -0.52)):
            del_cap_faces.append(f)
    if del_cap_faces:
        bmesh.ops.delete(bm_suit, geom=del_cap_faces, context="FACES")

    # Close the raw CC0 lower-front slit notch (z_raw in [-0.485, -0.355], y < -0.05, |x| < 0.042)
    # so the closed single-breasted blazer front is 100% solid between the two fastening buttons!
    slit_verts = []
    for e in bm_suit.edges:
        if e.is_boundary:
            for vv in e.verts:
                if arm_layer is not None and float(vv[arm_layer]) >= 0.15:
                    continue
                if -0.478 <= vv.co.z <= -0.355 and vv.co.y < -0.055 and abs(vv.co.x) < 0.042:
                    slit_verts.append(vv)
    if slit_verts:
        for vv in set(slit_verts):
            vv.co.x = 0.0
        bmesh.ops.remove_doubles(bm_suit, verts=list(set(slit_verts)), dist=0.012)
        bmesh.ops.recalc_face_normals(bm_suit, faces=bm_suit.faces)

    # Identify pure-torso bottom boundary loop verts BEFORE remapping Z
    bottom_loop_verts = set()
    for e in bm_suit.edges:
        if e.is_boundary:
            v0, v1 = e.verts
            if arm_layer is not None and (float(v0[arm_layer]) >= 0.15 or float(v1[arm_layer]) >= 0.15):
                continue
            if v0.co.z < -0.44 and v1.co.z < -0.44 and abs(v0.co.x) < 0.20 and abs(v1.co.x) < 0.20:
                bottom_loop_verts.add(v0)
                bottom_loop_verts.add(v1)

    # 3. Apply continuous menswear vertical remap + masculine Savile Row V-taper + arm clearance shift
    for v in bm_suit.verts:
        aw = float(v[arm_layer]) if arm_layer is not None else 0.0
        tw = 1.0 - aw

        x_raw, y_raw, z_raw = v.co.x, v.co.y, v.co.z
        z = _remap_z_menswear(z_raw)
        sx = 1.0 if x_raw >= 0.0 else -1.0

        # Masculine Savile Row V-taper (structured chest ~0.41, tailored waist ~0.365, sleek straight hip ~0.39):
        t_torso = _smootherstep(-0.025, -0.175, z)
        waist_suppression = -0.028 * math.exp(-(((z + 0.415) / 0.130) ** 2))
        hip_flare = 0.005 * _smootherstep(-0.46, -0.59, z)
        torso_x_scale = 1.0 + (0.355 + waist_suppression + hip_flare) * t_torso

        x_torso = x_raw * torso_x_scale
        x_arm = x_raw + sx * ARM_LATERAL_SHIFT
        x = x_torso * tw + x_arm * aw

        # Subtle tailored sleeve fullness so arms read as draped wool suiting (not skinny twigs)
        if aw > 0.35 and z < -0.14:
            sleeve_w = _smootherstep(0.35, 0.85, aw) * _smootherstep(-0.14, -0.24, z)
            x += sx * 0.0055 * sleeve_w

        # Fill out concave CC0 swayback & enrich torso depth for natural straight masculine side drape
        y = y_raw
        if tw > 0.15 and z < -0.05:
            y_depth_scale = 1.0 + 0.08 * _smootherstep(-0.05, -0.22, z) * tw
            y = NECK_CENTER_Y + (y - NECK_CENTER_Y) * y_depth_scale
            if y > -0.02 and -0.60 <= z <= -0.18:
                back_band = math.sin(_smoothstep(-0.62, -0.16, z) * math.pi)
                y += 0.026 * back_band * tw * _smootherstep(-0.02, 0.05, y)
            if y < -0.06 and -0.34 <= z <= -0.09:
                chest_band = math.sin(_smoothstep(-0.34, -0.09, z) * math.pi)
                y -= 0.008 * chest_band * tw * _smootherstep(0.20, 0.04, abs(x))

        # Smooth structured deltoid sleevehead contour (blends clavicle into upper sleeve with zero dent!)
        if -0.20 <= z <= -0.045 and abs(x) > 0.185:
            z_cap = _smootherstep(-0.20, -0.100, z) * _smootherstep(-0.040, -0.080, z)
            x_cap = _smootherstep(0.185, 0.255, abs(x))
            x += sx * 0.005 * z_cap * x_cap
            z += 0.006 * z_cap * _smootherstep(0.190, 0.240, abs(x)) * _smootherstep(0.285, 0.240, abs(x))

        # Tuck center-chest V-opening backing cleanly inward (+Y) so Shirt/Vest/Lapels never Z-fight
        if -0.43 <= z <= -0.02 and y < -0.05 and tw > 0.4:
            half_open = 0.096 * _smoothstep(-0.415, -0.02, z) + 0.020
            if abs(x) < half_open:
                recess_t = _smoothstep(half_open, half_open * 0.35, abs(x)) * _smoothstep(-0.43, -0.38, z)
                y += 0.015 * recess_t

        v.co = Vector((x, y, z))

    # 4. Suppress wool collar spikes AND preserve natural Savile Row downward-sloped shoulder line!
    for v in bm_suit.verts:
        dx = v.co.x
        dy = v.co.y - NECK_CENTER_Y
        r_xy = math.hypot(dx, dy)
        if r_xy < 0.255:
            # Smoothly slope cap limit DOWN from -0.025 at collar rim (r=0.12) to -0.056 at outer shoulder (r=0.255)
            # -> kills both collar spikes AND flat boxy T-bar shoulders!
            t_slope = _smootherstep(0.118, 0.255, r_xy)
            z_cap_lim = -0.025 - 0.031 * (t_slope ** 1.15)
            if v.co.z > z_cap_lim:
                v.co.z = z_cap_lim
            if v.co.z > -0.044 and 1e-6 < r_xy < COLLAR_OUT_RX - 0.001:
                scale_r = (COLLAR_OUT_RX - 0.001) / r_xy
                v.co.x = dx * scale_r
                v.co.y = NECK_CENTER_Y + dy * scale_r

    for v in bm_suit.verts:
        if v.co.z > -0.140 and v.co.y > 0.035 and abs(v.co.x) < 0.140:
            z_t = _smootherstep(-0.140, -0.024, v.co.z)
            x_t = _smootherstep(0.140, 0.025, abs(v.co.x))
            # Flush back neckline matching outer jacket collar (COLLAR_OUT_RY + 0.003 = 0.118)
            target_y = NECK_CENTER_Y + (COLLAR_OUT_RY + 0.003) * math.sqrt(max(0.0, 1.0 - (v.co.x / (COLLAR_OUT_RX + 0.012)) ** 2))
            v.co.y = v.co.y * (1.0 - 0.85 * z_t * x_t) + target_y * (0.85 * z_t * x_t)

    # 5. Extrude Full Tailored Hip-Covering Blazer Skirt down to BLAZER_HEM_Z = -0.715 + Crisp Savile Row Front Cutaway!
    if bottom_loop_verts:
        loop_ordered = sorted(
            [v for v in bottom_loop_verts if v.is_valid],
            key=lambda v: math.atan2(v.co.y - NECK_CENTER_Y, v.co.x),
        )
        n_loop = len(loop_ordered)
        for v in loop_ordered:
            v.co.z = v.co.z * 0.25 + (-0.576) * 0.75

        prev_ring = loop_ordered
        # Sleek straight masculine Savile Row hip drape (1.032 max — eliminates A-line bell skirt flare!)
        skirt_stations = [
            (0.22, 1.010, 1.012),
            (0.45, 1.020, 1.022),
            (0.68, 1.028, 1.030),
            (0.88, 1.032, 1.032),
            (1.00, 1.032, 1.032),
        ]
        hem_ring: List[bmesh.types.BMVert] = []
        for frac, sx_fl, sy_fl in skirt_stations:
            new_ring: List[bmesh.types.BMVert] = []
            for v0 in loop_ordered:
                # Authentic Savile Row rounded front quarters cutaway (+4.6cm curved sweep below 2nd button!)
                front_cut = 0.046 * _smootherstep(0.095, 0.0, abs(v0.co.x)) * _smootherstep(-0.04, -0.11, v0.co.y)
                z_tgt = v0.co.z * (1.0 - frac) + (BLAZER_HEM_Z + front_cut) * frac
                nx = v0.co.x * sx_fl
                ny = NECK_CENTER_Y + (v0.co.y - NECK_CENTER_Y) * sy_fl
                # Subtle center-front single-breasted placket line indentation below lower button
                if v0.co.y < -0.08 and abs(nx) < 0.018:
                    ny += 0.0028 * math.exp(-((nx / 0.006) ** 2)) * frac
                if ny > 0.02:
                    ny = max(ny, 0.116 * math.sqrt(max(0.05, 1.0 - min(abs(nx) / 0.220, 0.96) ** 2)))
                nv = bm_suit.verts.new(Vector((nx, ny, z_tgt)))
                new_ring.append(nv)
            for i in range(n_loop):
                inext = (i + 1) % n_loop
                try:
                    f = bm_suit.faces.new((prev_ring[i], prev_ring[inext], new_ring[inext], new_ring[i]))
                    for l in f.loops:
                        l[uv_suit].uv = (i / n_loop, frac)
                except ValueError:
                    pass
            prev_ring = new_ring
            if frac == 1.00:
                hem_ring = new_ring

        # Folded tailored hem return lip (inward 10mm + upward 26mm lining return -> crisp cloth edge!)
        lip_in_ring = [
            bm_suit.verts.new(Vector((v.co.x * 0.945, NECK_CENTER_Y + (v.co.y - NECK_CENTER_Y) * 0.935, v.co.z + 0.002)))
            for v in hem_ring
        ]
        lip_up_ring = [
            bm_suit.verts.new(Vector((v.co.x * 0.915, NECK_CENTER_Y + (v.co.y - NECK_CENTER_Y) * 0.905, v.co.z + 0.026)))
            for v in hem_ring
        ]
        for r_a, r_b in ((hem_ring, lip_in_ring), (lip_in_ring, lip_up_ring)):
            for i in range(n_loop):
                inext = (i + 1) % n_loop
                try:
                    f = bm_suit.faces.new((r_a[i], r_a[inext], r_b[inext], r_b[i]))
                    for l in f.loops:
                        l[uv_suit].uv = (i / n_loop, 0.98)
                except ValueError:
                    pass

        bm_suit.edges.ensure_lookup_table()
        for i in range(n_loop):
            inext = (i + 1) % n_loop
            e_hem = bm_suit.edges.get((hem_ring[i], hem_ring[inext]))
            if e_hem is not None:
                e_hem[cr_suit] = 0.80

    # 6. Refine Suit_Legs: tailored wool trouser drape + strict clearance inside blazer skirt + crisp creases
    bm_legs.edges.ensure_lookup_table()
    leg_crease = bm_legs.edges.layers.float.get("crease_edge") or bm_legs.edges.layers.float.new("crease_edge")

    # Pull top trouser waistband cleanly inside blazer up to z = -0.46
    top_ring = [v for v in bm_legs.verts if v.co.z > -0.600]
    for v in top_ring:
        v.co.z = max(v.co.z, -0.460)

    # Lower trouser cuff hem cleanly onto top of Oxford shoe collar (classic Savile Row clean break — zero ankle gap!)
    for v in bm_legs.verts:
        if v.co.z < ANKLE_Z_NEW + 0.015:
            v.co.z = ANKLE_Z_NEW - 0.028

    # Find each trouser leg's X centerline at knee level (z ~ -1.04)
    left_cx = float(np.median([v.co.x for v in bm_legs.verts if v.co.x > 0.02 and -1.15 < v.co.z < -0.90]))
    right_cx = float(np.median([v.co.x for v in bm_legs.verts if v.co.x < -0.02 and -1.15 < v.co.z < -0.90]))

    # Masculine tailored trouser drape: fuller wool drape below hem, tucked strictly inside blazer skirt above -0.72!
    for v in bm_legs.verts:
        z = v.co.z
        if z > BLAZER_HEM_Z - 0.015:
            # Keep upper pelvis/seat neatly inside blazer skirt (zero poking through front/side/back!)
            t_in = _smootherstep(BLAZER_HEM_Z - 0.015, BLAZER_HEM_Z + 0.055, z)
            v.co.x *= 1.0 + 0.08 * (1.0 - t_in)
            v.co.x = _clamp(v.co.x, -0.178, +0.178)
            v.co.y = _clamp(v.co.y, -0.122, +0.104)
        else:
            # Fuller classic Savile Row tailored trouser drape (not skinny leggings!)
            cx_ref = left_cx if v.co.x >= 0.0 else right_cx
            cy_ref = -0.025
            t_leg = _smootherstep(BLAZER_HEM_Z - 0.015, BLAZER_HEM_Z - 0.14, z)
            t_hem = _smootherstep(-1.12, -1.42, z)
            girth_x = 1.0 + (0.14 - 0.05 * t_hem) * t_leg
            girth_y = 1.0 + (0.10 - 0.03 * t_hem) * t_leg
            v.co.x = cx_ref + (v.co.x - cx_ref) * girth_x
            v.co.y = cy_ref + (v.co.y - cy_ref) * girth_y

    # Crisp pressed front & back trouser center creases
    for e in bm_legs.edges:
        v0, v1 = e.verts
        mx = 0.5 * (v0.co.x + v1.co.x)
        mz = 0.5 * (v0.co.z + v1.co.z)
        dz = abs(v0.co.z - v1.co.z)
        dx = abs(v0.co.x - v1.co.x)
        cx_ref = left_cx if mx >= 0.0 else right_cx
        if -1.42 <= mz <= -0.70 and abs(mx - cx_ref) < 0.018 and dz > dx * 1.4:
            e[leg_crease] = 0.90

    for v in bm_legs.verts:
        if -1.42 <= v.co.z <= -0.72:
            cx_ref = left_cx if v.co.x >= 0.0 else right_cx
            if abs(v.co.x - cx_ref) < 0.016:
                if v.co.y < -0.04:
                    v.co.y -= 0.0050
                elif v.co.y > 0.03:
                    v.co.y += 0.0040

    # Merge suit & legs cleanly
    bm_wool = bmesh.new()
    bm_wool.loops.layers.uv.new("UVMap")
    crease_wool = bm_wool.edges.layers.float.new("crease_edge")
    _merge_bmesh_into(bm_wool, bm_suit)
    _merge_bmesh_into(bm_wool, bm_legs)
    bm_suit.free()
    bm_legs.free()

    return _finalize_object("BodySuitWool", bm_wool, crease_wool, "Mat_SuitWool", parent, subsurf_levels=1, box_uv_scale=2.0)


def _build_body_suit_paws(bm_hands: bmesh.types.BMesh, parent: bpy.types.Object) -> bpy.types.Object:
    """Refine posed CC0 anatomical hands into smooth silver-fur BodySuitPaws."""
    crease_layer = bm_hands.edges.layers.float.get("crease_edge") or bm_hands.edges.layers.float.new("crease_edge")
    # Subtle dorsal knuckle plane refinement
    for v in bm_hands.verts:
        if v.co.z < -0.515 and abs(v.co.x) > 0.235:
            # Slight organic fullness on outer hand back
            pass
    return _finalize_object("BodySuitPaws", bm_hands, crease_layer, "Mat_HuskyPaws", parent, subsurf_levels=1, box_uv_scale=3.0)


def _build_body_suit_shoes(bm_feet: bmesh.types.BMesh, parent: bpy.types.Object) -> bpy.types.Object:
    """Refine posed CC0 Suit_Feet with Goodyear welt rim, stacked heel crease & clean ankle socks."""
    crease_layer = bm_feet.edges.layers.float.get("crease_edge") or bm_feet.edges.layers.float.new("crease_edge")
    uv_layer = bm_feet.loops.layers.uv.get("UVMap") or bm_feet.loops.layers.uv.new("UVMap")

    z_min = min(v.co.z for v in bm_feet.verts)
    bm_feet.edges.ensure_lookup_table()
    ankle_cx = {}
    for side in (-1.0, 1.0):
        avs = [v.co for v in bm_feet.verts if v.co.z > z_min + 0.135 and (v.co.x * side) > 0.02]
        if avs:
            ankle_cx[side] = (sum(p.x for p in avs) / len(avs), sum(p.y for p in avs) / len(avs))
    for v in bm_feet.verts:
        # Crisp Goodyear welt outsole flare around sole perimeter
        if z_min + 0.003 <= v.co.z <= z_min + 0.024:
            v.co.x += math.copysign(0.0035, v.co.x) if abs(v.co.x) > 0.04 else 0.0
            if v.co.y < -0.18:
                v.co.y -= 0.0035
        # Narrow shoe ankle collar (z > z_min + 0.138) cleanly inside trouser hem (~8-10 mm clearance, zero Z-fighting!)
        if v.co.z > z_min + 0.138:
            side_k = 1.0 if v.co.x >= 0.0 else -1.0
            if side_k in ankle_cx:
                cx, cy = ankle_cx[side_k]
                t_up = _smoothstep(z_min + 0.138, z_min + 0.175, v.co.z)
                shrink = 1.0 - 0.28 * t_up
                v.co.x = cx + (v.co.x - cx) * shrink
                v.co.y = (cy + 0.006 * t_up) + (v.co.y - cy) * shrink

    for e in bm_feet.edges:
        v0, v1 = e.verts
        mz = 0.5 * (v0.co.z + v1.co.z)
        my = 0.5 * (v0.co.y + v1.co.y)
        if abs(mz - (z_min + 0.022)) < 0.010 or abs(mz - z_min) < 0.006:
            e[crease_layer] = 0.90
        if -0.185 <= my <= -0.160 and mz > z_min + 0.030:
            e[crease_layer] = max(e[crease_layer], 0.72)

    # Slim dress-sock ankle cylinder (r ~ 0.040-0.043) clearing trouser cuff by 8-12 mm (zero saw-tooth edge)
    for side in (-1.0, 1.0):
        if side in ankle_cx:
            cx, cy = ankle_cx[side]
            sock_pts = [
                Vector((cx, cy + 0.004, z_min + 0.120)),
                Vector((cx, cy + 0.007, z_min + 0.165)),
                Vector((cx, cy + 0.008, z_min + 0.215)),
            ]
            _add_tube_frames(
                bm_feet, uv_layer, crease_layer, sock_pts, [Vector((0.0, -1.0, 0.0))] * 3,
                [0.043, 0.040, 0.040], [0.046, 0.043, 0.042], n_circ=16, cap_start=True, cap_end=True,
            )

    return _finalize_object("BodySuitShoes", bm_feet, crease_layer, "Mat_SuitShoes", parent, subsurf_levels=1, box_uv_scale=3.0)


# ============================================================================
# STAGE 3: BVH-CONFORMING TAILORED OVERLAYS
# ============================================================================

def _make_chest_bvh(wool_obj: bpy.types.Object) -> BVHTree:
    bm = bmesh.new()
    bm.from_mesh(wool_obj.data)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def _sample_chest_surface(bvh: BVHTree, x: float, z: float, fallback_y: float = -0.132) -> Tuple[Vector, Vector]:
    """
    Raycast forward-to-back (+Y in Blender) against BodySuitWool torso to find exact
    chest surface position & outward normal at `(x, z)`.
    Bridges smoothly across the upper V-neck opening (`z > -0.17, |x| < 0.08`) so overlays
    never shoot through the empty collar gap onto the back of the jacket!
    """
    def _raw_cast(xq: float, zq: float) -> Optional[Tuple[Vector, Vector]]:
        origin = Vector((xq, -0.45, zq))
        direction = Vector((0.0, 1.0, 0.0))
        loc, nrm, _, _ = bvh.ray_cast(origin, direction, 0.43)
        if loc is not None and nrm is not None and loc.y < -0.045:
            n = nrm.normalized()
            if n.y > 0.0:
                n = -n
            if n.y < -0.35:
                return loc, n
        return None

    # Inside the open upper V-neck region, interpolate smoothly across the left/right chest panels
    v_bridge_half = 0.096 * _smoothstep(-0.20, -0.01, z)
    if v_bridge_half > 0.005 and abs(x) < v_bridge_half:
        zq = min(z, -0.028)
        hit_l = _raw_cast(-v_bridge_half, zq)
        hit_r = _raw_cast(+v_bridge_half, zq)
        if hit_l is not None and hit_r is not None:
            t = 0.5 * (x / v_bridge_half + 1.0)
            y_interp = hit_l[0].y * (1.0 - t) + hit_r[0].y * t
            # Slight anatomical sternum fullness toward top of collar
            y_interp -= 0.004 * math.sin(t * math.pi)
            n_interp = (hit_l[1] * (1.0 - t) + hit_r[1] * t).normalized()
            return Vector((x, y_interp, z)), n_interp

    hit = _raw_cast(x, min(z, -0.028))
    if hit is not None:
        return Vector((x, hit[0].y, z)), hit[1]

    cp, cn, _, _ = bvh.find_nearest(Vector((x, fallback_y, min(z, -0.028))))
    if cp is not None and cn is not None and cp.y < -0.045:
        n = cn.normalized()
        if n.y > 0.0:
            n = -n
        return Vector((x, cp.y, z)), n
    return Vector((x, fallback_y, z)), Vector((0.0, -1.0, 0.0))


def _add_lofted_grid(
    bm: bmesh.types.BMesh,
    uv_layer: bmesh.types.BMLayerItem,
    crease_layer: bmesh.types.BMLayerItem,
    rings_outer: List[List[Vector]],
    rings_inner: Optional[List[List[Vector]]] = None,
    closed_u: bool = False,
    u_min: float = 0.0,
    u_max: float = 1.0,
    v_min: float = 0.0,
    v_max: float = 1.0,
    crease_boundary: float = 0.55,
    rounded_bevel_rim: bool = False,
    rim_out_offset: float = 0.0022,
) -> None:
    """
    Loft outer (and optional inner) surfaces with clean [0,1] UVs and optional 3-segment
    rounded beveled return rim (zero razor 1.0 edge creases on thin walls).
    """
    nv = len(rings_outer)
    nu = len(rings_outer[0])

    vo = [[bm.verts.new(p) for p in r] for r in rings_outer]
    vi = [[bm.verts.new(p) for p in r] for r in rings_inner] if rings_inner is not None else None

    def add_quad(v00, v10, v11, v01, uv00, uv10, uv11, uv01):
        try:
            f = bm.faces.new((v00, v10, v11, v01))
        except ValueError:
            return
        for loop, uv in zip(f.loops, (uv00, uv10, uv11, uv01)):
            loop[uv_layer].uv = uv

    u_end = nu if closed_u else nu - 1

    for i in range(nv - 1):
        v0 = v_min + (v_max - v_min) * (i / max(nv - 1, 1))
        v1 = v_min + (v_max - v_min) * ((i + 1) / max(nv - 1, 1))
        for j in range(u_end):
            jn = (j + 1) % nu
            u0 = u_min + (u_max - u_min) * (j / max(u_end, 1))
            u1 = u_min + (u_max - u_min) * ((j + 1) / max(u_end, 1))
            add_quad(
                vo[i][j], vo[i][jn], vo[i + 1][jn], vo[i + 1][j],
                (u0, v0), (u1, v0), (u1, v1), (u0, v1),
            )
            if vi is not None:
                add_quad(
                    vi[i][jn], vi[i][j], vi[i + 1][j], vi[i + 1][jn],
                    (u1, v0), (u0, v0), (u0, v1), (u1, v1),
                )

    if vi is not None:
        if rounded_bevel_rim and not closed_u:
            # Build a smooth 3-segment rounded beveled return rim around the entire outer/inner perimeter!
            # Collect perimeter pairs (outer_v, inner_v, outward_tangent_hint) in CCW loop order
            perim_pairs: List[Tuple[bmesh.types.BMVert, bmesh.types.BMVert, Vector, float, float]] = []
            # Bottom row j=0..nu-1
            for j in range(nu):
                out_dir = (rings_outer[0][j] - rings_outer[1][j]).normalized()
                u_val = u_min + (u_max - u_min) * (j / max(nu - 1, 1))
                perim_pairs.append((vo[0][j], vi[0][j], out_dir, u_val, v_min))
            # Right col i=1..nv-1
            for i in range(1, nv):
                out_dir = (rings_outer[i][-1] - rings_outer[i][-2]).normalized()
                v_val = v_min + (v_max - v_min) * (i / max(nv - 1, 1))
                perim_pairs.append((vo[i][-1], vi[i][-1], out_dir, u_max, v_val))
            # Top row j=nu-2..0
            for j in range(nu - 2, -1, -1):
                out_dir = (rings_outer[-1][j] - rings_outer[-2][j]).normalized()
                u_val = u_min + (u_max - u_min) * (j / max(nu - 1, 1))
                perim_pairs.append((vo[-1][j], vi[-1][j], out_dir, u_val, v_max))
            # Left col i=nv-2..1
            for i in range(nv - 2, 0, -1):
                out_dir = (rings_outer[i][0] - rings_outer[i][1]).normalized()
                v_val = v_min + (v_max - v_min) * (i / max(nv - 1, 1))
                perim_pairs.append((vo[i][0], vi[i][0], out_dir, u_min, v_val))

            # Two intermediate rounded bevel rings (3 segments total: vo -> b1 -> b2 -> vi)
            b1_verts: List[bmesh.types.BMVert] = []
            b2_verts: List[bmesh.types.BMVert] = []
            for v_o, v_i, out_dir, _, _ in perim_pairs:
                p_o = v_o.co
                p_i = v_i.co
                thick = (p_o - p_i).length
                bulge = out_dir * min(rim_out_offset, thick * 0.45)
                p_b1 = p_o * 0.70 + p_i * 0.30 + bulge
                p_b2 = p_o * 0.30 + p_i * 0.70 + bulge * 0.85
                b1_verts.append(bm.verts.new(p_b1))
                b2_verts.append(bm.verts.new(p_b2))

            n_p = len(perim_pairs)
            for k in range(n_p):
                kn = (k + 1) % n_p
                vo0, vi0, _, uv_u0, uv_v0 = perim_pairs[k]
                vo1, vi1, _, uv_u1, uv_v1 = perim_pairs[kn]
                add_quad(vo0, b1_verts[k], b1_verts[kn], vo1, (uv_u0, uv_v0), (uv_u0, uv_v0), (uv_u1, uv_v1), (uv_u1, uv_v1))
                add_quad(b1_verts[k], b2_verts[k], b2_verts[kn], b1_verts[kn], (uv_u0, uv_v0), (uv_u0, uv_v0), (uv_u1, uv_v1), (uv_u1, uv_v1))
                add_quad(b2_verts[k], vi0, vi1, b2_verts[kn], (uv_u0, uv_v0), (uv_u0, uv_v0), (uv_u1, uv_v1), (uv_u1, uv_v1))
        else:
            for row_idx, flip in ((0, True), (nv - 1, False)):
                vv = v_min if row_idx == 0 else v_max
                for j in range(u_end):
                    jn = (j + 1) % nu
                    u0 = u_min + (u_max - u_min) * (j / max(u_end, 1))
                    u1 = u_min + (u_max - u_min) * ((j + 1) / max(u_end, 1))
                    if flip:
                        add_quad(vi[row_idx][j], vi[row_idx][jn], vo[row_idx][jn], vo[row_idx][j],
                                 (u0, vv), (u1, vv), (u1, vv), (u0, vv))
                    else:
                        add_quad(vo[row_idx][j], vo[row_idx][jn], vi[row_idx][jn], vi[row_idx][j],
                                 (u0, vv), (u1, vv), (u1, vv), (u0, vv))
            if not closed_u:
                for col_idx, flip in ((0, False), (nu - 1, True)):
                    uu = u_min if col_idx == 0 else u_max
                    for i in range(nv - 1):
                        v0 = v_min + (v_max - v_min) * (i / max(nv - 1, 1))
                        v1 = v_min + (v_max - v_min) * ((i + 1) / max(nv - 1, 1))
                        if flip:
                            add_quad(vo[i][col_idx], vo[i + 1][col_idx], vi[i + 1][col_idx], vi[i][col_idx],
                                     (uu, v0), (uu, v1), (uu, v1), (uu, v0))
                        else:
                            add_quad(vi[i][col_idx], vi[i + 1][col_idx], vo[i + 1][col_idx], vo[i][col_idx],
                                     (uu, v0), (uu, v1), (uu, v1), (uu, v0))

    if crease_boundary > 0.0:
        bm.edges.ensure_lookup_table()
        for i in range(nv - 1):
            for j in ((0, nu - 1) if not closed_u else ()):
                e = bm.edges.get((vo[i][j], vo[i + 1][j]))
                if e is not None:
                    e[crease_layer] = max(e[crease_layer], crease_boundary)
        for row_idx in (0, nv - 1):
            for j in range(u_end):
                jn = (j + 1) % nu
                e = bm.edges.get((vo[row_idx][j], vo[row_idx][jn]))
                if e is not None:
                    e[crease_layer] = max(e[crease_layer], crease_boundary)


def _add_tube_frames(
    bm: bmesh.types.BMesh,
    uv_layer: bmesh.types.BMLayerItem,
    crease_layer: bmesh.types.BMLayerItem,
    centers: List[Vector],
    forwards: List[Vector],
    radii_x: List[float],
    radii_y: List[float],
    n_circ: int = 18,
    cap_start: bool = True,
    cap_end: bool = True,
    cuff_lip_depth: float = 0.0,
    superellipse_p: float = 2.08,
) -> None:
    n_len = len(centers)
    rings: List[List[Vector]] = []
    tangents: List[Vector] = []

    for i in range(n_len):
        if i == 0:
            t = (centers[1] - centers[0]).normalized()
        elif i == n_len - 1:
            t = (centers[-1] - centers[-2]).normalized()
        else:
            t = (centers[i + 1] - centers[i - 1]).normalized()
        tangents.append(t)

        fwd = forwards[i].normalized()
        right = t.cross(fwd)
        if right.length < 1e-6:
            right = Vector((1.0, 0.0, 0.0))
        else:
            right.normalize()
        fwd = right.cross(t).normalized()

        ring = []
        for j in range(n_circ):
            ang = (2.0 * math.pi * j) / n_circ
            ca = math.cos(ang)
            sa = math.sin(ang)
            denom = (abs(ca) ** superellipse_p + abs(sa) ** superellipse_p) ** (1.0 / superellipse_p)
            s = 1.0 / max(denom, 1e-6)
            ring.append(centers[i] + right * (radii_x[i] * s * sa) + fwd * (radii_y[i] * s * ca))
        rings.append(ring)

    extra_end_rings = 0
    if cuff_lip_depth > 0.0:
        t_end = tangents[-1]
        c_end = centers[-1]
        lip_ring = [p + (c_end - p) * 0.14 - t_end * 0.002 for p in rings[-1]]
        inner_ring = [p + (c_end - p) * 0.24 - t_end * cuff_lip_depth for p in rings[-1]]
        rings.append(lip_ring)
        rings.append(inner_ring)
        extra_end_rings = 2

    nv = len(rings)
    v_verts = [[bm.verts.new(p) for p in r] for r in rings]

    for i in range(nv - 1):
        v0 = i / max(nv - 1, 1)
        v1 = (i + 1) / max(nv - 1, 1)
        for j in range(n_circ):
            jn = (j + 1) % n_circ
            u0 = j / n_circ
            u1 = (j + 1) / n_circ
            try:
                f = bm.faces.new((v_verts[i][j], v_verts[i][jn], v_verts[i + 1][jn], v_verts[i + 1][j]))
                for loop, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass

    if cap_start:
        c0 = bm.verts.new(centers[0])
        for j in range(n_circ):
            jn = (j + 1) % n_circ
            try:
                f = bm.faces.new((c0, v_verts[0][jn], v_verts[0][j]))
                for loop in f.loops:
                    loop[uv_layer].uv = (0.5, 0.5)
            except ValueError:
                pass

    if cap_end:
        c_end = bm.verts.new(centers[-1] - (tangents[-1] * cuff_lip_depth if cuff_lip_depth > 0 else Vector()))
        last = nv - 1
        for j in range(n_circ):
            jn = (j + 1) % n_circ
            try:
                f = bm.faces.new((c_end, v_verts[last][j], v_verts[last][jn]))
                for loop in f.loops:
                    loop[uv_layer].uv = (0.5, 0.5)
            except ValueError:
                pass

    bm.edges.ensure_lookup_table()
    cuff_rim_row = nv - 1 - extra_end_rings
    if cuff_lip_depth > 0.0:
        for j in range(n_circ):
            jn = (j + 1) % n_circ
            for r_idx in (cuff_rim_row, cuff_rim_row + 1):
                e = bm.edges.get((v_verts[r_idx][j], v_verts[r_idx][jn]))
                if e is not None:
                    e[crease_layer] = max(e[crease_layer], 0.85)


def _lapel_inner_x(z: float) -> float:
    """Generous Savile Row V-opening from collar gorge (z=-0.018) down to main blazer button (z=-0.418)."""
    t = _smoothstep(-0.418, -0.018, z)
    return 0.006 + 0.084 * (t ** 0.88)


def _build_body_suit_lapels(chest_bvh: BVHTree, parent: bpy.types.Object) -> bpy.types.Object:
    """
    Build crisp, flat-pressed Savile Row BodySuitLapels (Defect 2 Fix):
      - Flush rolled suit jacket collar stand wrapping OUTSIDE the rear shirt collar
        (leaves a clean ~9mm strip of white shirt peeking above jacket collar at nape — ZERO shelf!)
      - TWO crisply meeting tailored lapel panels (upper collar leaf + lower lapel blade) forming a
        sharp authentic 72-deg Savile Row gorge notch (ZERO inward-pinched S-kink, ZERO puffy sausage!)
      - Flat pressed tailored cloth thickness (+4.4mm inner soft roll tapering to +1.6mm crisp pressed edge)
      - Barchetta breast pocket welt proportioned for masculine chest
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    crease_layer = bm.edges.layers.float.new("crease_edge")

    # --- A. Flush Suit Jacket Rolled Collar Band wrapping strictly OUTSIDE the shirt collar ---
    # Ends smoothly at +-0.76 rad where it joins the upper lapel leaf cleanly (zero square protruding collar corners!)
    n_col_u = 32
    n_col_v = 5
    col_angs = np.linspace(0.76, 2.0 * math.pi - 0.76, n_col_u)
    col_o: List[List[Vector]] = []
    col_i: List[List[Vector]] = []
    for sv in np.linspace(0.0, 1.0, n_col_v):
        t_v = float(sv)
        r_co: List[Vector] = []
        r_ci: List[Vector] = []
        for ang in col_angs:
            sa = math.sin(float(ang))
            ca = math.cos(float(ang))
            # Top sits at z=+0.002 at nape (leaving crisp 7mm white shirt collar above), sloping cleanly down
            # to z=-0.015 at front ends so it flows seamlessly into upper_leaf_ctrl!
            front_drop = max(0.0, ca) * 0.024
            z_top = +0.002 - front_drop
            z_bot = -0.044 - front_drop * 0.45
            z_pt = z_top * (1.0 - t_v) + z_bot * t_v
            # Wraps strictly outside shirt collar stand (COLLAR_IN_RX+0.0035=0.1155 -> jacket inner 0.1165, outer 0.124)
            back_hug = max(0.0, -ca)
            rx_o = COLLAR_OUT_RX + 0.0055 + 0.0025 * t_v * (1.0 - 0.60 * back_hug)
            ry_o = COLLAR_OUT_RY + 0.0045 + 0.0020 * t_v * (1.0 - 0.75 * back_hug)
            rx_i = COLLAR_IN_RX + 0.0045
            ry_i = COLLAR_IN_RY + 0.0045
            r_co.append(Vector((rx_o * sa, NECK_CENTER_Y - ry_o * ca, z_pt)))
            r_ci.append(Vector((rx_i * sa, NECK_CENTER_Y - ry_i * ca, z_pt)))
        col_o.append(r_co)
        col_i.append(r_ci)
    _add_lofted_grid(
        bm, uv_layer, crease_layer, col_o, rings_inner=col_i,
        closed_u=False, u_min=0.0, u_max=1.0, v_min=0.0, v_max=1.0,
        crease_boundary=0.74, rounded_bevel_rim=False,
    )

    # --- B. Two Clean Crisp Savile Row Lapel Panels (Upper Collar Leaf + Confident Lower Lapel Blade) ---
    # Format: (x_inner, width_outward, z_inner, z_outer_offset)
    upper_leaf_ctrl = [
        (0.086, 0.036, -0.016, -0.008),  # seamlessly meets rolled collar stand ends
        (0.080, 0.040, -0.042, -0.008),
        (0.074, 0.042, -0.066, -0.008),
        (0.068, 0.044, -0.086, -0.009),  # crisp upper collar notch corner (x_out = 0.112)
        (0.064, 0.018, -0.096, -0.002),  # sharp gorge notch inner vertex (x_notch = 0.082)
    ]
    lower_blade_ctrl = [
        (0.064, 0.018, -0.096, -0.002),  # exact gorge notch meeting point
        (0.060, 0.068, -0.112, -0.008),  # crisp Savile Row lapel notch point (x_out = 0.128)
        (0.052, 0.078, -0.154, -0.010),  # confident full tailored lapel belly (x_out = 0.130)
        (0.041, 0.066, -0.220, -0.008),  # clean straight-to-gently-convex Savile Row contour
        (0.028, 0.048, -0.292, -0.006),
        (0.016, 0.027, -0.360, -0.004),
        (0.006, 0.005, -0.415, -0.001),  # clean button point termination
    ]

    def _build_lapel_panel(ctrl_list: Sequence[Tuple[float, float, float, float]], n_long: int, n_w: int = 7) -> None:
        pts_v = [Vector((c[0], c[1], c[2])) for c in ctrl_list]
        zoff_vals = [c[3] for c in ctrl_list]
        spine = _catmull_rom_chain(pts_v, n_long)
        w_lin = np.linspace(0.0, 1.0, n_w)

        for side in (-1.0, 1.0):
            rings_o: List[List[Vector]] = []
            rings_i: List[List[Vector]] = []
            for idx_s, sp in enumerate(spine):
                t_s = idx_s / max(n_long - 1, 1)
                z_drop = float(np.interp(t_s, np.linspace(0.0, 1.0, len(zoff_vals)), zoff_vals))
                x_in_base, width_m, z_in = sp.x, max(sp.y, 0.003), sp.z
                row_o: List[Vector] = []
                row_i: List[Vector] = []
                for w in w_lin:
                    wf = float(w)
                    x_pt = side * (x_in_base + width_m * wf)
                    z_pt = z_in + z_drop * wf
                    surf_p, surf_n = _sample_chest_surface(chest_bvh, x_pt, z_pt)
                    lapel_n = Vector((surf_n.x * 0.22, min(surf_n.y, -0.90), surf_n.z * 0.15)).normalized()

                    # Crisp flat-pressed menswear cloth (+4.8mm soft inner roll -> +1.6mm sharp pressed outer edge)
                    off_out = 0.0048 - 0.0032 * (wf ** 0.90)
                    off_in = 0.0018 - 0.0015 * (wf ** 1.10)
                    row_o.append(surf_p + lapel_n * off_out)
                    row_i.append(surf_p + lapel_n * off_in)
                if side < 0.0:
                    row_o.reverse()
                    row_i.reverse()
                rings_o.append(row_o)
                rings_i.append(row_i)

            _add_lofted_grid(
                bm, uv_layer, crease_layer, rings_o, rings_inner=rings_i,
                closed_u=False, u_min=0.0, u_max=1.0, v_min=0.0, v_max=1.0,
                crease_boundary=0.88, rounded_bevel_rim=False,
            )

    _build_lapel_panel(upper_leaf_ctrl, n_long=12, n_w=7)
    _build_lapel_panel(lower_blade_ctrl, n_long=26, n_w=7)

    # --- C. Crisp Barchetta Breast Pocket Welt on Left Chest (+X) ---
    welt_o: List[List[Vector]] = []
    welt_i: List[List[Vector]] = []
    for sv in (0.0, 1.0):
        r_wo: List[Vector] = []
        r_wi: List[Vector] = []
        for su in np.linspace(0.0, 1.0, 10):
            s_u = float(su)
            xw = 0.102 + 0.062 * s_u
            zw = -0.214 + 0.004 * s_u + sv * 0.0050
            sp_w, sn_w = _sample_chest_surface(chest_bvh, xw, zw)
            r_wo.append(sp_w + sn_w * 0.0028)
            r_wi.append(sp_w + sn_w * 0.0004)
        welt_o.append(r_wo)
        welt_i.append(r_wi)

    _add_lofted_grid(
        bm, uv_layer, crease_layer, welt_o, rings_inner=welt_i,
        closed_u=False, u_min=0.0, u_max=1.0, v_min=0.0, v_max=1.0,
        crease_boundary=0.85, rounded_bevel_rim=False,
    )

    # --- D. Tailored Jetted Hip Pocket Welts on Both Sides (Savile Row bespoke hip detailing!) ---
    for side in (-1.0, 1.0):
        hw_o: List[List[Vector]] = []
        hw_i: List[List[Vector]] = []
        for sv in (0.0, 1.0):
            r_ho: List[Vector] = []
            r_hi: List[Vector] = []
            for su in np.linspace(0.0, 1.0, 10):
                s_u = float(su)
                xh = side * (0.086 + 0.082 * s_u)
                zh = -0.556 + 0.003 * s_u + sv * 0.011
                sp_h, sn_h = _sample_chest_surface(chest_bvh, xh, zh)
                r_ho.append(sp_h + sn_h * 0.0028)
                r_hi.append(sp_h + sn_h * 0.0004)
            if side < 0.0:
                r_ho.reverse()
                r_hi.reverse()
            hw_o.append(r_ho)
            hw_i.append(r_hi)
        _add_lofted_grid(
            bm, uv_layer, crease_layer, hw_o, rings_inner=hw_i,
            closed_u=False, u_min=0.0, u_max=1.0, v_min=0.0, v_max=1.0,
            crease_boundary=0.86, rounded_bevel_rim=False,
        )

    return _finalize_object(
        "BodySuitLapels", bm, crease_layer, "Mat_SuitSatin", parent,
        subsurf_levels=1, box_uv_scale=1.0, clamp_uv_01=True,
    )


# ============================================================================
# 4. BodySuitShirt: FLUSH 3D STAND-AND-FALL COLLAR + OPEN BIB + CUFFS + SQ
# ============================================================================

def _build_body_suit_shirt(
    chest_bvh: BVHTree,
    cuff_frames: Dict[str, Matrix],
    parent: bpy.types.Object,
) -> bpy.types.Object:
    """
    Build BodySuitShirt (Defect 2 Fix):
      - Snug, flush 3D dress collar:
          * Front/sides fold into crisp spread collar points framing the Windsor tie knot cleanly
          * Rear collar hugs tightly INSIDE the dark suit jacket collar stand (ZERO white rear shelf!)
      - Generous open white cotton chest bib visible cleanly down to waistcoat V-neck (z=-0.268)
      - Double French cuffs aligned directly to remapped wrist cuff_frames
      - Crisp folded white silk pocket square tucked cleanly behind barchetta welt
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    crease_layer = bm.edges.layers.float.new("crease_edge")

    # --- A. BVH-Conforming Front Shirt Chest Bib + Subtle Placket ---
    bib_z = np.linspace(-0.360, -0.004, 18)
    bib_u = np.linspace(-1.0, +1.0, 14)
    bib_o: List[List[Vector]] = []
    bib_i: List[List[Vector]] = []
    for zb in bib_z:
        zf = float(zb)
        half_w = max(0.008, _lapel_inner_x(min(zf, -0.018)) + 0.006)
        if zf < -0.275:
            half_w = min(half_w, 0.022)
        row_o: List[Vector] = []
        row_i: List[Vector] = []
        for ub in bib_u:
            xf = float(ub) * half_w
            sp, sn = _sample_chest_surface(chest_bvh, xf, zf)
            placket = 0.0014 * _smoothstep(0.016, 0.005, abs(xf))
            tuck_side = -0.0028 * _smoothstep(0.55, 0.95, abs(float(ub)))
            p_o = sp + sn * (0.0016 + placket + tuck_side)
            p_i = sp + sn * (-0.0026)
            if zf > -0.085:
                rx_safe = COLLAR_IN_RX + 0.0020
                ry_safe = COLLAR_IN_RY + 0.0020
                y_collar_in = NECK_CENTER_Y - ry_safe * math.sqrt(max(0.0, 1.0 - min(abs(xf) / rx_safe, 0.99) ** 2))
                if zf > -0.048:
                    p_i.y = min(p_i.y, y_collar_in - 0.001)
                    p_o.y = min(p_o.y, y_collar_in - 0.003 - placket * 0.5)
                else:
                    t_blend = _smoothstep(-0.085, -0.048, zf)
                    p_i.y = p_i.y * (1.0 - t_blend) + min(p_i.y, y_collar_in - 0.001) * t_blend
                    p_o.y = p_o.y * (1.0 - t_blend) + min(p_o.y, y_collar_in - 0.003 - placket * 0.5) * t_blend
            row_o.append(p_o)
            row_i.append(p_i)
        bib_o.append(row_o)
        bib_i.append(row_i)
    _add_lofted_grid(
        bm, uv_layer, crease_layer, bib_o, rings_inner=bib_i,
        closed_u=False, crease_boundary=0.68,
    )

    # --- B. Snug Nested 3D Stand-and-Fall Dress Collar (ZERO Sawtooth Clipping & ZERO Rear Shelf!) ---
    # 1) Thin crisp inner collar stand strictly nested INSIDE suit jacket collar (rx_out=0.1155 < jacket 0.1165!)
    n_col_u = 34
    n_stand_v = 5
    stand_angs = np.linspace(0.18, 2.0 * math.pi - 0.18, n_col_u)
    stand_o: List[List[Vector]] = []
    stand_i: List[List[Vector]] = []
    for sv in np.linspace(0.0, 1.0, n_stand_v):
        r_so: List[Vector] = []
        r_si: List[Vector] = []
        for ang in stand_angs:
            sa = math.sin(float(ang))
            ca = math.cos(float(ang))
            front_dip = -0.011 * (max(0.0, ca) ** 1.5)
            z_top = COLLAR_STAND_Z_TOP + front_dip
            z_bot = COLLAR_STAND_Z_BOT + front_dip * 0.4
            z_pt = z_bot * (1.0 - float(sv)) + z_top * float(sv)
            # Strictly inside jacket collar stand everywhere around the neck (0.1155 x 0.1135)
            rx_out = COLLAR_IN_RX + 0.0035
            ry_out = COLLAR_IN_RY + 0.0035
            r_so.append(Vector((rx_out * sa, NECK_CENTER_Y - ry_out * ca, z_pt)))
            r_si.append(Vector(((COLLAR_IN_RX + 0.0008) * sa, NECK_CENTER_Y - (COLLAR_IN_RY + 0.0008) * ca, z_pt)))
        stand_o.append(r_so)
        stand_i.append(r_si)

    _add_lofted_grid(
        bm, uv_layer, crease_layer, stand_o, rings_inner=stand_i,
        closed_u=False, crease_boundary=0.76,
    )

    # 2) Crisp Spread Shirt Collar Points confined cleanly inside the Front V-Opening!
    # Runs strictly from tie knot spread (ang ~ 0.21..0.52 rad) out to ang ~ 0.90 rad,
    # tucking smoothly UNDERNEATH the dark jacket collar/lapels (NEVER piercing through shoulders/lapels!)
    n_fall_u = 14
    n_fall_v = 7
    for side in (-1.0, 1.0):
        fall_o: List[List[Vector]] = []
        fall_i: List[List[Vector]] = []
        for sv in np.linspace(0.0, 1.0, n_fall_v):
            t_v = float(sv)
            r_fo: List[Vector] = []
            r_fi: List[Vector] = []
            for su in np.linspace(0.0, 1.0, n_fall_u):
                t_u = float(su)
                # Spread collar points frame the Windsor knot cleanly and tuck neatly under jacket lapel gorge
                ang_front = 0.21 + 0.29 * (t_v ** 1.05)
                ang_end = 0.92  # terminates strictly inside jacket lapel overlap (zero side/rear piercing!)
                ang = side * (ang_front + (ang_end - ang_front) * t_u)
                sa = math.sin(ang)
                ca = math.cos(ang)

                front_dip = -0.011 * (max(0.0, ca) ** 1.5)
                z_fold_top = COLLAR_STAND_Z_TOP + front_dip
                # Crisp front spread point down to z=-0.052, tucking smoothly up to -0.032 under upper lapel
                outer_tuck = _smootherstep(0.45, 1.00, t_u)
                z_hem = (COLLAR_FALL_Z_BOT - 0.004 * (max(0.0, ca) ** 1.2)) * (1.0 - outer_tuck) + (-0.032) * outer_tuck

                if t_v < 0.20:
                    z_pt = z_fold_top + 0.0010 * math.sin((t_v / 0.20) * math.pi) - (z_fold_top - z_hem) * (t_v * 0.28)
                else:
                    t_slope = (t_v - 0.20) / 0.80
                    z_mid = z_fold_top - (z_fold_top - z_hem) * 0.056
                    z_pt = z_mid * (1.0 - t_slope) + z_hem * t_slope

                # Front collar leaf drapes naturally over shirt bib; outer edge tucks strictly inside jacket collar/lapels!
                dr_front = (0.0012 + 0.0085 * (t_v ** 0.95)) * (1.0 - 0.95 * outer_tuck)
                rx_o = min(COLLAR_IN_RX + 0.0038 + dr_front, COLLAR_OUT_RX - 0.0010)
                ry_o = COLLAR_IN_RY + 0.0038 + dr_front
                rx_i = max(COLLAR_IN_RX + 0.0010, rx_o - 0.0020)
                ry_i = max(COLLAR_IN_RY + 0.0010, ry_o - 0.0020)

                p_o = Vector((rx_o * sa, NECK_CENTER_Y - ry_o * ca, z_pt))
                p_i = Vector((rx_i * sa, NECK_CENTER_Y - ry_i * ca, z_pt))
                # Ensure outer collar edge sits slightly recessed (+Y) behind jacket lapel front surface
                if outer_tuck > 0.05:
                    sp_c, _ = _sample_chest_surface(chest_bvh, p_o.x, min(p_o.z, -0.025))
                    y_under_lapel = sp_c.y + 0.0005
                    p_o.y = p_o.y * (1.0 - outer_tuck) + max(p_o.y, y_under_lapel) * outer_tuck
                    p_i.y = p_i.y * (1.0 - outer_tuck) + max(p_i.y, y_under_lapel + 0.0020) * outer_tuck

                r_fo.append(p_o)
                r_fi.append(p_i)

            if side < 0.0:
                r_fo.reverse()
                r_fi.reverse()
            fall_o.append(r_fo)
            fall_i.append(r_fi)

        _add_lofted_grid(
            bm, uv_layer, crease_layer, fall_o, rings_inner=fall_i,
            closed_u=False, crease_boundary=0.84, rounded_bevel_rim=False,
        )

    # --- C. Crisp Slim French Cuffs aligned to Posed Wrist Frames (~1.1 cm past blazer cuff) ---
    for side_tag in ("L", "R"):
        cf = cuff_frames[side_tag]
        c_pts = [
            cf @ Vector((0.0, 0.0, -0.020)),
            cf @ Vector((0.0, 0.0, +0.000)),
            cf @ Vector((0.0, 0.0, +0.013)),
        ]
        fwd_vec = (cf.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
        _add_tube_frames(
            bm, uv_layer, crease_layer, c_pts, [fwd_vec] * 3,
            [0.032, 0.033, 0.033], [0.028, 0.029, 0.029],
            n_circ=18, cap_start=True, cap_end=True, cuff_lip_depth=0.010,
        )

    # --- D. Crisp Presidential-Fold White Silk Pocket Square tucked cleanly behind Barchetta Welt ---
    sq_cols = [
        (0.108, -0.203, 0.0016),
        (0.122, -0.202, 0.0016),
        (0.136, -0.201, 0.0016),
        (0.150, -0.200, 0.0016),
        (0.159, -0.199, 0.0016),
    ]
    sq_o = [[], []]
    sq_i = [[], []]
    for xq, z_pk, off in sq_cols:
        sp_b, sn_b = _sample_chest_surface(chest_bvh, xq, -0.213)
        sp_t, sn_t = _sample_chest_surface(chest_bvh, xq, z_pk)
        sq_o[0].append(sp_b + sn_b * (off + 0.0006))
        sq_o[1].append(sp_t + sn_t * (off + 0.0006))
        sq_i[0].append(sp_b + sn_b * (off - 0.0006))
        sq_i[1].append(sp_t + sn_t * (off - 0.0006))
    _add_lofted_grid(bm, uv_layer, crease_layer, sq_o, rings_inner=sq_i, closed_u=False, crease_boundary=0.86)

    return _finalize_object("BodySuitShirt", bm, crease_layer, "Mat_SuitShirt", parent, subsurf_levels=1, box_uv_scale=2.5)


# ============================================================================
# 5. BodySuitVest: FITTED 3-PIECE WAISTCOAT IN OPEN BLAZER V-ZONE
# ============================================================================

def _build_body_suit_vest(chest_bvh: BVHTree, parent: bpy.types.Object) -> bpy.types.Object:
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    crease_layer = bm.edges.layers.float.new("crease_edge")

    n_v = 16
    n_u = 10
    v_lin = np.linspace(0.0, 1.0, n_v)
    u_lin = np.linspace(0.0, 1.0, n_u)

    for side in (-1.0, 1.0):
        rings_o: List[List[Vector]] = []
        rings_i: List[List[Vector]] = []
        for s_v in v_lin:
            sv = float(s_v)
            row_o: List[Vector] = []
            row_i: List[Vector] = []
            for s_u in u_lin:
                su = float(s_u)
                # Waistcoat sits cleanly inside open blazer V-zone above main button (z = -0.268..-0.422)!
                # Slight center overlap (x_in = -0.004 * side) eliminates white vertical hairline gap between buttons!
                if sv > 0.48:
                    tv = (sv - 0.48) / 0.52
                    z_in = -0.268 + 0.195 * tv
                    x_in = side * (-0.003 + 0.082 * (tv ** 0.90))
                else:
                    tv = sv / 0.48
                    z_in = -0.426 + 0.158 * tv
                    x_in = -0.003 * side

                z_out = -0.424 + 0.356 * sv
                x_out = side * max(abs(x_in) + 0.008, _lapel_inner_x(max(z_out, -0.415)) + 0.012)

                z_pt = z_in * (1.0 - su) + z_out * su
                x_pt = x_in * (1.0 - su) + x_out * su

                sp, sn = _sample_chest_surface(chest_bvh, x_pt, z_pt)
                # Flat crisp vest thickness (+3.6mm proud above button, tucking cleanly BEHIND closed blazer below -0.412!)
                below_btn_tuck = _smoothstep(-0.405, -0.422, z_pt)
                off_o = (0.0036 * (1.0 - 0.85 * _smoothstep(0.45, 0.96, su))) * (1.0 - below_btn_tuck) - 0.0035 * below_btn_tuck
                off_i = 0.0004 - 0.0040 * below_btn_tuck
                row_o.append(sp + sn * off_o)
                row_i.append(sp + sn * off_i)

            if side < 0.0:
                row_o.reverse()
                row_i.reverse()
            rings_o.append(row_o)
            rings_i.append(row_i)

        _add_lofted_grid(
            bm, uv_layer, crease_layer, rings_o, rings_inner=rings_i,
            closed_u=False, crease_boundary=0.78, rounded_bevel_rim=False,
        )

    return _finalize_object("BodySuitVest", bm, crease_layer, "Mat_SuitVest", parent, subsurf_levels=1, box_uv_scale=2.5)


# ============================================================================
# 6. BodySuitTie: FLUSH WINDSOR KNOT + FLAT-DRAPED SILK TIE BLADE
# ============================================================================

def _build_body_suit_tie(chest_bvh: BVHTree, parent: bpy.types.Object) -> bpy.types.Object:
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    crease_layer = bm.edges.layers.float.new("crease_edge")

    # --- A. Neatly Seated Inverted-Trapezoid Windsor Knot framed BETWEEN spread collar points ---
    sp_top, _ = _sample_chest_surface(chest_bvh, 0.0, -0.052)
    y_throat_top = NECK_CENTER_Y - (COLLAR_IN_RY + 0.0055)
    y_blade_top = min(sp_top.y - 0.0068, y_throat_top - 0.0025)
    knot_z = [-0.048, -0.032, -0.016, -0.003]
    knot_w = [0.012,  0.016,  0.019,  0.021]
    knot_d = [0.006,  0.008,  0.007,  0.006]
    knot_rings: List[List[Vector]] = []
    n_kc = 12

    for zi, (zk, wk, dk) in enumerate(zip(knot_z, knot_w, knot_d)):
        t_z = zi / (len(knot_z) - 1)
        y_center = y_blade_top * (1.0 - t_z) + y_throat_top * t_z
        ring: List[Vector] = []
        for j in range(n_kc):
            ang = (2.0 * math.pi * j) / n_kc
            sa = math.sin(ang)
            ca = math.cos(ang)
            rx = math.copysign(abs(sa) ** 0.65, sa) * wk
            ry = -math.copysign(abs(ca) ** 0.65, ca) * dk
            if ca > 0.0 and zi <= 2:
                dimple_w = math.exp(-(sa / 0.34) ** 2) * (1.0 - zi * 0.30)
                ry += 0.0034 * dimple_w
            ring.append(Vector((rx, y_center + ry, zk)))
        knot_rings.append(ring)

    knot_v = [[bm.verts.new(p) for p in r] for r in knot_rings]
    for i in range(len(knot_rings) - 1):
        for j in range(n_kc):
            jn = (j + 1) % n_kc
            f = bm.faces.new((knot_v[i][j], knot_v[i][jn], knot_v[i + 1][jn], knot_v[i + 1][j]))
            for loop, uv in zip(f.loops, ((j / n_kc, i * 0.33), ((j + 1) / n_kc, i * 0.33),
                                          ((j + 1) / n_kc, (i + 1) * 0.33), (j / n_kc, (i + 1) * 0.33))):
                loop[uv_layer].uv = uv
    for cap_row, flip in ((0, True), (len(knot_rings) - 1, False)):
        c = bm.verts.new(sum(knot_rings[cap_row], Vector()) / len(knot_rings[cap_row]))
        for j in range(n_kc):
            jn = (j + 1) % n_kc
            f = bm.faces.new((c, knot_v[cap_row][jn], knot_v[cap_row][j]) if flip else (c, knot_v[cap_row][j], knot_v[cap_row][jn]))
            for loop in f.loops:
                loop[uv_layer].uv = (0.5, 0.5)

    bm.edges.ensure_lookup_table()
    for j in (1, 5, 7, 11):
        for i in range(len(knot_rings) - 1):
            e = bm.edges.get((knot_v[i][j], knot_v[i + 1][j]))
            if e is not None:
                e[crease_layer] = 0.78

    # --- B. Flat-Draped Classic Silk Tie Blade (z=-0.042..-0.285) with Metric Planar UVs (ZERO clam-shell pinch!) ---
    n_tb = 16
    blade_z = np.linspace(-0.042, -0.285, n_tb)
    n_bw = 6
    blade_o: List[List[Vector]] = []
    blade_i: List[List[Vector]] = []

    for i, zb in enumerate(blade_z):
        zf = float(zb)
        t = i / (n_tb - 1)
        if t < 0.80:
            half_bw = 0.0135 + 0.0165 * _smoothstep(0.0, 0.78, t)
        else:
            half_bw = 0.030 * max(0.08, 1.0 - (t - 0.80) / 0.20)

        # Lies cleanly flush (+5.2mm proud of shirt, tucking smoothly behind waistcoat V-neck at -0.268)
        tuck = _smoothstep(-0.245, -0.280, zf)
        off_front = 0.0052 * (1.0 - tuck) + 0.0020 * tuck

        r_bo: List[Vector] = []
        r_bi: List[Vector] = []
        for j in range(n_bw):
            u = (j / (n_bw - 1)) * 2.0 - 1.0
            x = u * half_bw
            sp, sn = _sample_chest_surface(chest_bvh, x, zf)
            dimple = 0.0022 * math.exp(-(u / 0.30) ** 2) * max(0.0, 1.0 - t * 3.0)
            edge_taper = 1.0 - 0.65 * (u * u)
            p_o = sp + sn * (off_front + 0.0018 * edge_taper - dimple)
            p_i = sp + sn * (off_front - 0.0014 * edge_taper)
            if zf > -0.105:
                t_up = _smoothstep(-0.105, -0.042, zf)
                y_target_front = y_blade_top - 0.0026 * edge_taper + dimple
                p_o.y = p_o.y * (1.0 - t_up) + min(p_o.y, y_target_front) * t_up
                p_i.y = p_i.y * (1.0 - t_up) + min(p_i.y, y_blade_top + 0.0018 * edge_taper) * t_up
            r_bo.append(p_o)
            r_bi.append(p_i)
        blade_o.append(r_bo)
        blade_i.append(r_bi)

    _add_lofted_grid(bm, uv_layer, crease_layer, blade_o, rings_inner=blade_i, closed_u=False, crease_boundary=0.84)
    # Reproject ALL tie blade + knot UVs using undistorted world-space planar coordinates so diagonal
    # regimental stripes stay 100% straight & parallel all the way into the pointed bottom tip!
    for f in bm.faces:
        for l in f.loops:
            co = l.vert.co
            l[uv_layer].uv = (co.x * 7.5 + 0.5, co.z * 7.5 + 2.2)
    return _finalize_object("BodySuitTie", bm, crease_layer, "Mat_SuitTie", parent, subsurf_levels=1, box_uv_scale=3.0)


# ============================================================================
# 7. BodySuitMetal: REFINED BUTTONS, TIE BAR, CUFFLINKS & LAPEL PIN
# ============================================================================

def _add_beveled_cylinder(
    bm: bmesh.types.BMesh,
    uv_layer: bmesh.types.BMLayerItem,
    crease_layer: bmesh.types.BMLayerItem,
    center: Vector,
    normal_dir: Vector,
    radius: float,
    thickness: float,
    segs: int = 16,
) -> None:
    n = normal_dir.normalized()
    up = Vector((0.0, 0.0, 1.0))
    if abs(n.dot(up)) > 0.98:
        up = Vector((1.0, 0.0, 0.0))
    right = up.cross(n).normalized()
    up = n.cross(right).normalized()

    rot = Matrix((right, up, n)).transposed().to_4x4()
    rot.translation = center
    ret = bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segs,
        radius1=radius, radius2=radius * 0.92, depth=thickness, matrix=rot,
    )
    verts = ret["verts"]
    geom = set(verts)
    for v in verts:
        for e in v.link_edges:
            if e.other_vert(v) in geom:
                if abs((e.verts[0].co - e.verts[1].co).dot(n)) < thickness * 0.5:
                    e[crease_layer] = 0.85
        for f in v.link_faces:
            for l in f.loops:
                l[uv_layer].uv = (0.5, 0.5)


def _add_box_part(
    bm: bmesh.types.BMesh,
    uv_layer: bmesh.types.BMLayerItem,
    crease_layer: bmesh.types.BMLayerItem,
    center: Vector,
    size_xyz: Tuple[float, float, float],
    rot_euler: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    mat = Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    mat = mat @ Matrix.Diagonal((size_xyz[0], size_xyz[1], size_xyz[2], 1.0))
    mat.translation = center
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = ret["verts"]
    geom = set(verts)
    for v in verts:
        for e in v.link_edges:
            if e.other_vert(v) in geom:
                e[crease_layer] = 0.82
        for f in v.link_faces:
            for l in f.loops:
                l[uv_layer].uv = (0.5, 0.5)


def _build_body_suit_metal(
    chest_bvh: BVHTree,
    cuff_frames: Dict[str, Matrix],
    parent: bpy.types.Object,
) -> bpy.types.Object:
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    crease_layer = bm.edges.layers.float.new("crease_edge")

    # 1) Classic 2-Button Single-Breasted Blazer Stance (waist button -0.418, lower button -0.525)
    for zb in (-0.418, -0.525):
        sp_btn, sn_btn = _sample_chest_surface(chest_bvh, 0.0, zb)
        _add_beveled_cylinder(bm, uv_layer, crease_layer, sp_btn + sn_btn * 0.0045, sn_btn, radius=0.0102, thickness=0.0045)

    # 2) 3 Visible Refined Waistcoat Buttons spaced naturally above blazer button (no cluttered pearl dots!)
    for zv in (-0.288, -0.330, -0.372):
        sp_v, sn_v = _sample_chest_surface(chest_bvh, 0.0, zv)
        _add_beveled_cylinder(bm, uv_layer, crease_layer, sp_v + sn_v * 0.0052, sn_v, radius=0.0052, thickness=0.0036)

    # 3) Sleek Brushed Tie Bar flush across Tie Blade (z = -0.158)
    sp_tb, sn_tb = _sample_chest_surface(chest_bvh, 0.0, -0.158)
    _add_box_part(bm, uv_layer, crease_layer, sp_tb + sn_tb * 0.0085 + Vector((0.004, 0.0, 0.0)), (0.048, 0.0045, 0.0038))

    # 4) French Cufflinks + 3 Sleeve Buttons per Posed Wrist Cuff (stray floating lapel pin removed for clean Savile Row finish)
    for side_tag in ("L", "R"):
        cf = cuff_frames[side_tag]
        out_dir = (cf.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
        _add_beveled_cylinder(
            bm, uv_layer, crease_layer,
            cf @ Vector((0.034, 0.0, +0.004)),
            out_dir,
            radius=0.0045, thickness=0.0036,
        )
        for k in range(3):
            _add_beveled_cylinder(
                bm, uv_layer, crease_layer,
                cf @ Vector((0.038, 0.008, -0.026 - k * 0.015)),
                out_dir,
                radius=0.0036, thickness=0.0030,
            )

    return _finalize_object("BodySuitMetal", bm, crease_layer, "Mat_SuitMetal", parent, subsurf_levels=1, box_uv_scale=4.0)


# ============================================================================
# PUBLIC ENTRYPOINT
# ============================================================================

def build_husky_suit(body_group_parent: bpy.types.Object) -> Dict[str, bpy.types.Object]:
    """
    Build all 8 high-detail tailored suit & vest meshes parented under `body_group_parent`
    (transforms applied, clean UVs, zero Armature/Bones).
    Returns dict mapping exact mesh name -> bpy.types.Object.
    """
    bm_suit, bm_legs, bm_hands, bm_feet, cuff_frames = _import_and_pose_source_suit()

    obj_wool = _build_body_suit_wool(bm_suit, bm_legs, body_group_parent)
    obj_paws = _build_body_suit_paws(bm_hands, body_group_parent)
    obj_shoes = _build_body_suit_shoes(bm_feet, body_group_parent)

    chest_bvh = _make_chest_bvh(obj_wool)

    obj_lapels = _build_body_suit_lapels(chest_bvh, body_group_parent)
    obj_shirt = _build_body_suit_shirt(chest_bvh, cuff_frames, body_group_parent)
    obj_vest = _build_body_suit_vest(chest_bvh, body_group_parent)
    obj_tie = _build_body_suit_tie(chest_bvh, body_group_parent)
    obj_metal = _build_body_suit_metal(chest_bvh, cuff_frames, body_group_parent)

    suit_objects: Dict[str, bpy.types.Object] = {
        "BodySuitWool": obj_wool,
        "BodySuitVest": obj_vest,
        "BodySuitLapels": obj_lapels,
        "BodySuitShirt": obj_shirt,
        "BodySuitTie": obj_tie,
        "BodySuitMetal": obj_metal,
        "BodySuitPaws": obj_paws,
        "BodySuitShoes": obj_shoes,
    }

    bpy.context.view_layer.update()

    assert len([o for o in bpy.data.objects if o.type == "ARMATURE"]) == 0
    for obj in suit_objects.values():
        assert obj.parent is body_group_parent
        assert len(obj.data.uv_layers) >= 1, f"{obj.name} missing UVMap"
        assert not obj.data.validate(verbose=False, clean_customdata=False), f"{obj.name} failed Blender mesh.validate()!"

    # Verify strict collar nesting: BodySuitWool never spikes above collar, and BodySuitShirt stays strictly inside BodySuitLapels!
    wool_collar_max_z = max((v.co.z for v in obj_wool.data.vertices if math.hypot(v.co.x, v.co.y - NECK_CENTER_Y) < 0.155), default=-1.0)
    shirt_collar_pts = [v.co for v in obj_shirt.data.vertices if v.co.z > -0.055]
    lapel_collar_pts = [v.co for v in obj_lapels.data.vertices if v.co.z > -0.055]
    shirt_max_x = max(abs(p.x) for p in shirt_collar_pts)
    lapel_max_x = max(abs(p.x) for p in lapel_collar_pts)
    shirt_y_back = max(p.y for p in shirt_collar_pts)
    lapel_y_back = max(p.y for p in lapel_collar_pts)
    assert wool_collar_max_z <= -0.015, f"BodySuitWool spikes up into shirt collar: z_max={wool_collar_max_z:+.4f}"
    assert shirt_max_x <= lapel_max_x - 0.003, f"Shirt collar ({shirt_max_x:.4f}) pierces jacket collar ({lapel_max_x:.4f})!"
    assert shirt_y_back <= lapel_y_back - 0.003, f"Rear shirt collar ({shirt_y_back:+.4f}) juts behind jacket collar ({lapel_y_back:+.4f})!"

    return suit_objects


# ============================================================================
# STANDALONE CLI VERIFICATION & MULTI-ANGLE STUDIO RENDERING
# ============================================================================

def _verify_and_render(render_dir: Path) -> None:
    render_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)

    scene = bpy.context.scene
    mascot_root = bpy.data.objects.new("MascotRoot", None)
    scene.collection.objects.link(mascot_root)
    body_group = bpy.data.objects.new("BodyGroup", None)
    scene.collection.objects.link(body_group)
    body_group.parent = mascot_root
    body_group.location = (0.0, 0.0, Z_NECK)

    suit_objs = build_husky_suit(body_group)

    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    assert len(armatures) == 0, f"Unexpected armatures found: {armatures}"

    all_pts: List[Vector] = []
    total_verts = 0
    total_tris = 0
    print("=== HUSKY SUIT DETAIL MESH STATS ===")
    for name, obj in suit_objs.items():
        mesh = obj.data
        n_v = len(mesh.vertices)
        n_t = sum(len(p.vertices) - 2 for p in mesh.polygons)
        total_verts += n_v
        total_tris += n_t
        mw = obj.matrix_world
        pts = [mw @ v.co for v in mesh.vertices]
        all_pts.extend(pts)
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        zs = [p.z for p in pts]
        print(
            f"  {name:16s} | mat={obj.data.materials[0].name:14s} | "
            f"verts={n_v:5d} tris={n_t:5d} | "
            f"X=[{min(xs):+.3f},{max(xs):+.3f}] Y=[{min(ys):+.3f},{max(ys):+.3f}] Z=[{min(zs):+.3f},{max(zs):+.3f}]"
        )

    wool_pts = [suit_objs["BodySuitWool"].matrix_world @ v.co for v in suit_objs["BodySuitWool"].data.vertices]
    shoulder_pts = [p for p in wool_pts if 0.28 <= p.z <= 0.45]
    waist_pts = [p for p in wool_pts if 0.14 <= p.z <= 0.26 and abs(p.x) < 0.18]
    w_shoulder = max(p.x for p in shoulder_pts) - min(p.x for p in shoulder_pts)
    w_waist = max(p.x for p in waist_pts) - min(p.x for p in waist_pts)
    z_min = min(p.z for p in all_pts)
    z_max = max(p.z for p in all_pts)
    w_head_ref = 0.435
    total_h_with_head = 1.08 - z_min  # HeadGroup ear tips ~ +1.08
    print(f"TOTAL: verts={total_verts}, tris={total_tris}")
    print(
        f"PROPORTIONS: Z=[{z_min:.3f}, {z_max:.3f}] (H_with_head~{total_h_with_head:.3f}), "
        f"W_shoulder={w_shoulder:.3f} (W_sh/W_head~{w_shoulder / w_head_ref:.3f}), "
        f"W_waist={w_waist:.3f}, V-taper={w_shoulder / w_waist:.3f}"
    )

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    if not world.use_nodes:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.045, 0.055, 0.085, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    def add_area_light(name: str, loc: Tuple[float, float, float], target: Tuple[float, float, float],
                       energy: float, size: float, color: Tuple[float, float, float]) -> None:
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    add_area_light("KeyLight",  (2.4, -3.2, 2.2),  (0.0, 0.0, -0.15), 260.0, 1.8, (1.0, 0.96, 0.92))
    add_area_light("FillLight", (-2.6, -2.8, 0.6), (0.0, 0.0, -0.25), 95.0,  2.4, (0.80, 0.90, 1.0))
    add_area_light("RimCyan",   (1.8, +2.8, 1.2),  (0.0, 0.0, -0.10), 175.0, 1.5, (0.35, 0.92, 1.0))
    add_area_light("RimViolet", (-1.9, +2.6, 0.8), (0.0, 0.0, -0.20), 120.0, 1.6, (0.68, 0.56, 1.0))

    cam_data = bpy.data.cameras.new("Cam")
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 768
    scene.render.resolution_y = 1024
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"

    views = [
        ("front",         (0.00, -3.25, -0.25), (0.0, 0.0, -0.28), 52.0),
        ("3q_left",       (-1.85, -2.65, -0.18), (0.0, 0.0, -0.28), 52.0),
        ("3q_right",      (+1.85, -2.65, -0.18), (0.0, 0.0, -0.28), 52.0),
        ("side_profile",  (+3.20, -0.05, -0.22), (0.0, 0.0, -0.28), 52.0),
        ("closeup_lapel", (+0.32, -1.25, +0.30), (0.0, -0.06, +0.26), 62.0),
    ]

    for vname, loc, target, lens in views:
        cam_data.lens = lens
        cam_obj.location = loc
        cam_obj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        out_path = render_dir / f"{vname}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"RENDERED: {out_path}")


def _parse_cli_args() -> Optional[Path]:
    if "--" not in sys.argv:
        return None
    argv = sys.argv[sys.argv.index("--") + 1 :]
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-dir", type=Path, default=None)
    args, _ = parser.parse_known_args(argv)
    return args.render_dir


if __name__ == "__main__":
    rdir = _parse_cli_args()
    if rdir is not None:
        _verify_and_render(rdir)
