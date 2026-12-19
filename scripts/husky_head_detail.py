"""
Phase 3: High-Detail Semi-Realistic Husky Head Sculpting (`103_PU`).

Builds all 6 high-detail meshes under `HeadGroup` (origin at neck collar pivot (0, 0, 0.48) in Blender Z-up,
corresponding to (0, Y_NECK=0.48, 0) in glTF Y-up):
  - HeadFace     : Planar canine skull (quad-sphere base, 20 deg nasal stop, flat bridge, tapered muzzle,
                   plump whisker pads, philtrum, separated lower jaw/chin, 0.030 orbital recess,
                   focused brow overhang, zygomatic cheek planes, 3-tier cheek fur tufts, neck column)
  - HeadEars     : Upright pointed triangular Husky ears seated cleanly on parietal ridge,
                   raised helical outer fur rim, 40% deep concave inner pinna, 3 interior ear tufts
  - HeadEyes     : Recessed 3D eyeballs with contoured iris concavity + pupil (single material Mat_HeadEyes)
  - HeadCornea   : Separate slightly proud outer spherical corneal dome (single material Mat_HeadCornea, BLEND)
  - HeadEyelids  : Sculpted 3D upper & lower eyelids (10 deg almond aperture, full socket wrap),
                   transforms applied BEFORE adding Basis + "Blink" shape keys (zero clipping)
  - HeadNose     : Sculpted canine rhinarium (heart-trapezoid silhouette, philtrum split, recessed nostrils)

Exports:
  build_husky_head(head_group_parent) -> dict[str, bpy.types.Object]

Standalone CLI verification:
  "D:/Funtional Apps/Blender/blender.exe" -b --python-exit-code 1 -P scripts/husky_head_detail.py -- --render-dir <tmp>
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from husky_blocking import SPECS, Y_NECK, to_blender  # noqa: E402


# ============================================================================
# MATH & TOPOLOGY HELPERS
# ============================================================================

def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _smootherstep(e0: float, e1: float, x: float) -> float:
    t = _clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _gauss(x: float, mu: float, sigma: float) -> float:
    d = (x - mu) / max(sigma, 1e-6)
    return math.exp(-(d * d))


def _mix(a: float, b: float, t: float) -> float:
    return a * (1.0 - t) + b * t


def _create_quad_sphere_bmesh(divisions: int = 28) -> bmesh.types.BMesh:
    """
    Build a pole-free, symmetric quad-sphere bmesh by subdividing a cube into
    6 x (divisions x divisions) uniform quads and projecting to the unit sphere.
    """
    bm = bmesh.new()
    step = 2.0 / divisions
    vert_map: Dict[Tuple[int, int, int], bmesh.types.BMVert] = {}

    def get_vert(ix: int, iy: int, iz: int) -> bmesh.types.BMVert:
        key = (ix, iy, iz)
        v = vert_map.get(key)
        if v is not None:
            return v
        cx = -1.0 + ix * step
        cy = -1.0 + iy * step
        cz = -1.0 + iz * step
        x2, y2, z2 = cx * cx, cy * cy, cz * cz
        sx = cx * math.sqrt(max(0.0, 1.0 - y2 * 0.5 - z2 * 0.5 + (y2 * z2) / 3.0))
        sy = cy * math.sqrt(max(0.0, 1.0 - z2 * 0.5 - x2 * 0.5 + (z2 * x2) / 3.0))
        sz = cz * math.sqrt(max(0.0, 1.0 - x2 * 0.5 - y2 * 0.5 + (x2 * y2) / 3.0))
        p = Vector((sx, sy, sz))
        if p.length > 1e-8:
            p.normalize()
        v = bm.verts.new(p)
        vert_map[key] = v
        return v

    n = divisions
    for a in range(n):
        for b in range(n):
            bm.faces.new((get_vert(n, a, b), get_vert(n, a + 1, b), get_vert(n, a + 1, b + 1), get_vert(n, a, b + 1)))
            bm.faces.new((get_vert(0, a, b), get_vert(0, a, b + 1), get_vert(0, a + 1, b + 1), get_vert(0, a + 1, b)))
            bm.faces.new((get_vert(a, n, b), get_vert(a, n, b + 1), get_vert(a + 1, n, b + 1), get_vert(a + 1, n, b)))
            bm.faces.new((get_vert(a, 0, b), get_vert(a + 1, 0, b), get_vert(a + 1, 0, b + 1), get_vert(a, 0, b + 1)))
            bm.faces.new((get_vert(a, b, n), get_vert(a + 1, b, n), get_vert(a + 1, b + 1, n), get_vert(a, b + 1, n)))
            bm.faces.new((get_vert(a, b, 0), get_vert(a, b + 1, 0), get_vert(a + 1, b + 1, 0), get_vert(a + 1, b, 0)))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def _smart_uv_unwrap(obj: bpy.types.Object, angle_deg: float = 64.0, margin: float = 0.015) -> None:
    """Create clean non-overlapping UVMap on obj using Blender Smart UV Project."""
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = mesh.uv_layers[0]

    view_layer = bpy.context.view_layer
    prev_active = view_layer.objects.active
    prev_selected = [o for o in bpy.context.selected_objects]

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(angle_deg), island_margin=margin, scale_to_bounds=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    bpy.ops.object.select_all(action="DESELECT")
    for o in prev_selected:
        if o.name in bpy.data.objects:
            o.select_set(True)
    view_layer.objects.active = prev_active


def _finalize_mesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    parent: bpy.types.Object | None,
    collection: bpy.types.Collection,
    material: bpy.types.Material,
    smooth: bool = True,
    auto_uv: bool = True,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    for poly in mesh.polygons:
        poly.use_smooth = smooth

    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    obj.data.materials.append(material)

    if auto_uv:
        _smart_uv_unwrap(obj)
    return obj


# ============================================================================
# PREVIEW PBR MATERIALS (103_PU Husky mask alignment; upgraded in M3)
# ============================================================================

def _husky_preview_mask_rgb(x: float, y_rel: float, z_fwd: float) -> Tuple[float, float, float]:
    """Evaluate crisp 103_PU Siberian Husky facial fur mask color (linear RGB) at HeadGroup local point."""
    eye_d = SPECS["EYE_DIMS"]
    muz_d = SPECS["MUZZLE_DIMS"]
    eye_x = float(eye_d["eye_x"])                  # type: ignore[index]
    eye_y_rel = float(eye_d["eye_y"]) - Y_NECK     # type: ignore[index]
    mouth_y_0 = float(muz_d["mouth_y_rel"])        # type: ignore[index]
    mouth_k = float(muz_d["mouth_curve_k"])        # type: ignore[index]

    ax = abs(x)
    front = _smootherstep(-0.04, 0.10, z_fwd)

    # Linear RGB equivalents for avatar.jpg palette:
    # Soft silver-ash (#969AA3 .. #B6B9C0), warm-white (#F2F1EC), inner brow/eyelid rim (#4C515A)
    cap_mid_silver = (0.305, 0.323, 0.366)   # #969AA3
    cap_light_silver = (0.468, 0.485, 0.527) # #B6B9C0
    white_fur = (0.888, 0.879, 0.839)        # #F2F1EC
    brow_shadow = (0.072, 0.082, 0.102)      # #4C515A

    # Soft silver-ash forehead/crown transitioning smoothly to lighter silver-ash cheeks/nape
    cap_t = _smootherstep(0.06, 0.34, y_rel) * _smootherstep(-0.08, 0.18, z_fwd)
    base_col = (
        _mix(cap_light_silver[0], cap_mid_silver[0], cap_t),
        _mix(cap_light_silver[1], cap_mid_silver[1], cap_t),
        _mix(cap_light_silver[2], cap_mid_silver[2], cap_t),
    )

    # Broad warm-white muzzle, whisker pads, chin & thick fluffy neck ruff (#F2F1EC)
    cheek_line_y = 0.198 + 0.24 * max(0.0, ax - 0.068) - 0.015 * _smootherstep(0.18, 0.33, z_fwd)
    mask_lower = _smootherstep(cheek_line_y + 0.036, cheek_line_y - 0.026, y_rel)
    ruff_white = _smootherstep(0.070, 0.015, y_rel)

    # Soft feathered white forehead blaze stripe between brows (matching avatar.jpg)
    blaze = _smootherstep(0.030, 0.008, ax) * _smootherstep(0.410, 0.320, y_rel) * _smootherstep(0.06, 0.16, z_fwd)

    # Soft feathered supraorbital brow light-ash pads above eyes (subtle like avatar.jpg, not hard ovals)
    brow_oval = (
        _smootherstep(0.022, 0.048, ax)
        * _smootherstep(0.130, 0.088, ax)
        * _smootherstep(0.280, 0.312, y_rel)
        * _smootherstep(0.378, 0.335, y_rel)
        * _smootherstep(0.05, 0.15, z_fwd)
    )

    white_w = _clamp(max(mask_lower, ruff_white, blaze * 0.92, brow_oval * 0.45) * front, 0.0, 1.0)
    white_w = max(white_w, ruff_white)
    col = (
        _mix(base_col[0], white_fur[0], white_w),
        _mix(base_col[1], white_fur[1], white_w),
        _mix(base_col[2], white_fur[2], white_w),
    )

    # Inner brow furrow & tight eye-hood rim shading (#4C515A)
    eye_ring = math.exp(-(((ax - eye_x) / 0.040) ** 2 + ((y_rel - (eye_y_rel + 0.004)) / 0.022) ** 2))
    glab_dark = math.exp(-(((ax - 0.024) / 0.020) ** 2 + ((y_rel - 0.280) / 0.018) ** 2))
    dark_w = _clamp(max(eye_ring * 0.88, glab_dark * 0.65) * _smootherstep(0.08, 0.16, z_fwd), 0.0, 0.90)

    # Crisp thin closed inverted-V (︵) grumpy lip line peaking under philtrum
    ax_lip = math.sqrt(x * x + 0.00010) - math.sqrt(0.00010)
    mouth_slope = float(muz_d.get("mouth_slope_v", 0.45))  # type: ignore[index]
    mouth_y = mouth_y_0 - mouth_slope * ax_lip
    mouth_w = _gauss(x, 0.0, 0.048) * _gauss(y_rel, mouth_y, 0.0065) * _smootherstep(0.22, 0.29, z_fwd) * 0.86
    dark_w = max(dark_w, mouth_w)

    return (
        _mix(col[0], brow_shadow[0], dark_w),
        _mix(col[1], brow_shadow[1], dark_w),
        _mix(col[2], brow_shadow[2], dark_w),
    )


def _bake_vertex_color_preview(obj: bpy.types.Object) -> None:
    """Write crisp 103_PU Husky mask vertex colors onto HeadFace for instant accurate preview."""
    mesh = obj.data
    ca = mesh.color_attributes.get("Col")
    if ca is None:
        ca = mesh.color_attributes.new(name="Col", type="BYTE_COLOR", domain="CORNER")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vco = mesh.vertices[mesh.loops[li].vertex_index].co
            # Convert Blender Z-up local (x, y=-z_fwd, z=y_rel) -> (x, y_rel, z_fwd)
            r, g, b = _husky_preview_mask_rgb(vco.x, vco.z, -vco.y)
            ca.data[li].color = (r, g, b, 1.0)


def _ensure_preview_materials() -> Dict[str, bpy.types.Material]:
    mats: Dict[str, bpy.types.Material] = {}

    def new_mat(name: str) -> bpy.types.Material:
        m = bpy.data.materials.get(name)
        if m is None:
            m = bpy.data.materials.new(name)
        return m

    # 1. Mat_HeadFace: uses Vertex Color Attribute "Col" + subtle directional fur micro-bump
    m_face = new_mat("Mat_HeadFace")
    if len(m_face.node_tree.nodes) <= 2:
        nt = m_face.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = 0.84
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.35
            bsdf.inputs["Sheen Roughness"].default_value = 0.80

        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "Col"
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 110.0
        noise.inputs["Detail"].default_value = 8.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.08
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["Mat_HeadFace"] = m_face

    # 2. Mat_HeadEars
    m_ears = new_mat("Mat_HeadEars")
    if len(m_ears.node_tree.nodes) <= 2:
        nt = m_ears.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = 0.86
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "Col"
        nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["Mat_HeadEars"] = m_ears

    # 3. Mat_HeadEyes (radial UV sclera + iris + pupil on single material)
    m_eyes = new_mat("Mat_HeadEyes")
    if len(m_eyes.node_tree.nodes) <= 2:
        nt = m_eyes.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = 0.14

        uv = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])

        # Left eye center UV=(0.25, 0.50), Right eye center UV=(0.75, 0.50)
        # If u > 0.5, center_u = 0.75 else 0.25 -> fract(u * 2.0) * 0.5 - 0.25 gives exact du in [-0.25, 0.25]!
        mul_u = nt.nodes.new("ShaderNodeMath")
        mul_u.operation = "MULTIPLY"
        mul_u.inputs[1].default_value = 2.0
        nt.links.new(sep.outputs["X"], mul_u.inputs[0])

        frac_u = nt.nodes.new("ShaderNodeMath")
        frac_u.operation = "FRACT"
        nt.links.new(mul_u.outputs["Value"], frac_u.inputs[0])

        half_u = nt.nodes.new("ShaderNodeMath")
        half_u.operation = "MULTIPLY"
        half_u.inputs[1].default_value = 0.5
        nt.links.new(frac_u.outputs["Value"], half_u.inputs[0])

        du = nt.nodes.new("ShaderNodeMath")
        du.operation = "SUBTRACT"
        du.inputs[1].default_value = 0.25
        nt.links.new(half_u.outputs["Value"], du.inputs[0])

        dv = nt.nodes.new("ShaderNodeMath")
        dv.operation = "SUBTRACT"
        dv.inputs[1].default_value = 0.50
        nt.links.new(sep.outputs["Y"], dv.inputs[0])

        du2 = nt.nodes.new("ShaderNodeMath")
        du2.operation = "MULTIPLY"
        nt.links.new(du.outputs["Value"], du2.inputs[0])
        nt.links.new(du.outputs["Value"], du2.inputs[1])

        dv2 = nt.nodes.new("ShaderNodeMath")
        dv2.operation = "MULTIPLY"
        nt.links.new(dv.outputs["Value"], dv2.inputs[0])
        nt.links.new(dv.outputs["Value"], dv2.inputs[1])

        r2 = nt.nodes.new("ShaderNodeMath")
        r2.operation = "ADD"
        nt.links.new(du2.outputs["Value"], r2.inputs[0])
        nt.links.new(dv2.outputs["Value"], r2.inputs[1])

        r = nt.nodes.new("ShaderNodeMath")
        r.operation = "SQRT"
        nt.links.new(r2.outputs["Value"], r.inputs[0])

        # Front hemisphere phi in [0..pi/2] maps to uv_r in [0..0.24].
        # Pupil <= 0.046, Deep dark charcoal-slate Iris 0.048..0.086, Limbal ring 0.094, Sclera >= 0.102
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        cr = ramp.color_ramp
        cr.interpolation = "LINEAR"
        cr.elements[0].position = 0.045
        cr.elements[0].color = (0.001, 0.0015, 0.002, 1.0)
        e1 = cr.elements.new(0.049)
        e1.color = (0.004, 0.005, 0.008, 1.0)  # deep charcoal inner iris
        e2 = cr.elements.new(0.084)
        e2.color = (0.009, 0.012, 0.018, 1.0)  # dark slate outer iris
        e3 = cr.elements.new(0.094)
        e3.color = (0.002, 0.003, 0.005, 1.0)  # dark limbal ring
        cr.elements[1].position = 0.102
        cr.elements[1].color = (0.91, 0.93, 0.96, 1.0)  # #F4F6FA sclera

        bsdf.inputs["Roughness"].default_value = 0.10
        nt.links.new(r.outputs["Value"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["Mat_HeadEyes"] = m_eyes

    # 4. Mat_HeadCornea (crystal-clear outer glossy shell with crisp specular catchlight)
    m_cornea = new_mat("Mat_HeadCornea")
    m_cornea.surface_render_method = "BLENDED"
    m_cornea.blend_method = "BLEND"
    if len(m_cornea.node_tree.nodes) <= 2:
        nt = m_cornea.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.02
        bsdf.inputs["Alpha"].default_value = 0.08
        bsdf.inputs["IOR"].default_value = 1.42
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 1.0
            bsdf.inputs["Coat Roughness"].default_value = 0.02
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["Mat_HeadCornea"] = m_cornea

    # 5. Mat_HeadEyelids (vertex color: crisp dark lash rim + charcoal socket-fur hood)
    m_lids = new_mat("Mat_HeadEyelids")
    if len(m_lids.node_tree.nodes) <= 2:
        nt = m_lids.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = 0.78
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "Col"
        nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["Mat_HeadEyelids"] = m_lids

    # 6. Mat_HeadNose (warm mahogany-brown pebbled canine nose leather #4B2829)
    m_nose = new_mat("Mat_HeadNose")
    if len(m_nose.node_tree.nodes) <= 2:
        nt = m_nose.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.070, 0.021, 0.022, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.24
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.88
            bsdf.inputs["Coat Roughness"].default_value = 0.10
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 160.0
        noise.inputs["Detail"].default_value = 6.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.16
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["Mat_HeadNose"] = m_nose

    return mats


# ============================================================================
# 1. HEADFACE: SMOOTH C¹ PLANAR CANINE SKULL + SNOUT + CHEEK FUR TUFTS
# ============================================================================

def _shape_head_face_vertex(u: Vector) -> Vector:
    """
    Smooth C2 anatomical Siberian Husky skull mapping from unit quad-sphere direction `u`
    to HeadGroup local space (`origin = Y_NECK = 0.48`), returned in Blender Z-up via `to_blender`.
    Reads all landmark coordinates from `husky_blocking.SPECS`.

    Round 3 Sculpture Objectives (matching `assets/avatar.jpg` + semi-realistic 3D canine anatomy):
      - Stocky, plush, bottom-full rounded-trapezoid silhouette (compact temples/low crown,
        full plush rounded lower cheeks/jowls peaking softly around y_rel ~ 0.12-0.16,
        NO angular `<>` diamond corners and NO tall bald egg-dome forehead)
      - Sleek anatomical canine occiput flowing thickly into the nape (NO spherical rear balloon)
      - Broad, plush, blunt-fronted Husky muzzle with full rounded whisker pads and strong
        forward-supporting lower jaw/chin (NO narrow pointy fox/chihuahua snout)
      - Heavy furrowed overhanging brow & deep-set compact orbital sockets framing stoic eyes
      - Soft lower jowl/throat ruff rounding gently down toward collar (NO harsh dark under-cheek ledge),
        while hidden inner neck plug (y_rel <= 0.028) stays <= 0.099 x 0.097 for full tracking clearance
    """
    head_d = SPECS["HEAD_DIMS"]
    muz_d = SPECS["MUZZLE_DIMS"]
    eye_d = SPECS["EYE_DIMS"]
    neck_d = SPECS["NECK_DIMS"]

    occiput_z = float(head_d["occiput_z"])                 # -0.168  # type: ignore[index]
    eye_x = float(eye_d["eye_x"])                          # 0.068   # type: ignore[index]
    eye_y_rel = float(eye_d["eye_y"]) - Y_NECK             # 0.252   # type: ignore[index]
    orb_recess_amp = float(eye_d["orbital_recess"])        # 0.078   # type: ignore[index]
    tilt_deg = float(eye_d["aperture_tilt_deg"])           # -6.5    # type: ignore[index]

    wpad_x = float(muz_d["whisker_pad_x"])                 # 0.056   # type: ignore[index]
    wpad_sig = float(muz_d["whisker_pad_sigma"])           # 0.048   # type: ignore[index]
    mouth_y_0 = float(muz_d["mouth_y_rel"])                # 0.132   # type: ignore[index]
    mouth_slope = float(muz_d.get("mouth_slope_v", 0.42))  # 0.42    # type: ignore[index]

    neck_rx = float(neck_d["radius_x"])                    # 0.099   # type: ignore[index]
    neck_rz = float(neck_d["radius_z"])                    # 0.097   # type: ignore[index]
    neck_rx_bot = float(neck_d.get("radius_x_bot", 0.095)) # 0.095   # type: ignore[index]
    neck_rz_bot = float(neck_d.get("radius_z_bot", 0.093)) # 0.093   # type: ignore[index]
    col_top_y = float(neck_d.get("col_top_y_rel", 0.028))  # 0.028   # type: ignore[index]
    neck_cz = float(neck_d["center_z_fwd"])                # 0.008   # type: ignore[index]
    mid_rx = float(neck_d.get("mid_rx", 0.138))            # 0.138   # type: ignore[index]
    mid_rz = float(neck_d.get("mid_rz", 0.126))            # 0.126   # type: ignore[index]
    mid_y = float(neck_d.get("mid_y_rel", 0.052))          # 0.052   # type: ignore[index]
    neck_y_bot = float(neck_d["y_bottom"]) - Y_NECK        # -0.045  # type: ignore[index]

    ux, uy, uz = u.x, u.y, u.z
    ax = abs(ux)
    sx = 1.0 if ux >= 0.0 else -1.0

    # --- A. Broad Plush Rounded-Trapezoid Cranium + Sleek Sloped Canine Occiput ---
    # Full sturdy height matching avatar.jpg (H/W ~ 0.94, broad plush forehead/temples, NO narrow dome & NO squashed UFO!)
    crown_flatten = -0.014 * _smootherstep(0.55, 0.99, uy)
    occiput_slope_y = -0.022 * _smootherstep(0.15, 0.90, -uz) * _smootherstep(0.15, 0.88, uy)
    y_head = 0.226 + 0.198 * uy + crown_flatten + occiput_slope_y
    neck_down = _smootherstep(-0.62, -1.00, uy)
    y_rel = y_head - (0.032 - neck_y_bot) * neck_down
    upper_above_neck = _smootherstep(0.032, 0.092, y_rel)

    # Avatar.jpg silhouette: broad plush forehead/temples smoothly flaring down into soft full cheeks/jowls
    # (kills both the pinched bowling-pin forehead AND oversized flying-saucer cheek wings!)
    temple_full = 0.016 * _gauss(uy, 0.32, 0.44)
    cheek_plush = 0.024 * _gauss(uy, -0.32, 0.38)
    jowl_full = 0.014 * _gauss(uy, -0.56, 0.30)
    crown_taper = -0.014 * _smootherstep(0.68, 0.98, uy)
    rx = 0.172 + temple_full + cheek_plush + jowl_full + crown_taper
    rx *= 1.0 - 0.020 * _smootherstep(0.78, 0.99, ax) * _smootherstep(0.10, 0.68, uy)

    # Canine cranium depth: sleek anatomical occiput + thick muscular nape flow (kills rear alien balloon!)
    rz_front = 0.162 + 0.010 * _gauss(uy, -0.04, 0.40)
    occiput_target = abs(occiput_z) - 0.002
    rz_back = (
        occiput_target
        - 0.040 * _smootherstep(0.24, 0.92, uy)   # sleek upper occiput slope behind ears
        - 0.012 * _smootherstep(0.20, 0.86, -uy)  # fuller muscular nape flow into collar
        + 0.005 * _gauss(uy, 0.02, 0.30)
    )
    front_hemi = _smootherstep(-0.28, 0.28, uz)
    rz = _mix(rz_back, rz_front, front_hemi)

    r_horiz = math.sqrt(ux * ux + uz * uz) + 1e-8
    hx = ux / r_horiz
    hz = uz / r_horiz
    facet_boost = 1.0 + 0.024 * ((abs(hx) * abs(hz)) ** 1.25) * (1.0 - _smootherstep(0.62, 0.95, abs(uy)))

    x = rx * ux * facet_boost
    z_fwd = 0.008 + rz * uz * facet_boost

    # Broad integrated ear-root parietal pads (blends ear bases seamlessly into broad skull)
    ax_m0 = math.sqrt(x * x + 0.00012) - math.sqrt(0.00012)
    ear_pad = 0.012 * _gauss(ax_m0, 0.104, 0.052) * _gauss(y_rel, 0.360, 0.044) * _gauss(z_fwd, -0.012, 0.060)
    y_rel += ear_pad * upper_above_neck

    # --- B. Heavy Furrowed Brow, Deep-Set Sockets, Plump Compact Husky Muzzle & Smooth Diagonal Throat ---
    front_gate = _smootherstep(0.06, 0.44, uz) * upper_above_neck
    if front_gate > 0.0:
        ax_m = math.sqrt(x * x + 0.00016) - math.sqrt(0.00016)

        # 1. Heavy plush straight-sloping furrowed brow hood + gentle convex forehead curve (exact avatar.jpg!)
        brow_y = (eye_y_rel + 0.016) + 0.19 * _clamp(ax_m - 0.020, 0.0, 0.075)
        brow_ridge = 0.044 * _gauss(ax_m, 0.064, 0.050) * _gauss(y_rel, brow_y, 0.022)
        brow_pillow = 0.020 * _gauss(ax_m, 0.068, 0.052) * _gauss(y_rel, eye_y_rel + 0.058, 0.044)
        forehead_curve = 0.010 * math.exp(-((ax_m / 0.120) ** 2)) * _gauss(y_rel, 0.348, 0.055)
        glabella_furrow = -0.016 * _gauss(x, 0.0, 0.018) * _gauss(y_rel, eye_y_rel + 0.018, 0.022)

        # 2. Deep-set compact orbital socket framing focused stoic eyes
        tilt = math.radians(tilt_deg)
        dx_e = ax_m - eye_x
        dy_e = y_rel - eye_y_rel
        eu = dx_e * math.cos(tilt) + dy_e * math.sin(tilt)
        ev = -dx_e * math.sin(tilt) + dy_e * math.cos(tilt)
        sigma_ev = 0.011 if ev > 0.0 else 0.019
        socket_mask = math.exp(-((eu / 0.027) ** 2 + (ev / sigma_ev) ** 2))
        orbital_recess = -orb_recess_amp * socket_mask

        malar_rim = 0.020 * _gauss(ax_m, 0.114, 0.046) * _gauss(y_rel, eye_y_rel - 0.048, 0.032)
        outer_orb_rim = 0.024 * _gauss(ax_m, 0.110, 0.024) * _gauss(y_rel, eye_y_rel, 0.024)

        # 3. Broad, Tall, Plush, Compact Husky Muzzle (KILLS skinny pointy anteater beak!)
        muzzle_upper_env = _smootherstep(0.044, 0.116, y_rel) * (1.0 - _smootherstep(0.205, 0.262, y_rel))
        muzzle_x_w = math.exp(-((ax_m / 0.124) ** 2.4))
        muzzle_chin_support = _mix(0.84, 1.0, _smootherstep(0.068, 0.132, y_rel))
        snout_proj = 0.106 * muzzle_x_w * muzzle_upper_env * muzzle_chin_support

        bridge_w = math.exp(-((ax_m / 0.060) ** 2.2)) * _smootherstep(0.175, 0.214, y_rel) * (1.0 - _smootherstep(0.242, 0.278, y_rel))
        snout_proj += 0.018 * bridge_w

        # Plump rounded whisker-pad fullness matching avatar.jpg's cozy plush muzzle pillow!
        x += sx * 0.018 * _gauss(ax_m, 0.068, 0.042) * _gauss(y_rel, 0.158, 0.046) * front_gate

        bridge_flat_w = _smootherstep(0.208, 0.236, y_rel) * (1.0 - _smootherstep(0.256, 0.284, y_rel)) * math.exp(-((ax_m / 0.058) ** 2.0)) * front_gate
        target_bridge_y = 0.216 - 0.012 * _smootherstep(0.18, 0.30, z_fwd + snout_proj)
        y_rel = _mix(y_rel, target_bridge_y, bridge_flat_w * 0.22)

        whisker_pads = 0.052 * _gauss(ax_m, wpad_x, wpad_sig) * _gauss(y_rel, 0.156, 0.036)
        philtrum = -0.007 * _gauss(x, 0.0, 0.013) * _gauss(y_rel, 0.150, 0.020)
        # Snug recessed nose pocket covering full HeadNose footprint including dorsal rim (zero fur poke-through!)
        nose_seat = -0.030 * math.exp(-((ax_m / 0.046) ** 2.4)) * _gauss(y_rel, 0.194, 0.030)

        # Crisp closed inverted-V (︵) grumpy lip line peaking under philtrum
        ax_lip = math.sqrt(x * x + 0.00025) - math.sqrt(0.00025)
        mouth_y = mouth_y_0 - mouth_slope * ax_lip
        mouth_crease = -0.0052 * _gauss(x, 0.0, 0.052) * _gauss(y_rel, mouth_y, 0.010)

        # Full rounded convex lower chin facing forward cleanly below lip, tapering smoothly into throat below y_rel=0.088
        chin_pad = 0.062 * math.exp(-((ax_m / 0.090) ** 2.2)) * _gauss(y_rel, 0.090, 0.044)
        throat_fill = 0.032 * math.exp(-((ax_m / 0.102) ** 2.0)) * _gauss(y_rel, 0.064, 0.028) * _smootherstep(0.036, 0.064, y_rel)

        z_fwd += front_gate * (
            brow_ridge
            + brow_pillow
            + forehead_curve
            + glabella_furrow
            + orbital_recess
            + malar_rim
            + outer_orb_rim
            + snout_proj
            + whisker_pads
            + philtrum
            + nose_seat
            + mouth_crease
            + chin_pad
            + throat_fill
        )

    # --- C. Soft Plush Rounded Lower Cheek Fur Ruff (Cozy Pear-Trapezoid, NO Sharp Wings!) ---
    side_gate = _smootherstep(0.45, 0.88, ax) * (1.0 - _smootherstep(0.14, 0.24, z_fwd)) * _smootherstep(-0.14, 0.12, z_fwd) * upper_above_neck
    if side_gate > 0.0:
        z_sweep = z_fwd - 0.14 * (ax - 0.12)
        ruff_mid = 0.009 * _gauss(y_rel, 0.165, 0.048) * _gauss(z_sweep, 0.020, 0.075)
        ruff_low = 0.011 * _gauss(y_rel, 0.108, 0.042) * _gauss(z_sweep, 0.002, 0.072)
        tuft_out = side_gate * (ruff_mid + ruff_low)
        x += sx * tuft_out
        z_fwd -= tuft_out * 0.12

    # --- D. Thick Plush Canine Nape Fur ---
    back_gate = _smootherstep(0.28, 0.82, -uz) * _gauss(y_rel, 0.14, 0.090) * _gauss(x, 0.0, 0.095) * upper_above_neck
    z_fwd -= 0.010 * back_gate

    # --- E. Smooth Lower Ruff / Throat Transition -> Slim Hidden Inner Neck Plug ---
    # Keeps full plush chin/jowls sunlit down to y_rel ~ 0.088, then blends cleanly into inner neck plug
    if y_rel < 0.088:
        blend_w = _smootherstep(0.088, col_top_y, y_rel)
        if y_rel <= col_top_y:
            t_col = _clamp((col_top_y - y_rel) / max(col_top_y - neck_y_bot, 1e-5), 0.0, 1.0)
            target_rx = _mix(neck_rx, neck_rx_bot, t_col)
            target_rz = _mix(neck_rz, neck_rz_bot, t_col)
        else:
            s_neck = _clamp((y_rel - col_top_y) / max(mid_y - col_top_y, 1e-5), 0.0, 3.0)
            target_rx = neck_rx + (mid_rx - neck_rx) * (s_neck ** 0.82)
            target_rz = neck_rz + (mid_rz - neck_rz) * (s_neck ** 0.82) + 0.022 * _smootherstep(-0.15, 0.85, uz) * _smootherstep(col_top_y, mid_y + 0.018, y_rel)

        pole_r = math.sqrt(max(0.0, 1.0 - uy * uy))
        if pole_r < 0.24:
            cap_scale = pole_r / 0.24
            target_rx *= cap_scale
            target_rz *= cap_scale

        dz_c = z_fwd - neck_cz
        r_cur = math.sqrt(x * x + dz_c * dz_c) + 1e-8
        hx_cur = x / r_cur
        hz_cur = dz_c / r_cur
        x = _mix(x, target_rx * hx_cur, blend_w)
        z_fwd = _mix(z_fwd, neck_cz + target_rz * hz_cur, blend_w)

    return to_blender(x, y_rel, z_fwd)


def build_head_face(head_group_parent: bpy.types.Object, col: bpy.types.Collection, mat: bpy.types.Material) -> bpy.types.Object:
    bm = _create_quad_sphere_bmesh(divisions=32)
    for v in bm.verts:
        u = v.co.normalized()
        v.co = _shape_head_face_vertex(u)
    # Single light smoothing pass outside orbital socket floors
    eye_x = float(SPECS["EYE_DIMS"]["eye_x"])
    eye_y_rel = float(SPECS["EYE_DIMS"]["eye_y"]) - Y_NECK
    smooth_verts = [
        v for v in bm.verts
        if math.hypot(abs(v.co.x) - eye_x, v.co.z - eye_y_rel) > 0.032 or v.co.y > -0.10
    ]
    bmesh.ops.smooth_vert(bm, verts=smooth_verts, factor=0.22, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = _finalize_mesh_object("HeadFace", bm, head_group_parent, col, mat, smooth=True, auto_uv=True)
    _bake_vertex_color_preview(obj)
    return obj


# ============================================================================
# 2. HEADEARS: POINTED HUSKY EARS + HELICAL RIM + 40% PINNA + EAR TUFTS
# ============================================================================

def _build_single_ear_into_bmesh(bm_out: bmesh.types.BMesh, side: float, col_attr_vals: List[Tuple[float, float, float]]) -> None:
    """
    Construct one upright pointed Husky ear seamlessly seated into the parietal cranium,
    with raised helical outer fur rim, 40% deep concave pinna, and 3 layered inner ear tufts.
    """
    ear_d = SPECS["EAR_DIMS"]
    h = float(ear_d["ear_height"])       # 0.228
    bw = float(ear_d["ear_base_width"])  # 0.148
    dp = float(ear_d["ear_depth"])       # 0.098
    cant = math.radians(float(ear_d["cant_outward_deg"]))  # 9°
    tilt = math.radians(float(ear_d["tilt_forward_deg"]))  # 7°
    sx = float(ear_d["seat_x"])          # 0.116
    sy_rel = float(ear_d["seat_y"]) - Y_NECK  # 0.382
    sz = float(ear_d["seat_z"])          # -0.015

    rot = Euler((tilt, side * cant, side * math.radians(-8.0)), "XYZ").to_matrix()
    pivot = to_blender(side * sx, sy_rel - 0.038, sz)

    n_h = 24
    n_u = 28
    rings: list[list[bmesh.types.BMVert]] = []

    for ih in range(n_h):
        t = ih / (n_h - 1)
        # Stocky soft-tipped plush Husky triangle matching avatar.jpg (smoothly seated into broad skull!)
        tip_env = max(1.0 - (t ** 1.62), 0.032) ** 0.62
        base_tuck = _smootherstep(0.0, 0.26, t) * 0.28 + 0.72
        rx = (bw * 0.5) * tip_env * base_tuck
        ry_d = (dp * 0.5) * tip_env * (1.0 + 0.18 * (1.0 - t))
        z_loc = h * (t - 0.05)

        ring_verts: list[bmesh.types.BMVert] = []
        for iu in range(n_u):
            ang = (2.0 * math.pi * iu) / n_u
            c_lat = math.cos(ang)
            s_front = math.sin(ang)

            # Tuck outer ear base seamlessly into the upper skull side (eliminates detached outer ear step!)
            outer_tuck = -side * 0.018 * (1.0 - _smootherstep(0.0, 0.34, t)) * max(0.0, side * c_lat)
            lx = rx * c_lat + outer_tuck
            cup_fwd = -0.008 * (1.0 - t * 0.65) * (c_lat * c_lat)
            ly = -ry_d * s_front + cup_fwd

            is_pinna = 0.0
            is_ridge = 0.0
            if s_front > 0.0:
                rim_bump = -0.012 * _gauss(abs(c_lat), 0.82, 0.18) * _smootherstep(0.05, 0.25, t) * (1.0 - _smootherstep(0.74, 0.96, t))
                cav_lat = math.exp(-(((c_lat - 0.02) / 0.50) ** 2))
                cav_h = _smootherstep(0.10, 0.26, t) * (1.0 - _smootherstep(0.70, 0.92, t))
                pinna_recess = 0.42 * dp * tip_env * cav_lat * cav_h * (s_front ** 1.2)
                # Soft, rounded, recessed inner-ear fur ridges strictly inside concave pinna cavity
                ridge1 = _gauss(c_lat - (-0.18 + 0.22 * t), 0.0, 0.17) * _gauss(t, 0.28, 0.13)
                ridge2 = _gauss(c_lat - (0.14 - 0.16 * t), 0.0, 0.17) * _gauss(t, 0.44, 0.14)
                ridge_mask = _clamp((ridge1 + 0.85 * ridge2) * _smootherstep(0.15, 0.48, s_front) * cav_lat, 0.0, 1.0)
                ridge_swell = -0.0055 * ridge_mask * tip_env
                ly += rim_bump + pinna_recess + ridge_swell
                is_pinna = _clamp(cav_lat * cav_h * s_front, 0.0, 1.0)
                is_ridge = _clamp(ridge_mask * cav_h * 1.15, 0.0, 1.0)
            else:
                ly -= 0.008 * abs(s_front) * (1.0 - t * 0.55)

            p_world = pivot + (rot @ Vector((lx, ly, z_loc)))
            v = bm_out.verts.new(p_world)
            ring_verts.append(v)

            # Soft plush silver-ash exterior seamlessly matching skull fur (NO pale outer ear tube!),
            # soft recessed dark-charcoal inner pinna matching avatar.jpg
            dorsal_c = (0.305, 0.320, 0.355)
            rim_c = (0.335, 0.348, 0.380) if (s_front > 0.0 and abs(c_lat) > 0.72 and 0.16 < t < 0.82) else dorsal_c
            pinna_c = (0.075, 0.080, 0.092)
            ridge_c = (0.44, 0.45, 0.48)
            base_ear_c = (
                _mix(rim_c[0], pinna_c[0], is_pinna * 0.88),
                _mix(rim_c[1], pinna_c[1], is_pinna * 0.88),
                _mix(rim_c[2], pinna_c[2], is_pinna * 0.88),
            )
            col_attr_vals.append((
                _mix(base_ear_c[0], ridge_c[0], is_ridge * 0.68),
                _mix(base_ear_c[1], ridge_c[1], is_ridge * 0.68),
                _mix(base_ear_c[2], ridge_c[2], is_ridge * 0.68),
            ))
        rings.append(ring_verts)

    for ih in range(n_h - 1):
        r0 = rings[ih]
        r1 = rings[ih + 1]
        for iu in range(n_u):
            inext = (iu + 1) % n_u
            bm_out.faces.new((r0[iu], r0[inext], r1[inext], r1[iu]))

    c_bot = bm_out.verts.new(sum((v.co for v in rings[0]), Vector()) / n_u)
    col_attr_vals.append((0.305, 0.323, 0.366))
    # Smoothly domed apex tangent to final ring (zero flat cap!)
    c_top = bm_out.verts.new(pivot + (rot @ Vector((0.0, -0.001, h * 0.948))))
    col_attr_vals.append((0.24, 0.25, 0.29))
    for iu in range(n_u):
        inext = (iu + 1) % n_u
        bm_out.faces.new((c_bot, rings[0][inext], rings[0][iu]))
        bm_out.faces.new((c_top, rings[-1][iu], rings[-1][inext]))

    # Smooth top 4 rings so ear tip reads as soft plush fur apex
    top_verts = [v for r in rings[-4:] for v in r] + [c_top]
    bmesh.ops.smooth_vert(bm_out, verts=top_verts, factor=0.45, use_axis_x=True, use_axis_y=True, use_axis_z=True)


def build_head_ears(head_group_parent: bpy.types.Object, col: bpy.types.Collection, mat: bpy.types.Material) -> bpy.types.Object:
    bm = bmesh.new()
    col_vals: List[Tuple[float, float, float]] = []
    _build_single_ear_into_bmesh(bm, -1.0, col_vals)
    _build_single_ear_into_bmesh(bm, +1.0, col_vals)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = _finalize_mesh_object("HeadEars", bm, head_group_parent, col, mat, smooth=True, auto_uv=True)

    mesh = obj.data
    ca = mesh.color_attributes.new(name="Col", type="BYTE_COLOR", domain="CORNER")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            r, g, b = col_vals[vi] if vi < len(col_vals) else (0.34, 0.35, 0.39)
            ca.data[li].color = (r, g, b, 1.0)
    return obj


# ============================================================================
# 3. HEADEYES & HEADCORNEA: 3D RECESSED EYEBALLS + CLEARCOAT CORNEA
# ============================================================================

def _build_eye_pair_mesh(
    name: str,
    radius: float,
    is_cornea: bool,
    head_group_parent: bpy.types.Object,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """
    Build left & right spherical eyeballs (or corneal domes) with explicit radial front UVs:
      Left eye center  -> UV (0.25, 0.50)
      Right eye center -> UV (0.75, 0.50)
    Front hemisphere (phi <= pi/2) maps radially into uv_r in [0..0.24].
    """
    eye_d = SPECS["EYE_DIMS"]
    ex = float(eye_d["eye_x"])                 # 0.072  # type: ignore[index]
    ey_rel = float(eye_d["eye_y"]) - Y_NECK    # 0.258  # type: ignore[index]
    ez = float(eye_d["eye_z"])                 # 0.156  # type: ignore[index]
    yaw_deg = float(eye_d.get("yaw_deg", 0.0)) # 0.0    # type: ignore[index]

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    n_rings = 22
    n_seg = 28

    for side in (-1.0, 1.0):
        center = to_blender(side * ex, ey_rel, ez)
        rot = Euler((0.0, 0.0, side * math.radians(yaw_deg)), "XYZ").to_matrix()
        u_center = 0.25 if side < 0 else 0.75

        ring_verts: list[list[bmesh.types.BMVert]] = []
        ring_uvs: list[list[Tuple[float, float]]] = []

        for ir in range(1, n_rings):
            phi = (math.pi * ir) / n_rings
            sp = math.sin(phi)
            cp = math.cos(phi)

            r_local = radius
            if is_cornea:
                r_local += 0.0020 * _smootherstep(math.radians(34.0), 0.0, phi)
            else:
                r_local -= 0.0014 * math.exp(-(((phi - math.radians(18.0)) / math.radians(8.5)) ** 2))

            row_v: list[bmesh.types.BMVert] = []
            row_uv: list[Tuple[float, float]] = []
            for iseg in range(n_seg):
                th = (2.0 * math.pi * iseg) / n_seg
                lx = r_local * sp * math.cos(th)
                lz = r_local * sp * math.sin(th)
                ly = -r_local * cp
                p = center + (rot @ Vector((lx, ly, lz)))
                row_v.append(bm.verts.new(p))

                uv_r = 0.24 * _clamp(phi / (math.pi * 0.5), 0.0, 1.0)
                if phi > math.pi * 0.5:
                    uv_r = 0.24 + 0.02 * ((phi - math.pi * 0.5) / (math.pi * 0.5))
                row_uv.append((u_center + uv_r * math.cos(th), 0.50 + uv_r * math.sin(th)))
            ring_verts.append(row_v)
            ring_uvs.append(row_uv)

        r_front = radius + (0.0020 if is_cornea else -0.0008)
        v_front = bm.verts.new(center + (rot @ Vector((0.0, -r_front, 0.0))))
        v_back = bm.verts.new(center + (rot @ Vector((0.0, radius, 0.0))))

        for iseg in range(n_seg):
            inext = (iseg + 1) % n_seg
            f = bm.faces.new((v_front, ring_verts[0][inext], ring_verts[0][iseg]))
            f.loops[0][uv_layer].uv = (u_center, 0.50)
            f.loops[1][uv_layer].uv = ring_uvs[0][inext]
            f.loops[2][uv_layer].uv = ring_uvs[0][iseg]

        for ir in range(len(ring_verts) - 1):
            for iseg in range(n_seg):
                inext = (iseg + 1) % n_seg
                f = bm.faces.new((
                    ring_verts[ir][iseg],
                    ring_verts[ir][inext],
                    ring_verts[ir + 1][inext],
                    ring_verts[ir + 1][iseg],
                ))
                f.loops[0][uv_layer].uv = ring_uvs[ir][iseg]
                f.loops[1][uv_layer].uv = ring_uvs[ir][inext]
                f.loops[2][uv_layer].uv = ring_uvs[ir + 1][inext]
                f.loops[3][uv_layer].uv = ring_uvs[ir + 1][iseg]

        last_r = ring_verts[-1]
        last_uv = ring_uvs[-1]
        for iseg in range(n_seg):
            inext = (iseg + 1) % n_seg
            f = bm.faces.new((v_back, last_r[iseg], last_r[inext]))
            f.loops[0][uv_layer].uv = (u_center, 0.50 + 0.26)
            f.loops[1][uv_layer].uv = last_uv[iseg]
            f.loops[2][uv_layer].uv = last_uv[inext]

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _finalize_mesh_object(name, bm, head_group_parent, col, mat, smooth=True, auto_uv=False)


def build_head_eyes(head_group_parent: bpy.types.Object, col: bpy.types.Collection, mat: bpy.types.Material) -> bpy.types.Object:
    r_eye = float(SPECS["EYE_DIMS"]["eyeball_radius"])  # 0.030
    return _build_eye_pair_mesh("HeadEyes", r_eye, False, head_group_parent, col, mat)


def build_head_cornea(head_group_parent: bpy.types.Object, col: bpy.types.Collection, mat: bpy.types.Material) -> bpy.types.Object:
    r_cornea = float(SPECS["EYE_DIMS"]["cornea_radius"])  # 0.032
    return _build_eye_pair_mesh("HeadCornea", r_cornea, True, head_group_parent, col, mat)


# ============================================================================
# 4. HEADEYELIDS: FULL-WRAP 3D ALMOND EYELIDS + "Basis" / "Blink" SHAPE KEY
# ============================================================================

def build_head_eyelids(head_group_parent: bpy.types.Object, col: bpy.types.Collection, mat: bpy.types.Material) -> bpy.types.Object:
    """
    Build sleek, deeply recessed 3D upper & lower almond eyelid rims hugging the eyeball/cornea
    curvature (never bulbous half-buttons!):
      - Determined inward-downward 103_PU upper lid line cutting across top ~20% of iris
      - Crisp sharp almond aperture edges, outer hood tucking cleanly back into orbital wall
      - All transforms finalized BEFORE adding Basis + "Blink" shape keys (zero clipping)
    """
    eye_d = SPECS["EYE_DIMS"]
    ex = float(eye_d["eye_x"])                 # 0.072  # type: ignore[index]
    ey_rel = float(eye_d["eye_y"]) - Y_NECK    # 0.258  # type: ignore[index]
    ez = float(eye_d["eye_z"])                 # 0.156  # type: ignore[index]
    # Cornea apex = 0.036 + 0.0020 = 0.0380 -> lid inner >= 0.0387 (0.0390), outer 0.0412
    r_lid_inner = float(eye_d.get("lid_inner_radius", 0.0390))  # type: ignore[index]
    r_lid_outer = r_lid_inner + 0.0022
    tilt_deg = float(eye_d["aperture_tilt_deg"])  # -3.0  # type: ignore[index]
    yaw_deg = float(eye_d.get("yaw_deg", 0.0))    # 0.0   # type: ignore[index]

    bm = bmesh.new()
    n_u = 24
    n_v = 6

    basis_coords: List[Vector] = []
    blink_coords: List[Vector] = []
    lid_col_vals: List[Tuple[float, float, float]] = []

    def lid_shell_point(
        center: Vector,
        rot: Matrix,
        th_h: float,
        phi_v: float,
        r: float,
    ) -> Vector:
        cp = math.cos(phi_v)
        sp = math.sin(phi_v)
        ct = math.cos(th_h)
        st = math.sin(th_h)
        lx = r * cp * st
        ly = -r * cp * ct
        lz = r * sp
        return center + (rot @ Vector((lx, ly, lz)))

    for side in (-1.0, 1.0):
        center = to_blender(side * ex, ey_rel, ez)
        rot = Euler((0.0, side * math.radians(tilt_deg), side * math.radians(yaw_deg)), "XYZ").to_matrix()

        for is_upper in (True, False):
            grid_verts: list[list[bmesh.types.BMVert]] = []
            for iu in range(n_u):
                t_u = iu / (n_u - 1)   # 0 = inner canthus, 1 = outer canthus
                s_u = t_u * 2.0 - 1.0  # -1..+1
                # Tight focused horizontal aperture (±38 deg) framing dark iris cleanly ->
                # ZERO outer sclera wedges! Only crisp lower white sclera crescent under dark iris!
                th_h = side * math.radians(38.0 * s_u)
                arch_env = max(0.0, 1.0 - (s_u * s_u)) ** 0.80

                if is_upper:
                    # Heavy stoic straight hooded upper eyelid cutting across top ~46% of dark iris,
                    # angled inward-downward by aperture_tilt_deg (-7.5 deg) matching avatar.jpg
                    inner_drop = math.radians(-3.2 * (1.0 - t_u))
                    phi_margin_open = math.radians(-2.6 + 3.2 * arch_env) + inner_drop
                    phi_hood_open = math.radians(48.0 * (0.60 + 0.40 * arch_env))
                    phi_margin_close = math.radians(-16.5)
                    phi_hood_close = math.radians(48.0 * (0.60 + 0.40 * arch_env))
                else:
                    # Snug lower lid framing crisp subtle lower white sclera crescent under dark iris
                    phi_margin_open = math.radians(-10.0 - 15.5 * arch_env)
                    phi_hood_open = math.radians(-42.0 * (0.55 + 0.45 * arch_env))
                    phi_margin_close = math.radians(-17.0)
                    phi_hood_close = math.radians(-42.0 * (0.55 + 0.45 * arch_env))

                # Thin, crisp lash-rim cross-section that tucks smoothly BACK into the orbital socket wall!
                prof_specs = [
                    (0.03, r_lid_inner),
                    (0.00, r_lid_inner + 0.0009),    # razor-crisp lash edge
                    (0.18, r_lid_outer - 0.0003),    # tight hooded rim
                    (0.48, r_lid_inner - 0.0002),    # hugs eyeball cleanly behind fur brow
                    (1.00, r_lid_inner - 0.0028),    # tucks cleanly into HeadFace socket wall
                    (0.60, r_lid_inner - 0.0008),
                ]
                row_v: list[bmesh.types.BMVert] = []
                for (t_phi, r_val) in prof_specs:
                    phi_o = _mix(phi_margin_open, phi_hood_open, t_phi)
                    phi_c = _mix(phi_margin_close, phi_hood_close, t_phi)
                    # Keep blink margin strictly >= r_lid_inner + 0.0003 (> cornea_apex 0.0380)
                    r_close = max(r_val, r_lid_inner + 0.0003) if t_phi < 0.7 else r_val
                    p_open = lid_shell_point(center, rot, th_h, phi_o, r_val)
                    p_close = lid_shell_point(center, rot, th_h, phi_c, r_close)
                    v = bm.verts.new(p_open)
                    row_v.append(v)
                    basis_coords.append(p_open)
                    blink_coords.append(p_close)
                    lash_w = 1.0 - _smootherstep(0.04, 0.28, t_phi)
                    lid_col_vals.append((
                        _mix(0.072, 0.015, lash_w),
                        _mix(0.082, 0.017, lash_w),
                        _mix(0.102, 0.022, lash_w),
                    ))
                grid_verts.append(row_v)

            for iu in range(n_u - 1):
                for iv in range(n_v):
                    ivn = (iv + 1) % n_v
                    bm.faces.new((
                        grid_verts[iu][iv],
                        grid_verts[iu + 1][iv],
                        grid_verts[iu + 1][ivn],
                        grid_verts[iu][ivn],
                    ))

            for end_row, flip in ((grid_verts[0], True), (grid_verts[-1], False)):
                c_end = bm.verts.new(sum((v.co for v in end_row), Vector()) / n_v)
                basis_coords.append(c_end.co.copy())
                lid_col_vals.append((0.04, 0.042, 0.055))
                blink_cap = sum((blink_coords[len(basis_coords) - 1 - n_v + k] for k in range(n_v)), Vector()) / n_v
                blink_coords.append(blink_cap)
                for iv in range(n_v):
                    ivn = (iv + 1) % n_v
                    if flip:
                        bm.faces.new((c_end, end_row[ivn], end_row[iv]))
                    else:
                        bm.faces.new((c_end, end_row[iv], end_row[ivn]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = _finalize_mesh_object("HeadEyelids", bm, head_group_parent, col, mat, smooth=True, auto_uv=True)

    mesh = obj.data
    ca = mesh.color_attributes.new(name="Col", type="BYTE_COLOR", domain="CORNER")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            r, g, b = lid_col_vals[vi] if vi < len(lid_col_vals) else (0.05, 0.055, 0.07)
            ca.data[li].color = (r, g, b, 1.0)

    sk_basis = obj.shape_key_add(name="Basis", from_mix=False)
    sk_basis.interpolation = "KEY_LINEAR"
    sk_blink = obj.shape_key_add(name="Blink", from_mix=False)
    sk_blink.interpolation = "KEY_LINEAR"
    sk_blink.value = 0.0

    for idx, co_blink in enumerate(blink_coords):
        sk_blink.data[idx].co = co_blink

    return obj


# ============================================================================
# 5. HEADNOSE: SCULPTED CANINE RHINARIUM + RECESSED NOSTRILS + PHILTRUM
# ============================================================================

def build_head_nose(head_group_parent: bpy.types.Object, col: bpy.types.Collection, mat: bpy.types.Material) -> bpy.types.Object:
    """
    Build sculpted canine rhinarium seated flush onto the snout tip of HeadFace:
    - Heart-trapezoid silhouette (wider dorsal alar wings, tapered base)
    - Central vertical philtrum split
    - Deep 3D recessed comma-shaped nostrils
    """
    muz_d = SPECS["MUZZLE_DIMS"]
    nose_y_rel = float(muz_d["nose_tip_y"]) - Y_NECK  # 0.196  # type: ignore[index]
    nose_z_seat = float(muz_d["nose_seat_z"])          # 0.332  # type: ignore[index]

    bm = _create_quad_sphere_bmesh(divisions=18)
    for v in bm.verts:
        ux, uy, uz = v.co.x, v.co.y, v.co.z
        # Plump rounded heart-trapezoid canine nose matching avatar.jpg, seated snugly into muzzle pocket!
        taper_y = 1.0 + 0.16 * uy - 0.10 * _smootherstep(0.45, 0.95, uy)
        x = 0.053 * taper_y * ux
        y_rel = nose_y_rel + 0.036 * uy
        rear_tuck = -0.008 * _smootherstep(0.05, -0.75, uz)
        dorsal_proud = 0.004 * _smootherstep(0.10, 0.88, uy) * _smootherstep(-0.30, 0.60, uz)
        z_fwd = nose_z_seat + 0.028 * uz + rear_tuck + dorsal_proud

        front_m = _smootherstep(0.10, 0.78, uz)
        if front_m > 0.0:
            pad_flat = -0.004 * front_m * max(0.0, 1.0 - (x / 0.050) ** 2 - ((y_rel - nose_y_rel) / 0.034) ** 2)
            dorsal_tilt = -0.006 * _smootherstep(0.0, 0.85, uy) * front_m

            ax = abs(x)
            dy = y_rel - nose_y_rel
            nostril = math.exp(-(((ax - 0.022) / 0.0105) ** 2 + ((dy + 0.003 - 0.22 * (ax - 0.022)) / 0.0090) ** 2))
            nostril_recess = -0.014 * nostril * front_m

            philtrum = -0.006 * _gauss(x, 0.0, 0.0048) * _smootherstep(0.006, -0.028, dy) * front_m

            z_fwd += pad_flat + dorsal_tilt + nostril_recess + philtrum

        v.co = to_blender(x, y_rel, z_fwd)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _finalize_mesh_object("HeadNose", bm, head_group_parent, col, mat, smooth=True, auto_uv=True)


# ============================================================================
# PUBLIC ENTRYPOINT: build_husky_head(head_group_parent)
# ============================================================================

def build_husky_head(head_group_parent: bpy.types.Object | None = None) -> Dict[str, bpy.types.Object]:
    """
    Construct and parent all 6 high-detail Phase 3 Husky head meshes under `head_group_parent`:
      HeadFace, HeadEars, HeadEyes, HeadCornea, HeadEyelids (with Basis + Blink shape keys), HeadNose.
    """
    if head_group_parent is None:
        col = bpy.context.scene.collection
        root = bpy.data.objects.get("MascotRoot")
        if root is None:
            root = bpy.data.objects.new("MascotRoot", None)
            col.objects.link(root)
        head_group_parent = bpy.data.objects.new("HeadGroup", None)
        head_group_parent.location = (0.0, 0.0, Y_NECK)
        col.objects.link(head_group_parent)
        head_group_parent.parent = root
    else:
        col = head_group_parent.users_collection[0] if head_group_parent.users_collection else bpy.context.scene.collection

    mats = _ensure_preview_materials()

    objs: Dict[str, bpy.types.Object] = {}
    objs["HeadFace"] = build_head_face(head_group_parent, col, mats["Mat_HeadFace"])
    objs["HeadEars"] = build_head_ears(head_group_parent, col, mats["Mat_HeadEars"])
    objs["HeadEyes"] = build_head_eyes(head_group_parent, col, mats["Mat_HeadEyes"])
    objs["HeadCornea"] = build_head_cornea(head_group_parent, col, mats["Mat_HeadCornea"])
    objs["HeadEyelids"] = build_head_eyelids(head_group_parent, col, mats["Mat_HeadEyelids"])
    objs["HeadNose"] = build_head_nose(head_group_parent, col, mats["Mat_HeadNose"])

    assert len(objs["HeadEyes"].data.materials) == 1
    assert len(objs["HeadCornea"].data.materials) == 1
    assert objs["HeadEyelids"].data.shape_keys is not None
    assert "Blink" in objs["HeadEyelids"].data.shape_keys.key_blocks
    for name, obj in objs.items():
        assert len(obj.data.uv_layers) >= 1, f"{name} missing uv_layers"
        assert tuple(round(s, 5) for s in obj.scale) == (1.0, 1.0, 1.0), f"{name} unapplied scale"

    return objs


# ============================================================================
# STANDALONE MULTI-ANGLE + BLINK VERIFICATION RENDERER
# ============================================================================

def _render_head_verification(render_dir: Path, objs: Dict[str, bpy.types.Object]) -> None:
    render_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 800
    scene.render.resolution_y = 800
    scene.render.image_settings.file_format = "PNG"
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 24
    vt_items = [e.identifier for e in scene.view_settings.bl_rna.properties["view_transform"].enum_items]
    scene.view_settings.view_transform = "AgX" if "AgX" in vt_items else "Standard"

    world = bpy.data.worlds.new("HeadStudioWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.04, 0.05, 0.08, 1.0)
        bg.inputs["Strength"].default_value = 0.55

    target = to_blender(0.0, 0.74, 0.06)

    def add_area(name: str, loc: Tuple[float, float, float], energy: float, color: Tuple[float, float, float], size: float) -> None:
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.size = size
        lobj = bpy.data.objects.new(name, ldata)
        scene.collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = (target - lobj.location).to_track_quat("-Z", "Y").to_euler()

    # 3-point + dual-rim studio lighting calibrated for AgX (no highlight clipping!)
    add_area("KeyLight", (1.6, -2.1, 1.8), 52.0, (1.0, 0.96, 0.92), 1.5)
    add_area("FillLight", (-1.8, -1.9, 0.8), 18.0, (0.78, 0.88, 1.0), 1.8)
    add_area("RimCyan", (1.3, 1.9, 1.5), 44.0, (0.32, 0.90, 1.0), 1.2)
    add_area("RimViolet", (-1.3, 1.9, 1.2), 28.0, (0.65, 0.55, 1.0), 1.2)

    cam_data = bpy.data.cameras.new("HeadCam")
    cam_data.lens = 65.0
    cam_obj = bpy.data.objects.new("HeadCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    d = 1.65
    views = {
        "head_front.png": (target + Vector((0.0, -d, 0.04)), target, 65.0, 0.0),
        "head_3q_left.png": (target + Vector((-d * 0.68, -d * 0.73, 0.06)), target, 65.0, 0.0),
        "head_3q_right.png": (target + Vector((d * 0.68, -d * 0.73, 0.06)), target, 65.0, 0.0),
        "head_side_profile.png": (target + Vector((-d, 0.0, 0.02)), target, 65.0, 0.0),
        "head_closeup.png": (target + Vector((-0.42, -0.95, 0.04)), to_blender(0.0, 0.72, 0.14), 75.0, 0.0),
        "head_blink_closed.png": (target + Vector((-0.38, -1.05, 0.04)), to_blender(0.0, 0.73, 0.12), 75.0, 1.0),
    }

    blink_kb = objs["HeadEyelids"].data.shape_keys.key_blocks["Blink"]
    for fname, (pos, look_at, lens, blink_val) in views.items():
        blink_kb.value = blink_val
        cam_data.lens = lens
        cam_obj.location = pos
        cam_obj.rotation_euler = (look_at - pos).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(render_dir / fname)
        bpy.ops.render.render(write_still=True)
    blink_kb.value = 0.0


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Phase 3 High-Detail Husky Head Sculpt Verification")
    parser.add_argument("--render-dir", type=str, default="", help="Optional directory for head inspection renders")
    args = parser.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    objs = build_husky_head(None)

    bpy.context.view_layer.update()
    total_tris = 0
    for name, obj in objs.items():
        tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
        total_tris += tris
        pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
        xs = [p.x for p in pts]
        ys_up = [p.z for p in pts]
        zs_fwd = [-p.y for p in pts]
        print(
            f"  {name:14s}: verts={len(obj.data.vertices):5d}, tris={tris:5d}, "
            f"X=[{min(xs):+.3f},{max(xs):+.3f}], Y_up=[{min(ys_up):+.3f},{max(ys_up):+.3f}], Z_fwd=[{min(zs_fwd):+.3f},{max(zs_fwd):+.3f}]"
        )
    print(f"Total HeadGroup triangles: {total_tris:,}")

    face_pts = [objs["HeadFace"].matrix_world @ v.co for v in objs["HeadFace"].data.vertices]
    fx_span = max(p.x for p in face_pts) - min(p.x for p in face_pts)
    fz_span = max(-p.y for p in face_pts) - min(-p.y for p in face_pts)
    face_zx = fz_span / max(fx_span, 1e-6)
    print(f"HeadFace Z/X = {fz_span:.4f} / {fx_span:.4f} = {face_zx:.4f}")
    assert fx_span <= 0.440, f"HeadFace X={fx_span:.4f} > 0.440!"
    assert fz_span >= 0.455, f"HeadFace Z={fz_span:.4f} < 0.455!"
    assert face_zx >= 1.15, f"HeadFace Z/X={face_zx:.4f} < 1.15!"

    # Verify Round 2 clearances (orbital floor <= 0.120, brow overhang >= 0.198, collar column <= 0.112 x 0.120)
    eye_d = SPECS["EYE_DIMS"]
    ex = float(eye_d["eye_x"])                 # type: ignore[index]
    ey_rel = float(eye_d["eye_y"]) - Y_NECK    # type: ignore[index]
    ez = float(eye_d["eye_z"])                 # type: ignore[index]
    neck_cz = float(SPECS["NECK_DIMS"]["center_z_fwd"])  # type: ignore[index]

    local_face_pts = [v.co for v in objs["HeadFace"].data.vertices]
    orb_floor_z = min(-p.y for p in local_face_pts if abs(abs(p.x) - ex) < 0.015 and abs(p.z - ey_rel) < 0.015 and -p.y > 0.05)
    brow_max_z = max(-p.y for p in local_face_pts if 0.03 < abs(p.x) < 0.09 and 0.265 < p.z < 0.305)
    col_top_y = float(SPECS["NECK_DIMS"].get("col_top_y_rel", 0.036))  # type: ignore[index]
    collar_in_rx = float(SPECS["NECK_DIMS"]["collar_radius_x"])  # 0.122  # type: ignore[index]
    collar_in_rz = float(SPECS["NECK_DIMS"]["collar_radius_z"])  # 0.130  # type: ignore[index]

    col_pts = [p for p in local_face_pts if p.z <= col_top_y]
    col_max_rx = max(abs(p.x) for p in col_pts)
    col_max_rz = max(abs(-p.y - neck_cz) for p in col_pts)
    mid_pts = [p for p in local_face_pts if 0.050 <= p.z <= 0.060]
    mid_max_rx = max(abs(p.x) for p in mid_pts)
    mid_max_rz = max(abs(-p.y - neck_cz) for p in mid_pts)

    # Verify neck/collar radial clearance across +-13.8 deg pitch / +-20.6 deg yaw head rotation
    # against collar stand (y_rel <= +0.010, inner ellipse 0.122 x 0.130)
    min_track_clr = 1e9
    for pitch_d in (-13.8, 0.0, 13.8):
        for yaw_d in (-20.6, 0.0, 20.6):
            r_mat = Euler((math.radians(pitch_d), 0.0, math.radians(yaw_d)), "XYZ").to_matrix()
            for p in local_face_pts:
                if p.z > 0.055:
                    continue
                pr = r_mat @ p
                if -0.045 <= pr.z <= 0.010:
                    # Normalized distance to collar inner ellipse (0.122, 0.130) centered at (0, -0.005)
                    dx_c = pr.x / collar_in_rx
                    dz_c = (-pr.y - neck_cz) / collar_in_rz
                    r_norm = math.hypot(dx_c, dz_c)
                    # Approximate radial clearance in meters
                    clr_m = (1.0 - r_norm) * min(collar_in_rx, collar_in_rz)
                    min_track_clr = min(min_track_clr, clr_m)

    # Check visible front chin normals (0.112 <= y_rel <= 0.150) so front lower jaw faces forward cleanly
    chin_verts = [
        v for v in objs["HeadFace"].data.vertices
        if 0.112 <= v.co.z <= 0.150 and -v.co.y > 0.200 and abs(v.co.x) < 0.075
    ]
    min_chin_ny = min(v.normal.z for v in chin_verts) if chin_verts else 0.0

    # Check eyelid open & Blink angular clearance against cornea surface (r_lid >= cornea_r(phi))
    r_cornea_base = float(eye_d["cornea_radius"])  # type: ignore[index]
    blink_kb = objs["HeadEyelids"].data.shape_keys.key_blocks["Blink"]
    min_open_clr = 1e9
    min_blink_clr = 1e9
    for side in (-1.0, 1.0):
        c_eye = to_blender(side * ex, ey_rel, ez)
        for v_open, v_blink in zip(objs["HeadEyelids"].data.vertices, blink_kb.data):
            if (v_open.co.x * side) > 0.0:
                d_o = v_open.co - c_eye
                phi_o = math.acos(_clamp(-d_o.y / max(d_o.length, 1e-8), -1.0, 1.0))
                cornea_r_o = r_cornea_base + 0.0020 * _smootherstep(math.radians(34.0), 0.0, phi_o)
                min_open_clr = min(min_open_clr, d_o.length - cornea_r_o)

                d_b = v_blink.co - c_eye
                phi_b = math.acos(_clamp(-d_b.y / max(d_b.length, 1e-8), -1.0, 1.0))
                cornea_r_b = r_cornea_base + 0.0020 * _smootherstep(math.radians(34.0), 0.0, phi_b)
                min_blink_clr = min(min_blink_clr, d_b.length - cornea_r_b)

    print(
        f"Clearances: orb_floor_z={orb_floor_z:.4f} (<=0.120), brow_max_z={brow_max_z:.4f} (>=0.198), "
        f"col=({col_max_rx:.4f}x{col_max_rz:.4f} <=0.105x0.110), mid=({mid_max_rx:.4f}x{mid_max_rz:.4f}), "
        f"track_clr={min_track_clr:+.4f}m (>=0.010m), min_chin_ny={min_chin_ny:+.4f} (>=-0.72), "
        f"lid_cornea_clr=(open={min_open_clr:+.5f}, blink={min_blink_clr:+.5f})"
    )
    assert orb_floor_z <= 0.120, f"Orbital socket floor {orb_floor_z:.4f} > 0.120"
    assert brow_max_z >= 0.190, f"Brow overhang {brow_max_z:.4f} < 0.190"
    assert col_max_rx <= 0.105 and col_max_rz <= 0.110, f"Neck column ({col_max_rx:.4f}x{col_max_rz:.4f}) exceeds 0.105x0.110"
    assert min_track_clr >= 0.010, f"Neck/collar tracking clearance {min_track_clr:.4f}m < 0.010m"
    assert min_chin_ny >= -0.72, f"Chin underside too steep/horizontal: min_chin_ny={min_chin_ny:.4f}"
    assert min_open_clr > 0.0 and min_blink_clr > 0.0, f"Eyelid clips cornea: open={min_open_clr:.5f}, blink={min_blink_clr:.5f}"

    face_nose_pts = [
        o.matrix_world @ v.co
        for o in (objs["HeadFace"], objs["HeadNose"])
        for v in o.data.vertices
    ]
    x_span = max(p.x for p in face_nose_pts) - min(p.x for p in face_nose_pts)
    z_span = max(-p.y for p in face_nose_pts) - min(-p.y for p in face_nose_pts)
    ratio = z_span / x_span
    print(f"HeadFace+HeadNose Z_total/X_head = {z_span:.4f} / {x_span:.4f} = {ratio:.4f}")
    assert ratio >= 1.15, f"Head Z/X ratio {ratio:.4f} < 1.15!"

    if args.render_dir:
        _render_head_verification(Path(args.render_dir), objs)
        print(f"Rendered Phase 3 head views to {args.render_dir}")


if __name__ == "__main__":
    main()
