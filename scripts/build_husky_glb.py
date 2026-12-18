"""
Build Full-Body Executive 3D Mascot (assets/husky.glb) for 103_PU Landing-Bio (V7 Bespoke 3-Piece Tailored Suit + Sculpted Husky Head).

Architecture:
- Suit Base: Derived from CC0 1.0 Public Domain Quaternius Modular Men Suit (scripts/source_suit_cc0.glb),
  accurately posed via full-body + 10-finger Linear Blend Skinning (LBS) into a confident, relaxed executive stance
  (broad tailored shoulders, natural elbow bend, realistically proportioned & gently curled fur-textured Husky hands),
  Loop-subdivided for smooth tailored fabric contours, and enhanced with watertight custom 3D tailoring:
    - Tailored midnight charcoal-navy wool blazer & trousers (woven twill albedo + tangent normal map, athletic V-taper)
    - Watertight 3-piece pinstripe waistcoat / vest filling the blazer chest V & lower waist V-split (zero hem gap)
    - Clean non-clipping satin notched lapels + folded silk pocket square with welt + brushed chrome lapel pin
    - Crisp white spread dress shirt collar & sleek tapered French cuffs with cufflinks
    - Royal-sapphire & ice-cyan regimental silk Windsor-knot necktie + brushed chrome tie bar
    - Fur-textured silver-dove Husky hands (naturally curled fingers) + polished obsidian leather Oxford shoes & belt
- Husky Head: Faithful high-detail 3D sculpt matching assets/avatar.jpg (zero clay/balloon look):
    - Canine Husky profile (balanced occiput, articulated muzzle, fluffy cheek ruff, smooth furry neck collar seat)
    - Baked tangent-space directional fur normal map + micro-sharpened de-yawed avatar.jpg albedo + glossy eye/nose PBR map
    - Separate 3D sculpted anatomical moist pebbled-leather dog nose (HeadNose) with nostrils
    - Pointed triangular Arctic Husky ears (HeadEars) with concave dark pinna cavities & fur normal map

Scene graph (compatible with js/bg-3d.js split head/body tracking, emotes, and GPU blink):
    MascotRoot
      ├── HeadGroup (pivot at neck collar (0, Y_NECK, 0))
      │     ├── HeadFace   (96x64 sculpted Husky head + 1024x1024 WebP fur albedo + 512x512 fur normal map + PBR roughness)
      │     ├── HeadEars   (pointed mirror-symmetric Arctic Husky ears + 512x256 albedo + normal map)
      │     └── HeadNose   (sculpted 3D canine leather nose with nostrils + pebbled leather normal map)
      └── BodyGroup (pivot at neck collar (0, Y_NECK, 0))
            ├── BodySuitWool     (posed, subdivided charcoal-navy wool blazer + tailored trousers)
            ├── BodySuitVest     (watertight 3-piece pinstripe waistcoat / vest including lower V-hem)
            ├── BodySuitLapels   (clean surface-conforming satin notched lapels, zero clipping)
            ├── BodySuitShirt    (crisp white dress shirt, spread collar, tapered French cuffs, pocket square)
            ├── BodySuitTie      (sculpted royal-sapphire silk Windsor-knot tie)
            ├── BodySuitMetal    (brushed chrome tie bar, blazer/vest buttons, lapel pin, cufflinks, belt buckle)
            ├── BodySuitPaws     (fur-textured, naturally curled silver-dove Husky hands)
            └── BodySuitShoes    (polished obsidian dress shoes + leather belt)
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals


ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
SCRIPTS_DIR = ROOT_DIR / "scripts"
SUIT_SOURCE_PATH = SCRIPTS_DIR / "source_suit_cc0.glb"
CUTOUT_PATH = ASSETS_DIR / "husky_cutout.png"
BLINK_CUTOUT_PATH = ASSETS_DIR / "husky_cutout_blink.png"
HEAD_BLINK_OUT_PATH = ASSETS_DIR / "husky_head_blink.webp"
OUTPUT_GLB_PATH = ASSETS_DIR / "husky.glb"

# Final normalized scene units (centered around torso/chest, total height ~2.35 units)
# Neck collar pivot sits near y = +0.50 in MascotRoot space (will be auto-centered in Three.js too)
Y_NECK = 0.52

# Calibrated projection between HeadGroup local (unscaled head space) and 1043x1043 husky_cutout.png
IMG_SIZE = 1043.0
PROJ_PY_NECK = 935.0
PROJ_SCALE = 590.0
Z_CAM_LOCAL = 4.54
Y_CAM_LOCAL = 0.52

# Head scale relative to the suit body (balanced athletic executive mascot ratio:
# commanding broad tailored suit shoulders + iconic Husky head cleanly revealing crisp white collar & Windsor tie knot)
HEAD_LOCAL_SCALE = 0.312
HEAD_Y_OFFSET = 0.008
HEAD_Z_OFFSET = 0.020


# ============================================================================
# MATH, NORMAL MAP & IMAGE UTILITIES
# ============================================================================

def smootherstep(edge0: np.ndarray | float, edge1: np.ndarray | float, x: np.ndarray | float) -> np.ndarray:
    x_arr = np.asarray(x)
    dt = np.float32 if x_arr.dtype == np.float32 else np.float64
    e0 = np.asarray(edge0, dtype=dt)
    e1 = np.asarray(edge1, dtype=dt)
    span = e1 - e0
    eps = dt(1e-7) if dt == np.float32 else dt(1e-8)
    span = np.where(np.abs(span) < eps, np.where(span >= 0, eps, -eps), span)
    t = np.clip((x_arr.astype(dt, copy=False) - e0) / span, dt(0.0), dt(1.0))
    return t * t * t * (t * (t * dt(6.0) - dt(15.0)) + dt(10.0))


def sample_rgb_bilinear(img_rgb: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    h, w, c = img_rgb.shape
    x_clamped = np.clip(px, 0.0, w - 1.0001)
    y_clamped = np.clip(py, 0.0, h - 1.0001)
    x0 = np.floor(x_clamped).astype(int)
    y0 = np.floor(y_clamped).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x_clamped - x0)[..., None].astype(np.float32)
    fy = (y_clamped - y0)[..., None].astype(np.float32)

    c00 = img_rgb[y0, x0].astype(np.float32)
    c10 = img_rgb[y0, x1].astype(np.float32)
    c01 = img_rgb[y1, x0].astype(np.float32)
    c11 = img_rgb[y1, x1].astype(np.float32)
    c0 = c00 * (1.0 - fx) + c10 * fx
    c1 = c01 * (1.0 - fx) + c11 * fx
    out = c0 * (1.0 - fy) + c1 * fy
    return out if c > 1 else out[..., 0]


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(norms, 1e-8)


def height_to_normal_map(height_2d: np.ndarray, strength: float = 2.0, wrap_u: bool = True) -> Image.Image:
    """Convert a 2D float height field [0..1] into an OpenGL tangent-space RGB normal map."""
    h_arr = height_2d.astype(np.float32)
    if wrap_u:
        gx = (np.roll(h_arr, -1, axis=1) - np.roll(h_arr, 1, axis=1)) * 0.5
    else:
        gx = np.gradient(h_arr, axis=1)
    gy = np.gradient(h_arr, axis=0)

    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(nx, dtype=np.float32)
    length = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx /= length
    ny /= length
    nz /= length

    rgb = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def make_directional_fur_noise(h: int, w: int, seed: int = 42, stretch_y: float = 7.0, stretch_x: float = 1.6) -> np.ndarray:
    """Fine anisotropic hair-strand micro-noise for crisp fur normal & albedo texture."""
    rng = np.random.default_rng(seed)
    low_h = max(16, int(h / stretch_y))
    low_w = max(16, int(w / stretch_x))
    base = rng.normal(0.0, 1.0, (low_h, low_w)).astype(np.float32)
    img = Image.fromarray(np.clip((base * 0.25 + 0.5) * 255.0, 0, 255).astype(np.uint8))
    up = np.asarray(img.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0 - 0.5
    # Add fine secondary strand layer
    hi_h = max(24, int(h / (stretch_y * 0.45)))
    hi_w = max(24, int(w / max(1.0, stretch_x * 0.6)))
    hi = rng.normal(0.0, 1.0, (hi_h, hi_w)).astype(np.float32)
    hi_img = Image.fromarray(np.clip((hi * 0.25 + 0.5) * 255.0, 0, 255).astype(np.uint8))
    hi_up = np.asarray(hi_img.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0 - 0.5
    combined = (up * 0.65 + hi_up * 0.35) * 2.0
    # Periodic horizontal seam blend
    seam = 10
    for i in range(seam):
        a = (i + 0.5) / (2.0 * seam)
        avg = 0.5 * (combined[:, i] + combined[:, -1 - i])
        combined[:, i] = avg * (1.0 - a) + combined[:, i] * a
        combined[:, -1 - i] = avg * (1.0 - a) + combined[:, -1 - i] * a
    return combined


def make_box_uvs(verts: np.ndarray, normals: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """Triplanar box projection UVs for procedural fabric/weave textures on suit meshes."""
    an = np.abs(normals)
    uvs = np.zeros((len(verts), 2), dtype=np.float32)
    x_dom = (an[:, 0] >= an[:, 1]) & (an[:, 0] >= an[:, 2])
    y_dom = (an[:, 1] > an[:, 0]) & (an[:, 1] >= an[:, 2])
    z_dom = ~(x_dom | y_dom)
    uvs[x_dom, 0] = verts[x_dom, 2] * scale
    uvs[x_dom, 1] = verts[x_dom, 1] * scale
    uvs[y_dom, 0] = verts[y_dom, 0] * scale
    uvs[y_dom, 1] = verts[y_dom, 2] * scale
    uvs[z_dom, 0] = verts[z_dom, 0] * scale
    uvs[z_dom, 1] = verts[z_dom, 1] * scale
    return uvs


def weld_and_subdivide(
    verts: np.ndarray,
    faces: np.ndarray,
    iterations: int = 1,
    weld_decimals: int = 5,
    ensure_outward_ref: np.ndarray | None = None,
) -> trimesh.Trimesh:
    """Weld split-normal low-poly vertices and apply Loop subdivision for silky smooth surfaces."""
    rounded = np.round(verts, decimals=weld_decimals)
    _, unique_idx, inv_idx = np.unique(rounded, axis=0, return_index=True, return_inverse=True)
    w_verts = verts[unique_idx].astype(np.float64)
    w_faces = inv_idx[faces].astype(np.int64)
    # Remove degenerate faces created by welding
    non_deg = (w_faces[:, 0] != w_faces[:, 1]) & (w_faces[:, 1] != w_faces[:, 2]) & (w_faces[:, 0] != w_faces[:, 2])
    w_faces = w_faces[non_deg]

    mesh = trimesh.Trimesh(vertices=w_verts, faces=w_faces, process=False)
    if iterations > 0 and len(mesh.faces) > 0:
        try:
            mesh = mesh.subdivide_loop(iterations=iterations)
        except Exception:
            # Fallback to midpoint subdivision if non-manifold edge appears
            for _ in range(iterations):
                v_sub, f_sub = trimesh.remesh.subdivide(mesh.vertices, mesh.faces)
                mesh = trimesh.Trimesh(vertices=v_sub, faces=f_sub, process=False)

    if ensure_outward_ref is not None:
        fv0 = mesh.vertices[mesh.faces[:, 0]]
        fv1 = mesh.vertices[mesh.faces[:, 1]]
        fv2 = mesh.vertices[mesh.faces[:, 2]]
        fn = np.cross(fv1 - fv0, fv2 - fv0)
        fc = (fv0 + fv1 + fv2) / 3.0 - ensure_outward_ref
        if np.mean(np.sum(fn * fc, axis=1)) < 0:
            mesh.faces = mesh.faces[:, [0, 2, 1]]

    norms = compute_vertex_normals(mesh.vertices, mesh.faces)
    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, vertex_normals=norms, process=False)


# ============================================================================
# PART 1: QUATERNIUS CC0 SUIT LBS POSING + LUXURY 3-PIECE TAILORING
# ============================================================================

def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n > 0:
        x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )


def _axis_angle_quat(axis: Tuple[float, float, float], deg: float) -> np.ndarray:
    rad = np.deg2rad(deg) * 0.5
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    s = np.sin(rad)
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, np.cos(rad)], dtype=np.float64)


def _qmul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def _trs_mat(t: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    m = _quat_to_mat(r)
    m[:3, 0] *= s[0]
    m[:3, 1] *= s[1]
    m[:3, 2] *= s[2]
    m[:3, 3] = t
    return m


def _make_wool_textures() -> Tuple[Image.Image, Image.Image, Image.Image]:
    """Tailored midnight charcoal-navy wool twill texture + normal map + metallicRoughness."""
    w = h = 512
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    twill = 0.5 + 0.5 * np.sin((xx + yy * 1.15) * (2.0 * np.pi / 6.0))
    cross = 0.5 + 0.5 * np.sin((xx - yy * 0.9) * (2.0 * np.pi / 4.0))
    rng = np.random.default_rng(77)
    fiber = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)

    base = np.array([34.0, 42.0, 62.0], dtype=np.float32)
    weave_delta = (twill - 0.5) * 9.0 + (cross - 0.5) * 4.5 + fiber * 2.2
    rgb = np.clip(base[None, None, :] + weave_delta[..., None], 16, 110).astype(np.uint8)
    albedo = Image.fromarray(rgb, mode="RGB")

    height = np.clip(0.5 + (twill - 0.5) * 0.35 + (cross - 0.5) * 0.2 + fiber * 0.08, 0.0, 1.0)
    normal_img = height_to_normal_map(height, strength=1.45, wrap_u=True)

    mr = np.zeros((128, 128, 3), dtype=np.uint8)
    mr[:, :, 0] = 255
    mr[:, :, 1] = int(0.68 * 255)
    mr[:, :, 2] = int(0.05 * 255)
    return albedo, normal_img, Image.fromarray(mr, mode="RGB")


def _make_vest_textures() -> Tuple[Image.Image, Image.Image]:
    """Tailored slate-charcoal pinstripe waistcoat/vest fabric."""
    w = h = 256
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    stripe = np.exp(-((((xx % 16.0) - 8.0) / 1.15) ** 2))
    weave = 0.5 + 0.5 * np.sin((xx + yy) * (2.0 * np.pi / 4.0))
    base = np.array([44.0, 54.0, 78.0], dtype=np.float32)
    stripe_col = np.array([96.0, 118.0, 156.0], dtype=np.float32)
    rgb = base * (1.0 - 0.42 * stripe[..., None]) + stripe_col * (0.42 * stripe[..., None])
    rgb = np.clip(rgb + (weave - 0.5)[..., None] * 6.0, 20, 180).astype(np.uint8)
    normal_img = height_to_normal_map(0.5 + 0.25 * weave + 0.15 * stripe, strength=1.2)
    return Image.fromarray(rgb, mode="RGB"), normal_img


def _make_tie_textures() -> Tuple[Image.Image, Image.Image]:
    """Luxury royal-sapphire & ice-cyan regimental diagonal silk necktie."""
    w = h = 256
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    diag = (xx + yy * 1.15) % 44.0
    cyan_stripe = np.exp(-(((diag - 10.0) / 2.2) ** 2))
    navy_stripe = np.exp(-(((diag - 26.0) / 5.0) ** 2))
    silk_rib = 0.5 + 0.5 * np.sin((xx - yy) * (2.0 * np.pi / 3.0))

    royal = np.array([30.0, 92.0, 206.0], dtype=np.float32)
    deep_navy = np.array([18.0, 48.0, 128.0], dtype=np.float32)
    ice_cyan = np.array([56.0, 212.0, 246.0], dtype=np.float32)

    rgb = royal * (1.0 - 0.62 * navy_stripe[..., None]) + deep_navy * (0.62 * navy_stripe[..., None])
    rgb = rgb * (1.0 - 0.82 * cyan_stripe[..., None]) + ice_cyan * (0.82 * cyan_stripe[..., None])
    rgb = np.clip(rgb + (silk_rib - 0.5)[..., None] * 8.0, 0, 255).astype(np.uint8)
    normal_img = height_to_normal_map(0.5 + 0.25 * silk_rib + 0.12 * cyan_stripe, strength=1.1)
    return Image.fromarray(rgb, mode="RGB"), normal_img


def _build_extruded_strip_mesh(
    center_pts: np.ndarray,
    widths: np.ndarray,
    thicknesses: np.ndarray,
    normals_fwd: np.ndarray,
) -> trimesh.Trimesh:
    """Build a smooth rounded-edge 3D tailored cloth ribbon (lapel, collar, tie, pocket square)."""
    n_len = len(center_pts)
    n_prof = 16
    angles = np.linspace(0.0, 2.0 * np.pi, n_prof, endpoint=False)

    tangents = np.zeros_like(center_pts)
    tangents[0] = center_pts[1] - center_pts[0]
    tangents[-1] = center_pts[-1] - center_pts[-2]
    if n_len > 2:
        tangents[1:-1] = center_pts[2:] - center_pts[:-2]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-8)

    verts = []
    for i in range(n_len):
        fwd = normals_fwd[i]
        fwd = fwd / max(np.linalg.norm(fwd), 1e-8)
        right = np.cross(tangents[i], fwd)
        rn = np.linalg.norm(right)
        if rn < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        else:
            right /= rn
        fwd = np.cross(right, tangents[i])
        fwd /= max(np.linalg.norm(fwd), 1e-8)

        w_half = widths[i] * 0.5
        t_half = thicknesses[i] * 0.5
        # Squircle-like crisp tailored fabric cross-section
        ca = np.cos(angles)
        sa = np.sin(angles)
        rx = np.sign(ca) * (np.abs(ca) ** 0.72) * w_half
        rz = np.sign(sa) * (np.abs(sa) ** 0.72) * t_half
        ring = center_pts[i][None, :] + rx[:, None] * right[None, :] + rz[:, None] * fwd[None, :]
        verts.append(ring)

    verts_arr = np.vstack(verts)
    cap_start = center_pts[0][None, :]
    cap_end = center_pts[-1][None, :]
    idx_start = len(verts_arr)
    idx_end = idx_start + 1
    verts_all = np.vstack([verts_arr, cap_start, cap_end])

    faces = []
    for i in range(n_len - 1):
        for j in range(n_prof):
            jn = (j + 1) % n_prof
            v00 = i * n_prof + j
            v10 = (i + 1) * n_prof + j
            v01 = i * n_prof + jn
            v11 = (i + 1) * n_prof + jn
            faces.append([v00, v01, v10])
            faces.append([v10, v01, v11])
    for j in range(n_prof):
        jn = (j + 1) % n_prof
        faces.append([idx_start, jn, j])
        last = (n_len - 1) * n_prof
        faces.append([idx_end, last + j, last + jn])

    faces_arr = np.asarray(faces, dtype=np.int64)
    center = np.mean(center_pts, axis=0)
    fv0, fv1, fv2 = verts_all[faces_arr[:, 0]], verts_all[faces_arr[:, 1]], verts_all[faces_arr[:, 2]]
    fn = np.cross(fv1 - fv0, fv2 - fv0)
    fc = (fv0 + fv1 + fv2) / 3.0 - center
    if np.mean(np.sum(fn * fc, axis=1)) < 0:
        faces_arr = faces_arr[:, [0, 2, 1]]

    norms = compute_vertex_normals(verts_all, faces_arr)
    return trimesh.Trimesh(vertices=verts_all, faces=faces_arr, vertex_normals=norms, process=False)


def _merge_meshes(meshes: List[trimesh.Trimesh]) -> trimesh.Trimesh:
    verts = []
    faces = []
    norms = []
    offset = 0
    for m in meshes:
        v = np.asarray(m.vertices, dtype=np.float64)
        f = np.asarray(m.faces, dtype=np.int64) + offset
        n = np.asarray(m.vertex_normals, dtype=np.float64) if len(m.vertex_normals) == len(v) else compute_vertex_normals(v, m.faces)
        verts.append(v)
        faces.append(f)
        norms.append(n)
        offset += len(v)
    return trimesh.Trimesh(
        vertices=np.vstack(verts),
        faces=np.vstack(faces),
        vertex_normals=np.vstack(norms),
        process=False,
    )


def build_tailored_suit_parts() -> Dict[str, trimesh.Trimesh]:
    """
    Load CC0 Quaternius Suit.glb, apply relaxed executive LBS pose, Loop-subdivide into smooth
    tailored geometry, and augment with 3D waistcoat/vest, notched lapels, structured dress collar,
    sculpted Windsor-knot royal silk necktie, tie bar, buttons, pocket square, and Husky fur paws.
    All parts are returned in BodyGroup local coordinates (where origin (0,0,0) is the neck collar pivot!).
    """
    if not SUIT_SOURCE_PATH.exists():
        raise FileNotFoundError(f"Missing CC0 suit base: {SUIT_SOURCE_PATH}")

    data = SUIT_SOURCE_PATH.read_bytes()
    json_len = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    bin_data = data[20 + json_len + 8 :]

    def read_acc(idx: int) -> np.ndarray:
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        ctype = {
            5120: np.int8,
            5121: np.uint8,
            5122: np.int16,
            5123: np.uint16,
            5125: np.uint32,
            5126: np.float32,
        }[acc["componentType"]]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
        arr = np.frombuffer(bin_data, dtype=ctype, count=acc["count"] * ncomp, offset=off).copy()
        if ncomp == 16:
            return arr.reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
        return arr.reshape(-1, ncomp) if ncomp > 1 else arr

    nodes = gltf["nodes"]
    parents: Dict[int, int] = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parents[c] = i

    # Confident, relaxed executive stance:
    # - Shoulders & arms draped close alongside tailored blazer with subtle forward elbow poise
    # - Hands scaled to refined proportions with ALL 10 fingers naturally curled & adducted (zero splayed zombie hands!)
    # - Subtle athletic leg stance with gentle natural foot turnout
    pose_rots: Dict[str, List[Tuple[Tuple[float, float, float], float]]] = {
        "Shoulder.L": [((0, 0, 1), -1.5)],
        "Shoulder.R": [((0, 0, 1), 1.5)],
        # Arms draped naturally alongside tailored jacket with subtle forward poise
        "UpperArm.L": [((1, 0, 0), -86.5), ((0, 0, 1), -2.5), ((0, 1, 0), 6.0)],
        "UpperArm.R": [((1, 0, 0), -86.5), ((0, 0, 1), 2.5), ((0, 1, 0), -6.0)],
        # Natural neutral pronation: palms face thighs cleanly, thumbs forward, slim graceful front silhouette!
        "LowerArm.L": [((0, 0, 1), -14.0), ((0, 1, 0), 6.0), ((1, 0, 0), -2.0)],
        "LowerArm.R": [((0, 0, 1), 14.0), ((0, 1, 0), -6.0), ((1, 0, 0), -2.0)],
        "Hand.L": [((0, 1, 0), 4.0), ((1, 0, 0), -4.0)],
        "Hand.R": [((0, 1, 0), -4.0), ((1, 0, 0), -4.0)],
        "UpperLeg.L": [((0, 1, 0), 4.5), ((0, 0, 1), -1.8)],
        "UpperLeg.R": [((0, 1, 0), -4.5), ((0, 0, 1), 1.8)],
        "Foot.L": [((0, 1, 0), 3.0)],
        "Foot.R": [((0, 1, 0), -3.0)],
    }

    # Natural relaxed gentleman finger curl & close adduction (sleek, realistic tucked fingers!)
    for side_tag, z_sign in (("L", 1.0), ("R", -1.0)):
        pose_rots[f"Index2.{side_tag}"] = [((1, 0, 0), -26.0), ((0, 0, 1), -8.0 * z_sign)]
        pose_rots[f"Index3.{side_tag}"] = [((1, 0, 0), -34.0)]
        pose_rots[f"Index4.{side_tag}"] = [((1, 0, 0), -20.0)]
        pose_rots[f"Middle2.{side_tag}"] = [((1, 0, 0), -32.0), ((0, 0, 1), -2.0 * z_sign)]
        pose_rots[f"Middle3.{side_tag}"] = [((1, 0, 0), -38.0)]
        pose_rots[f"Middle4.{side_tag}"] = [((1, 0, 0), -22.0)]
        pose_rots[f"Ring2.{side_tag}"] = [((1, 0, 0), -38.0), ((0, 0, 1), 8.0 * z_sign)]
        pose_rots[f"Ring3.{side_tag}"] = [((1, 0, 0), -42.0)]
        pose_rots[f"Ring4.{side_tag}"] = [((1, 0, 0), -24.0)]
        pose_rots[f"Pinky2.{side_tag}"] = [((1, 0, 0), -44.0), ((0, 0, 1), 16.0 * z_sign)]
        pose_rots[f"Pinky3.{side_tag}"] = [((1, 0, 0), -46.0)]
        pose_rots[f"Pinky4.{side_tag}"] = [((1, 0, 0), -26.0)]
        pose_rots[f"Thumb2.{side_tag}"] = [((1, 0, 0), -18.0), ((0, 0, 1), 22.0 * z_sign)]
        pose_rots[f"Thumb3.{side_tag}"] = [((1, 0, 0), -22.0)]

    # Uniform refined hand scale eliminates oversized glove silhouette cleanly with zero skinning spikes
    pose_scales: Dict[str, Tuple[float, float, float]] = {
        "Hand.L": (0.72, 0.72, 0.72),
        "Hand.R": (0.72, 0.72, 0.72),
    }

    def compute_world(
        extra: Dict[str, List[Tuple[Tuple[float, float, float], float]]],
        extra_scales: Dict[str, Tuple[float, float, float]] | None = None,
    ) -> List[np.ndarray]:
        extra_scales = extra_scales or {}
        local = []
        for n in nodes:
            t = np.array(n.get("translation", [0, 0, 0]), dtype=np.float64)
            r = np.array(n.get("rotation", [0, 0, 0, 1]), dtype=np.float64)
            s = np.array(n.get("scale", [1, 1, 1]), dtype=np.float64)
            name = n.get("name", "")
            if name in extra:
                for ax, deg in extra[name]:
                    r = _qmul(r, _axis_angle_quat(ax, deg))
            if name in extra_scales:
                s = s * np.asarray(extra_scales[name], dtype=np.float64)
            local.append(_trs_mat(t, r, s))
        world: List[np.ndarray | None] = [None] * len(nodes)

        def get_w(i: int) -> np.ndarray:
            if world[i] is not None:
                return world[i]  # type: ignore[return-value]
            world[i] = (get_w(parents[i]) @ local[i]) if i in parents else local[i]
            return world[i]  # type: ignore[return-value]

        for i in range(len(nodes)):
            get_w(i)
        return world  # type: ignore[return-value]

    world_posed = compute_world(pose_rots, pose_scales)

    # Locate posed Neck pivot to anchor BodyGroup neatly at (0, 0, 0)
    neck_idx = next(i for i, n in enumerate(nodes) if n.get("name") == "Neck")
    neck_pos_raw = world_posed[neck_idx][:3, 3].copy()

    # Uniform suit scale factor so total full-body figure stands ~2.25 units tall with athletic executive proportions
    suit_scale = 1.24

    def skin_mesh_node(node_name: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        node = next(n for n in nodes if n.get("name") == node_name)
        mesh_def = gltf["meshes"][node["mesh"]]
        skin_def = gltf["skins"][node["skin"]]
        joints = skin_def["joints"]
        ibms = read_acc(skin_def["inverseBindMatrices"])

        skin_mats = np.empty((len(joints), 4, 4), dtype=np.float64)
        for ji, joint_node in enumerate(joints):
            skin_mats[ji] = world_posed[joint_node] @ ibms[ji]

        out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for prim in mesh_def["primitives"]:
            mat_name = gltf["materials"][prim["material"]]["name"]
            pos = read_acc(prim["attributes"]["POSITION"]).astype(np.float64)
            j_idx = read_acc(prim["attributes"]["JOINTS_0"]).astype(np.int64)
            w_val = read_acc(prim["attributes"]["WEIGHTS_0"]).astype(np.float64)
            w_sum = np.maximum(np.sum(w_val, axis=1, keepdims=True), 1e-8)
            w_val = w_val / w_sum

            pos_h = np.concatenate([pos, np.ones((len(pos), 1), dtype=np.float64)], axis=1)
            skinned = np.zeros((len(pos), 3), dtype=np.float64)
            for k in range(4):
                m_k = skin_mats[j_idx[:, k]]
                v_k = np.einsum("nij,nj->ni", m_k, pos_h)[:, :3]
                skinned += v_k * w_val[:, k : k + 1]

            # Center X/Z, athletic executive V-taper (broader shoulders & tailored drape), anchor Neck at (0, 0, 0)
            y_loc = (skinned[:, 1] - neck_pos_raw[1]) * suit_scale
            shoulder_broad = 1.0 + 0.10 * smootherstep(-0.46, -0.06, y_loc)
            leg_fullness = 1.0 + 0.08 * smootherstep(-0.62, -1.55, y_loc)
            skinned[:, 0] = (skinned[:, 0] - neck_pos_raw[0]) * suit_scale * 1.18 * shoulder_broad
            skinned[:, 1] = y_loc
            skinned[:, 2] = (skinned[:, 2] - neck_pos_raw[2]) * suit_scale * 1.13 * leg_fullness

            faces = read_acc(prim["indices"]).reshape(-1, 3).astype(np.int64)
            out[mat_name] = (skinned, faces)
        return out

    body_prims = skin_mesh_node("Suit_Body")
    legs_prims = skin_mesh_node("Suit_Legs")
    feet_prims = skin_mesh_node("Suit_Feet")

    # Separate lower-center white hem triangles (y < -0.32, |x| < 0.16) and REASSIGN them to the 3-piece waistcoat
    # instead of deleting them -> 100% watertight blazer bottom V-split with zero hollow gap!
    sw_v, sw_f = body_prims["White"]
    tri_c = (sw_v[sw_f[:, 0]] + sw_v[sw_f[:, 1]] + sw_v[sw_f[:, 2]]) / 3.0
    is_lower_hem = (tri_c[:, 1] < -0.32) & (np.abs(tri_c[:, 0]) < 0.16)
    shirt_only_f = sw_f[~is_lower_hem]
    hem_vest_f = sw_f[is_lower_hem]

    # Smooth-subdivide cloth & shoes; keep finely modeled curled hands un-subdivided for crisp silhouette
    blazer_mesh = weld_and_subdivide(*body_prims["Suit"], iterations=1)
    trousers_mesh = weld_and_subdivide(*legs_prims["Suit"], iterations=1)
    shirt_base_mesh = weld_and_subdivide(sw_v, shirt_only_f, iterations=1)
    hem_vest_mesh = weld_and_subdivide(sw_v, hem_vest_f, iterations=1) if len(hem_vest_f) > 0 else None
    paws_mesh = weld_and_subdivide(*body_prims["Skin"], iterations=0, weld_decimals=4)
    shoes_mesh = weld_and_subdivide(*feet_prims["Black"], iterations=1)

    # Strict smooth upper-envelope Z_front(x, y) over the actual posed blazer + shirt chest meshes
    # (prevents any blazer/shirt polygon from ever poking through lapels, vest, tie, or pocket square!)
    front_cloud = np.vstack([blazer_mesh.vertices, shirt_base_mesh.vertices])
    front_cloud = front_cloud[(front_cloud[:, 2] > 0.04) & (front_cloud[:, 1] > -0.58) & (front_cloud[:, 1] < 0.08)]

    def sample_chest_z(qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
        qx_f = np.asarray(qx, dtype=np.float64).ravel()
        qy_f = np.asarray(qy, dtype=np.float64).ravel()
        out_z = np.empty_like(qx_f)
        cx = front_cloud[:, 0]
        cy = front_cloud[:, 1]
        cz = front_cloud[:, 2]
        for idx_pt in range(len(qx_f)):
            # Symmetrize query against both +/- X so left & right lapels stay 100% mirror-clean
            d2_a = ((cx - qx_f[idx_pt]) / 0.048) ** 2 + ((cy - qy_f[idx_pt]) / 0.048) ** 2
            d2_b = ((cx + qx_f[idx_pt]) / 0.048) ** 2 + ((cy - qy_f[idx_pt]) / 0.048) ** 2
            k_n = min(18, len(cx) - 1)
            top_a = np.argpartition(d2_a, k_n)[:k_n]
            top_b = np.argpartition(d2_b, k_n)[:k_n]
            z_max_sym = max(float(np.percentile(cz[top_a], 96)), float(np.percentile(cz[top_b], 96)))
            out_z[idx_pt] = z_max_sym
        return out_z.reshape(np.shape(qx))

    sb_v = shirt_base_mesh.vertices
    collar_top_y = float(np.percentile(sb_v[sb_v[:, 1] > -0.05, 1], 92)) if np.any(sb_v[:, 1] > -0.05) else 0.032

    # --- CUSTOM 3D TAILORED LUXURY SUIT DETAILS (STRICT UPPER-ENVELOPE CLEARANCE, ZERO CLIPPING) ---

    # 1. Structured 3D White Spread Dress Shirt Collar (cleanly frames tie knot below Husky's chin!)
    n_col = 34
    col_angs = np.linspace(np.deg2rad(20.0), np.deg2rad(340.0), n_col)
    col_r_x = 0.118
    col_r_z = 0.116
    front_drop = np.maximum(np.cos(col_angs), 0.0)
    col_pts = np.stack(
        [
            col_r_x * np.sin(col_angs),
            np.full(n_col, collar_top_y + 0.012) - 0.030 * front_drop,
            col_r_z * np.cos(col_angs) + 0.018,
        ],
        axis=-1,
    )
    col_fwd = np.stack([np.sin(col_angs), -0.14 * front_drop, np.cos(col_angs)], axis=-1)
    collar_mesh = _build_extruded_strip_mesh(col_pts, np.full(n_col, 0.052), np.full(n_col, 0.014), col_fwd)

    # Crisp sleek tapered white French dress cuffs peeking cleanly from blazer sleeves + silver cufflinks
    cuff_meshes = [shirt_base_mesh, collar_mesh]
    metal_parts: List[trimesh.Trimesh] = []
    pv = paws_mesh.vertices
    for side_sign in (-1.0, 1.0):
        side_p = pv[(pv[:, 0] * side_sign) > 0.12]
        if len(side_p) > 0:
            y_top = float(np.percentile(side_p[:, 1], 97))
            wrist_pts = side_p[side_p[:, 1] > y_top - 0.035]
            wx = float(np.mean(wrist_pts[:, 0]))
            wy = y_top + 0.012
            wz = float(np.mean(wrist_pts[:, 2])) - 0.008
            cuff = trimesh.creation.cylinder(radius=0.036, height=0.026, sections=24)
            cuff.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(side_sign * -3.0), [0, 0, 1]))
            cuff.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(-16.0), [1, 0, 0]))
            cuff.apply_translation([wx, wy, wz])
            cuff_meshes.append(cuff)

            # Subtle brushed silver cufflink button on outer wrist cuff
            cl = trimesh.creation.icosphere(subdivisions=2, radius=0.0055)
            cl.apply_translation([wx + side_sign * 0.036, wy - 0.001, wz - 0.004])
            metal_parts.append(cl)

    # Crisp folded white silk pocket square sitting flush at left breast pocket (with thin satin pocket welt)
    ps_x = np.array([0.098, 0.132, 0.166], dtype=np.float64)
    ps_y = np.array([-0.150, -0.137, -0.146], dtype=np.float64)
    ps_z = sample_chest_z(ps_x, ps_y) + 0.011
    ps_pts = np.stack([ps_x, ps_y, ps_z], axis=-1)
    ps_fwd = np.array([[0.20, 0.0, 0.98], [0.26, 0.0, 0.96], [0.32, 0.0, 0.95]], dtype=np.float64)
    pocket_sq = _build_extruded_strip_mesh(ps_pts, np.array([0.016, 0.025, 0.013]), np.array([0.007, 0.009, 0.007]), ps_fwd)
    cuff_meshes.append(pocket_sq)
    shirt_full = _merge_meshes(cuff_meshes)

    # 2. Tailored 3-Piece Pinstripe Waistcoat / Vest Panel conforming strictly ahead of blazer chest!
    n_vy, n_vx = 16, 18
    vy_lin = np.linspace(-0.365, -0.052, n_vy)
    vx_lin = np.linspace(-1.0, 1.0, n_vx)
    vyy, vxx = np.meshgrid(vy_lin, vx_lin, indexing="ij")
    t_v = (vyy - (-0.365)) / (-0.052 - (-0.365))
    half_w_vest = 0.046 + 0.046 * smootherstep(0.0, 0.72, t_v)
    vx_pos = vxx * half_w_vest
    v_cut_depth = 0.130 * np.clip(1.0 - np.abs(vxx) / 0.80, 0.0, 1.0)
    vy_pos = np.minimum(vyy, -0.052 - v_cut_depth * (t_v ** 1.65))
    vz_surf = sample_chest_z(vx_pos, vy_pos)
    vz_pos = vz_surf + 0.008
    vest_verts_f = np.stack([vx_pos, vy_pos, vz_pos], axis=-1).reshape(-1, 3)
    vest_verts_b = np.stack([vx_pos, vy_pos, vz_pos - 0.014], axis=-1).reshape(-1, 3)
    vest_faces = []
    for i in range(n_vy - 1):
        for j in range(n_vx - 1):
            a = i * n_vx + j
            b = a + 1
            c = a + n_vx
            d = c + 1
            vest_faces.append([a, b, c])
            vest_faces.append([b, d, c])
    n_vf = len(vest_verts_f)
    vest_faces_b = [[n_vf + f[0], n_vf + f[2], n_vf + f[1]] for f in vest_faces]
    vest_v_all = np.vstack([vest_verts_f, vest_verts_b])
    vest_f_all = np.asarray(vest_faces + vest_faces_b, dtype=np.int64)
    vest_panel = trimesh.Trimesh(
        vertices=vest_v_all,
        faces=vest_f_all,
        vertex_normals=compute_vertex_normals(vest_v_all, vest_f_all),
        process=False,
    )
    if hem_vest_mesh is not None:
        vest_panel = _merge_meshes([vest_panel, hem_vest_mesh])

    # 3. Crisp Symmetrical Satin Notched Blazer Lapels (strict upper-envelope clearance -> ZERO clipping shards!)
    lapel_meshes = []
    for side in (-1.0, 1.0):
        n_ls, n_lw = 20, 7
        s_lin = np.linspace(0.0, 1.0, n_ls)  # 0 = collar break, 1 = center blazer button
        w_lin = np.linspace(0.0, 1.0, n_lw)  # 0 = inner V-edge, 1 = outer notched lapel edge
        ss, ww = np.meshgrid(s_lin, w_lin, indexing="ij")

        # Smooth mirror-symmetric V-line sweeping from collar sides cleanly to the center blazer button
        x_in = side * (0.076 * ((1.0 - ss) ** 0.88) + 0.009 * ss)
        y_l = (collar_top_y - 0.010) * (1.0 - ss) + (-0.312) * ss

        # Classic sharp Savile Row notched lapel flare
        notch_cut = 1.0 - 0.32 * np.exp(-(((ss - 0.30) / 0.036) ** 2))
        flap_w = (0.018 + 0.062 * np.sin(np.clip(ss * 1.04, 0.0, 1.0) * np.pi) ** 0.65) * notch_cut
        x_l = x_in + side * ww * flap_w

        # Fit a C-infinity smooth quadratic surface to the sampled upper envelope so lapels look razor-pressed
        # (eliminates wavy crinkled specular highlights from discrete KNN stair-steps while guaranteeing zero clipping!)
        z_raw = sample_chest_z(x_l, y_l)
        xf_q = x_l.ravel()
        yf_q = y_l.ravel()
        zf_q = z_raw.ravel()
        design = np.column_stack([np.ones_like(xf_q), xf_q, yf_q, xf_q * xf_q, xf_q * yf_q, yf_q * yf_q])
        coeffs, _, _, _ = np.linalg.lstsq(design, zf_q, rcond=None)
        z_fit = (design @ coeffs).reshape(z_raw.shape)
        max_deficit = float(np.max(z_raw - z_fit))
        z_l = z_fit + max(0.0, max_deficit) + 0.011 + 0.005 * (1.0 - ww)
        vf = np.stack([x_l, y_l, z_l], axis=-1).reshape(-1, 3)
        vb = np.stack([x_l, y_l, z_l - 0.010], axis=-1).reshape(-1, 3)
        lf = []
        for i in range(n_ls - 1):
            for j in range(n_lw - 1):
                a = i * n_lw + j
                b = a + 1
                c = a + n_lw
                d = c + 1
                if side > 0:
                    lf.append([a, c, b])
                    lf.append([b, c, d])
                else:
                    lf.append([a, b, c])
                    lf.append([b, d, c])
        nf = len(vf)
        lb = [[nf + f[0], nf + f[2], nf + f[1]] for f in lf]
        edge_f = []
        for i in range(n_ls - 1):
            for j_edge, flip_e in ((0, side > 0), (n_lw - 1, side < 0)):
                a = i * n_lw + j_edge
                b = (i + 1) * n_lw + j_edge
                if flip_e:
                    edge_f.append([a, nf + a, b])
                    edge_f.append([b, nf + a, nf + b])
                else:
                    edge_f.append([a, b, nf + a])
                    edge_f.append([b, nf + b, nf + a])
        lv = np.vstack([vf, vb])
        lf_all = np.asarray(lf + lb + edge_f, dtype=np.int64)
        lapel_meshes.append(
            trimesh.Trimesh(vertices=lv, faces=lf_all, vertex_normals=compute_vertex_normals(lv, lf_all), process=False)
        )
    # Add crisp satin breast-pocket welt right beneath pocket square so pocket square sits tucked naturally
    welt_x = np.array([0.094, 0.132, 0.170], dtype=np.float64)
    welt_y = np.array([-0.156, -0.152, -0.155], dtype=np.float64)
    welt_z = sample_chest_z(welt_x, welt_y) + 0.014
    welt_mesh = _build_extruded_strip_mesh(
        np.stack([welt_x, welt_y, welt_z], axis=-1),
        np.array([0.010, 0.010, 0.010]),
        np.array([0.007, 0.008, 0.007]),
        ps_fwd,
    )
    lapel_meshes.append(welt_mesh)
    lapels_full = _merge_meshes(lapel_meshes)

    # 4. Sculpted 3D Royal-Sapphire Silk Necktie + Windsor Knot (strictly ahead of shirt & waistcoat!)
    tie_t = np.linspace(0.0, 1.0, 20)
    ty = (collar_top_y - 0.018) * (1.0 - tie_t) + (-0.342) * tie_t
    tx = np.zeros_like(tie_t)
    tz = sample_chest_z(tx, ty) + 0.019 + 0.004 * (1.0 - tie_t)
    tie_pts = np.stack([tx, ty, tz], axis=-1)
    tie_fwd = np.tile(np.array([[0.0, 0.0, 1.0]]), (len(tie_t), 1))
    tip_taper = np.where(tie_t > 0.85, np.maximum(0.06, 1.0 - (tie_t - 0.85) / 0.15), 1.0)
    tie_w = (0.025 + 0.032 * (tie_t ** 0.75)) * tip_taper
    tie_th = np.full_like(tie_t, 0.011)
    tie_blade = _build_extruded_strip_mesh(tie_pts, tie_w, tie_th, tie_fwd)

    knot_y = collar_top_y - 0.018
    knot_z = float(sample_chest_z(np.array([0.0]), np.array([knot_y]))[0]) + 0.025
    knot = trimesh.creation.icosphere(subdivisions=2, radius=0.024)
    knot.apply_scale([1.18, 0.92, 0.72])
    knot.apply_translation([0.0, knot_y, knot_z])
    tie_full = _merge_meshes([tie_blade, knot])

    # 5. Metallic Hardware: Brushed Chrome Tie Bar + Crisp Round Blazer/Vest Buttons + Lapel Pin + Belt Buckle
    tb_y = -0.175
    tb_z = float(sample_chest_z(np.array([0.0]), np.array([tb_y]))[0]) + 0.028
    tie_bar = trimesh.creation.box(extents=[0.045, 0.0065, 0.008])
    tie_bar.apply_translation([0.002, tb_y, tb_z])
    metal_parts.append(tie_bar)

    for by, br, dz in [
        (-0.315, 0.0115, 0.019),
        (-0.405, 0.0115, 0.016),
        (-0.245, 0.0075, 0.015),
    ]:
        bz = float(sample_chest_z(np.array([0.0]), np.array([by]))[0]) + dz
        btn = trimesh.creation.cylinder(radius=br, height=0.007, sections=20)
        btn.apply_translation([0.0, by, bz])
        metal_parts.append(btn)

    pin_x, pin_y = 0.086, -0.112
    pin_z = float(sample_chest_z(np.array([pin_x]), np.array([pin_y]))[0]) + 0.020
    pin = trimesh.creation.cylinder(radius=0.0085, height=0.006, sections=20)
    pin.apply_translation([pin_x, pin_y, pin_z])
    metal_parts.append(pin)

    # Refined slim metallic belt buckle tucked cleanly beneath waistcoat hem
    buckle = trimesh.creation.box(extents=[0.042, 0.028, 0.012])
    buckle.apply_translation([0.0, -0.588, 0.148])
    metal_parts.append(buckle)
    metal_full = _merge_meshes(metal_parts)

    # Polished black leather dress belt strap wrapping cleanly under blazer hem
    belt_n = 32
    belt_ang = np.linspace(0.0, 2.0 * np.pi, belt_n, endpoint=False)
    belt_pts = np.stack([0.165 * np.sin(belt_ang), np.full(belt_n, -0.585), 0.132 * np.cos(belt_ang) + 0.014], axis=-1)
    belt_pts = np.vstack([belt_pts, belt_pts[0:1]])
    belt_fwd = np.stack([np.sin(belt_ang), np.zeros(belt_n), np.cos(belt_ang)], axis=-1)
    belt_fwd = np.vstack([belt_fwd, belt_fwd[0:1]])
    belt_mesh = _build_extruded_strip_mesh(belt_pts, np.full(belt_n + 1, 0.030), np.full(belt_n + 1, 0.014), belt_fwd)
    shoes_and_belt = _merge_meshes([shoes_mesh, belt_mesh])

    # --- ASSIGN RICH TAILORED PBR MATERIALS ---
    wool_albedo, wool_norm, wool_mr = _make_wool_textures()
    mat_wool = PBRMaterial(
        name="Mat_SuitWool",
        baseColorTexture=wool_albedo,
        normalTexture=wool_norm,
        metallicRoughnessTexture=wool_mr,
        roughnessFactor=1.0,
        metallicFactor=1.0,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    suit_wool = _merge_meshes([blazer_mesh, trousers_mesh])
    suit_wool.visual = TextureVisuals(
        uv=make_box_uvs(suit_wool.vertices, suit_wool.vertex_normals, scale=3.2),
        material=mat_wool,
    )

    vest_albedo, vest_norm = _make_vest_textures()
    mat_vest = PBRMaterial(
        name="Mat_SuitVest",
        baseColorTexture=vest_albedo,
        normalTexture=vest_norm,
        roughnessFactor=0.60,
        metallicFactor=0.06,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    vest_panel.visual = TextureVisuals(
        uv=make_box_uvs(vest_panel.vertices, vest_panel.vertex_normals, scale=4.0),
        material=mat_vest,
    )

    # Deep tailored midnight-obsidian silk-grosgrain lapels (silky satin sheen, zero plastic glare)
    mat_satin = PBRMaterial(
        name="Mat_SuitSatin",
        baseColorFactor=[0.038, 0.050, 0.084, 1.0],
        roughnessFactor=0.52,
        metallicFactor=0.04,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    lapels_full.visual = TextureVisuals(
        uv=make_box_uvs(lapels_full.vertices, lapels_full.vertex_normals, scale=3.0),
        material=mat_satin,
    )

    mat_shirt = PBRMaterial(
        name="Mat_SuitShirt",
        baseColorFactor=[0.95, 0.96, 0.99, 1.0],
        roughnessFactor=0.76,
        metallicFactor=0.0,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    shirt_full.visual = TextureVisuals(
        uv=make_box_uvs(shirt_full.vertices, shirt_full.vertex_normals, scale=3.0),
        material=mat_shirt,
    )

    tie_albedo, tie_norm = _make_tie_textures()
    mat_tie = PBRMaterial(
        name="Mat_SuitTie",
        baseColorTexture=tie_albedo,
        normalTexture=tie_norm,
        roughnessFactor=0.30,
        metallicFactor=0.08,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    tie_full.visual = TextureVisuals(
        uv=make_box_uvs(tie_full.vertices, tie_full.vertex_normals, scale=4.5),
        material=mat_tie,
    )

    mat_metal = PBRMaterial(
        name="Mat_SuitMetal",
        baseColorFactor=[0.80, 0.90, 0.98, 1.0],
        roughnessFactor=0.20,
        metallicFactor=0.88,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    metal_full.visual = TextureVisuals(
        uv=make_box_uvs(metal_full.vertices, metal_full.vertex_normals, scale=5.0),
        material=mat_metal,
    )

    # Fur-textured silver-dove Husky hands matching the Husky head coat (zero sterile white plastic gloves!)
    paw_fur = make_directional_fur_noise(256, 256, seed=313, stretch_y=5.0, stretch_x=1.4)
    paw_base = np.array([194.0, 192.0, 196.0], dtype=np.float32)
    paw_rgb = np.clip(paw_base[None, None, :] + paw_fur[..., None] * 11.0, 135, 232).astype(np.uint8)
    paw_albedo = Image.fromarray(paw_rgb, mode="RGB")
    paw_norm = height_to_normal_map(0.5 + paw_fur * 0.24, strength=1.85, wrap_u=True)
    mat_paws = PBRMaterial(
        name="Mat_HuskyPaws",
        baseColorTexture=paw_albedo,
        normalTexture=paw_norm,
        roughnessFactor=0.86,
        metallicFactor=0.0,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    paws_mesh.visual = TextureVisuals(
        uv=make_box_uvs(paws_mesh.vertices, paws_mesh.vertex_normals, scale=5.5),
        material=mat_paws,
    )

    mat_shoes = PBRMaterial(
        name="Mat_SuitShoes",
        baseColorFactor=[0.032, 0.038, 0.052, 1.0],
        roughnessFactor=0.26,
        metallicFactor=0.06,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    shoes_and_belt.visual = TextureVisuals(
        uv=make_box_uvs(shoes_and_belt.vertices, shoes_and_belt.vertex_normals, scale=3.0),
        material=mat_shoes,
    )

    return {
        "BodySuitWool": suit_wool,
        "BodySuitVest": vest_panel,
        "BodySuitLapels": lapels_full,
        "BodySuitShirt": shirt_full,
        "BodySuitTie": tie_full,
        "BodySuitMetal": metal_full,
        "BodySuitPaws": paws_mesh,
        "BodySuitShoes": shoes_and_belt,
    }


# ============================================================================
# PART 2: HIGH-DETAIL NON-CLAY 3D HUSKY HEAD (MATCHING assets/avatar.jpg)
# ============================================================================

def prepare_clean_fur_canvas(
    cutout_rgba: np.ndarray,
    mask_ears_for_cranium: bool = True,
    iterations: int = 36,
) -> Tuple[np.ndarray, np.ndarray]:
    """Halo-free, ear-ghost-free, scarf-free RGB fur canvas from husky_cutout.png."""
    h, w, _ = cutout_rgba.shape
    rgb = cutout_rgba[:, :, :3].astype(np.float32).copy()
    alpha = cutout_rgba[:, :, 3].copy()

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    # Mask out 2D blue scarf at bottom cleanly
    b_minus_r = rgb[:, :, 2] - rgb[:, :, 0]
    scarf_zone = (yy > 750.0) & (b_minus_r > 16.0) & (rgb[:, :, 2] > 70.0)
    alpha[scarf_zone] = 0

    if mask_ears_for_cranium:
        y_skull_arch = 202.0 + 198.0 * (((xx - 505.0) / 322.0) ** 2)
        alpha[yy < y_skull_arch] = 0

    eroded_rim = np.asarray(
        Image.fromarray(alpha, mode="L").filter(ImageFilter.MinFilter(25)),
        dtype=np.float32,
    )
    near_rim = eroded_rim < 250.0
    neutral_lum = 0.52 * rgb[:, :, 0] + 0.48 * rgb[:, :, 1]
    fix_blue = near_rim & (rgb[:, :, 2] > (neutral_lum + 2.0))
    rgb[:, :, 2][fix_blue] = neutral_lum[fix_blue] + 0.5
    rgb[:, :, 1][fix_blue] = 0.5 * (rgb[:, :, 1][fix_blue] + neutral_lum[fix_blue])

    eroded_alpha = np.asarray(
        Image.fromarray(alpha, mode="L").filter(ImageFilter.MinFilter(13)),
        dtype=np.uint8,
    )
    soft_alpha = np.asarray(
        Image.fromarray(eroded_alpha, mode="L").filter(ImageFilter.GaussianBlur(radius=18.0)),
        dtype=np.float32,
    )
    solid = (eroded_alpha >= 245) & ((rgb[:, :, 2] - rgb[:, :, 0]) <= 8.0)

    filled = rgb.copy()
    valid = solid.copy()
    for _ in range(iterations):
        if valid.all():
            break
        acc = np.zeros_like(filled)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            sy0, sy1 = max(0, -dy), h - max(0, dy)
            sx0, sx1 = max(0, -dx), w - max(0, dx)
            ty0, ty1 = max(0, dy), h - max(0, -dy)
            tx0, tx1 = max(0, dx), w - max(0, -dx)
            m = valid[sy0:sy1, sx0:sx1]
            acc[ty0:ty1, tx0:tx1][m] += filled[sy0:sy1, sx0:sx1][m]
            cnt[ty0:ty1, tx0:tx1][m] += 1.0
        grow = (~valid) & (cnt > 0)
        filled[grow] = acc[grow] / cnt[grow, None]
        valid[grow] = True

    if not valid.all():
        w_mask = valid.astype(np.float32)
        premul = filled * w_mask[..., None]
        p_small = np.asarray(
            Image.fromarray(np.clip(premul, 0, 255).astype(np.uint8)).resize((48, 48), Image.Resampling.BOX),
            dtype=np.float32,
        )
        w_small = (
            np.asarray(
                Image.fromarray(np.clip(w_mask * 255.0, 0, 255).astype(np.uint8)).resize((48, 48), Image.Resampling.BOX),
                dtype=np.float32,
            )
            / 255.0
        )
        norm_small = p_small / np.maximum(w_small[..., None], 1e-4)
        norm_small[w_small < 1e-3] = np.array([162.0, 158.0, 159.0], dtype=np.float32)
        up = np.asarray(
            Image.fromarray(np.clip(norm_small, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC),
            dtype=np.float32,
        )
        filled[~valid] = up[~valid]

    return np.clip(filled, 0, 255).astype(np.uint8), soft_alpha


def artwork_midline_cx(py: np.ndarray) -> np.ndarray:
    return (
        485.8
        + 19.2 * smootherstep(380.0, 215.0, py)
        - 18.6 * smootherstep(495.0, 690.0, py)
        - 6.2 * np.exp(-(((py - 825.0) / 58.0) ** 2))
    )


def project_head_to_artwork_pxpy(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    persp = Z_CAM_LOCAL / np.maximum(Z_CAM_LOCAL - z, 2.2)
    x_app = x * persp
    y_app = Y_CAM_LOCAL + (y - Y_CAM_LOCAL) * persp

    py = PROJ_PY_NECK - y_app * PROJ_SCALE
    cx = artwork_midline_cx(py)

    dx = x_app * PROJ_SCALE
    margin = 195.0
    soft_k = 34.0

    u_left = -margin - dx
    soft_left = 0.5 * (u_left + np.sqrt(u_left * u_left + soft_k * soft_k))
    soft_left_0 = 0.5 * (-margin + np.sqrt(margin * margin + soft_k * soft_k))
    left_compress = 0.17 * (soft_left - soft_left_0)

    u_right = dx - margin
    soft_right = 0.5 * (u_right + np.sqrt(u_right * u_right + soft_k * soft_k))
    right_expand = 0.03 * (soft_right - soft_left_0)

    px = cx + dx + left_compress + right_expand
    return px, py


def head_surface_points(theta: np.ndarray, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Crisp Anatomical 3D Siberian Husky Head Sculpt (faithful to assets/avatar.jpg):
    - Replaces the clay-egg sphere with an authentic Husky cheek-ruff taper: sleek narrower forehead
      widening into plush fluffy lower cheeks (u ~ 0.62) with subtle sculpted cheek-tuft contour!
    - Deeper orbital eye sockets under heavier defined grumpy brow ridges!
    - Stronger, well-defined canine muzzle block, nasal bridge, philtrum groove, and plush chin!
    - Smooth furry neck taper descending cleanly into the crisp white dress shirt collar!
    """
    sin_p = np.sin(phi)
    cos_p = np.cos(phi)
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    u = phi / np.pi  # 0 = crown, 1 = neck base

    sin_round = sin_p * ((sin_p * sin_p + 0.025) ** -0.05)

    # Crown at +1.23, wide fluffy cheeks around +0.38, neck extension down to -0.26 (tucks inside collar!)
    y_base = 0.525 + 0.705 * cos_p - 0.040 * smootherstep(0.82, 1.0, u)

    # Balanced Arctic Husky cheek contour matching avatar.jpg (fluffy mid-lower cheeks, smooth chin taper)
    temple_slim = -0.056 * np.exp(-(((u - 0.24) / 0.16) ** 2))
    cheek_ruff = 0.072 * np.exp(-(((u - 0.56) / 0.23) ** 2))
    neck_taper = -0.220 * smootherstep(0.75, 0.98, u)
    rx_profile = 0.708 + temple_slim + cheek_ruff + neck_taper

    # Subtle fur-tuft contour along cheek silhouette
    side_mask = (sin_t ** 2) * np.exp(-(((u - 0.56) / 0.19) ** 2))
    tuft_ripple = 0.016 * side_mask * (0.5 + 0.5 * np.cos((u - 0.55) * 30.0))
    rx_profile = rx_profile + tuft_ripple

    rz_front = 0.560 + 0.056 * np.exp(-(((u - 0.56) / 0.26) ** 2))
    # Sleeker anatomical canine occiput (eliminates round bulbous bowling-ball back profile from side view!)
    rz_back = 0.548 + 0.032 * np.exp(-(((u - 0.44) / 0.26) ** 2)) - 0.042 * smootherstep(0.60, 0.92, u)
    front_hemi = smootherstep(-0.32, 0.36, cos_t)
    rz_profile = (rz_back * (1.0 - front_hemi) + rz_front * front_hemi) * (1.0 - 0.24 * smootherstep(0.78, 0.98, u))

    s_theta = sin_t * (1.0 + 0.032 * (cos_t ** 2))
    c_theta = cos_t * (1.0 + 0.025 * (sin_t ** 2))

    x = rx_profile * sin_round * s_theta
    y = y_base
    z = rz_profile * sin_round * c_theta

    # Cranial ear-root pads
    ear_pad = 0.024 * np.exp(-(((np.abs(x) - 0.38) / 0.16) ** 2 + ((y - 0.97) / 0.14) ** 2 + ((z - 0.07) / 0.18) ** 2))
    y = y + ear_pad

    front_mask = (
        smootherstep(0.06, 0.54, cos_t)
        * smootherstep(0.09, 0.22, u)
        * (1.0 - smootherstep(0.80, 0.93, u))
    )

    # 1. Strong defined Husky grumpy brow ridges + vertical glabella furrow
    brow_y_curve = 0.838 + 0.12 * (np.abs(x) - 0.16)
    dz_brow = 0.044 * np.exp(-(((np.abs(x) - 0.21) / 0.15) ** 2 + ((y - brow_y_curve) / 0.056) ** 2))
    furrow = -0.016 * np.exp(-((x / 0.048) ** 2 + ((y - 0.845) / 0.090) ** 2))

    # 2. Recessed orbital eye sockets (creates authentic depth for 3D glossy eyeballs!)
    dz_eyes = -0.032 * np.exp(-(((np.abs(x) - 0.236) / 0.088) ** 2 + ((y - 0.768) / 0.046) ** 2))

    # 3. Sculpted canine nasal bridge + prominent plush muzzle whisker pads
    dz_bridge = 0.062 * np.exp(-((x / 0.125) ** 2 + ((y - 0.615) / 0.160) ** 2))
    muzzle_r2 = (x / 0.352) ** 2 + ((y - 0.405) / 0.265) ** 2
    dz_muzzle = 0.212 * np.exp(-1.05 * muzzle_r2)
    # Distinct paired plump whisker pads flanking the philtrum
    dz_whisker_pads = 0.036 * np.exp(-(((np.abs(x) - 0.145) / 0.135) ** 2 + ((y - 0.315) / 0.115) ** 2))
    philtrum_cleft = -0.014 * np.exp(-((x / 0.026) ** 2 + ((y - 0.295) / 0.085) ** 2))

    # 4. Nose base support (actual crisp 3D leather nose sits right on top of this!)
    nose_r2 = (x / 0.145) ** 2 + ((y - 0.430) / 0.112) ** 2
    dz_nose = 0.032 * np.exp(-1.25 * nose_r2)

    # 5. Crisp grumpy downturned mouth crease & firm chin
    mouth_arc_y = 0.194 - 0.16 * (x ** 2)
    dz_mouth = -0.022 * np.exp(-((x / 0.155) ** 2 + ((y - mouth_arc_y) / 0.028) ** 2))
    dz_chin = 0.036 * np.exp(-((x / 0.220) ** 2 + ((y - 0.098) / 0.092) ** 2))

    # 6. Cheek apple fullness
    dz_cheeks = 0.034 * np.exp(-(((np.abs(x) - 0.48) / 0.24) ** 2 + ((y - 0.42) / 0.22) ** 2))

    z = z + front_mask * (
        dz_brow
        + furrow
        + dz_eyes
        + dz_bridge
        + dz_muzzle
        + dz_whisker_pads
        + philtrum_cleft
        + dz_nose
        + dz_mouth
        + dz_chin
        + dz_cheeks
    )
    return x, y, z


def evaluate_skull_normal_at_xyz(px: np.ndarray, py: np.ndarray, pz: np.ndarray) -> np.ndarray:
    theta_q = np.arctan2(px, pz)
    u_approx = np.arccos(np.clip((py - 0.525) / 0.705, -0.995, 0.995))
    eps = 1e-3
    x0, y0, z0 = head_surface_points(theta_q, u_approx)
    xt, yt, zt = head_surface_points(theta_q + eps, u_approx)
    xp, yp, zp = head_surface_points(theta_q, np.clip(u_approx + eps, 1e-4, np.pi - 1e-4))
    dt = np.stack([xt - x0, yt - y0, zt - z0], axis=-1)
    dp = np.stack([xp - x0, yp - y0, zp - z0], axis=-1)
    n = np.cross(dp, dt)
    ref = np.stack([x0, y0 - 0.525, z0], axis=-1)
    flip = np.sum(n * ref, axis=-1, keepdims=True) < 0
    n = np.where(flip, -n, n)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)


def equalize_cheek_illumination(
    front_rgb: np.ndarray,
    t_map: np.ndarray,
    mpx: np.ndarray,
    mpy: np.ndarray,
    cx_art: np.ndarray,
) -> np.ndarray:
    lum = 0.299 * front_rgb[:, :, 0] + 0.587 * front_rgb[:, :, 1] + 0.114 * front_rgb[:, :, 2]
    lum_img = Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8), mode="L")
    blur_radius = max(10, front_rgb.shape[1] // 64)
    low_lum = np.asarray(lum_img.filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float32)
    low_mirror = low_lum[:, ::-1]
    low_sym = 0.35 * (0.5 * (low_lum + low_mirror)) + 0.65 * np.maximum(low_lum, low_mirror)

    ratio = np.clip(low_sym / np.maximum(low_lum, 28.0), 0.85, 1.56)

    dx_c = mpx - cx_art
    eye_prot = np.exp(-((((np.abs(dx_c) - 142.0) / 68.0) ** 2 + ((mpy - 474.0) / 52.0) ** 2)))
    brow_prot = np.exp(-(((dx_c / 88.0) ** 2 + ((mpy - 412.0) / 64.0) ** 2)))
    nose_prot = np.exp(-(((dx_c / 112.0) ** 2 + ((mpy - 683.0) / 84.0) ** 2)))
    mouth_prot = np.exp(-(((dx_c / 102.0) ** 2 + ((mpy - 826.0) / 44.0) ** 2)))
    protect = np.clip(eye_prot + 0.78 * brow_prot + nose_prot + mouth_prot, 0.0, 1.0)

    active = (1.0 - protect) * (1.0 - smootherstep(1.05, 1.45, np.abs(t_map)))
    gain = 1.0 + (ratio - 1.0) * active * 0.92
    return np.clip(front_rgb * gain[..., None], 0.0, 255.0)


def bake_head_equirect_textures(
    source_rgba: np.ndarray,
    tex_size: int = 1024,
    include_pbr_maps: bool = False,
) -> Tuple[Image.Image, Image.Image | None, Image.Image | None]:
    """
    Bake crisp, micro-sharpened 1024x1024 Husky head albedo + 512x512 directional fur tangent-space
    normal map + 256x256 PBR metallicRoughness map!
    """
    w = h = tex_size
    u_lin = (np.arange(w, dtype=np.float32) + np.float32(0.5)) / np.float32(w)
    v_lin = (np.arange(h, dtype=np.float32) + np.float32(0.5)) / np.float32(h)
    uu, vv = np.meshgrid(u_lin, v_lin)
    t_map = uu * np.float32(2.0 * np.pi) - np.float32(np.pi)
    p_map = vv * np.float32(np.pi)
    p_norm = p_map / np.float32(np.pi)

    mx, my, mz = head_surface_points(t_map, p_map)
    mpx, mpy = project_head_to_artwork_pxpy(mx, my, mz)

    clean_src_rgb, soft_fur_alpha = prepare_clean_fur_canvas(source_rgba, mask_ears_for_cranium=True)
    exact_rgb = sample_rgb_bilinear(clean_src_rgb, mpx, mpy)
    cx_map = artwork_midline_cx(mpy)
    balanced_front_rgb = equalize_cheek_illumination(exact_rgb, t_map, mpx, mpy, cx_map)
    alpha_sampled = sample_rgb_bilinear(soft_fur_alpha[..., None], mpx, mpy)

    # Harmonized 360-degree Arctic Husky coat matched dynamically to avatar.jpg fur tones
    crown_dove = np.array([159.0, 156.0, 158.0], dtype=np.float32)
    occiput_taupe = np.array([118.0, 116.0, 122.0], dtype=np.float32)
    occiput_slate = np.array([76.0, 80.0, 92.0], dtype=np.float32)
    nape_silver = np.array([144.0, 142.0, 148.0], dtype=np.float32)

    cheek_sample_mask = (
        (np.abs(t_map) >= 0.50)
        & (np.abs(t_map) <= 0.92)
        & (p_norm >= 0.45)
        & (p_norm <= 0.68)
        & (alpha_sampled > 190.0)
    )
    if np.any(cheek_sample_mask):
        sampled_cheek = np.percentile(balanced_front_rgb[cheek_sample_mask], 65, axis=0).astype(np.float32)
        cheek_cream = np.float32(0.15) * np.array([208.0, 205.0, 207.0], dtype=np.float32) + np.float32(0.85) * sampled_cheek
    else:
        cheek_cream = np.array([202.0, 199.0, 200.0], dtype=np.float32)

    jaw_sample_mask = (
        (np.abs(t_map) >= 0.42)
        & (np.abs(t_map) <= 0.95)
        & (p_norm >= 0.68)
        & (p_norm <= 0.86)
        & (alpha_sampled > 190.0)
    )
    if np.any(jaw_sample_mask):
        sampled_jaw = np.median(balanced_front_rgb[jaw_sample_mask], axis=0).astype(np.float32)
        jaw_frost = np.float32(0.20) * np.array([186.0, 184.0, 186.0], dtype=np.float32) + np.float32(0.80) * sampled_jaw
    else:
        jaw_frost = np.array([184.0, 182.0, 184.0], dtype=np.float32)

    back_depth = smootherstep(0.65, 2.15, np.abs(t_map)) * smootherstep(0.08, 0.28, p_norm)
    dorsal_col = crown_dove * (1.0 - 0.82 * back_depth[..., None]) + occiput_taupe * (0.82 * back_depth[..., None])

    back_dist = np.pi - np.abs(t_map)
    v_half_width = 0.24 + 0.86 * smootherstep(0.82, 0.18, p_norm)
    occiput_v = (
        smootherstep(v_half_width + 0.22, v_half_width - 0.22, back_dist)
        * smootherstep(0.10, 0.26, p_norm)
        * (1.0 - smootherstep(0.74, 0.90, p_norm))
    )
    dorsal_col = dorsal_col * (1.0 - 0.68 * occiput_v[..., None]) + occiput_slate * (0.68 * occiput_v[..., None])

    cheek_band = smootherstep(0.32, 0.54, p_norm) * (1.0 - smootherstep(0.76, 0.94, p_norm))
    side_ruff_mask = cheek_band * (1.0 - 0.72 * smootherstep(1.30, 2.45, np.abs(t_map)))
    throat_band = smootherstep(0.72, 0.92, p_norm) * (1.0 - 0.55 * smootherstep(1.20, 2.40, np.abs(t_map)))
    nape_band = smootherstep(0.70, 0.92, p_norm) * smootherstep(1.50, 2.60, np.abs(t_map))

    coat_rgb = dorsal_col.copy()
    coat_rgb = coat_rgb * (1.0 - side_ruff_mask[..., None]) + cheek_cream * side_ruff_mask[..., None]
    coat_rgb = coat_rgb * (1.0 - throat_band[..., None]) + jaw_frost * throat_band[..., None]
    coat_rgb = coat_rgb * (1.0 - 0.65 * nape_band[..., None]) + nape_silver * (0.65 * nape_band[..., None])

    fur_noise = make_directional_fur_noise(h, w, seed=103, stretch_y=5.0, stretch_x=1.15)
    coat_rgb = np.clip(coat_rgb + fur_noise[..., None] * 13.5, 0.0, 255.0)

    w_theta = 1.0 - smootherstep(0.48, 1.38, np.abs(t_map))
    w_top = smootherstep(200.0, 265.0, mpy)
    w_bot = 1.0 - smootherstep(895.0, 950.0, mpy)
    w_alpha = smootherstep(60.0, 235.0, alpha_sampled)
    art_weight = (w_theta * w_top * w_bot * w_alpha)[..., None]

    final_rgb = coat_rgb * (1.0 - art_weight) + balanced_front_rgb * art_weight
    albedo_raw = Image.fromarray(np.clip(final_rgb, 0, 255).astype(np.uint8), mode="RGB")
    # Crisp fine-hair UnsharpMask so fur reads razor-sharp instead of soft airbrushed clay!
    albedo_img = albedo_raw.filter(ImageFilter.UnsharpMask(radius=1.6, percent=135, threshold=2))

    if not include_pbr_maps:
        return albedo_img, None, None

    # --- 1. REAL TANGENT-SPACE FUR NORMAL MAP (512x512) ---
    # Extract crisp fur-strand high-frequency luminance detail + directional fur strands!
    albedo_512 = np.asarray(albedo_img.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32)
    lum_512 = (0.299 * albedo_512[:, :, 0] + 0.587 * albedo_512[:, :, 1] + 0.114 * albedo_512[:, :, 2]) / 255.0
    lum_blur = np.asarray(
        Image.fromarray(np.clip(lum_512 * 255.0, 0, 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=3.5)),
        dtype=np.float32,
    ) / 255.0
    high_pass = lum_512 - lum_blur
    fur_strand_512 = make_directional_fur_noise(512, 512, seed=209, stretch_y=5.5, stretch_x=1.1)

    # Dampen fur normal inside glossy eye sockets so eyes stay crisp
    nu = (np.arange(512, dtype=np.float32) + 0.5) / 512.0
    nv = (np.arange(512, dtype=np.float32) + 0.5) / 512.0
    nuu, nvv = np.meshgrid(nu, nv)
    nt = nuu * (2.0 * np.pi) - np.pi
    np_p = nvv * np.pi
    nx_m, ny_m, nz_m = head_surface_points(nt, np_p)
    npx, npy = project_head_to_artwork_pxpy(nx_m, ny_m, nz_m)
    ncx = artwork_midline_cx(npy)
    ndx = npx - ncx
    front_vis_n = 1.0 - smootherstep(0.70, 1.0, np.abs(nt))
    eye_smooth_mask = np.exp(-((((np.abs(ndx) - 142.0) / 42.0) ** 2 + ((npy - 479.0) / 22.0) ** 2))) * front_vis_n

    height_field = 0.5 + (high_pass * 1.65 + fur_strand_512 * 0.14) * (1.0 - 0.92 * eye_smooth_mask)
    normal_img = height_to_normal_map(height_field, strength=2.6, wrap_u=True)

    # --- 2. PBR METALLIC-ROUGHNESS MAP (256x256) ---
    rw = rh = 256
    ru = (np.arange(rw, dtype=np.float64) + 0.5) / rw
    rv = (np.arange(rh, dtype=np.float64) + 0.5) / rh
    ruu, rvv = np.meshgrid(ru, rv)
    rt = ruu * (2.0 * np.pi) - np.pi
    rp = rvv * np.pi
    rx_m, ry_m, rz_m = head_surface_points(rt, rp)
    rpx, rpy = project_head_to_artwork_pxpy(rx_m, ry_m, rz_m)
    rcx = artwork_midline_cx(rpy)
    rdx = rpx - rcx

    front_vis = 1.0 - smootherstep(0.75, 1.05, np.abs(rt))
    nose_gloss = np.exp(-(((rdx / 92.0) ** 2 + ((rpy - 683.0) / 66.0) ** 2) ** 1.3)) * front_vis
    eye_gloss = np.exp(-((((np.abs(rdx) - 142.0) / 38.0) ** 2 + ((rpy - 479.0) / 20.0) ** 2))) * front_vis

    roughness = 0.88 - 0.52 * nose_gloss - 0.62 * eye_gloss
    roughness = np.clip(roughness, 0.16, 0.92)

    mr_arr = np.zeros((rh, rw, 3), dtype=np.uint8)
    mr_arr[:, :, 0] = 255
    mr_arr[:, :, 1] = np.clip(roughness * 255.0, 0, 255).astype(np.uint8)
    mr_arr[:, :, 2] = 0
    mr_img = Image.fromarray(mr_arr, mode="RGB")

    return albedo_img, normal_img, mr_img


def _transform_head_part(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Place an unscaled HeadGroup submesh cleanly at calibrated mascot head scale & collar seat."""
    v = np.asarray(mesh.vertices, dtype=np.float64) * HEAD_LOCAL_SCALE
    v[:, 1] += HEAD_Y_OFFSET
    v[:, 2] += HEAD_Z_OFFSET
    out = trimesh.Trimesh(
        vertices=v,
        faces=mesh.faces,
        vertex_normals=mesh.vertex_normals,
        process=False,
    )
    out.visual = mesh.visual
    return out


def build_unified_head_mesh(cutout_rgba: np.ndarray) -> trimesh.Trimesh:
    n_theta = 96
    n_phi = 64
    thetas = np.linspace(-np.pi, np.pi, n_theta + 1)
    phis = np.linspace(0.0, np.pi, n_phi + 1)
    tt, pp = np.meshgrid(thetas, phis, indexing="ij")

    vx, vy, vz = head_surface_points(tt, pp)
    vx[:, 0], vz[:, 0], vy[:, 0] = 0.0, 0.0, float(np.mean(vy[:, 0]))
    vx[:, -1], vz[:, -1], vy[:, -1] = 0.0, 0.0, float(np.mean(vy[:, -1]))
    vx[-1, :], vy[-1, :], vz[-1, :] = vx[0, :], vy[0, :], vz[0, :]

    verts = np.stack([vx, vy, vz], axis=-1).reshape(-1, 3)

    it_idx = np.arange(n_theta, dtype=np.int64)[:, None]
    ip_idx = np.arange(n_phi, dtype=np.int64)[None, :]
    v00 = it_idx * (n_phi + 1) + ip_idx
    v10 = (it_idx + 1) * (n_phi + 1) + ip_idx
    v01 = it_idx * (n_phi + 1) + (ip_idx + 1)
    v11 = (it_idx + 1) * (n_phi + 1) + (ip_idx + 1)

    tris_a = np.stack([v00[:, 1:], v01[:, 1:], v10[:, 1:]], axis=-1).reshape(-1, 3)
    tris_b = np.stack([v10[:, :-1], v01[:, :-1], v11[:, :-1]], axis=-1).reshape(-1, 3)
    all_faces = np.vstack([tris_a, tris_b])

    head_center = np.array([0.0, 0.525, 0.0])
    f_v0, f_v1, f_v2 = verts[all_faces[:, 0]], verts[all_faces[:, 1]], verts[all_faces[:, 2]]
    if np.mean(np.sum(np.cross(f_v1 - f_v0, f_v2 - f_v0) * ((f_v0 + f_v1 + f_v2) / 3.0 - head_center), axis=1)) < 0:
        all_faces = all_faces[:, [0, 2, 1]]

    raw_normals = compute_vertex_normals(verts, all_faces)
    n_grid = raw_normals.reshape(n_theta + 1, n_phi + 1, 3)
    seam_avg = n_grid[0] + n_grid[-1]
    seam_avg /= np.maximum(np.linalg.norm(seam_avg, axis=1, keepdims=True), 1e-8)
    n_grid[0] = seam_avg
    n_grid[-1] = seam_avg
    for pole in (0, -1):
        p_avg = np.mean(n_grid[:, pole], axis=0, keepdims=True)
        p_avg /= np.maximum(np.linalg.norm(p_avg), 1e-8)
        n_grid[:, pole] = p_avg
    shared_normals = n_grid.reshape(-1, 3)

    uv_equirect = np.stack(
        [(tt.ravel() + np.pi) / (2.0 * np.pi), 1.0 - (pp.ravel() / np.pi)],
        axis=-1,
    )

    head_tex_img, head_norm_img, head_mr_img = bake_head_equirect_textures(
        cutout_rgba, tex_size=1024, include_pbr_maps=True
    )
    mat_face = PBRMaterial(
        name="Mat_HeadFace",
        baseColorTexture=head_tex_img,
        normalTexture=head_norm_img,
        metallicRoughnessTexture=head_mr_img,
        roughnessFactor=1.0,
        metallicFactor=0.0,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    head_mesh = trimesh.Trimesh(vertices=verts, faces=all_faces, vertex_normals=shared_normals, process=False)
    head_mesh.visual = TextureVisuals(uv=uv_equirect, material=mat_face)
    return _transform_head_part(head_mesh)


def ear_surface_coords(side: int, hh: np.ndarray, uu: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Crisp Pointed Triangular Arctic Husky Ear (matching avatar.jpg, NOT rounded clay sausages!):
    - Sharper triangular taper to a tiny plush apex point, angled subtly outward (~12 deg)
    - Deep dark concave pinna dish with distinct raised outer fur rim!
    """
    hh_c = np.clip(hh, 0.0, 1.0)
    c_lat = np.cos(uu)
    s_front = np.sin(uu)

    # Crisp triangular Husky ear taper (much sharper than the previous 0.56 rounded sausage dome!)
    tip_taper = np.maximum(1.0 - (hh_c ** 1.35), 0.0) ** 0.78
    root_flare = 1.0 + 0.28 * np.exp(-((hh_c / 0.19) ** 2))
    width_env = tip_taper * root_flare

    rx = 0.245 * width_env
    rz_base = (0.118 + 0.036 * (1.0 - hh_c)) * tip_taper * root_flare

    # Deep concave inner ear dish framed by sharp plush fur rims
    cavity_lat = np.exp(-(((c_lat + 0.02) / 0.50) ** 2))
    cavity_h = smootherstep(0.14, 0.34, hh_c) * (1.0 - smootherstep(0.68, 0.90, hh_c))
    cavity_front = smootherstep(0.0, 0.38, s_front)
    pinna_recess = -0.102 * cavity_lat * cavity_h * cavity_front

    lx_mag = rx * c_lat
    lz = rz_base * s_front + pinna_recess
    lz = np.where(s_front < 0.0, lz * 1.16, lz)

    # Outward-canted Arctic ear axis matching avatar.jpg's alert silhouette
    cx_mag = 0.375 + 0.145 * hh_c - 0.022 * (hh_c ** 2)
    cy_base = 0.935 + 0.575 * hh
    y_tilt = -0.145 * c_lat * ((1.0 - hh_c) ** 1.6) * tip_taper

    cz_base = (
        0.112
        - 0.030 * hh_c
        + 0.020 * np.sin(hh_c * np.pi)
        - 0.034 * np.maximum(c_lat, 0.0) * (1.0 - hh_c)
        - 0.024 * np.exp(-((hh_c / 0.12) ** 2))
    )

    return side * (cx_mag + lx_mag), cy_base + y_tilt, cz_base + lz


def build_ear_mesh(side: int) -> trimesh.Trimesh:
    n_h = 32
    n_u = 40
    t_lin = np.linspace(0.0, 1.0, n_h)
    hs = -0.05 + 1.0485 * (0.5 - 0.5 * np.cos(t_lin * np.pi))
    us = np.linspace(0.0, 2.0 * np.pi, n_u, endpoint=False)
    hh, uu = np.meshgrid(hs, us, indexing="ij")

    px, py, pz = ear_surface_coords(side, hh, uu)
    verts = np.stack([px, py, pz], axis=-1).reshape(-1, 3)

    bot_x, bot_y, bot_z = ear_surface_coords(side, np.array(hs[0]), np.array(np.pi * 0.5))
    bot_center = np.array([[float(bot_x), float(bot_y) - 0.04, float(bot_z) - 0.08]], dtype=np.float64)
    tip_x, tip_y, tip_z = ear_surface_coords(side, np.array(1.0), np.array(0.0))
    top_center = np.array([[float(tip_x), float(tip_y) + 0.004, float(tip_z)]], dtype=np.float64)

    c_lat = np.cos(uu)
    is_front = np.sin(uu) >= 0.0
    u_tex = np.where(is_front, 0.25 + 0.21 * c_lat, 0.75 - 0.21 * c_lat)
    v_tex = np.clip(hh, 0.0, 1.0) * 0.92 + 0.04
    uvs = np.stack([u_tex, v_tex], axis=-1).reshape(-1, 2)

    verts_all = np.vstack([verts, bot_center, top_center])
    uvs_all = np.vstack([uvs, [[0.75, 0.04]], [[0.25, 0.96]]])
    idx_bot = len(verts)
    idx_top = len(verts) + 1

    faces = []
    for ih in range(n_h - 1):
        for iu in range(n_u):
            iu_next = (iu + 1) % n_u
            v00 = ih * n_u + iu
            v10 = (ih + 1) * n_u + iu
            v01 = ih * n_u + iu_next
            v11 = (ih + 1) * n_u + iu_next
            faces.append([v00, v01, v10])
            faces.append([v10, v01, v11])
    for iu in range(n_u):
        iu_next = (iu + 1) % n_u
        faces.append([idx_bot, iu_next, iu])
        top_ring = (n_h - 1) * n_u
        faces.append([idx_top, top_ring + iu, top_ring + iu_next])

    faces_arr = np.asarray(faces, dtype=np.int64)
    ear_center = np.array([side * 0.43, 1.20, 0.09], dtype=np.float64)
    fv0, fv1, fv2 = verts_all[faces_arr[:, 0]], verts_all[faces_arr[:, 1]], verts_all[faces_arr[:, 2]]
    if np.mean(np.sum(np.cross(fv1 - fv0, fv2 - fv0) * ((fv0 + fv1 + fv2) / 3.0 - ear_center), axis=1)) < 0:
        faces_arr = faces_arr[:, [0, 2, 1]]

    ear_norms = compute_vertex_normals(verts_all, faces_arr)
    skull_n = evaluate_skull_normal_at_xyz(px, py, pz).reshape(-1, 3)
    w_blend = (smootherstep(0.26, 0.0, np.clip(hh, 0.0, 1.0)) * 0.94).reshape(-1, 1)
    ring_norms = ear_norms[: len(verts)] * (1.0 - w_blend) + skull_n * w_blend
    ring_norms /= np.maximum(np.linalg.norm(ring_norms, axis=1, keepdims=True), 1e-8)
    ear_norms[: len(verts)] = ring_norms

    top_ring = (n_h - 1) * n_u
    tip_avg = np.mean(ear_norms[top_ring : len(verts)], axis=0)
    tip_avg /= max(np.linalg.norm(tip_avg), 1e-8)
    ear_norms[idx_top] = tip_avg

    mesh = trimesh.Trimesh(vertices=verts_all, faces=faces_arr, vertex_normals=ear_norms, process=False)
    mesh.visual = TextureVisuals(uv=uvs_all)
    return mesh


def build_head_ears() -> trimesh.Trimesh:
    ear_l = build_ear_mesh(-1)
    ear_r = build_ear_mesh(+1)
    verts = np.vstack([ear_l.vertices, ear_r.vertices])
    faces = np.vstack([ear_l.faces, ear_r.faces + len(ear_l.vertices)])
    uvs = np.vstack([ear_l.visual.uv, ear_r.visual.uv])
    normals = np.vstack([ear_l.vertex_normals, ear_r.vertex_normals])

    # Crisp 512x256 ear albedo + matching fur normal map
    w, h = 512, 256
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    hh = np.clip((1.0 - vv - 0.04) / 0.92, 0.0, 1.0)

    c_front = np.clip((uu - 0.25) / 0.21, -1.0, 1.0)
    d_rim = np.abs(c_front)

    crown_dove = np.array([159.0, 156.0, 158.0], dtype=np.float32)
    rim_cream = np.array([212.0, 210.0, 212.0], dtype=np.float32)
    pinna_deep = np.array([36.0, 34.0, 38.0], dtype=np.float32)
    pinna_mid = np.array([68.0, 65.0, 70.0], dtype=np.float32)
    tuft_light = np.array([188.0, 186.0, 188.0], dtype=np.float32)

    rim_t = smootherstep(0.42, 0.84, d_rim)
    front_base = crown_dove * (1.0 - 0.72 * rim_t[..., None]) + rim_cream * (0.72 * rim_t[..., None])

    cavity_w = np.exp(-(((c_front + 0.02) / 0.50) ** 2))
    cavity_v = smootherstep(0.08, 0.26, hh) * (1.0 - smootherstep(0.68, 0.90, hh))
    cavity_mask = cavity_w * cavity_v
    deep_core = np.exp(-(((c_front + 0.01) / 0.32) ** 2)) * smootherstep(0.14, 0.34, hh) * (1.0 - smootherstep(0.62, 0.84, hh))

    pinna_col = pinna_mid * (1.0 - 0.80 * deep_core[..., None]) + pinna_deep * (0.80 * deep_core[..., None])
    front_rgb = front_base * (1.0 - 0.94 * cavity_mask[..., None]) + pinna_col * (0.94 * cavity_mask[..., None])

    tuft_stripes = 0.5 + 0.5 * np.sin(c_front * 38.0 + hh * 10.0)
    tuft_zone = smootherstep(0.04, 0.16, hh) * (1.0 - smootherstep(0.24, 0.50, hh)) * smootherstep(0.18, 0.68, d_rim)
    front_rgb = front_rgb * (1.0 - 0.44 * (tuft_zone * tuft_stripes)[..., None]) + tuft_light * (
        0.44 * (tuft_zone * tuft_stripes)[..., None]
    )

    root_match = smootherstep(0.20, 0.0, hh)
    front_rgb = front_rgb * (1.0 - root_match[..., None]) + crown_dove * root_match[..., None]

    d_back = np.clip(np.abs(uu - 0.75) / 0.21, 0.0, 1.0)
    dorsal_mid = np.array([124.0, 121.0, 126.0], dtype=np.float32)
    dorsal_tip = np.array([150.0, 148.0, 152.0], dtype=np.float32)
    back_rgb = dorsal_mid * (1.0 - 0.55 * hh[..., None]) + dorsal_tip * (0.55 * hh[..., None])
    back_rim = smootherstep(0.58, 0.94, d_back)
    back_rgb = back_rgb * (1.0 - 0.62 * back_rim[..., None]) + rim_cream * (0.62 * back_rim[..., None])
    back_rgb = back_rgb * (1.0 - 0.90 * root_match[..., None]) + crown_dove * (0.90 * root_match[..., None])

    rgb = np.where((uu < 0.50)[..., None], front_rgb, back_rgb)
    fur = make_directional_fur_noise(h, w, seed=207, stretch_y=5.5, stretch_x=1.2)
    rgb = np.clip(rgb + fur[..., None] * 6.5, 0.0, 255.0).astype(np.uint8)
    ear_tex = Image.fromarray(rgb, mode="RGB")
    ear_norm = height_to_normal_map(0.5 + fur * 0.22, strength=2.2, wrap_u=False)

    mat_ears = PBRMaterial(
        name="Mat_HeadEars",
        baseColorTexture=ear_tex,
        normalTexture=ear_norm,
        roughnessFactor=0.86,
        metallicFactor=0.0,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    ears = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals, process=False)
    ears.visual = TextureVisuals(uv=uvs, material=mat_ears)
    return _transform_head_part(ears)


def build_head_nose() -> trimesh.Trimesh:
    """
    Separate sculpted 3D anatomical moist leather dog nose (HeadNose) with:
    - Heart-trapezoid canine nose pad silhouette matching avatar.jpg
    - Real 3D recessed comma-shaped nostrils + central vertical philtrum groove
    - Pebbled moist dark-espresso leather albedo + normal map + glossy sheen (roughness 0.26)
    """
    n_u, n_v = 40, 28
    thetas = np.linspace(-np.pi, np.pi, n_u + 1)
    phis = np.linspace(0.0, np.pi, n_v + 1)
    tt, pp = np.meshgrid(thetas, phis, indexing="ij")

    sp = np.sin(pp)
    cp = np.cos(pp)
    st = np.sin(tt)
    ct = np.cos(tt)

    # Heart-trapezoid dog nose pad matching avatar.jpg's broad velvety dark-espresso nose
    taper_y = 1.0 + 0.22 * cp
    rx = 0.140 * taper_y
    ry = 0.098
    rz = 0.090

    nx = rx * sp * st
    ny = ry * cp
    nz = rz * sp * ct

    # Flatten front leather plane slightly + sculpt top bridge curve
    front_m = smootherstep(0.15, 0.85, ct)
    nz = nz - 0.016 * front_m * (1.0 - np.clip((nx / 0.12) ** 2 + (ny / 0.09) ** 2, 0.0, 1.0))

    # Real 3D recessed comma-shaped nostrils at x = +-0.056, y = -0.008
    nostril_l = np.exp(-((((nx + 0.054) / 0.026) ** 2) + (((ny + 0.010 - 0.16 * (nx + 0.054)) / 0.022) ** 2)))
    nostril_r = np.exp(-((((nx - 0.054) / 0.026) ** 2) + (((ny + 0.010 + 0.16 * (nx - 0.054)) / 0.022) ** 2)))
    nostrils = np.clip(nostril_l + nostril_r, 0.0, 1.0) * front_m

    # Vertical median philtrum crease at bottom center
    philtrum = np.exp(-((nx / 0.014) ** 2)) * smootherstep(0.02, -0.075, ny) * front_m

    nz = nz - 0.028 * nostrils - 0.010 * philtrum

    # Seat flush onto the snout tip of HeadFace (x=0, y=0.432, z=head_surface_z)
    _, _, z_snout = head_surface_points(np.array(0.0), np.array(np.arccos(np.clip((0.432 - 0.525) / 0.705, -0.99, 0.99))))
    cx, cy, cz = 0.0, 0.432, float(z_snout) - 0.030
    vx, vy, vz = nx + cx, ny + cy, nz + cz

    vx[:, 0], vz[:, 0], vy[:, 0] = cx, cz, float(np.mean(vy[:, 0]))
    vx[:, -1], vz[:, -1], vy[:, -1] = cx, cz, float(np.mean(vy[:, -1]))
    vx[-1, :], vy[-1, :], vz[-1, :] = vx[0, :], vy[0, :], vz[0, :]
    verts = np.stack([vx, vy, vz], axis=-1).reshape(-1, 3)

    iu = np.arange(n_u, dtype=np.int64)[:, None]
    iv = np.arange(n_v, dtype=np.int64)[None, :]
    v00 = iu * (n_v + 1) + iv
    v10 = (iu + 1) * (n_v + 1) + iv
    v01 = iu * (n_v + 1) + (iv + 1)
    v11 = (iu + 1) * (n_v + 1) + (iv + 1)
    faces = np.vstack(
        [
            np.stack([v00[:, 1:], v01[:, 1:], v10[:, 1:]], axis=-1).reshape(-1, 3),
            np.stack([v10[:, :-1], v01[:, :-1], v11[:, :-1]], axis=-1).reshape(-1, 3),
        ]
    )
    center = np.array([cx, cy, cz])
    fv0, fv1, fv2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    if np.mean(np.sum(np.cross(fv1 - fv0, fv2 - fv0) * ((fv0 + fv1 + fv2) / 3.0 - center), axis=1)) < 0:
        faces = faces[:, [0, 2, 1]]

    norms = compute_vertex_normals(verts, faces)
    uvs = np.stack([(tt.ravel() + np.pi) / (2.0 * np.pi), 1.0 - (pp.ravel() / np.pi)], axis=-1)

    # Bake 256x256 pebbled moist espresso-leather nose albedo + normal map
    nw = nh = 256
    nu = (np.arange(nw, dtype=np.float32) + 0.5) / nw
    nv = (np.arange(nh, dtype=np.float32) + 0.5) / nh
    nuu, nvv = np.meshgrid(nu, nv)
    nt = nuu * (2.0 * np.pi) - np.pi
    np_p = nvv * np.pi
    snx = 0.132 * (1.0 + 0.22 * np.cos(np_p)) * np.sin(np_p) * np.sin(nt)
    sny = 0.098 * np.cos(np_p)
    sfm = smootherstep(0.15, 0.85, np.cos(nt))
    sn_l = np.exp(-((((snx + 0.054) / 0.026) ** 2) + (((sny + 0.010 - 0.16 * (snx + 0.054)) / 0.022) ** 2)))
    sn_r = np.exp(-((((snx - 0.054) / 0.026) ** 2) + (((sny + 0.010 + 0.16 * (snx - 0.054)) / 0.022) ** 2)))
    s_nos = np.clip(sn_l + sn_r, 0.0, 1.0) * sfm

    # Organic leather pebble dimples
    rng = np.random.default_rng(505)
    pebble = rng.normal(0.0, 1.0, (96, 96)).astype(np.float32)
    peb_up = (
        np.asarray(
            Image.fromarray(np.clip((pebble * 0.25 + 0.5) * 255.0, 0, 255).astype(np.uint8))
            .resize((nw, nh), Image.Resampling.BICUBIC),
            dtype=np.float32,
        )
        / 255.0
    )

    # Rich dark warm-mahogany espresso nose matching avatar.jpg
    leather_top = np.array([76.0, 44.0, 44.0], dtype=np.float32)
    leather_base = np.array([48.0, 26.0, 28.0], dtype=np.float32)
    nostril_dark = np.array([14.0, 7.0, 9.0], dtype=np.float32)
    top_grad = smootherstep(-0.04, 0.07, sny)[..., None]
    n_rgb = leather_base * (1.0 - top_grad) + leather_top * top_grad
    n_rgb = n_rgb * (1.0 - 0.85 * s_nos[..., None]) + nostril_dark * (0.85 * s_nos[..., None])
    n_rgb = np.clip(n_rgb + (peb_up - 0.5)[..., None] * 14.0, 4, 140).astype(np.uint8)

    nose_albedo = Image.fromarray(n_rgb, mode="RGB")
    nose_norm = height_to_normal_map(0.5 + (peb_up - 0.5) * 0.35 - 0.30 * s_nos, strength=2.4, wrap_u=True)

    mat_nose = PBRMaterial(
        name="Mat_HeadNose",
        baseColorTexture=nose_albedo,
        normalTexture=nose_norm,
        roughnessFactor=0.34,
        metallicFactor=0.02,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    nose_mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=norms, process=False)
    nose_mesh.visual = TextureVisuals(uv=uvs, material=mat_nose)
    return _transform_head_part(nose_mesh)


# ============================================================================
# GLB BUFFER OPTIMIZATION & EXPORT
# ============================================================================

def _pad4(data: bytes) -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + (b"\x00" * (4 - rem))


def _optimize_glb_buffers(buffer_items, tree: dict, webp_quality: int = 86) -> None:
    keys = list(buffer_items.keys())
    accessors = list(tree["accessors"].values())

    for acc in accessors:
        if acc.get("componentType") == 5125 and acc.get("type") == "SCALAR":
            acc_max = acc.get("max", [65535])[0]
            if acc_max < 65535 and "bufferView" in acc:
                bv_idx = acc["bufferView"]
                k = keys[bv_idx]
                raw = buffer_items[k]
                arr32 = np.frombuffer(raw, dtype="<u4")[: acc["count"]]
                arr16 = arr32.astype("<u2")
                buffer_items[k] = _pad4(arr16.tobytes())
                acc["componentType"] = 5123

    for img_def in tree.get("images", []):
        if img_def.get("mimeType") == "image/webp" and "bufferView" in img_def:
            bv_idx = img_def["bufferView"]
            k = keys[bv_idx]
            with Image.open(io.BytesIO(buffer_items[k])) as im:
                buf = io.BytesIO()
                im.save(buf, format="WEBP", quality=webp_quality, method=6)
                buffer_items[k] = _pad4(buf.getvalue())

    used = set(tree.get("extensionsUsed", []))
    req = set(tree.get("extensionsRequired", []))
    used.add("EXT_texture_webp")
    req.add("EXT_texture_webp")
    tree["extensionsUsed"] = sorted(used)
    tree["extensionsRequired"] = sorted(req)


def main() -> None:
    if not CUTOUT_PATH.exists():
        raise FileNotFoundError(f"Missing source artwork: {CUTOUT_PATH}")

    cutout_rgba = np.asarray(Image.open(CUTOUT_PATH).convert("RGBA"))

    # Build High-Detail Husky Head submeshes (HeadFace PBR glossy eyes + HeadNose + HeadEars)
    head_face = build_unified_head_mesh(cutout_rgba)
    head_ears = build_head_ears()
    head_nose = build_head_nose()

    # Bake matching GPU blink equirect texture for HeadFace
    if BLINK_CUTOUT_PATH.exists():
        blink_rgba = np.asarray(Image.open(BLINK_CUTOUT_PATH).convert("RGBA"))
        head_blink_img, _, _ = bake_head_equirect_textures(blink_rgba, tex_size=1024, include_pbr_maps=False)
        head_blink_img.save(HEAD_BLINK_OUT_PATH, format="WEBP", quality=88, method=6)
        print(f"Wrote {HEAD_BLINK_OUT_PATH} ({HEAD_BLINK_OUT_PATH.stat().st_size:,} bytes)")

    # Build Posed, Smooth-Subdivided Executive Tailored 3-Piece Suit Body
    suit_parts = build_tailored_suit_parts()

    scene = trimesh.Scene()
    base_frame = scene.graph.base_frame
    t_identity = np.eye(4, dtype=np.float64)
    t_neck = np.eye(4, dtype=np.float64)
    t_neck[1, 3] = Y_NECK

    scene.graph.update(frame_to="MascotRoot", frame_from=base_frame, matrix=t_identity)
    scene.graph.update(frame_to="HeadGroup", frame_from="MascotRoot", matrix=t_neck)
    scene.graph.update(frame_to="BodyGroup", frame_from="MascotRoot", matrix=t_neck)

    scene.add_geometry(head_face, node_name="HeadFace", geom_name="HeadFace", parent_node_name="HeadGroup")
    scene.add_geometry(head_ears, node_name="HeadEars", geom_name="HeadEars", parent_node_name="HeadGroup")
    scene.add_geometry(head_nose, node_name="HeadNose", geom_name="HeadNose", parent_node_name="HeadGroup")

    for name, mesh in suit_parts.items():
        scene.add_geometry(mesh, node_name=name, geom_name=name, parent_node_name="BodyGroup")

    glb_bytes = trimesh.exchange.gltf.export_glb(
        scene,
        include_normals=True,
        extension_webp=True,
        buffer_postprocessor=lambda b_items, t_dict: _optimize_glb_buffers(b_items, t_dict, webp_quality=86),
    )
    OUTPUT_GLB_PATH.write_bytes(glb_bytes)

    total_tris = sum(len(g.faces) for g in scene.geometry.values())
    print(f"Wrote {OUTPUT_GLB_PATH} ({len(glb_bytes):,} bytes / {len(glb_bytes) / 1024:.1f} KB), total_tris={total_tris:,}")
    print(f"Scene bounds: {np.round(scene.bounds, 3).tolist()}, extents: {np.round(scene.extents, 3).tolist()}")
    for name, geom in scene.geometry.items():
        b = geom.bounds
        print(
            f"  {name:16s}: verts={len(geom.vertices):5d}, faces={len(geom.faces):5d}, "
            f"Y=[{b[0,1]:+.3f},{b[1,1]:+.3f}], Z=[{b[0,2]:+.3f},{b[1,2]:+.3f}]"
        )


if __name__ == "__main__":
    main()
