"""
Build Full-Bust 3D Mascot (assets/husky.glb) for 103_PU Landing-Bio (V5 Smooth Plush Sculpt).

Approach: C2-Continuous Mochi-Plush 3D Sculpt + De-Yawed Symmetric Artwork Projection
- Uses ONLY numpy, PIL, trimesh (+ Python stdlib).
- Scene graph:
    MascotRoot
      ├── HeadGroup (pivot at neck (0, y_neck, 0))
      │     ├── HeadFace   (96x64 C2-smooth symmetrical plush Husky head & 3D muzzle/nose/brows,
      │     │               de-yawed & illumination-balanced 1024x1024 equirect WebP texture + PBR roughness map)
      │     └── HeadEars   (32x40 per ear mirror-symmetric plush 3D ears with rounded tips, deep forward
      │                     pinna cavities, flared C1 root skirt seated into skull & skull-normal transfer,
      │                     512x256 WebP ear atlas)
      └── BodyGroup (pivot at neck (0, y_neck, 0))
            ├── BodyScarf  (80x28 cozy diagonal-wrapped polar-fleece collar with seamless periodic UV
            │               & 512x256 WebP texture, tucked neatly under chin & cheeks)
            └── BodyHoodie (48x72 tailored chibi esports hoodie with sloped shoulders, raglan seams,
                            stitched back hood panel, back chevron mark, 512x512 WebP texture, and
                            3D 16x12 cylindrical drawstrings with cyan aglet tips)

Exports uint16-indexed meshes + EXT_texture_webp textures for compact production payload (< 900 KB).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals


ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
CUTOUT_PATH = ASSETS_DIR / "husky_cutout.png"
BLINK_CUTOUT_PATH = ASSETS_DIR / "husky_cutout_blink.png"
HEAD_BLINK_OUT_PATH = ASSETS_DIR / "husky_head_blink.webp"
OUTPUT_GLB_PATH = ASSETS_DIR / "husky.glb"

# Neck ball-and-socket pivot in MascotRoot space
Y_NECK = -0.18

# Calibrated projection between HeadGroup local (x, y, z) and 1043x1043 husky_cutout.png
IMG_SIZE = 1043.0
PROJ_PY_NECK = 935.0
PROJ_SCALE = 590.0

# Portrait camera reference in HeadGroup local units (camera.z=5.65 / modelScale~1.245)
Z_CAM_LOCAL = 4.54
Y_CAM_LOCAL = 0.52


def smootherstep(edge0: np.ndarray | float, edge1: np.ndarray | float, x: np.ndarray | float) -> np.ndarray:
    """C2-continuous quintic Hermite interpolation (preserves float32 to keep peak RAM low)."""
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
    norms = np.maximum(norms, 1e-8)
    return vn / norms


def make_plush_microfur(h: int, w: int, seed: int = 42, vertical_stretch: float = 5.0) -> np.ndarray:
    """Silky, ultra-fine brushed plush micro-texture (smooth bicubic, zero coarse grain)."""
    rng = np.random.default_rng(seed)
    low_h = max(12, int(h // vertical_stretch))
    low_w = max(12, int(w // 2.2))
    base = rng.normal(0.0, 1.0, (low_h, low_w)).astype(np.float32)
    img = (
        Image.fromarray(np.clip((base * 0.22 + 0.5) * 255.0, 0, 255).astype(np.uint8))
        .resize((w, h), Image.Resampling.BICUBIC)
        .filter(ImageFilter.GaussianBlur(radius=1.2))
    )
    return (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) * 2.0


def prepare_clean_fur_canvas(
    cutout_rgba: np.ndarray,
    mask_ears_for_cranium: bool = True,
    iterations: int = 36,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Produce a 100% halo-free, ear-ghost-free, scarf-free RGB fur canvas + soft interior alpha:
    - Neutralizes cool blue background-removal fringe on fur tips.
    - When mask_ears_for_cranium=True, masks out the 2D painted ears above the natural round
      skull arch y_skull_arch(x) so dark 2D ear cavities NEVER project onto the 3D forehead.
    - Dilates clean interior Husky fur outward and fills the background via smooth pyramid.
    """
    h, w, _ = cutout_rgba.shape
    rgb = cutout_rgba[:, :, :3].astype(np.float32).copy()
    alpha = cutout_rgba[:, :, 3].copy()

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    # Mask out 2D blue scarf at bottom
    b_minus_r = rgb[:, :, 2] - rgb[:, :, 0]
    scarf_zone = (yy > 760.0) & (b_minus_r > 18.0) & (rgb[:, :, 2] > 75.0)
    alpha[scarf_zone] = 0

    if mask_ears_for_cranium:
        # Exact round forehead/temple arch separating the cranium from the two 2D ears
        y_skull_arch = 202.0 + 198.0 * (((xx - 505.0) / 322.0) ** 2)
        alpha[yy < y_skull_arch] = 0

    # Neutralize any residual blue sky halo near alpha rims
    eroded_rim = np.asarray(
        Image.fromarray(alpha, mode="L").filter(ImageFilter.MinFilter(25)),
        dtype=np.float32,
    )
    near_rim = eroded_rim < 250.0
    neutral_lum = 0.52 * rgb[:, :, 0] + 0.48 * rgb[:, :, 1]
    fix_blue = near_rim & (rgb[:, :, 2] > (neutral_lum + 2.0))
    rgb[:, :, 2][fix_blue] = neutral_lum[fix_blue] + 0.5
    rgb[:, :, 1][fix_blue] = 0.5 * (rgb[:, :, 1][fix_blue] + neutral_lum[fix_blue])

    # Erode inward to pure interior fur seeds
    eroded_alpha = np.asarray(
        Image.fromarray(alpha, mode="L").filter(ImageFilter.MinFilter(13)),
        dtype=np.uint8,
    )
    soft_alpha = np.asarray(
        Image.fromarray(eroded_alpha, mode="L").filter(ImageFilter.GaussianBlur(radius=20.0)),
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
    """
    Exact anatomical midline cx(py) of avatar.jpg (which was rendered at ~5.8 deg left yaw):
    - Crown (py=220): 505.0
    - Brow & eyes (py=440..480): 485.6 (exact midpoint of pupils 343.6 & 627.0)
    - Nose tip (py=685): 467.2
    - Mouth frown apex (py=825): 461.0
    - Chin (py=895): 465.5
    """
    return (
        485.8
        + 19.2 * smootherstep(380.0, 215.0, py)
        - 18.6 * smootherstep(495.0, 690.0, py)
        - 6.2 * np.exp(-(((py - 825.0) / 58.0) ** 2))
    )


def project_head_to_artwork_pxpy(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perspective-precompensated, de-yawed symmetric projection onto husky_cutout.png:
    - Aligns crown, brows, eye midpoint, nose, mouth, and chin onto x = 0 of the symmetric 3D head.
    - Preserves 1:1 isotropic scale across the central facial mask (eyes, brows, nose, mouth)
      so pupils and nostrils remain 100% undistorted while equalizing outer cheek margins.
    """
    persp = Z_CAM_LOCAL / np.maximum(Z_CAM_LOCAL - z, 2.2)
    x_app = x * persp
    y_app = Y_CAM_LOCAL + (y - Y_CAM_LOCAL) * persp

    py = PROJ_PY_NECK - y_app * PROJ_SCALE
    cx = artwork_midline_cx(py)

    dx = x_app * PROJ_SCALE
    margin = 195.0
    soft_k = 34.0

    # Smooth C2 softplus excess on left (< -195px) and right (> +195px), zeroed at dx = 0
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
    100% Left-Right Symmetric, Strictly-Convex C-infinity Round Plush 3D Husky Head:
    - Regularized sin_round = sin(phi) * (sin(phi)^2 + 0.028)^(-0.06) maintains analytic C-infinity
      spherical poles while giving constant circular curvature (d2x/dy2 ~ -2.0) from forehead to jaw
      (ZERO snow-globe helmet, ZERO concave eye-level pinch, ZERO chipmunk jowl pouches!).
    - Symmetric 3D canine muzzle, tactile nose button, brow cushions, and full visible chin.
    """
    sin_p = np.sin(phi)
    cos_p = np.cos(phi)
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    u = phi / np.pi  # [0..1] from crown pole to neck base

    # Regularized spherical-roundness factor (analytic at poles, luscious round circle across face)
    sin_round = sin_p * ((sin_p * sin_p + 0.028) ** -0.06)

    # Vertical coordinate: crown at +1.240 (py~203), plump cheeks at +0.44 (py~675), neck base at -0.140
    y_base = 0.550 + 0.690 * cos_p - 0.022 * np.sin(2.0 * phi)

    # Strictly convex circular-plush horizontal radius (d2x/dy2 < 0 everywhere on [0.15..0.85]!)
    rx_profile = (
        0.734
        + 0.066 * np.exp(-(((u - 0.555) / 0.305) ** 2))
        - 0.036 * (u ** 3)
    )

    # Balanced round cranium & occiput depth
    rz_front = 0.560 + 0.048 * np.exp(-(((u - 0.55) / 0.28) ** 2))
    rz_back = 0.665 + 0.042 * np.exp(-(((u - 0.48) / 0.30) ** 2))
    front_hemi = smootherstep(-0.32, 0.36, cos_t)
    rz_profile = (rz_back * (1.0 - front_hemi) + rz_front * front_hemi) * (1.0 - 0.06 * (u ** 3))

    # Infinitely differentiable cross-section fullness (zero curvature singularities at theta=0 or pi/2)
    s_theta = sin_t * (1.0 + 0.040 * (cos_t ** 2))
    c_theta = cos_t * (1.0 + 0.030 * (sin_t ** 2))

    x = rx_profile * sin_round * s_theta
    y = y_base
    z = rz_profile * sin_round * c_theta

    # Subtle symmetric cranial ear-root pads so skull rises organically into the 3D ear bases
    ear_pad = (
        0.022
        * np.exp(-(((np.abs(x) - 0.39) / 0.17) ** 2 + ((y - 0.98) / 0.15) ** 2 + ((z - 0.08) / 0.19) ** 2))
    )
    y = y + ear_pad

    # Smooth C2 front facial mask for 100% symmetric 3D sculpted features
    front_mask = (
        smootherstep(0.08, 0.56, cos_t)
        * smootherstep(0.10, 0.24, u)
        * (1.0 - smootherstep(0.82, 0.95, u))
    )

    # 1. Expressive symmetric Husky brow cushions (x = +-0.205, y = 0.855)
    brow_y_curve = 0.842 + 0.11 * (np.abs(x) - 0.16)
    dz_brow = 0.024 * np.exp(-(((np.abs(x) - 0.205) / 0.155) ** 2 + ((y - brow_y_curve) / 0.068) ** 2))
    furrow = -0.007 * np.exp(-((x / 0.055) ** 2 + ((y - 0.855) / 0.095) ** 2))

    # 2. Gentle symmetric eye socket recesses (x = +-0.240, y = 0.775)
    dz_eyes = -0.010 * np.exp(-(((np.abs(x) - 0.240) / 0.098) ** 2 + ((y - 0.775) / 0.056) ** 2))

    # 3. Smooth nasal bridge + fuller round plush canine muzzle silhouette + cheek-to-muzzle bridge
    dz_bridge = 0.036 * np.exp(-((x / 0.135) ** 2 + ((y - 0.610) / 0.165) ** 2))
    muzzle_r2 = (x / 0.365) ** 2 + ((y - 0.405) / 0.275) ** 2
    dz_muzzle = 0.148 * np.exp(-0.98 * muzzle_r2)
    cheek_muzzle_bridge = 0.022 * np.exp(-(((np.abs(x) - 0.26) / 0.19) ** 2 + ((y - 0.42) / 0.22) ** 2))

    # 4. Tactile 3D button nose (centered at x = 0, y = 0.430)
    nose_taper = 1.0 - 0.18 * np.clip((0.430 - y) / 0.11, -1.0, 1.0)
    nose_r2 = (x / (0.152 * nose_taper)) ** 2 + ((y - 0.430) / 0.118) ** 2
    dz_nose = 0.042 * np.exp(-1.12 * nose_r2)

    # 5. Cute grumpy mouth tuck & plump chubby chin puff above scarf
    mouth_arc_y = 0.192 - 0.15 * (x ** 2)
    dz_mouth = -0.010 * np.exp(-((x / 0.155) ** 2 + ((y - mouth_arc_y) / 0.036) ** 2))
    dz_chin = 0.032 * np.exp(-((x / 0.235) ** 2 + ((y - 0.090) / 0.100) ** 2))

    # 6. Gentle symmetric cheek apple roundness
    dz_cheeks = 0.026 * np.exp(-(((np.abs(x) - 0.48) / 0.25) ** 2 + ((y - 0.44) / 0.24) ** 2))

    z = z + front_mask * (
        dz_brow + furrow + dz_eyes + dz_bridge + dz_muzzle + cheek_muzzle_bridge + dz_nose + dz_mouth + dz_chin + dz_cheeks
    )
    return x, y, z


def evaluate_skull_normal_at_xyz(px: np.ndarray, py: np.ndarray, pz: np.ndarray) -> np.ndarray:
    """Analytical finite-difference normal of HeadFace at arbitrary ear-root coordinates."""
    theta_q = np.arctan2(px, pz)
    u_approx = np.arccos(np.clip((py - 0.545) / 0.700, -0.995, 0.995))
    eps = 1e-3
    x0, y0, z0 = head_surface_points(theta_q, u_approx)
    xt, yt, zt = head_surface_points(theta_q + eps, u_approx)
    xp, yp, zp = head_surface_points(theta_q, np.clip(u_approx + eps, 1e-4, np.pi - 1e-4))
    dt = np.stack([xt - x0, yt - y0, zt - z0], axis=-1)
    dp = np.stack([xp - x0, yp - y0, zp - z0], axis=-1)
    # Outward normal points away from head center (0, 0.55, 0)
    n = np.cross(dp, dt)
    ref = np.stack([x0, y0 - 0.55, z0], axis=-1)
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
    """
    Intrinsic fur albedo equalization:
    Lifts the asymmetric 2D directional cast shadow on the right jowl/cheek (~115 vs ~188 on left)
    using medium-scale symmetric envelope matching while preserving 100% of fine fur hair detail
    and strictly protecting eyes, pupils, dark brow V, leather nose, and grumpy mouth!
    """
    lum = 0.299 * front_rgb[:, :, 0] + 0.587 * front_rgb[:, :, 1] + 0.114 * front_rgb[:, :, 2]
    lum_img = Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8), mode="L")
    blur_radius = max(10, front_rgb.shape[1] // 64)
    low_lum = np.asarray(lum_img.filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float32)
    low_mirror = low_lum[:, ::-1]
    low_sym = 0.35 * (0.5 * (low_lum + low_mirror)) + 0.65 * np.maximum(low_lum, low_mirror)

    ratio = np.clip(low_sym / np.maximum(low_lum, 28.0), 0.85, 1.56)

    # Protect core expressive features (eyes, dark brow V, nose leather, mouth frown) from gain changes
    dx_c = mpx - cx_art
    eye_prot = np.exp(-((((np.abs(dx_c) - 142.0) / 68.0) ** 2 + ((mpy - 474.0) / 52.0) ** 2)))
    brow_prot = np.exp(-(((dx_c / 88.0) ** 2 + ((mpy - 412.0) / 64.0) ** 2)))
    nose_prot = np.exp(-(((dx_c / 112.0) ** 2 + ((mpy - 683.0) / 84.0) ** 2)))
    mouth_prot = np.exp(-(((dx_c / 102.0) ** 2 + ((mpy - 826.0) / 44.0) ** 2)))
    protect = np.clip(eye_prot + 0.78 * brow_prot + nose_prot + mouth_prot, 0.0, 1.0)

    active = (1.0 - protect) * (1.0 - smootherstep(1.05, 1.45, np.abs(t_map)))
    gain = 1.0 + (ratio - 1.0) * active * 0.94
    return np.clip(front_rgb * gain[..., None], 0.0, 255.0)


def bake_head_equirect_textures(
    source_rgba: np.ndarray,
    tex_size: int = 1024,
    include_roughness: bool = False,
) -> Tuple[Image.Image, Image.Image | None]:
    """
    Bake seamless 1024x1024 equirectangular head texture (+ optional 256x256 glTF metallicRoughness):
    - Ear-cleaned, halo-free, de-yawed, illumination-balanced front facial fur.
    - Dynamically matched cheek/jaw perimeter tone with wide C2 feathering (zero sticker seam at 65 deg yaw).
    - Harmonized 360-degree plush Siberian Husky coat with subtle V-shaped silver-slate occiput shading.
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

    # Harmonized 3D analytical plush Husky coat dynamically matched to perimeter fur of balanced_front_rgb
    crown_dove = np.array([159.0, 155.0, 156.0], dtype=np.float32)
    occiput_taupe = np.array([124.0, 121.0, 126.0], dtype=np.float32)
    occiput_slate = np.array([86.0, 90.0, 102.0], dtype=np.float32)
    nape_silver = np.array([142.0, 140.0, 144.0], dtype=np.float32)

    cheek_sample_mask = (
        (np.abs(t_map) >= 0.50)
        & (np.abs(t_map) <= 0.92)
        & (p_norm >= 0.45)
        & (p_norm <= 0.68)
        & (alpha_sampled > 190.0)
    )
    if np.any(cheek_sample_mask):
        sampled_cheek = np.percentile(balanced_front_rgb[cheek_sample_mask], 65, axis=0).astype(np.float32)
        cheek_cream = np.float32(0.15) * np.array([204.0, 200.0, 200.0], dtype=np.float32) + np.float32(0.85) * sampled_cheek
    else:
        cheek_cream = np.array([198.0, 194.0, 194.0], dtype=np.float32)

    jaw_sample_mask = (
        (np.abs(t_map) >= 0.42)
        & (np.abs(t_map) <= 0.95)
        & (p_norm >= 0.68)
        & (p_norm <= 0.86)
        & (alpha_sampled > 190.0)
    )
    if np.any(jaw_sample_mask):
        sampled_jaw = np.median(balanced_front_rgb[jaw_sample_mask], axis=0).astype(np.float32)
        jaw_frost = np.float32(0.20) * np.array([182.0, 178.0, 179.0], dtype=np.float32) + np.float32(0.80) * sampled_jaw
    else:
        jaw_frost = np.array([180.0, 176.0, 177.0], dtype=np.float32)

    # Smooth vertical coat zones + V-shaped silver-slate occiput fur shading on rear of HeadFace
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

    # Subtle silky brushed plush micro-strands (periodic across u=0/1 seam)
    micro_fur = make_plush_microfur(h, w, seed=103, vertical_stretch=6.0)
    seam_w = 12
    for i in range(seam_w):
        a_s = (i + 0.5) / (2.0 * seam_w)
        avg_col = 0.5 * (micro_fur[:, i] + micro_fur[:, -1 - i])
        micro_fur[:, i] = avg_col * (1.0 - a_s) + micro_fur[:, i] * a_s
        micro_fur[:, -1 - i] = avg_col * (1.0 - a_s) + micro_fur[:, -1 - i] * a_s

    coat_rgb = np.clip(coat_rgb + micro_fur[..., None] * 3.2, 0.0, 255.0)

    # Wide, buttery C2 feathering between front de-yawed artwork and matching 3D plush coat
    w_theta = 1.0 - smootherstep(0.48, 1.38, np.abs(t_map))
    w_top = smootherstep(200.0, 265.0, mpy)
    w_bot = 1.0 - smootherstep(900.0, 955.0, mpy)
    w_alpha = smootherstep(60.0, 235.0, alpha_sampled)
    art_weight = (w_theta * w_top * w_bot * w_alpha)[..., None]

    final_rgb = coat_rgb * (1.0 - art_weight) + balanced_front_rgb * art_weight
    albedo_img = Image.fromarray(np.clip(final_rgb, 0, 255).astype(np.uint8), mode="RGB")

    if not include_roughness:
        return albedo_img, None

    # Build glTF 2.0 metallicRoughnessTexture (R=unused/AO, G=Roughness, B=Metallic=0)
    # Soft supple sheen on 3D nose button (roughness ~0.36) & eyes (~0.40), velvety matte fur (~0.90)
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

    roughness = 0.90 - 0.50 * nose_gloss - 0.26 * eye_gloss
    roughness = np.clip(roughness, 0.36, 0.94)

    mr_arr = np.zeros((rh, rw, 3), dtype=np.uint8)
    mr_arr[:, :, 0] = 255
    mr_arr[:, :, 1] = np.clip(roughness * 255.0, 0, 255).astype(np.uint8)
    mr_arr[:, :, 2] = 0
    mr_img = Image.fromarray(mr_arr, mode="RGB")
    return albedo_img, mr_img


def build_unified_head_mesh(cutout_rgba: np.ndarray) -> trimesh.Trimesh:
    """
    Build watertight C2-smooth 3D Husky cranium mesh (HeadFace, 96x64)
    with seamless 1024x1024 equirectangular WebP albedo + PBR roughness map.
    """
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

    head_center = np.array([0.0, 0.55, 0.0])
    f_v0, f_v1, f_v2 = verts[all_faces[:, 0]], verts[all_faces[:, 1]], verts[all_faces[:, 2]]
    fn = np.cross(f_v1 - f_v0, f_v2 - f_v0)
    fc = (f_v0 + f_v1 + f_v2) / 3.0 - head_center
    if np.mean(np.sum(fn * fc, axis=1)) < 0:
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
        [
            (tt.ravel() + np.pi) / (2.0 * np.pi),
            1.0 - (pp.ravel() / np.pi),
        ],
        axis=-1,
    )

    head_tex_img, head_mr_img = bake_head_equirect_textures(cutout_rgba, tex_size=1024, include_roughness=True)
    mat_face = PBRMaterial(
        name="Mat_HeadFace",
        baseColorTexture=head_tex_img,
        metallicRoughnessTexture=head_mr_img,
        roughnessFactor=1.0,
        metallicFactor=0.0,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    head_mesh = trimesh.Trimesh(
        vertices=verts,
        faces=all_faces,
        vertex_normals=shared_normals,
        process=False,
    )
    head_mesh.visual = TextureVisuals(uv=uv_equirect, material=mat_face)
    return head_mesh


def ear_surface_coords(side: int, hh: np.ndarray, uu: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    100% Mirror-Symmetric, Rounded-Tip Plush 3D Husky Ear (side = -1 Left, +1 Right):
    - uu=0 corresponds to the outer/lateral temple edge; uu=pi to the inner/medial crown edge,
      guaranteeing exact x_left == -x_right symmetry!
    - Root (hh <= 0, extended -0.05 into cranium) and cz_base sit flush inside/with HeadFace skull
      to eliminate any ear-base crescent notch while keeping pinna cavity cleanly forward!
    - Smooth hemispherical plush tip at hh -> 1.0 (zero pointy faceted cone spike!).
    """
    hh_c = np.clip(hh, 0.0, 1.0)
    c_lat = np.cos(uu)  # +1 = lateral outer edge, -1 = medial inner edge
    s_front = np.sin(uu)  # +1 = front pinna face, -1 = back dorsal ear

    # Rounded plush apex envelope (vertical tangent at hh=1 -> smooth dome tip) + wider C1 root fillet
    tip_dome = np.maximum(1.0 - hh_c * hh_c, 0.0) ** 0.56
    root_flare = 1.0 + 0.24 * np.exp(-((hh_c / 0.17) ** 2))
    width_env = tip_dome * root_flare

    rx = 0.222 * width_env
    rz_base = (0.132 + 0.035 * (1.0 - hh_c)) * tip_dome * root_flare

    # Deep velvety concave pinna cup on front face (s_front > 0) framed by thick plush fur rims
    cavity_lat = np.exp(-(((c_lat + 0.04) / 0.54) ** 2))
    cavity_h = smootherstep(0.18, 0.36, hh_c) * (1.0 - smootherstep(0.68, 0.90, hh_c))
    cavity_front = smootherstep(0.0, 0.42, s_front)
    pinna_recess = -0.090 * cavity_lat * cavity_h * cavity_front

    lx_mag = rx * c_lat
    lz = rz_base * s_front + pinna_recess
    lz = np.where(s_front < 0.0, lz * 1.18, lz)

    # Spine from deep inside cranium (hh=-0.05) through diagonal skull arch to softly rounded plush apex (hh=1)
    cx_mag = 0.395 + 0.068 * hh_c - 0.018 * (hh_c ** 2)
    cy_base = 0.955 + 0.515 * hh
    # Diagonal base tilt: medial inner root sits higher on crown, lateral root flows tangentially into temple
    y_tilt = -0.138 * c_lat * ((1.0 - hh_c) ** 1.65) * tip_dome

    # Flush skull seating at base (eliminates crescent notch) transitioning cleanly forward into pinna
    cz_base = (
        0.122
        - 0.035 * hh_c
        + 0.022 * np.sin(hh_c * np.pi)
        - 0.036 * np.maximum(c_lat, 0.0) * (1.0 - hh_c)
        - 0.024 * np.exp(-((hh_c / 0.12) ** 2))
    )

    px = side * (cx_mag + lx_mag)
    py = cy_base + y_tilt
    pz = cz_base + lz
    return px, py, pz


def build_ear_mesh(side: int) -> trimesh.Trimesh:
    n_h = 32
    n_u = 40

    # Cosine-clustered height spacing starting at -0.05 into cranium for seamless zero-notch ear root
    t_lin = np.linspace(0.0, 1.0, n_h)
    hs = -0.05 + 1.0485 * (0.5 - 0.5 * np.cos(t_lin * np.pi))
    us = np.linspace(0.0, 2.0 * np.pi, n_u, endpoint=False)
    hh, uu = np.meshgrid(hs, us, indexing="ij")

    px, py, pz = ear_surface_coords(side, hh, uu)
    verts = np.stack([px, py, pz], axis=-1).reshape(-1, 3)

    bot_x, bot_y, bot_z = ear_surface_coords(side, np.array(hs[0]), np.array(np.pi * 0.5))
    bot_center = np.array([[float(bot_x), float(bot_y) - 0.04, float(bot_z) - 0.08]], dtype=np.float64)
    tip_x, tip_y, tip_z = ear_surface_coords(side, np.array(1.0), np.array(0.0))
    top_center = np.array([[float(tip_x), float(tip_y) + 0.002, float(tip_z)]], dtype=np.float64)

    # Symmetric UV layout in 512x256 ear atlas:
    # u in [0.03..0.47]: Front ear (thick silver-white fur rim + deep dark charcoal pinna + wispy base tufts)
    # u in [0.53..0.97]: Back dorsal ear (plush silver-dove & slate Husky coat)
    c_lat = np.cos(uu)
    is_front = np.sin(uu) >= 0.0
    u_tex = np.where(is_front, 0.25 + 0.21 * c_lat, 0.75 - 0.21 * c_lat)
    v_tex = np.clip(hh, 0.0, 1.0) * 0.92 + 0.04

    uvs = np.stack([u_tex, v_tex], axis=-1).reshape(-1, 2)
    uv_bot = np.array([[0.75, 0.04]], dtype=np.float64)
    uv_top = np.array([[0.25, 0.96]], dtype=np.float64)

    verts_all = np.vstack([verts, bot_center, top_center])
    uvs_all = np.vstack([uvs, uv_bot, uv_top])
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
    for iu in range(n_u):
        iu_next = (iu + 1) % n_u
        faces.append([idx_top, top_ring + iu, top_ring + iu_next])

    faces = np.asarray(faces, dtype=np.int64)
    ear_center = np.array([side * 0.41, 1.18, 0.09], dtype=np.float64)
    fv0, fv1, fv2 = verts_all[faces[:, 0]], verts_all[faces[:, 1]], verts_all[faces[:, 2]]
    fn = np.cross(fv1 - fv0, fv2 - fv0)
    fc = (fv0 + fv1 + fv2) / 3.0 - ear_center
    if np.mean(np.sum(fn * fc, axis=1)) < 0:
        faces = faces[:, [0, 2, 1]]

    ear_norms = compute_vertex_normals(verts_all, faces)

    # C1 Skull-Normal Transfer along flared ear root (hh in [-0.05..0.28]) so ear melts seamlessly into HeadFace!
    skull_n = evaluate_skull_normal_at_xyz(px, py, pz).reshape(-1, 3)
    w_blend = (smootherstep(0.28, 0.0, np.clip(hh, 0.0, 1.0)) * 0.96).reshape(-1, 1)
    ring_norms = ear_norms[: len(verts)] * (1.0 - w_blend) + skull_n * w_blend
    ring_norms /= np.maximum(np.linalg.norm(ring_norms, axis=1, keepdims=True), 1e-8)
    ear_norms[: len(verts)] = ring_norms

    # Smooth apex cap normal
    tip_avg = np.mean(ear_norms[top_ring : len(verts)], axis=0)
    tip_avg /= np.maximum(np.linalg.norm(tip_avg), 1e-8)
    ear_norms[idx_top] = tip_avg

    mesh = trimesh.Trimesh(vertices=verts_all, faces=faces, vertex_normals=ear_norms, process=False)
    mesh.visual = TextureVisuals(uv=uvs_all)
    return mesh


def build_ears_texture() -> Image.Image:
    """
    Crisp, 100% symmetric, silky-smooth 512x256 plush Husky ear atlas matched directly
    to avatar.jpg's warm silver-dove crown, creamy frosted fur rims, wispy inner ear tufts,
    and deep velvety charcoal-umber pinna cavity.
    """
    w, h = 512, 256
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    hh = np.clip((1.0 - vv - 0.04) / 0.92, 0.0, 1.0)

    # Front half: u in [0..0.50], center at 0.25, c_lat in [-1..+1]
    c_front = np.clip((uu - 0.25) / 0.21, -1.0, 1.0)
    d_rim = np.abs(c_front)

    crown_dove = np.array([159.0, 155.0, 156.0], dtype=np.float32)
    rim_cream = np.array([202.0, 198.0, 199.0], dtype=np.float32)
    pinna_deep = np.array([44.0, 41.0, 44.0], dtype=np.float32)
    pinna_mid = np.array([78.0, 74.0, 77.0], dtype=np.float32)
    tuft_light = np.array([178.0, 174.0, 175.0], dtype=np.float32)

    # Outer rim & tip plush fur
    rim_t = smootherstep(0.45, 0.86, d_rim)
    front_base = crown_dove * (1.0 - 0.65 * rim_t[..., None]) + rim_cream * (0.65 * rim_t[..., None])

    # Deep velvety inner pinna cavity (matching avatar.jpg's soft dark ear interior)
    cavity_w = np.exp(-(((c_front + 0.03) / 0.52) ** 2))
    cavity_v = smootherstep(0.08, 0.28, hh) * (1.0 - smootherstep(0.68, 0.91, hh))
    cavity_mask = cavity_w * cavity_v
    deep_core = np.exp(-(((c_front + 0.02) / 0.34) ** 2)) * smootherstep(0.16, 0.36, hh) * (1.0 - smootherstep(0.62, 0.84, hh))

    pinna_col = pinna_mid * (1.0 - 0.78 * deep_core[..., None]) + pinna_deep * (0.78 * deep_core[..., None])
    front_rgb = front_base * (1.0 - 0.92 * cavity_mask[..., None]) + pinna_col * (0.92 * cavity_mask[..., None])

    # Soft directional fluffy ear-tuft wisps sweeping into lower pinna from inner & outer rims (like avatar.jpg!)
    tuft_stripes = 0.5 + 0.5 * np.sin(c_front * 34.0 + hh * 8.0)
    tuft_zone = smootherstep(0.04, 0.16, hh) * (1.0 - smootherstep(0.24, 0.48, hh)) * smootherstep(0.20, 0.68, d_rim)
    front_rgb = front_rgb * (1.0 - 0.38 * (tuft_zone * tuft_stripes)[..., None]) + tuft_light * (
        0.38 * (tuft_zone * tuft_stripes)[..., None]
    )

    # Seamless root transition into HeadFace's exact crown_dove fur at hh -> 0
    root_match = smootherstep(0.22, 0.0, hh)
    front_rgb = front_rgb * (1.0 - root_match[..., None]) + crown_dove * root_match[..., None]

    # Back dorsal half: u in [0.50..1.0], center at 0.75
    d_back = np.clip(np.abs(uu - 0.75) / 0.21, 0.0, 1.0)
    dorsal_mid = np.array([132.0, 128.0, 131.0], dtype=np.float32)
    dorsal_tip = np.array([154.0, 150.0, 152.0], dtype=np.float32)
    back_rgb = dorsal_mid * (1.0 - 0.55 * hh[..., None]) + dorsal_tip * (0.55 * hh[..., None])
    back_rim = smootherstep(0.60, 0.96, d_back)
    back_rgb = back_rgb * (1.0 - 0.58 * back_rim[..., None]) + rim_cream * (0.58 * back_rim[..., None])
    back_rgb = back_rgb * (1.0 - 0.92 * root_match[..., None]) + crown_dove * (0.92 * root_match[..., None])

    rgb = np.where((uu < 0.50)[..., None], front_rgb, back_rgb)
    micro = make_plush_microfur(h, w, seed=207, vertical_stretch=5.0)
    rgb = np.clip(rgb + micro[..., None] * 3.5, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def build_head_ears() -> trimesh.Trimesh:
    ear_l = build_ear_mesh(-1)
    ear_r = build_ear_mesh(+1)

    verts = np.vstack([ear_l.vertices, ear_r.vertices])
    faces = np.vstack([ear_l.faces, ear_r.faces + len(ear_l.vertices)])
    uvs = np.vstack([ear_l.visual.uv, ear_r.visual.uv])
    normals = np.vstack([ear_l.vertex_normals, ear_r.vertex_normals])

    ear_tex = build_ears_texture()
    mat_ears = PBRMaterial(
        name="Mat_HeadEars",
        baseColorTexture=ear_tex,
        roughnessFactor=0.90,
        metallicFactor=0.0,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    ears = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals, process=False)
    ears.visual = TextureVisuals(uv=uvs, material=mat_ears)
    return ears


def build_body_scarf() -> trimesh.Trimesh:
    """
    Sleek, smooth, cozy wrapped polar-fleece collar inside BodyGroup (80x28, zero UV seam):
    - Tucked neatly UNDER the plump cheeks (outer_x ~0.67 vs cheek ~0.81) so head doesn't look
      like stacked snowman balls!
    - Gentle U-shaped front chin dip (y_top_front ~ -0.032) keeps the grumpy mouth and chubby chin
      100% uncovered and clearly visible!
    - Crisp 512x256 royal sky-blue polar-fleece weave with 2*pi-periodic UV terms (zero v=0.5 seam).
    """
    n_ring = 80
    n_tube = 28

    phis = np.linspace(-np.pi, np.pi, n_ring + 1)
    psis = np.linspace(0.0, 2.0 * np.pi, n_tube + 1)
    pp, ss = np.meshgrid(phis, psis, indexing="ij")

    cos_p = np.cos(pp)
    sin_p = np.sin(pp)
    cos_s = np.cos(ss)
    sin_s = np.sin(ss)

    major_rx = 0.515
    major_rz = 0.468
    front_w = smootherstep(-0.25, 0.88, cos_p)
    chin_dip = np.exp(-((pp / 0.72) ** 2))

    # Dips gently under the center chin (-0.175 + 0.142 = -0.033 top) while cradling side neck
    y_center = 0.005 - 0.145 * front_w - 0.032 * chin_dip

    tube_r = 0.142 + 0.020 * front_w
    tube_h = 0.138 + 0.014 * front_w

    # Smooth sculpted diagonal crossover wrap fold on front-right (like avatar.jpg's scarf wrap)
    wrap_overlap = 0.026 * np.exp(-(((pp - 0.18 + 0.14 * sin_s) / 0.36) ** 2)) * smootherstep(-0.1, 0.85, cos_s)
    drape_soft = 0.009 * np.sin(pp * 3.0 + ss * 1.2) * smootherstep(-0.2, 0.85, cos_s)

    # Flatter tailored collar cross-section (sleek wrapped cloth, not an inflated tire)
    r_radial = (tube_r + wrap_overlap + drape_soft) * (cos_s + 0.10 * np.cos(2.0 * ss))
    x = (major_rx + r_radial) * sin_p
    z = (major_rz + r_radial) * cos_p
    y = y_center + (tube_h + 0.35 * drape_soft) * sin_s

    x[-1, :], y[-1, :], z[-1, :] = x[0, :], y[0, :], z[0, :]
    x[:, -1], y[:, -1], z[:, -1] = x[:, 0], y[:, 0], z[:, 0]

    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    ip_idx = np.arange(n_ring, dtype=np.int64)[:, None]
    is_idx = np.arange(n_tube, dtype=np.int64)[None, :]
    v00 = ip_idx * (n_tube + 1) + is_idx
    v10 = (ip_idx + 1) * (n_tube + 1) + is_idx
    v01 = ip_idx * (n_tube + 1) + (is_idx + 1)
    v11 = (ip_idx + 1) * (n_tube + 1) + (is_idx + 1)
    faces = np.vstack(
        [
            np.stack([v00, v01, v10], axis=-1).reshape(-1, 3),
            np.stack([v10, v01, v11], axis=-1).reshape(-1, 3),
        ]
    )

    u_grid = (pp + np.pi) / (2.0 * np.pi)
    v_grid = ss / (2.0 * np.pi)
    uvs = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 2)

    # Crisp 512x256 royal sky-blue polar-fleece scarf texture (2*pi-periodic in both u and v -> zero v=0.5 seam)
    sw, sh = 512, 256
    su = (np.arange(sw, dtype=np.float32) + 0.5) / sw
    sv = (np.arange(sh, dtype=np.float32) + 0.5) / sh
    suu, svv = np.meshgrid(su, sv)
    s_phi = suu * (2.0 * np.pi) - np.pi
    s_psi = (1.0 - svv) * (2.0 * np.pi)
    sin_psi = np.sin(s_psi)
    cos_psi = np.cos(s_psi)

    fleece_royal = np.array([58.0, 128.0, 224.0], dtype=np.float32)
    fleece_light = np.array([96.0, 162.0, 244.0], dtype=np.float32)
    fleece_shadow = np.array([28.0, 68.0, 152.0], dtype=np.float32)
    jacquard_ice = np.array([182.0, 214.0, 250.0], dtype=np.float32)

    outer_lit = smootherstep(-0.45, 0.75, cos_psi)
    soft_folds = 0.5 + 0.5 * np.sin(s_phi * 4.0 - 1.5 * sin_psi - 0.5 * cos_psi)
    rgb = fleece_shadow * (1.0 - outer_lit)[..., None] + fleece_royal * outer_lit[..., None]
    rgb = rgb * (1.0 - 0.24 * soft_folds[..., None]) + fleece_light * (0.24 * soft_folds * outer_lit)[..., None]

    # Clean diagonal crossover seam shadow in center-front (periodic across v=0/0.5/1)
    seam_line = s_phi + 0.22 * sin_psi - 0.04
    wrap_shadow = np.exp(-((seam_line / 0.11) ** 2)) * smootherstep(-0.3, 0.65, cos_psi)
    rgb = rgb * (1.0 - 0.52 * wrap_shadow[..., None]) + fleece_shadow * (0.52 * wrap_shadow[..., None])

    # Smooth, continuous tonal woven polar-fleece rib & soft ice-blue piping (100% 2*pi-periodic)
    fine_rib = 0.5 + 0.5 * np.sin(s_phi * 48.0 + 2.0 * sin_psi + 1.0 * cos_psi)
    rgb = rgb + (fine_rib[..., None] - 0.5) * 6.5 * outer_lit[..., None]

    # Periodic trim band centered at s_psi = -0.28 without arctan2 branch cut
    trim_dist2 = 2.0 * (1.0 - np.cos(s_psi + 0.28))
    soft_trim_band = (
        np.exp(-(trim_dist2 / (0.16 ** 2)))
        * smootherstep(0.24, 0.55, np.abs(s_phi))
        * (1.0 - smootherstep(1.35, 1.85, np.abs(s_phi)))
        * smootherstep(0.05, 0.50, cos_psi)
    )
    rgb = rgb * (1.0 - 0.34 * soft_trim_band[..., None]) + jacquard_ice * (0.34 * soft_trim_band[..., None])

    fleece_fuzz = make_plush_microfur(sh, sw, seed=311, vertical_stretch=1.6)
    # Periodic seam blend across both u=0/1 and v=0/1
    for i in range(6):
        a_s = (i + 0.5) / 12.0
        avg_u = 0.5 * (fleece_fuzz[:, i] + fleece_fuzz[:, -1 - i])
        fleece_fuzz[:, i] = avg_u * (1.0 - a_s) + fleece_fuzz[:, i] * a_s
        fleece_fuzz[:, -1 - i] = avg_u * (1.0 - a_s) + fleece_fuzz[:, -1 - i] * a_s
        avg_v = 0.5 * (fleece_fuzz[i, :] + fleece_fuzz[-1 - i, :])
        fleece_fuzz[i, :] = avg_v * (1.0 - a_s) + fleece_fuzz[i, :] * a_s
        fleece_fuzz[-1 - i, :] = avg_v * (1.0 - a_s) + fleece_fuzz[-1 - i, :] * a_s
    rgb = np.clip(rgb + fleece_fuzz[..., None] * 3.0, 0.0, 255.0).astype(np.uint8)
    scarf_img = Image.fromarray(rgb, mode="RGB")

    mat_scarf = PBRMaterial(
        name="Mat_BodyScarf",
        baseColorTexture=scarf_img,
        roughnessFactor=0.88,
        metallicFactor=0.0,
        alphaMode="OPAQUE",
        doubleSided=False,
    )

    fv0, fv1, fv2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(fv1 - fv0, fv2 - fv0)
    fc = (fv0 + fv1 + fv2) / 3.0
    fc_ang = np.arctan2(fc[:, 0] / major_rx, fc[:, 2] / major_rz)
    ring_cx = major_rx * np.sin(fc_ang)
    ring_cz = major_rz * np.cos(fc_ang)
    ring_cy = 0.005 - 0.145 * smootherstep(-0.25, 0.88, np.cos(fc_ang)) - 0.032 * np.exp(-((fc_ang / 0.72) ** 2))
    radial = fc - np.stack([ring_cx, ring_cy, ring_cz], axis=-1)
    if np.mean(np.sum(fn * radial, axis=1)) < 0:
        faces = faces[:, [0, 2, 1]]

    norms = compute_vertex_normals(verts, faces).reshape(n_ring + 1, n_tube + 1, 3)
    avg_p = norms[0] + norms[-1]
    avg_p /= np.maximum(np.linalg.norm(avg_p, axis=1, keepdims=True), 1e-8)
    norms[0] = avg_p
    norms[-1] = avg_p
    avg_s = norms[:, 0] + norms[:, -1]
    avg_s /= np.maximum(np.linalg.norm(avg_s, axis=1, keepdims=True), 1e-8)
    norms[:, 0] = avg_s
    norms[:, -1] = avg_s

    scarf = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        vertex_normals=norms.reshape(-1, 3),
        process=False,
    )
    scarf.visual = TextureVisuals(uv=uvs, material=mat_scarf)
    return scarf


def build_drawstring_cord(side: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a smooth 3D cylindrical hoodie drawstring + sleek cyan metal aglet tip
    (side = -1 Left, +1 Right), UV-mapped into [0.0..0.06, 0.0..1.0] of the hoodie texture.
    """
    n_seg = 16
    n_circ = 12
    s_lin = np.linspace(0.0, 1.0, n_seg)  # 0 = top under scarf, 1 = bottom aglet tip
    ang = np.linspace(0.0, 2.0 * np.pi, n_circ, endpoint=False)
    ss, aa = np.meshgrid(s_lin, ang, indexing="ij")

    # Natural gentle vertical hang on front chest
    cx = side * (0.118 + 0.010 * (ss ** 1.5))
    cy = -0.145 - 0.365 * ss
    # Match chest front surface depth z_chest + cord clearance
    t_body = (cy - (-0.88)) / 0.92
    cz = 0.455 * np.sin(np.clip(t_body / 0.16, 0.0, 1.0) * 0.5 * np.pi) + 0.032 - 0.018 * (ss ** 2)

    # Cord radius swells cleanly at s in [0.76..0.96] for metal aglet, then rounds off at tip s=1
    aglet_swell = 1.0 + 0.24 * smootherstep(0.74, 0.80, ss)
    tip_round = np.sin(np.clip((1.0 - ss) / 0.05, 0.0, 1.0) * 0.5 * np.pi) ** 0.65
    rad = 0.0145 * aglet_swell * np.where(ss > 0.95, tip_round, 1.0)

    px = cx + rad * np.cos(aa)
    py = cy
    pz = cz + rad * np.sin(aa)

    verts = np.stack([px, py, pz], axis=-1).reshape(-1, 3)
    tip_pt = np.array([[float(cx[-1, 0]), float(cy[-1, 0]) - 0.004, float(cz[-1, 0])]], dtype=np.float64)
    top_pt = np.array([[float(cx[0, 0]), float(cy[0, 0]) + 0.004, float(cz[0, 0])]], dtype=np.float64)
    verts_all = np.vstack([verts, top_pt, tip_pt])
    idx_top = len(verts)
    idx_tip = len(verts) + 1

    # Dedicated UV strip u in [0.485..0.515]? No — use reserved strip u in [0.492..0.508] is back seam!
    # Wait: u = (ang + pi)/(2*pi), so u=0 and u=1 are the BACK center of the hoodie!
    # Instead, reserve v in [0.94..0.995] (inside neck cap hidden under scarf!) for cord + aglet colors!
    # At s < 0.77 (fabric cord): sample v = 0.965, u = 0.25; at s >= 0.77 (cyan aglet): sample v = 0.985, u = 0.25!
    v_cord = 0.955 + 0.035 * smootherstep(0.75, 0.79, ss)
    u_cord = 0.20 + 0.10 * (aa / (2.0 * np.pi))
    uvs = np.stack([u_cord, v_cord], axis=-1).reshape(-1, 2)
    uvs_all = np.vstack([uvs, [[0.25, 0.955]], [[0.25, 0.990]]])

    faces = []
    for i in range(n_seg - 1):
        for j in range(n_circ):
            jn = (j + 1) % n_circ
            v00 = i * n_circ + j
            v10 = (i + 1) * n_circ + j
            v01 = i * n_circ + jn
            v11 = (i + 1) * n_circ + jn
            faces.append([v00, v10, v01])
            faces.append([v10, v11, v01])

    for j in range(n_circ):
        jn = (j + 1) % n_circ
        faces.append([idx_top, jn, j])

    last_ring = (n_seg - 1) * n_circ
    for j in range(n_circ):
        jn = (j + 1) % n_circ
        faces.append([idx_tip, last_ring + j, last_ring + jn])

    faces_arr = np.asarray(faces, dtype=np.int64)
    fv0, fv1, fv2 = verts_all[faces_arr[:, 0]], verts_all[faces_arr[:, 1]], verts_all[faces_arr[:, 2]]
    fn = np.cross(fv1 - fv0, fv2 - fv0)
    fc = (fv0 + fv1 + fv2) / 3.0 - np.array([side * 0.123, -0.33, 0.47])
    if np.mean(np.sum(fn * fc, axis=1)) < 0:
        faces_arr = faces_arr[:, [0, 2, 1]]

    norms = compute_vertex_normals(verts_all, faces_arr)
    return verts_all, faces_arr, norms, uvs_all


def build_body_hoodie() -> trimesh.Trimesh:
    """
    Tailored Chibi Esports Hoodie Bust inside BodyGroup (48x72 + 16x12 3D Drawstrings & Cyan Aglets):
    - Structured chibi shoulders, subtle raglan sleeve-to-chest seam contours, and tapered ribcage.
    - Cozy draped back hood with stitched panel seam & subtle rear chevron mark.
    - Real 3D cylindrical drawstrings with sleek cyan aglet tips.
    """
    n_y = 48
    n_u = 72

    ts = np.linspace(0.0, 1.0, n_y + 1)  # 0 = bottom bust base (-0.88), 1 = neck cap (+0.04)
    us = np.linspace(-np.pi, np.pi, n_u + 1)
    tt, uu = np.meshgrid(ts, us, indexing="ij")

    cos_u = np.cos(uu)
    sin_u = np.sin(uu)

    y = -0.88 + 0.92 * tt

    # Smooth bottom bust base & neck closure + structured shoulder-to-waist chibi taper
    bottom_dome = np.sin(np.clip(tt / 0.16, 0.0, 1.0) * 0.5 * np.pi) ** 0.78
    top_dome = np.sin(np.clip((1.0 - tt) / 0.15, 0.0, 1.0) * 0.5 * np.pi)
    shoulder_taper = 0.74 + 0.26 * smootherstep(0.12, 0.68, tt)

    rx = 0.735 * bottom_dome * top_dome * shoulder_taper
    rz = 0.465 * bottom_dome * top_dome * (0.78 + 0.22 * smootherstep(0.14, 0.64, tt))

    # Distinct chibi upper-sleeve fullness + subtle raglan armhole seam indentation
    sleeve_swell = 1.0 + 0.075 * (sin_u ** 2) * np.exp(-(((tt - 0.56) / 0.24) ** 2))
    raglan_angle = 0.66 - 0.14 * (tt - 0.50)
    raglan_groove = -0.016 * np.exp(-(((np.abs(uu) - raglan_angle) / 0.065) ** 2)) * smootherstep(0.22, 0.42, tt) * (
        1.0 - smootherstep(0.78, 0.90, tt)
    )
    rx = rx * sleeve_swell + raglan_groove * np.abs(sin_u)

    # Natural chibi shoulder drop on sides
    y = y - 0.048 * (sin_u ** 2) * smootherstep(0.56, 0.88, tt) * (1.0 - smootherstep(0.90, 0.99, tt))

    # Clean front chest fullness & subtle center-zip seam
    chest_puff = 0.042 * smootherstep(0.12, 0.85, cos_u) * smootherstep(0.24, 0.68, tt) * (
        1.0 - smootherstep(0.82, 0.94, tt)
    )
    center_seam = -0.006 * np.exp(-((uu / 0.032) ** 2)) * smootherstep(0.16, 0.30, tt) * (
        1.0 - smootherstep(0.80, 0.92, tt)
    )

    # Cozy draped back hood (Z < 0, tucked naturally below scarf)
    back_hood_zone = smootherstep(-0.18, -0.78, cos_u) * np.exp(-(((tt - 0.68) / 0.16) ** 2))
    hood_lip = 0.138 * back_hood_zone * (0.76 + 0.24 * np.cos(uu * 2.0))
    hood_fold = 0.020 * back_hood_zone * np.sin((tt - 0.56) * 22.0)

    x = rx * sin_u
    z = (
        rz * cos_u
        + chest_puff
        + center_seam
        + raglan_groove * np.maximum(cos_u, 0.0)
        - (hood_lip + hood_fold) * smootherstep(-0.10, -0.65, cos_u)
    )
    y = y + 0.068 * back_hood_zone

    x[0, :], z[0, :], y[0, :] = 0.0, 0.0, float(np.mean(y[0, :]))
    x[-1, :], z[-1, :], y[-1, :] = 0.0, 0.0, float(np.mean(y[-1, :]))
    x[:, -1], y[:, -1], z[:, -1] = x[:, 0], y[:, 0], z[:, 0]

    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    iy_idx = np.arange(n_y, dtype=np.int64)[:, None]
    iu_idx = np.arange(n_u, dtype=np.int64)[None, :]
    v00 = iy_idx * (n_u + 1) + iu_idx
    v10 = (iy_idx + 1) * (n_u + 1) + iu_idx
    v01 = iy_idx * (n_u + 1) + (iu_idx + 1)
    v11 = (iy_idx + 1) * (n_u + 1) + (iu_idx + 1)

    tris_a = np.stack([v00[1:, :], v10[1:, :], v01[1:, :]], axis=-1).reshape(-1, 3)
    tris_b = np.stack([v10[:-1, :], v11[:-1, :], v01[:-1, :]], axis=-1).reshape(-1, 3)
    faces = np.vstack([tris_a, tris_b])

    center = np.array([0.0, -0.44, 0.0])
    fv0, fv1, fv2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    if np.mean(np.sum(np.cross(fv1 - fv0, fv2 - fv0) * ((fv0 + fv1 + fv2) / 3.0 - center), axis=1)) < 0:
        faces = faces[:, [0, 2, 1]]

    norms = compute_vertex_normals(verts, faces).reshape(n_y + 1, n_u + 1, 3)
    avg_u = norms[:, 0] + norms[:, -1]
    avg_u /= np.maximum(np.linalg.norm(avg_u, axis=1, keepdims=True), 1e-8)
    norms[:, 0] = avg_u
    norms[:, -1] = avg_u
    for cap in (0, -1):
        avg_c = np.mean(norms[cap], axis=0, keepdims=True)
        avg_c /= np.maximum(np.linalg.norm(avg_c), 1e-8)
        norms[cap] = avg_c

    # Map torso v into [0.0 .. 0.93] so [0.94 .. 1.0] is cleanly reserved for 3D drawstrings & aglets!
    uvs = np.stack([(uu + np.pi) / (2.0 * np.pi), tt * 0.92], axis=-1).reshape(-1, 2)
    torso_norms = norms.reshape(-1, 3)

    # Merge left & right 3D cylindrical drawstrings + cyan aglets
    cord_l_v, cord_l_f, cord_l_n, cord_l_uv = build_drawstring_cord(-1)
    cord_r_v, cord_r_f, cord_r_n, cord_r_uv = build_drawstring_cord(+1)

    off_l = len(verts)
    off_r = off_l + len(cord_l_v)
    all_verts = np.vstack([verts, cord_l_v, cord_r_v])
    all_faces = np.vstack([faces, cord_l_f + off_l, cord_r_f + off_r])
    all_norms = np.vstack([torso_norms, cord_l_n, cord_r_n])
    all_uvs = np.vstack([uvs, cord_l_uv, cord_r_uv])

    # Crisp 512x512 esports hoodie texture + roughness map (glossy cyan aglets, matte tech-fleece)
    hw = hh_px = 512
    hu = (np.arange(hw, dtype=np.float32) + 0.5) / hw
    hv = (np.arange(hh_px, dtype=np.float32) + 0.5) / hh_px
    huu, hvv = np.meshgrid(hu, hv)

    # glTF UV v_gltf = 1.0 - hvv -> torso uses v_gltf in [0..0.92], cords use v_gltf in [0.94..1.0]
    v_gltf = 1.0 - hvv
    t_img = np.clip(v_gltf / 0.92, 0.0, 1.0)
    ang = huu * (2.0 * np.pi) - np.pi
    back_dist_h = np.pi - np.abs(ang)

    panel_sleeve = np.array([20.0, 25.0, 38.0], dtype=np.float32)
    panel_chest = np.array([30.0, 37.0, 54.0], dtype=np.float32)
    hood_col = np.array([24.0, 30.0, 46.0], dtype=np.float32)
    stitch_col = np.array([66.0, 86.0, 118.0], dtype=np.float32)
    cobalt = np.array([58.0, 128.0, 224.0], dtype=np.float32)
    cyan = np.array([0.0, 236.0, 234.0], dtype=np.float32)

    raglan_tex_ang = 0.66 - 0.14 * (t_img - 0.50)
    is_sleeve = smootherstep(raglan_tex_ang - 0.04, raglan_tex_ang + 0.04, np.abs(ang)) * (
        1.0 - smootherstep(2.15, 2.50, np.abs(ang))
    )
    rgb = panel_chest * (1.0 - 0.75 * is_sleeve)[..., None] + panel_sleeve * (0.75 * is_sleeve)[..., None]

    # Stitched back-hood panel + center hood seam
    hood_r = np.sqrt((back_dist_h / 1.08) ** 2 + ((t_img - 0.68) / 0.19) ** 2)
    is_hood = smootherstep(-0.20, -0.70, np.cos(ang)) * np.exp(-(((t_img - 0.68) / 0.16) ** 2))
    rgb = rgb * (1.0 - 0.58 * is_hood[..., None]) + hood_col * (0.58 * is_hood[..., None])

    hood_stitch_outer = np.exp(-(((hood_r - 0.94) / 0.032) ** 2)) * (0.55 + 0.45 * np.sin(ang * 40.0 + t_img * 40.0))
    hood_center_seam = np.exp(-((back_dist_h / 0.014) ** 2)) * (1.0 - smootherstep(0.84, 1.02, hood_r))
    hood_stitch = np.clip(0.65 * hood_stitch_outer + 0.75 * hood_center_seam, 0.0, 1.0)
    rgb = rgb * (1.0 - 0.60 * hood_stitch[..., None]) + stitch_col * (0.60 * hood_stitch[..., None])

    # Clean anti-aliased raglan cobalt piping & subtle front zipper trim
    piping = (
        np.exp(-(((np.abs(ang) - raglan_tex_ang) / 0.016) ** 2))
        * smootherstep(0.20, 0.30, t_img)
        * (1.0 - smootherstep(0.80, 0.88, t_img))
    )
    rgb = rgb * (1.0 - 0.82 * piping[..., None]) + cobalt * (0.82 * piping[..., None])

    zipper = (
        np.exp(-((ang / 0.010) ** 2))
        * smootherstep(0.14, 0.24, t_img)
        * (1.0 - smootherstep(0.82, 0.88, t_img))
    )
    rgb = rgb * (1.0 - 0.60 * zipper[..., None]) + np.array([52.0, 62.0, 84.0], dtype=np.float32) * (
        0.60 * zipper[..., None]
    )

    weave = make_plush_microfur(hh_px, hw, seed=409, vertical_stretch=1.2)
    rgb = np.clip(rgb + weave[..., None] * 2.8, 0.0, 255.0)

    # Reserved top UV strip (v_gltf >= 0.94 -> hvv <= 0.06) for 3D drawstrings & cyan anodized aglets!
    is_cord_band = v_gltf >= 0.94
    aglet_blend = smootherstep(0.968, 0.980, v_gltf)
    cord_white = np.array([224.0, 232.0, 242.0], dtype=np.float32) * (0.88 + 0.12 * np.sin(huu * 40.0 * np.pi))[..., None]
    cord_rgb = cord_white * (1.0 - aglet_blend[..., None]) + cyan * aglet_blend[..., None]
    rgb = np.where(is_cord_band[..., None], cord_rgb, rgb)

    hoodie_img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(hoodie_img)
    # Subtle esports chevron + emblem on back center (cx_emb in (0, hw) wraps seamlessly across u=0/1)
    cy_emb = int((1.0 - 0.36 * 0.92) * hh_px)
    s_px = hw / 1024.0
    for cx_emb in (0, hw):
        w_out = int(round(56 * s_px))
        h_out = int(round(36 * s_px))
        w_in = int(round(34 * s_px))
        h_in = int(round(22 * s_px))
        # Upper chevron V
        draw.line(
            [(cx_emb - w_out, cy_emb - h_out), (cx_emb, cy_emb + int(round(10 * s_px))), (cx_emb + w_out, cy_emb - h_out)],
            fill=(0, 228, 226),
            width=max(2, int(round(5 * s_px))),
        )
        # Nested cobalt chevron
        draw.line(
            [(cx_emb - w_in, cy_emb - h_in + int(round(14 * s_px))), (cx_emb, cy_emb + int(round(32 * s_px))), (cx_emb + w_in, cy_emb - h_in + int(round(14 * s_px)))],
            fill=(58, 128, 224),
            width=max(2, int(round(4 * s_px))),
        )

    # MetallicRoughness map for hoodie (matte fleece 0.85, sleek glossy metallic cyan aglets 0.24)
    mr_h = np.zeros((128, 128, 3), dtype=np.uint8)
    mr_v = 1.0 - (np.arange(128, dtype=np.float32) + 0.5) / 128.0
    is_aglet_mr = smootherstep(0.968, 0.980, mr_v)[:, None]
    rough_h = 0.85 * (1.0 - is_aglet_mr) + 0.24 * is_aglet_mr
    metal_h = 0.04 * (1.0 - is_aglet_mr) + 0.45 * is_aglet_mr
    mr_h[:, :, 0] = 255
    mr_h[:, :, 1] = np.clip(rough_h * 255.0, 0, 255).astype(np.uint8)
    mr_h[:, :, 2] = np.clip(metal_h * 255.0, 0, 255).astype(np.uint8)
    mr_hoodie_img = Image.fromarray(mr_h, mode="RGB")

    mat_hoodie = PBRMaterial(
        name="Mat_BodyHoodie",
        baseColorTexture=hoodie_img,
        metallicRoughnessTexture=mr_hoodie_img,
        roughnessFactor=1.0,
        metallicFactor=1.0,
        alphaMode="OPAQUE",
        doubleSided=False,
    )
    hoodie = trimesh.Trimesh(
        vertices=all_verts,
        faces=all_faces,
        vertex_normals=all_norms,
        process=False,
    )
    hoodie.visual = TextureVisuals(uv=all_uvs, material=mat_hoodie)
    return hoodie


def _pad4(data: bytes) -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + (b"\x00" * (4 - rem))


def _optimize_glb_buffers(buffer_items, tree: dict, webp_quality: int = 87) -> None:
    """
    Post-process trimesh glTF structure & buffer_items before GLB serialization:
    1. Downcast SCALAR uint32 (5125) triangle index accessors to uint16 (5123) when max index < 65535.
    2. Re-encode embedded WebP images at target quality (86..88) with method=6.
    3. Ensure EXT_texture_webp is in extensionsUsed/extensionsRequired and textures[*].extensions.EXT_texture_webp.source is set.
    """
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

    cutout_img = Image.open(CUTOUT_PATH).convert("RGBA")
    cutout_rgba = np.asarray(cutout_img)

    head_face = build_unified_head_mesh(cutout_rgba)
    head_ears = build_head_ears()
    body_scarf = build_body_scarf()
    body_hoodie = build_body_hoodie()

    if BLINK_CUTOUT_PATH.exists():
        blink_rgba = np.asarray(Image.open(BLINK_CUTOUT_PATH).convert("RGBA"))
        head_blink_img, _ = bake_head_equirect_textures(blink_rgba, tex_size=1024, include_roughness=False)
        head_blink_img.save(HEAD_BLINK_OUT_PATH, format="WEBP", quality=88, method=6)
        print(f"Wrote {HEAD_BLINK_OUT_PATH} ({HEAD_BLINK_OUT_PATH.stat().st_size:,} bytes)")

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

    scene.add_geometry(body_scarf, node_name="BodyScarf", geom_name="BodyScarf", parent_node_name="BodyGroup")
    scene.add_geometry(body_hoodie, node_name="BodyHoodie", geom_name="BodyHoodie", parent_node_name="BodyGroup")

    glb_bytes = trimesh.exchange.gltf.export_glb(
        scene,
        include_normals=True,
        extension_webp=True,
        buffer_postprocessor=lambda b_items, t_dict: _optimize_glb_buffers(b_items, t_dict, webp_quality=87),
    )
    OUTPUT_GLB_PATH.write_bytes(glb_bytes)

    total_tris = sum(len(g.faces) for g in scene.geometry.values())
    print(f"Wrote {OUTPUT_GLB_PATH} ({len(glb_bytes):,} bytes / {len(glb_bytes)/1024:.1f} KB), total_tris={total_tris:,}")
    print(f"Scene bounds: {scene.bounds.tolist()}, extents: {scene.extents.tolist()}")
    for name, geom in scene.geometry.items():
        b = geom.bounds
        ext = geom.extents
        print(
            f"  {name:11s}: verts={len(geom.vertices):5d}, faces={len(geom.faces):5d}, "
            f"watertight={str(geom.is_watertight):5s}, "
            f"Z=[{b[0,2]:+.3f},{b[1,2]:+.3f}], ext=[{ext[0]:.3f},{ext[1]:.3f},{ext[2]:.3f}]"
        )


if __name__ == "__main__":
    main()
