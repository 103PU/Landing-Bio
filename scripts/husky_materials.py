"""
Phase 4: Surface Detailing, PBR Materials & Texture Baking (`103_PU` Husky Mascot).

Runs strictly inside Blender 5.2.0 LTS (`bpy` + `numpy`, ZERO `PIL` dependency).
Authors and bakes all 14 production PBR materials synchronized to `husky_blocking.SPECS`:
  - HeadFace     (`Mat_HeadFace`):     1024x1024 per-pixel 3D-projected Husky coat albedo (#969AA3-#B6B9C0
                                       silver-ash, #F2F1EC warm-white with AO floor >= 0.94, #4C515A inner
                                       brow/eye-hood rim, closed inverted-V lip line) + Cycles AO
                                       + Cycles directional fur normal + roughness (0.80-0.88), Sheen
  - HeadEars     (`Mat_HeadEars`):     512x512 Cycles-baked silver-ash dorsal (#969AA3-#858A94) / dark slate
                                       pinna (#282B33) / warm-white inner ridges (#F2F1EC) + AO + fur normal
                                       + roughness (0.82-0.90), Sheen
  - HeadNose     (`Mat_HeadNose`):     512x512 per-pixel mahogany-brown leather (#5E3132/#7D4445, #1B0C0D
                                       nostrils) + Cycles AO + pebbled normal, roughness 0.24, Coat 0.88
                                       (clearcoatRoughness 0.10)
  - HeadEyes     (`Mat_HeadEyes`):     512x512 radial cool-white sclera (#F4F6FA) / dark charcoal-slate iris
                                       (#141820-#222832, limbal #0B0D12) / pupil (#030406), roughness 0.10
  - HeadCornea   (`Mat_HeadCornea`):   BLEND alpha=0.04, roughness 0.02, Coat 1.0 (clearcoatRoughness 0.02)
  - HeadEyelids  (`Mat_HeadEyelids`):  256x256 dark matte charcoal-slate (#1A1D24-#22262E), roughness 0.86
  - SuitWool     (`Mat_SuitWool`):     512x512 fine Savile Row worsted wool twill (#161D2E), metallicFactor 0.0,
                                       normal_strength 0.24, roughness (0.78-0.84), Sheen
  - SuitVest     (`Mat_SuitVest`):     512x512 slate-navy pinstripe albedo + weave normal, roughness 0.64
  - SuitLapels   (`Mat_SuitSatin`):    512x512 deep midnight silk-grosgrain (#0F1626) + subtle rib normal
                                       (normal_strength 0.38), roughness 0.40
  - SuitShirt    (`Mat_SuitShirt`):    512x512 optical cotton poplin albedo + micro-weave normal, roughness 0.74
  - SuitTie      (`Mat_SuitTie`):      512x512 royal-sapphire & ice-cyan regimental silk jacquard + rib normal, roughness 0.26
  - SuitMetal    (`Mat_SuitMetal`):    Brushed palladium/chrome (#CEDCEB), Metallic 0.92, roughness 0.20
  - SuitPaws     (`Mat_HuskyPaws`):    512x512 silver-warm-white fur (#D8D8DC) + directional fur normal, roughness 0.84, Sheen
  - SuitShoes    (`Mat_SuitShoes`):    256x256 polished obsidian calfskin (#0A0C12) + grain normal, roughness 0.30, Coat 0.26

CRITICAL Blender 5.2 Bake Hygiene:
  - Never reassign `img.colorspace_settings.name` AFTER Cycles bakes into an internal image
    (reassigning colorspace_settings frees/clears the generated image buffer!).
  - Always read/refresh pixel buffers (`foreach_get`/`foreach_set`/`update()`) and `pack()` BEFORE export,
    and assert `img.packed_file is not None`.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import bpy
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from husky_blocking import SPECS, Y_NECK  # noqa: E402

HEAD_DIMS = SPECS["HEAD_DIMS"]
MUZZLE_DIMS = SPECS["MUZZLE_DIMS"]
EYE_DIMS = SPECS["EYE_DIMS"]
EAR_DIMS = SPECS["EAR_DIMS"]
NECK_DIMS = SPECS["NECK_DIMS"]


# ============================================================================
# COLOR, IMAGE & NORMAL MAP UTILITIES (PURE NUMPY + BPY, NO PIL)
# ============================================================================

def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _hex_srgb(hex_str: str) -> Tuple[float, float, float]:
    h = hex_str.lstrip("#")
    return (
        int(h[0:2], 16) / 255.0,
        int(h[2:4], 16) / 255.0,
        int(h[4:6], 16) / 255.0,
    )


def _hex_lin(hex_str: str) -> Tuple[float, float, float, float]:
    r, g, b = _hex_srgb(hex_str)
    lin = _srgb_to_linear(np.array([r, g, b], dtype=np.float32))
    return (float(lin[0]), float(lin[1]), float(lin[2]), 1.0)


def _np_smootherstep(e0: np.ndarray | float, e1: np.ndarray | float, x: np.ndarray) -> np.ndarray:
    span = e1 - e0
    if np.ndim(span) == 0 and abs(float(span)) < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    t = np.clip((x - e0) / span, 0.0, 1.0).astype(np.float32)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _np_gauss(x: np.ndarray, mu: np.ndarray | float, sigma: float) -> np.ndarray:
    d = (x - mu) / max(sigma, 1e-6)
    return np.exp(-(d * d)).astype(np.float32)


def _create_image_from_rgb_array(
    name: str,
    rgb: np.ndarray,
    is_non_color: bool = False,
    srgb_input: bool = True,
) -> bpy.types.Image:
    """Create a packed Blender Image from a (H, W, 3) float32 array in [0, 1]."""
    h, w, _ = rgb.shape
    existing = bpy.data.images.get(name)
    if existing is not None:
        bpy.data.images.remove(existing)

    img = bpy.data.images.new(name=name, width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color" if is_non_color else "sRGB"

    work = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    if not is_non_color and srgb_input:
        work = _srgb_to_linear(work)

    rgba = np.empty((h, w, 4), dtype=np.float32)
    rgba[..., :3] = work
    rgba[..., 3] = 1.0
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    img.pack()
    assert img.packed_file is not None, f"Failed to pack image {name}"
    return img


def _height_to_tangent_normal_rgb(height: np.ndarray, strength: float = 1.5, wrap: bool = True) -> np.ndarray:
    """Convert a (H, W) float32 height field [0..1] into an OpenGL tangent-space normal RGB [0..1]."""
    h_arr = height.astype(np.float32)
    if wrap:
        gx = (np.roll(h_arr, -1, axis=1) - np.roll(h_arr, 1, axis=1)) * 0.5
        gy = (np.roll(h_arr, -1, axis=0) - np.roll(h_arr, 1, axis=0)) * 0.5
    else:
        gx = np.gradient(h_arr, axis=1)
        gy = np.gradient(h_arr, axis=0)

    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(nx, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-10)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    return np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)


def _tileable_fbm(h: int, w: int, seed: int, freq_x: float, freq_y: float, octaves: int = 3) -> np.ndarray:
    """Fast tileable periodic multi-octave noise in pure NumPy (zero PIL)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0

    for oct_i in range(octaves):
        mul = 2 ** oct_i
        kx = max(1, int(round(freq_x * mul)))
        ky = max(1, int(round(freq_y * mul)))
        spec = np.zeros((h, w), dtype=np.complex64)
        n_modes = 32
        for _ in range(n_modes):
            mx = int(rng.integers(-kx, kx + 1))
            my = int(rng.integers(-ky, ky + 1))
            if mx == 0 and my == 0:
                continue
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            spec[my % h, mx % w] += complex(math.cos(phase), math.sin(phase))
        layer = np.fft.ifft2(spec).real.astype(np.float32)
        std = float(layer.std())
        if std > 1e-6:
            layer /= std
        acc += layer * amp
        amp_sum += amp
        amp *= 0.55

    acc /= max(amp_sum, 1e-6)
    return np.clip(acc * 0.22 + 0.5, 0.0, 1.0)


def _new_bake_image(name: str, size: int, is_non_color: bool = False, float_buffer: bool = False) -> bpy.types.Image:
    existing = bpy.data.images.get(name)
    if existing is not None:
        bpy.data.images.remove(existing)
    img = bpy.data.images.new(name=name, width=size, height=size, alpha=False, float_buffer=float_buffer)
    img.colorspace_settings.name = "Non-Color" if is_non_color else "sRGB"
    return img


def _configure_cycles_bake(samples: int = 20, margin: int = 10) -> None:
    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("BakeWorld")
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = False
    scene.render.bake.margin = margin
    scene.render.bake.use_selected_to_active = False
    scene.render.bake.use_clear = True
    scene.render.bake.target = "IMAGE_TEXTURES"


def _bake_image_on_object(
    obj: bpy.types.Object,
    nt: bpy.types.NodeTree,
    target_img: bpy.types.Image,
    bake_type: str,
    pass_filter: Optional[set] = None,
    normal_space: str = "TANGENT",
) -> np.ndarray:
    """
    Bake a Cycles pass onto `target_img` and immediately read back the (H, W, 3) float32 array.
    """
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = target_img
    tex_node.location = (600, 400)
    nt.nodes.active = tex_node

    view_layer = bpy.context.view_layer
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    view_layer.objects.active = obj

    kwargs: Dict[str, object] = {"type": bake_type, "use_clear": True}
    if pass_filter is not None:
        kwargs["pass_filter"] = pass_filter
    if bake_type == "NORMAL":
        kwargs["normal_space"] = normal_space

    bpy.ops.object.bake(**kwargs)  # type: ignore[arg-type]
    nt.nodes.remove(tex_node)

    w, h = target_img.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    target_img.pixels.foreach_get(buf)
    return buf.reshape((h, w, 4))[..., :3].copy()


def _bake_object_position_map(obj: bpy.types.Object, size: int) -> np.ndarray:
    """
    Bake 3D Object coordinates (x, y_blender=-z_fwd, z_blender=y_rel) into a (size, size, 3)
    float32 array via Cycles EMIT so per-pixel procedural masks have zero triangle sawtooth artifacts.
    """
    mat = obj.data.materials[0]
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    # Encode [-1.0, +1.0] object coords -> [0.0, 1.0] cleanly with zero negative clamping
    add_v = nt.nodes.new("ShaderNodeVectorMath")
    add_v.operation = "ADD"
    add_v.inputs[1].default_value = (1.0, 1.0, 1.0)
    scale_v = nt.nodes.new("ShaderNodeVectorMath")
    scale_v.operation = "SCALE"
    scale_v.inputs["Scale"].default_value = 0.5

    nt.links.new(tc.outputs["Object"], add_v.inputs[0])
    nt.links.new(add_v.outputs["Vector"], scale_v.inputs[0])
    nt.links.new(scale_v.outputs["Vector"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    _configure_cycles_bake(samples=4, margin=12)
    img_pos = _new_bake_image("Tmp_ObjPos", size, is_non_color=True, float_buffer=True)
    enc = _bake_image_on_object(obj, nt, img_pos, "EMIT")
    bpy.data.images.remove(img_pos)
    return enc * 2.0 - 1.0


def _set_principled_base(
    mat: bpy.types.Material,
    roughness_val: float = 0.5,
    metallic_val: float = 0.0,
    sheen_weight: float = 0.0,
    sheen_roughness: float = 0.80,
    sheen_tint: Tuple[float, float, float, float] = (0.30, 0.32, 0.36, 1.0),
    coat_weight: float = 0.0,
    coat_roughness: float = 0.0,
    backface_culling: bool = True,
) -> Tuple[bpy.types.NodeTree, bpy.types.Node]:
    mat.use_nodes = True
    mat.use_backface_culling = backface_culling
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (520, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (200, 0)
    bsdf.inputs["Roughness"].default_value = roughness_val
    bsdf.inputs["Metallic"].default_value = metallic_val
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen_weight
        bsdf.inputs["Sheen Roughness"].default_value = sheen_roughness
        if "Sheen Tint" in bsdf.inputs:
            bsdf.inputs["Sheen Tint"].default_value = sheen_tint
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return nt, bsdf


def _link_pbr_maps(
    nt: bpy.types.NodeTree,
    bsdf: bpy.types.Node,
    albedo_img: Optional[bpy.types.Image] = None,
    normal_img: Optional[bpy.types.Image] = None,
    normal_strength: float = 1.0,
    rough_img: Optional[bpy.types.Image] = None,
    base_color_rgba: Optional[Tuple[float, float, float, float]] = None,
) -> None:
    if albedo_img is not None:
        assert albedo_img.packed_file is not None, f"Albedo image {albedo_img.name} is not packed!"
        tex_a = nt.nodes.new("ShaderNodeTexImage")
        tex_a.image = albedo_img
        tex_a.location = (-280, 220)
        nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])
    elif base_color_rgba is not None:
        bsdf.inputs["Base Color"].default_value = base_color_rgba

    if rough_img is not None:
        assert rough_img.packed_file is not None, f"Roughness image {rough_img.name} is not packed!"
        tex_r = nt.nodes.new("ShaderNodeTexImage")
        tex_r.image = rough_img
        tex_r.location = (-280, -40)
        nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_img is not None:
        assert normal_img.packed_file is not None, f"Normal image {normal_img.name} is not packed!"
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = normal_img
        tex_n.location = (-360, -320)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.space = "TANGENT"
        nmap.inputs["Strength"].default_value = normal_strength
        nmap.location = (-80, -320)
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])


# ============================================================================
# CYCLES 3D-PROJECTED PER-PIXEL TEXTURE BAKING (HEAD MESHES)
# ============================================================================

def _bake_head_face_material(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    """
    Bake 1024x1024 Mat_HeadFace (avatar.jpg-faithful plush directional micro-fur coat):
      - All landmark coordinates synchronized directly from `husky_blocking.SPECS`.
      - Two-scale directional Cycles fur normal map (eliminates smooth plastic grey forehead!).
      - True 3D radial combed-fur micro-strand variation in NumPy albedo + feathered fur mask edges.
      - Exact avatar.jpg coat zones:
          * Broad warm cream-white (#F3F1EC) muzzle, whisker pads, chin, ruff & central forehead blaze
          * Two large soft light-silver-cream (#DCDEE2) plush supraorbital brow pillows above the eyes
          * Soft dark charcoal-ash (#454A54 -> #242830) inner brow furrows flanking the blaze & eye hoods
          * Silky warm silver-ash (#9EA2AA -> #C4C7CE) crown, temples & plush outer cheeks
      - High AO floor (0.88 silver / 0.94 cream-white) eliminates harsh dark under-cheek shadow band.
    """
    size = 1024

    eye_x = float(EYE_DIMS["eye_x"])                   # 0.068  # type: ignore[index]
    eye_y_rel = float(EYE_DIMS["eye_y"]) - Y_NECK      # 0.252  # type: ignore[index]
    brow_z = float(HEAD_DIMS["brow_z"])                # 0.188  # type: ignore[index]
    crown_y_rel = float(HEAD_DIMS["crown_y"]) - Y_NECK # 0.416  # type: ignore[index]
    bridge_y_rel = float(MUZZLE_DIMS["bridge_y"]) - Y_NECK  # 0.226  # type: ignore[index]
    nose_seat_z = float(MUZZLE_DIMS["nose_seat_z"])    # 0.322  # type: ignore[index]
    mouth_y_0 = float(MUZZLE_DIMS["mouth_y_rel"])      # 0.132  # type: ignore[index]
    mouth_slope = float(MUZZLE_DIMS.get("mouth_slope_v", 0.42))  # 0.42  # type: ignore[index]
    ruff_y_min = float(NECK_DIMS.get("col_top_y_rel", 0.036))    # 0.036  # type: ignore[index]

    # 1) Bake 3D Object coordinates (x, y_blender=-z_fwd, z_blender=y_rel)
    pos = _bake_object_position_map(obj, size)
    x = pos[..., 0]
    y_rel = pos[..., 2]
    z_fwd = -pos[..., 1]
    ax = np.abs(x)

    # 2) Bake 3D Ambient Occlusion + Two-Scale Directional Plush Fur Tangent Normal via Cycles
    nt, bsdf = _set_principled_base(
        mat, roughness_val=0.86, metallic_val=0.0,
        sheen_weight=0.40, sheen_roughness=0.82, sheen_tint=(0.38, 0.40, 0.43, 1.0),
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")

    # Coarse fur clump flow stretched along vertical/cheek sweep
    map_clump = nt.nodes.new("ShaderNodeMapping")
    map_clump.inputs["Scale"].default_value = (4.8, 3.4, 0.80)
    nt.links.new(tc.outputs["Object"], map_clump.inputs["Vector"])

    noise_clump = nt.nodes.new("ShaderNodeTexNoise")
    noise_clump.inputs["Scale"].default_value = 54.0
    noise_clump.inputs["Detail"].default_value = 7.0
    noise_clump.inputs["Roughness"].default_value = 0.66
    nt.links.new(map_clump.outputs["Vector"], noise_clump.inputs["Vector"])

    # Fine combed guard-hair strands
    map_fine = nt.nodes.new("ShaderNodeMapping")
    map_fine.inputs["Scale"].default_value = (8.5, 5.8, 1.15)
    nt.links.new(tc.outputs["Object"], map_fine.inputs["Vector"])

    noise_fine = nt.nodes.new("ShaderNodeTexNoise")
    noise_fine.inputs["Scale"].default_value = 128.0
    noise_fine.inputs["Detail"].default_value = 8.0
    noise_fine.inputs["Roughness"].default_value = 0.68
    nt.links.new(map_fine.outputs["Vector"], noise_fine.inputs["Vector"])

    mix_fur = nt.nodes.new("ShaderNodeMath")
    mix_fur.operation = "MULTIPLY_ADD"
    mix_fur.inputs[1].default_value = 0.58
    nt.links.new(noise_clump.outputs["Fac"], mix_fur.inputs[0])

    scale_fine = nt.nodes.new("ShaderNodeMath")
    scale_fine.operation = "MULTIPLY"
    scale_fine.inputs[1].default_value = 0.42
    nt.links.new(noise_fine.outputs["Fac"], scale_fine.inputs[0])
    nt.links.new(scale_fine.outputs["Value"], mix_fur.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.42
    bump.inputs["Distance"].default_value = 0.0024
    nt.links.new(mix_fur.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _configure_cycles_bake(samples=20, margin=10)
    tmp_ao = _new_bake_image("Tmp_HeadFace_AO", size, is_non_color=True)
    ao_rgb = _bake_image_on_object(obj, nt, tmp_ao, "AO")
    bpy.data.images.remove(tmp_ao)

    tmp_nrm = _new_bake_image("Tmp_HeadFace_Nrm", size, is_non_color=True)
    nrm_rgb = _bake_image_on_object(obj, nt, tmp_nrm, "NORMAL", normal_space="TANGENT")
    bpy.data.images.remove(tmp_nrm)

    # Also bake true 3D seamless multi-scale combed fur grain via Cycles EMIT (ZERO periodic zebra stripes & ZERO UV seams!)
    emit_fur = nt.nodes.new("ShaderNodeEmission")
    out_node = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    nt.links.new(mix_fur.outputs["Value"], emit_fur.inputs["Color"])
    nt.links.new(emit_fur.outputs["Emission"], out_node.inputs["Surface"])
    _configure_cycles_bake(samples=6, margin=10)
    tmp_fur = _new_bake_image("Tmp_HeadFace_FurGrain", size, is_non_color=True)
    fur_3d_rgb = _bake_image_on_object(obj, nt, tmp_fur, "EMIT")
    bpy.data.images.remove(tmp_fur)

    assert float(nrm_rgb[..., 2].mean()) > 0.65, f"Unexpected normal bake Z mean: {nrm_rgb[..., 2].mean()}"

    # 3) Seamless 3D Plush Velvety Fur Micro-Grain (eliminates horizontal corduroy/zebra sine-wave stripes!)
    fur_3d = fur_3d_rgb[..., 0].astype(np.float32)
    uv_fbm_f = _tileable_fbm(size, size, seed=17, freq_x=160, freq_y=120, octaves=2)
    strand_01 = np.clip(0.72 * fur_3d + 0.28 * uv_fbm_f, 0.0, 1.0).astype(np.float32)
    fur_jitter = (strand_01 - 0.5) * 0.016

    # Avatar.jpg warm plush Husky coat palette (soft silver-grey cheeks + round creamy central muzzle pillow!)
    cap_mid_silver = np.array(_hex_srgb("#9DA1AA"), dtype=np.float32)[None, None, :]
    cap_light_silver = np.array(_hex_srgb("#B9BCC4"), dtype=np.float32)[None, None, :]
    brow_pillow_col = np.array(_hex_srgb("#D6D8DD"), dtype=np.float32)[None, None, :]
    white_fur = np.array(_hex_srgb("#F1EFE9"), dtype=np.float32)[None, None, :]
    ruff_cream = np.array(_hex_srgb("#E2E2E0"), dtype=np.float32)[None, None, :]
    brow_shadow = np.array(_hex_srgb("#4B505A"), dtype=np.float32)[None, None, :]
    socket_rim = np.array(_hex_srgb("#22262E"), dtype=np.float32)[None, None, :]

    front = _np_smootherstep(-0.08, 0.10, z_fwd)

    # Base coat: soft velvety silver-ash crown (#9DA1AA) transitioning seamlessly into plush silver-grey cheeks/jowls (#B9BCC4)!
    # Matches avatar.jpg where the cheeks/jowls are PLUSH SILVER-GREY, NOT stark bright white!
    crown_cap_w = _np_smootherstep(0.14, 0.36, y_rel + fur_jitter * 0.6) * _np_smootherstep(-0.12, 0.16, z_fwd)
    col = cap_light_silver * (1.0 - crown_cap_w[..., None]) + cap_mid_silver * crown_cap_w[..., None]

    # Soft luminous plush outer cheeks & lower jowls (#B9BCC4)
    cheek_silver_w = _np_smootherstep(0.095, 0.175, ax + fur_jitter * 0.7) * _np_smootherstep(0.35, 0.14, y_rel)
    col = col * (1.0 - 0.78 * cheek_silver_w[..., None]) + cap_light_silver * (0.78 * cheek_silver_w[..., None])

    # Signature avatar.jpg large soft plush light-silver supraorbital brow domes above the furrowed eyes!
    brow_pillow = (
        _np_smootherstep(0.024, 0.058, ax + fur_jitter * 0.5)
        * _np_smootherstep(0.156, 0.092, ax + fur_jitter * 0.6)
        * _np_smootherstep(eye_y_rel + 0.012, eye_y_rel + 0.056, y_rel + fur_jitter * 0.5)
        * _np_smootherstep(crown_y_rel - 0.012, crown_y_rel - 0.075, y_rel + fur_jitter * 0.5)
        * _np_smootherstep(0.02, 0.13, z_fwd)
    )
    col = col * (1.0 - 0.78 * brow_pillow[..., None]) + brow_pillow_col * (0.78 * brow_pillow[..., None])

    # ICONIC avatar.jpg ROUNDED CREAM-WHITE MUZZLE PILLOW centered around nose/whisker pads/chin!
    # Confined smoothly to the central muzzle cushion (|x| <= ~0.105, softly feathered into silver-grey cheeks!)
    muzzle_cx = ax / 0.108
    muzzle_cy = (y_rel - 0.158) / 0.088
    muzzle_r = np.sqrt(muzzle_cx * muzzle_cx + muzzle_cy * muzzle_cy) + fur_jitter * 2.8
    muzzle_dome = (
        _np_smootherstep(1.18, 0.70, muzzle_r)
        * _np_smootherstep(0.125, 0.205, z_fwd + fur_jitter * 0.6)
    )
    # Soft cream blend down chin and upper throat
    chin_white = (
        _np_smootherstep(0.118, 0.058, ax + fur_jitter * 0.5)
        * _np_smootherstep(0.185, 0.125, y_rel + fur_jitter * 0.4)
        * _np_smootherstep(0.105, 0.195, z_fwd)
    )

    # Crisp-yet-feathered narrow cream-white central forehead blaze running up between the furrowed brows!
    blaze_hw = 0.014 + 0.003 * _np_gauss(y_rel, eye_y_rel + 0.038, 0.042) - 0.005 * _np_smootherstep(0.34, crown_y_rel - 0.02, y_rel)
    blaze = (
        _np_smootherstep(blaze_hw + 0.013, np.maximum(0.002, blaze_hw - 0.004), ax + fur_jitter * 0.45)
        * _np_smootherstep(crown_y_rel - 0.022, crown_y_rel - 0.095, y_rel + fur_jitter * 0.35)
        * _np_smootherstep(0.04, 0.14, z_fwd)
    )

    white_w = np.clip(
        np.maximum(np.maximum(muzzle_dome, chin_white), blaze * 0.96) * front,
        0.0,
        1.0,
    )
    col = col * (1.0 - white_w[..., None]) + white_fur * white_w[..., None]

    # Soft cream-silver lower neck ruff transition down into dress collar
    ruff_w = _np_smootherstep(ruff_y_min + 0.052, ruff_y_min - 0.004, y_rel + fur_jitter * 0.35) * (1.0 - white_w)
    col = col * (1.0 - 0.72 * ruff_w[..., None]) + ruff_cream * (0.72 * ruff_w[..., None])

    # Soft feathered dark charcoal-ash inner brow furrows flanking the narrow blaze & sweeping over heavy eye hoods!
    hood_gate = _np_smootherstep(0.07, 0.14, z_fwd)
    blaze_flank = (
        np.exp(-(((ax - 0.026) / 0.014) ** 2))
        * _np_smootherstep(eye_y_rel - 0.010, eye_y_rel + 0.020, y_rel + fur_jitter * 0.3)
        * _np_smootherstep(crown_y_rel - 0.032, eye_y_rel + 0.070, y_rel + fur_jitter * 0.3)
        * hood_gate
    )
    # Heavy sloping eye-hood brow shadow sweeping straight-outward over each eye (matches avatar.jpg scowl!)
    eye_hood_y = (eye_y_rel + 0.010) + 0.15 * np.clip(ax - 0.024, 0.0, 0.076)
    eye_hood = np.exp(-(((ax - (eye_x - 0.004)) / 0.044) ** 2 + ((y_rel - eye_hood_y) / 0.020) ** 2)).astype(np.float32) * hood_gate
    dark_w = np.clip(np.maximum(eye_hood * 0.88, blaze_flank * 0.74), 0.0, 0.88)
    col = col * (1.0 - dark_w[..., None]) + brow_shadow * dark_w[..., None]

    # Tight deep socket rim around immediate eyelid recess (#22262E)
    inner_socket = np.exp(-(((ax - eye_x) / 0.028) ** 2 + ((y_rel - (eye_y_rel + 0.003)) / 0.014) ** 2)).astype(np.float32) * hood_gate
    rim_w = np.clip(inner_socket * 0.82, 0.0, 0.85)
    col = col * (1.0 - rim_w[..., None]) + socket_rim * rim_w[..., None]

    # Crisp closed inverted-V (︵) grumpy canine lip line synced to MUZZLE_DIMS
    lip_shadow = np.array(_hex_srgb("#2B2022"), dtype=np.float32)[None, None, :]
    ax_lip = np.sqrt(x * x + 0.00025) - math.sqrt(0.00025)
    mouth_y = mouth_y_0 - mouth_slope * ax_lip
    mouth_taper = _np_smootherstep(0.062, 0.040, ax) * _np_gauss(x, 0.0, 0.050)
    mouth_cleft = mouth_taper * _np_gauss(y_rel, mouth_y, 0.0030) * _np_smootherstep(0.19, 0.25, z_fwd) * 0.56
    col = col * (1.0 - mouth_cleft[..., None]) + lip_shadow * mouth_cleft[..., None]

    # Soft velvety plush guard-hair breakup across forehead, cheeks, and muzzle (ZERO corduroy zebra striping!)
    strand_amp = 0.14 * (1.0 - white_w) + 0.055 * white_w
    fur_mod = 1.0 + (strand_01 - 0.5) * strand_amp

    # Generous AO floor (0.91 silver, 0.96 cream-white) + gentle lower-jaw bounce lift -> clean soft shading!
    ao_gray = ao_rgb[..., :1]
    ao_floor = 0.91 * (1.0 - white_w[..., None]) + 0.96 * white_w[..., None]
    ao_mod = ao_floor + (1.0 - ao_floor) * ao_gray
    under_jaw_lift = 1.0 + 0.12 * _np_smootherstep(0.145, 0.055, y_rel)
    col = np.clip(col * fur_mod[..., None] * ao_mod * under_jaw_lift[..., None], 0.0, 1.0)

    # Matte velvety plush fur roughness 0.90 - 0.96 (completely kills glossy plastic forehead!)
    rough_val = np.clip(0.93 + (strand_01 - 0.5) * 0.05 - dark_w * 0.02 + white_w * 0.015, 0.90, 0.96)
    rough_rgb = np.stack([np.zeros_like(rough_val), rough_val, np.zeros_like(rough_val)], axis=-1)

    img_alb = _create_image_from_rgb_array("Tex_HeadFace_Albedo", col, is_non_color=False, srgb_input=True)
    img_nrm = _create_image_from_rgb_array("Tex_HeadFace_Normal", nrm_rgb, is_non_color=True)
    img_rgh = _create_image_from_rgb_array("Tex_HeadFace_Roughness", rough_rgb, is_non_color=True)

    nt, bsdf = _set_principled_base(
        mat, roughness_val=0.93, metallic_val=0.0,
        sheen_weight=0.42, sheen_roughness=0.86, sheen_tint=(0.38, 0.40, 0.43, 1.0),
    )
    _link_pbr_maps(nt, bsdf, albedo_img=img_alb, normal_img=img_nrm, normal_strength=1.12, rough_img=img_rgh)


def _bake_head_ears_material(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    """
    Bake 512x512 Mat_HeadEars (avatar.jpg-faithful plush Husky ears):
      - Warm silver-ash dorsal (#9CA0A8 -> #848992 tip), soft dark-charcoal pinna recess (#2C3038),
        and soft feathered light-silver inner-ear fur (#D8D9DC) — no chunky white plastic border!
    """
    size = 512
    mesh = obj.data
    col_attr = mesh.color_attributes.get("Col")
    ca_ref = mesh.color_attributes.get("EarMaskRef")
    if ca_ref is None:
        ca_ref = mesh.color_attributes.new(name="EarMaskRef", type="FLOAT_COLOR", domain="CORNER")

    ear_seat_y_rel = float(EAR_DIMS["seat_y"]) - Y_NECK  # 0.358  # type: ignore[index]
    ear_h = float(EAR_DIMS["ear_height"])                 # 0.205  # type: ignore[index]

    dorsal_lin = _hex_lin("#9498A1")
    tip_lin = _hex_lin("#727780")
    pinna_lin = _hex_lin("#2E323A")
    tuft_lin = _hex_lin("#A6AAB3")

    def _lerp_c(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], t: float) -> Tuple[float, float, float, float]:
        t_c = min(1.0, max(0.0, t))
        return (
            a[0] * (1.0 - t_c) + b[0] * t_c,
            a[1] * (1.0 - t_c) + b[1] * t_c,
            a[2] * (1.0 - t_c) + b[2] * t_c,
            1.0,
        )

    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            vco = mesh.vertices[vi].co
            src_c = col_attr.data[li].color if col_attr is not None else (0.315, 0.330, 0.365, 1.0)
            lum = 0.299 * src_c[0] + 0.587 * src_c[1] + 0.114 * src_c[2]

            tip_t = min(1.0, max(0.0, (vco.z - (ear_seat_y_rel + 0.25 * ear_h)) / max(0.65 * ear_h, 1e-4)))
            tip_t = tip_t * tip_t * (3.0 - 2.0 * tip_t)
            dorsal_c = _lerp_c(dorsal_lin, tip_lin, tip_t)

            if lum <= 0.18:
                c = pinna_lin
            elif lum <= 0.34:
                w_d = min(1.0, max(0.0, (lum - 0.18) / (0.34 - 0.18)))
                c = _lerp_c(pinna_lin, dorsal_c, w_d)
            else:
                w_t = min(1.0, max(0.0, (lum - 0.34) / (0.60 - 0.34)))
                c = _lerp_c(dorsal_c, tuft_lin, w_t)
            ca_ref.data[li].color = c

    nt, bsdf = _set_principled_base(
        mat, roughness_val=0.88, metallic_val=0.0,
        sheen_weight=0.38, sheen_roughness=0.82, sheen_tint=(0.38, 0.40, 0.43, 1.0),
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (4.2, 4.2, 0.85)
    nt.links.new(tc.outputs["Object"], mapping.inputs["Vector"])

    noise_fur = nt.nodes.new("ShaderNodeTexNoise")
    noise_fur.inputs["Scale"].default_value = 90.0
    noise_fur.inputs["Detail"].default_value = 7.0
    nt.links.new(mapping.outputs["Vector"], noise_fur.inputs["Vector"])

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "EarMaskRef"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.26
    bump.inputs["Distance"].default_value = 0.0020
    nt.links.new(noise_fur.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _configure_cycles_bake(samples=20, margin=8)
    tmp_alb = _new_bake_image("Tmp_HeadEars_Alb", size, is_non_color=False)
    alb_lin = _bake_image_on_object(obj, nt, tmp_alb, "DIFFUSE", pass_filter={"COLOR"})
    bpy.data.images.remove(tmp_alb)

    tmp_ao = _new_bake_image("Tmp_HeadEars_AO", size, is_non_color=True)
    ao_rgb = _bake_image_on_object(obj, nt, tmp_ao, "AO")
    bpy.data.images.remove(tmp_ao)

    tmp_nrm = _new_bake_image("Tmp_HeadEars_Nrm", size, is_non_color=True)
    nrm_rgb = _bake_image_on_object(obj, nt, tmp_nrm, "NORMAL", normal_space="TANGENT")
    bpy.data.images.remove(tmp_nrm)

    assert float(nrm_rgb[..., 2].mean()) > 0.65, f"Unexpected ear normal Z mean: {nrm_rgb[..., 2].mean()}"

    fur_tex = _tileable_fbm(size, size, seed=22, freq_x=42, freq_y=12, octaves=3)
    alb_lin = alb_lin * (0.93 + 0.14 * fur_tex[..., None]) * (0.80 + 0.20 * ao_rgb[..., :1])
    rough_val = np.clip(0.88 + (fur_tex - 0.5) * 0.06, 0.84, 0.92)
    rough_rgb = np.stack([np.zeros_like(rough_val), rough_val, np.zeros_like(rough_val)], axis=-1)

    img_alb = _create_image_from_rgb_array("Tex_HeadEars_Albedo", alb_lin, is_non_color=False, srgb_input=False)
    img_nrm = _create_image_from_rgb_array("Tex_HeadEars_Normal", nrm_rgb, is_non_color=True)
    img_rgh = _create_image_from_rgb_array("Tex_HeadEars_Roughness", rough_rgb, is_non_color=True)

    nt, bsdf = _set_principled_base(
        mat, roughness_val=0.88, metallic_val=0.0,
        sheen_weight=0.38, sheen_roughness=0.82, sheen_tint=(0.38, 0.40, 0.43, 1.0),
    )
    _link_pbr_maps(nt, bsdf, albedo_img=img_alb, normal_img=img_nrm, normal_strength=1.08, rough_img=img_rgh)


def _bake_head_nose_material(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    """
    Bake 512x512 Mat_HeadNose (avatar.jpg-faithful warm satin-moist mahogany-cocoa leather):
      - Warm mahogany-brown leather (#643839 base, #845051 dorsal highlight, #201011 nostrils)
      - Realistic moist pebbled leather sheen (roughness 0.34, Coat 0.42, Coat Roughness 0.24)
        instead of mirror-black patent vinyl!
    """
    size = 512
    nose_y_rel = float(MUZZLE_DIMS["nose_tip_y"]) - Y_NECK  # 0.188  # type: ignore[index]
    nose_seat_z = float(MUZZLE_DIMS["nose_seat_z"])          # 0.322  # type: ignore[index]
    nose_tip_z = float(MUZZLE_DIMS["nose_tip_z"])            # 0.352  # type: ignore[index]

    pos = _bake_object_position_map(obj, size)
    x = pos[..., 0]
    y_rel = pos[..., 2]
    z_fwd = -pos[..., 1]
    ax = np.abs(x)

    nt, bsdf = _set_principled_base(
        mat, roughness_val=0.34, metallic_val=0.0,
        coat_weight=0.42, coat_roughness=0.24,
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 320.0
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

    pebble_ramp = nt.nodes.new("ShaderNodeMapRange")
    pebble_ramp.inputs["From Min"].default_value = 0.0
    pebble_ramp.inputs["From Max"].default_value = 0.35
    pebble_ramp.inputs["To Min"].default_value = 0.0
    pebble_ramp.inputs["To Max"].default_value = 1.0
    nt.links.new(vor.outputs["Distance"], pebble_ramp.inputs["Value"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.26
    bump.inputs["Distance"].default_value = 0.0012
    nt.links.new(pebble_ramp.outputs["Result"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _configure_cycles_bake(samples=16, margin=8)
    tmp_ao = _new_bake_image("Tmp_HeadNose_AO", size, is_non_color=True)
    ao_rgb = _bake_image_on_object(obj, nt, tmp_ao, "AO")
    bpy.data.images.remove(tmp_ao)

    tmp_nrm = _new_bake_image("Tmp_HeadNose_Nrm", size, is_non_color=True)
    nrm_rgb = _bake_image_on_object(obj, nt, tmp_nrm, "NORMAL", normal_space="TANGENT")
    bpy.data.images.remove(tmp_nrm)

    assert float(nrm_rgb[..., 2].mean()) > 0.65, f"Unexpected nose normal Z mean: {nrm_rgb[..., 2].mean()}"

    base_srgb = np.array(_hex_srgb("#6D3B3C"), dtype=np.float32)[None, None, :]
    bridge_srgb = np.array(_hex_srgb("#8E5556"), dtype=np.float32)[None, None, :]
    nostril_srgb = np.array(_hex_srgb("#210F10"), dtype=np.float32)[None, None, :]

    z_front_lo = nose_seat_z + 0.004
    z_front_hi = nose_tip_z - 0.004
    bridge_w = _np_gauss(x, 0.0, 0.036) * _np_smootherstep(nose_y_rel - 0.012, nose_y_rel + 0.024, y_rel) * _np_smootherstep(z_front_lo - 0.004, z_front_hi, z_fwd)
    dy = y_rel - nose_y_rel
    nostril_w = np.exp(-(((ax - 0.022) / 0.0115) ** 2 + ((dy + 0.003 - 0.22 * (ax - 0.022)) / 0.0095) ** 2)).astype(np.float32)
    nostril_w *= _np_smootherstep(z_front_lo + 0.004, nose_tip_z - 0.007, z_fwd)
    philtrum_w = _np_gauss(x, 0.0, 0.0052) * _np_smootherstep(0.002, -0.026, dy) * _np_smootherstep(z_front_lo + 0.006, nose_tip_z - 0.003, z_fwd)
    dark_w = np.clip(np.maximum(nostril_w, philtrum_w * 0.85), 0.0, 1.0)

    rgb = base_srgb * (1.0 - 0.85 * bridge_w[..., None]) + bridge_srgb * (0.85 * bridge_w[..., None])
    rgb = rgb * (1.0 - dark_w[..., None]) + nostril_srgb * dark_w[..., None]
    rgb = rgb * (0.88 + 0.12 * ao_rgb[..., :1])

    img_alb = _create_image_from_rgb_array("Tex_HeadNose_Albedo", rgb, is_non_color=False, srgb_input=True)
    img_nrm = _create_image_from_rgb_array("Tex_HeadNose_Normal", nrm_rgb, is_non_color=True)

    nt, bsdf = _set_principled_base(
        mat, roughness_val=0.42, metallic_val=0.0,
        coat_weight=0.22, coat_roughness=0.32,
    )
    _link_pbr_maps(nt, bsdf, albedo_img=img_alb, normal_img=img_nrm, normal_strength=0.95)


def _bake_head_eyelids_material(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    """
    Bake 256x256 Mat_HeadEyelids:
      - Dark matte charcoal-slate (#1A1D24 lash edge blending to #22262E outer lid hood),
        roughness 0.86 so upper lids blend seamlessly into HeadFace's tight dark eye-hood rim.
    """
    size = 256
    mesh = obj.data
    col_attr = mesh.color_attributes.get("Col")
    ca_ref = mesh.color_attributes.get("LidMaskRef")
    if ca_ref is None:
        ca_ref = mesh.color_attributes.new(name="LidMaskRef", type="FLOAT_COLOR", domain="CORNER")

    lash_lin = _hex_lin("#1A1D24")
    hood_lin = _hex_lin("#22262E")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            src_c = col_attr.data[li].color if col_attr is not None else (0.02, 0.022, 0.028, 1.0)
            lum = 0.299 * src_c[0] + 0.587 * src_c[1] + 0.114 * src_c[2]
            t = min(1.0, max(0.0, (lum - 0.017) / 0.065))
            ca_ref.data[li].color = (
                lash_lin[0] * (1.0 - t) + hood_lin[0] * t,
                lash_lin[1] * (1.0 - t) + hood_lin[1] * t,
                lash_lin[2] * (1.0 - t) + hood_lin[2] * t,
                1.0,
            )

    nt, bsdf = _set_principled_base(mat, roughness_val=0.86, metallic_val=0.0, sheen_weight=0.05, sheen_roughness=0.84)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "LidMaskRef"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])

    _configure_cycles_bake(samples=16, margin=6)
    tmp_alb = _new_bake_image("Tmp_HeadEyelids_Alb", size, is_non_color=False)
    alb_lin = _bake_image_on_object(obj, nt, tmp_alb, "DIFFUSE", pass_filter={"COLOR"})
    bpy.data.images.remove(tmp_alb)

    img_alb = _create_image_from_rgb_array("Tex_HeadEyelids_Albedo", alb_lin, is_non_color=False, srgb_input=False)
    nt, bsdf = _set_principled_base(mat, roughness_val=0.86, metallic_val=0.0, sheen_weight=0.05, sheen_roughness=0.84)
    _link_pbr_maps(nt, bsdf, albedo_img=img_alb)


# ============================================================================
# PROCEDURAL NUMPY PBR TEXTURES (EYES, CORNEA & MENSWEAR SUIT)
# ============================================================================

def _build_head_eyes_material(mat: bpy.types.Material) -> None:
    """
    512x512 Mat_HeadEyes (avatar.jpg-faithful dark charcoal-slate iris):
      UV centers L=(0.25, 0.50), R=(0.75, 0.50) where uv_r = 0.24 * (phi / 90deg).
      - Deep black pupil (#030406)
      - Dark charcoal-slate iris (#141820 inner -> #222832 outer) with subtle radial iris fibers
      - Dark limbal ring (#0B0D12)
      - Crisp cool-white sclera (#F4F6FA)
      - Roughness = 0.10
    """
    w = h = 512
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, endpoint=False, dtype=np.float32),
        np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32),
        indexing="ij",
    )

    v_center = 0.532
    du = np.where(xx < 0.5, xx - 0.25, xx - 0.75)
    dv = yy - v_center
    r = np.sqrt(du * du + dv * dv)
    theta = np.arctan2(dv, du)

    # Deep dark espresso-charcoal iris tucked up beneath heavy hooded upper lid ->
    # iconic avatar.jpg crisp lower white sclera crescent & ZERO outer sclera wedges!
    pupil_r = 0.058
    iris_r = 0.108
    limbal_r = 0.116

    sclera = np.array(_hex_srgb("#F2F5FA"), dtype=np.float32)[None, None, :]
    iris_inner = np.array(_hex_srgb("#0D1016"), dtype=np.float32)[None, None, :]
    iris_outer = np.array(_hex_srgb("#1B202A"), dtype=np.float32)[None, None, :]
    limbal = np.array(_hex_srgb("#080A0E"), dtype=np.float32)[None, None, :]
    pupil = np.array(_hex_srgb("#020305"), dtype=np.float32)[None, None, :]

    fibers = (
        0.55 * np.sin(theta * 34.0 + 1.1 * np.sin(theta * 9.0))
        + 0.45 * np.sin(theta * 62.0 - 0.7 * np.cos(theta * 15.0))
    )
    iris_t = np.clip((r - pupil_r) / max(iris_r - pupil_r, 1e-5), 0.0, 1.0)
    iris_col = iris_inner * (1.0 - iris_t[..., None] ** 0.85) + iris_outer * (iris_t[..., None] ** 0.85)
    iris_col = np.clip(iris_col * (1.0 + 0.14 * fibers[..., None] * np.sin(iris_t * math.pi)[..., None]), 0.0, 1.0)

    def step_smooth(e0: float, e1: float, val: np.ndarray) -> np.ndarray:
        t = np.clip((val - e0) / (e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    rgb = sclera.repeat(h, axis=0).repeat(w, axis=1)
    upper_shadow = 1.0 - 0.06 * step_smooth(v_center + 0.032, v_center + 0.095, yy)
    rgb = rgb * upper_shadow[..., None]

    w_limbal = 1.0 - step_smooth(limbal_r - 0.005, limbal_r + 0.005, r)
    rgb = rgb * (1.0 - w_limbal[..., None]) + limbal * w_limbal[..., None]

    w_iris = 1.0 - step_smooth(iris_r - 0.004, iris_r + 0.003, r)
    rgb = rgb * (1.0 - w_iris[..., None]) + iris_col * w_iris[..., None]

    w_pupil = 1.0 - step_smooth(pupil_r - 0.003, pupil_r + 0.003, r)
    rgb = rgb * (1.0 - w_pupil[..., None]) + pupil * w_pupil[..., None]

    img_alb = _create_image_from_rgb_array("Tex_HeadEyes_Albedo", rgb, is_non_color=False, srgb_input=True)
    nt, bsdf = _set_principled_base(mat, roughness_val=0.10, metallic_val=0.0, coat_weight=0.18, coat_roughness=0.06)
    _link_pbr_maps(nt, bsdf, albedo_img=img_alb)


def _build_head_cornea_material(mat: bpy.types.Material) -> None:
    """
    Mat_HeadCornea:
      alphaMode = "BLEND", Alpha = 0.04,
      Roughness = 0.02, Coat Weight = 1.0, Coat Roughness = 0.02.
    """
    mat.blend_method = "BLEND"
    mat.surface_render_method = "BLENDED"
    nt, bsdf = _set_principled_base(
        mat, roughness_val=0.02, metallic_val=0.0,
        coat_weight=1.0, coat_roughness=0.02, backface_culling=True,
    )
    bsdf.inputs["Base Color"].default_value = (0.12, 0.14, 0.18, 1.0)
    bsdf.inputs["Alpha"].default_value = 0.04
    bsdf.inputs["IOR"].default_value = 1.42


def _build_suit_wool_material(mat: bpy.types.Material) -> None:
    """512x512 Mat_SuitWool: fine Savile Row midnight charcoal-navy worsted wool twill (#161D2E), roughness 0.78-0.84, Sheen."""
    w = h = 512
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    # 2.5x finer integer-tileable worsted twill weave (160 cycles across 512px -> ~3.2px rib period)
    twill = 0.5 + 0.5 * np.sin((xx + yy * 1.0) * (2.0 * math.pi * 160.0 / float(w)))
    cross = 0.5 + 0.5 * np.sin((xx - yy * 1.0) * (2.0 * math.pi * 320.0 / float(w)))
    fbm = _tileable_fbm(h, w, seed=101, freq_x=44, freq_y=44, octaves=3)

    base = np.array(_hex_srgb("#192133"), dtype=np.float32)[None, None, :]
    delta = (twill - 0.5) * 0.015 + (cross - 0.5) * 0.008 + (fbm - 0.5) * 0.022
    rgb = np.clip(base + delta[..., None], 0.02, 0.35)

    height = np.clip(0.5 + (twill - 0.5) * 0.24 + (cross - 0.5) * 0.14 + (fbm - 0.5) * 0.16, 0.0, 1.0)
    nrm_rgb = _height_to_tangent_normal_rgb(height, strength=0.95, wrap=True)

    rough_val = np.clip(0.82 + (twill - 0.5) * 0.025 + (fbm - 0.5) * 0.04, 0.79, 0.86)
    rough_rgb = np.stack([np.zeros_like(rough_val), rough_val, np.zeros_like(rough_val)], axis=-1)

    img_a = _create_image_from_rgb_array("Tex_SuitWool_Albedo", rgb, is_non_color=False, srgb_input=True)
    img_n = _create_image_from_rgb_array("Tex_SuitWool_Normal", nrm_rgb, is_non_color=True)
    img_r = _create_image_from_rgb_array("Tex_SuitWool_Roughness", rough_rgb, is_non_color=True)

    nt, bsdf = _set_principled_base(
        mat, roughness_val=0.82, metallic_val=0.0,
        sheen_weight=0.20, sheen_roughness=0.78, sheen_tint=(0.22, 0.26, 0.34, 1.0),
    )
    _link_pbr_maps(nt, bsdf, albedo_img=img_a, normal_img=img_n, normal_strength=0.28, rough_img=img_r)


def _build_suit_vest_material(mat: bpy.types.Material) -> None:
    """512x512 Mat_SuitVest: slate-navy pinstripe (#242E46 + crisp #5C6F94 pinstripes), roughness 0.64."""
    w = h = 512
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    stripe = np.exp(-((((xx % 32.0) - 16.0) / 1.45) ** 2))
    weave = 0.5 + 0.5 * np.sin((xx + yy) * (2.0 * math.pi / 4.0))
    fbm = _tileable_fbm(h, w, seed=202, freq_x=20, freq_y=20, octaves=2)

    base = np.array(_hex_srgb("#242E46"), dtype=np.float32)[None, None, :]
    pin = np.array(_hex_srgb("#5C6F94"), dtype=np.float32)[None, None, :]
    rgb = base * (1.0 - 0.72 * stripe[..., None]) + pin * (0.72 * stripe[..., None])
    rgb = np.clip(rgb + ((weave - 0.5) * 0.018 + (fbm - 0.5) * 0.020)[..., None], 0.02, 0.70)

    height = np.clip(0.5 + (weave - 0.5) * 0.25 + stripe * 0.16, 0.0, 1.0)
    nrm_rgb = _height_to_tangent_normal_rgb(height, strength=1.2, wrap=True)

    img_a = _create_image_from_rgb_array("Tex_SuitVest_Albedo", rgb, is_non_color=False, srgb_input=True)
    img_n = _create_image_from_rgb_array("Tex_SuitVest_Normal", nrm_rgb, is_non_color=True)

    nt, bsdf = _set_principled_base(mat, roughness_val=0.64, metallic_val=0.0, sheen_weight=0.22, sheen_roughness=0.72)
    _link_pbr_maps(nt, bsdf, albedo_img=img_a, normal_img=img_n, normal_strength=0.85)


def _build_suit_satin_material(mat: bpy.types.Material) -> None:
    """512x512 Mat_SuitSatin: deep refined midnight wool-grosgrain (#121827), subtle rib normal, roughness 0.44."""
    w = h = 512
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    rib = 0.5 + 0.5 * np.sin(yy * (2.0 * math.pi / 4.0))
    micro = 0.5 + 0.5 * np.sin(xx * (2.0 * math.pi / 2.0))

    base = np.array(_hex_srgb("#121827"), dtype=np.float32)[None, None, :]
    rgb = np.clip(base + ((rib - 0.5) * 0.010)[..., None], 0.01, 0.20)
    height = np.clip(0.5 + (rib - 0.5) * 0.20 + (micro - 0.5) * 0.06, 0.0, 1.0)
    nrm_rgb = _height_to_tangent_normal_rgb(height, strength=0.72, wrap=True)

    img_a = _create_image_from_rgb_array("Tex_SuitSatin_Albedo", rgb, is_non_color=False, srgb_input=True)
    img_n = _create_image_from_rgb_array("Tex_SuitSatin_Normal", nrm_rgb, is_non_color=True)

    nt, bsdf = _set_principled_base(
        mat, roughness_val=0.44, metallic_val=0.0,
        sheen_weight=0.16, sheen_roughness=0.70, sheen_tint=(0.20, 0.25, 0.34, 1.0),
    )
    _link_pbr_maps(nt, bsdf, albedo_img=img_a, normal_img=img_n, normal_strength=0.26)


def _build_suit_shirt_material(mat: bpy.types.Material) -> None:
    """512x512 Mat_SuitShirt: crisp optical cotton poplin (#F2F5FC), micro-weave normal, roughness 0.74."""
    w = h = 512
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    warp = np.sin(xx * (2.0 * math.pi / 4.0))
    weft = np.sin(yy * (2.0 * math.pi / 4.0))
    poplin = 0.5 + 0.25 * warp + 0.25 * weft

    base = np.array(_hex_srgb("#F2F5FC"), dtype=np.float32)[None, None, :]
    rgb = np.clip(base + ((poplin - 0.5) * 0.015)[..., None], 0.80, 1.0)
    height = np.clip(0.5 + (poplin - 0.5) * 0.28, 0.0, 1.0)
    nrm_rgb = _height_to_tangent_normal_rgb(height, strength=0.95, wrap=True)

    img_a = _create_image_from_rgb_array("Tex_SuitShirt_Albedo", rgb, is_non_color=False, srgb_input=True)
    img_n = _create_image_from_rgb_array("Tex_SuitShirt_Normal", nrm_rgb, is_non_color=True)

    nt, bsdf = _set_principled_base(mat, roughness_val=0.74, metallic_val=0.0, sheen_weight=0.18, sheen_roughness=0.76)
    _link_pbr_maps(nt, bsdf, albedo_img=img_a, normal_img=img_n, normal_strength=0.70)


def _build_suit_tie_material(mat: bpy.types.Material) -> None:
    """512x512 Mat_SuitTie: refined royal-navy & steel-sky diagonal regimental silk jacquard (#153E92 / #42A6EC), roughness 0.30."""
    w = h = 512
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    diag = (xx + yy) % 128.0
    cyan_stripe = np.exp(-(((diag - 26.0) / 4.5) ** 2))
    navy_stripe = np.exp(-(((diag - 68.0) / 11.0) ** 2))
    silk_rib = 0.5 + 0.5 * np.sin((xx - yy) * (2.0 * math.pi / 4.0))

    royal = np.array(_hex_srgb("#153E92"), dtype=np.float32)[None, None, :]
    deep_navy = np.array(_hex_srgb("#0C245C"), dtype=np.float32)[None, None, :]
    ice_cyan = np.array(_hex_srgb("#42A6EC"), dtype=np.float32)[None, None, :]

    rgb = royal * (1.0 - 0.65 * navy_stripe[..., None]) + deep_navy * (0.65 * navy_stripe[..., None])
    rgb = rgb * (1.0 - 0.72 * cyan_stripe[..., None]) + ice_cyan * (0.72 * cyan_stripe[..., None])
    rgb = np.clip(rgb + ((silk_rib - 0.5) * 0.020)[..., None], 0.0, 1.0)

    height = np.clip(0.5 + (silk_rib - 0.5) * 0.24 + cyan_stripe * 0.10, 0.0, 1.0)
    nrm_rgb = _height_to_tangent_normal_rgb(height, strength=0.85, wrap=True)

    img_a = _create_image_from_rgb_array("Tex_SuitTie_Albedo", rgb, is_non_color=False, srgb_input=True)
    img_n = _create_image_from_rgb_array("Tex_SuitTie_Normal", nrm_rgb, is_non_color=True)

    nt, bsdf = _set_principled_base(mat, roughness_val=0.30, metallic_val=0.0)
    _link_pbr_maps(nt, bsdf, albedo_img=img_a, normal_img=img_n, normal_strength=0.52)


def _build_suit_metal_material(mat: bpy.types.Material) -> None:
    """Mat_SuitMetal: brushed smoked gunmetal/pewter (#6C7686), Metallic 0.84, Roughness 0.34 (no glowing white button dots!)."""
    nt, bsdf = _set_principled_base(
        mat, roughness_val=0.34, metallic_val=0.84,
        coat_weight=0.08, coat_roughness=0.22,
    )
    bsdf.inputs["Base Color"].default_value = _hex_lin("#6C7686")


def _build_husky_paws_material(mat: bpy.types.Material) -> None:
    """512x512 Mat_HuskyPaws: warm plush silver-cream Husky fur (#CECFD2) + directional fur normal, roughness 0.88."""
    w = h = 512
    fbm = _tileable_fbm(h, w, seed=303, freq_x=28, freq_y=8, octaves=3)
    fine = _tileable_fbm(h, w, seed=304, freq_x=56, freq_y=14, octaves=2)
    fur = 0.65 * fbm + 0.35 * fine

    base = np.array(_hex_srgb("#CECFD2"), dtype=np.float32)[None, None, :]
    rgb = np.clip(base * (0.93 + 0.12 * fur[..., None]), 0.25, 0.96)
    nrm_rgb = _height_to_tangent_normal_rgb(fur, strength=1.20, wrap=True)

    img_a = _create_image_from_rgb_array("Tex_HuskyPaws_Albedo", rgb, is_non_color=False, srgb_input=True)
    img_n = _create_image_from_rgb_array("Tex_HuskyPaws_Normal", nrm_rgb, is_non_color=True)

    nt, bsdf = _set_principled_base(
        mat, roughness_val=0.88, metallic_val=0.0,
        sheen_weight=0.36, sheen_roughness=0.84, sheen_tint=(0.35, 0.37, 0.40, 1.0),
    )
    _link_pbr_maps(nt, bsdf, albedo_img=img_a, normal_img=img_n, normal_strength=0.82)


def _build_suit_shoes_material(mat: bpy.types.Material) -> None:
    """256x256 Mat_SuitShoes: satin-polished obsidian calfskin (#0E1118), roughness 0.38, Coat 0.12 (no neon disco glare!)."""
    w = h = 256
    grain = _tileable_fbm(h, w, seed=404, freq_x=32, freq_y=32, octaves=3)
    base = np.array(_hex_srgb("#0E1118"), dtype=np.float32)[None, None, :]
    rgb = np.clip(base + ((grain - 0.5) * 0.012)[..., None], 0.01, 0.12)
    nrm_rgb = _height_to_tangent_normal_rgb(grain, strength=0.65, wrap=True)

    img_a = _create_image_from_rgb_array("Tex_SuitShoes_Albedo", rgb, is_non_color=False, srgb_input=True)
    img_n = _create_image_from_rgb_array("Tex_SuitShoes_Normal", nrm_rgb, is_non_color=True)

    nt, bsdf = _set_principled_base(
        mat, roughness_val=0.38, metallic_val=0.0,
        coat_weight=0.12, coat_roughness=0.34,
    )
    _link_pbr_maps(nt, bsdf, albedo_img=img_a, normal_img=img_n, normal_strength=0.55)


# ============================================================================
# PUBLIC ENTRYPOINT
# ============================================================================

def apply_and_bake_all_materials(
    head_objs: Dict[str, bpy.types.Object],
    suit_objs: Dict[str, bpy.types.Object],
) -> Dict[str, bpy.types.Material]:
    """
    Author and bake all 14 production PBR materials onto the Husky head & tailored suit meshes.
    Returns dict mapping material name -> bpy.types.Material.
    """
    def get_obj_mat(obj: bpy.types.Object, mat_name: str) -> bpy.types.Material:
        mat = bpy.data.materials.get(mat_name)
        if mat is None:
            mat = bpy.data.materials.new(name=mat_name)
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        return mat

    mats: Dict[str, bpy.types.Material] = {}

    # 1. Head Materials
    mats["Mat_HeadFace"] = get_obj_mat(head_objs["HeadFace"], "Mat_HeadFace")
    _bake_head_face_material(head_objs["HeadFace"], mats["Mat_HeadFace"])

    mats["Mat_HeadEars"] = get_obj_mat(head_objs["HeadEars"], "Mat_HeadEars")
    _bake_head_ears_material(head_objs["HeadEars"], mats["Mat_HeadEars"])

    mats["Mat_HeadNose"] = get_obj_mat(head_objs["HeadNose"], "Mat_HeadNose")
    _bake_head_nose_material(head_objs["HeadNose"], mats["Mat_HeadNose"])

    mats["Mat_HeadEyelids"] = get_obj_mat(head_objs["HeadEyelids"], "Mat_HeadEyelids")
    _bake_head_eyelids_material(head_objs["HeadEyelids"], mats["Mat_HeadEyelids"])

    mats["Mat_HeadEyes"] = get_obj_mat(head_objs["HeadEyes"], "Mat_HeadEyes")
    _build_head_eyes_material(mats["Mat_HeadEyes"])

    mats["Mat_HeadCornea"] = get_obj_mat(head_objs["HeadCornea"], "Mat_HeadCornea")
    _build_head_cornea_material(mats["Mat_HeadCornea"])

    # 2. Suit Materials
    mats["Mat_SuitWool"] = get_obj_mat(suit_objs["BodySuitWool"], "Mat_SuitWool")
    _build_suit_wool_material(mats["Mat_SuitWool"])

    mats["Mat_SuitVest"] = get_obj_mat(suit_objs["BodySuitVest"], "Mat_SuitVest")
    _build_suit_vest_material(mats["Mat_SuitVest"])

    mats["Mat_SuitSatin"] = get_obj_mat(suit_objs["BodySuitLapels"], "Mat_SuitSatin")
    _build_suit_satin_material(mats["Mat_SuitSatin"])

    mats["Mat_SuitShirt"] = get_obj_mat(suit_objs["BodySuitShirt"], "Mat_SuitShirt")
    _build_suit_shirt_material(mats["Mat_SuitShirt"])

    mats["Mat_SuitTie"] = get_obj_mat(suit_objs["BodySuitTie"], "Mat_SuitTie")
    _build_suit_tie_material(mats["Mat_SuitTie"])

    mats["Mat_SuitMetal"] = get_obj_mat(suit_objs["BodySuitMetal"], "Mat_SuitMetal")
    _build_suit_metal_material(mats["Mat_SuitMetal"])

    mats["Mat_HuskyPaws"] = get_obj_mat(suit_objs["BodySuitPaws"], "Mat_HuskyPaws")
    _build_husky_paws_material(mats["Mat_HuskyPaws"])

    mats["Mat_SuitShoes"] = get_obj_mat(suit_objs["BodySuitShoes"], "Mat_SuitShoes")
    _build_suit_shoes_material(mats["Mat_SuitShoes"])

    # Remove temporary baking color attributes so GLB stays compact and clean
    for name in ("HeadFace", "HeadEars", "HeadNose", "HeadEyelids"):
        mesh = head_objs[name].data
        for attr_name in list(mesh.color_attributes.keys()):
            mesh.color_attributes.remove(mesh.color_attributes[attr_name])

    return mats
