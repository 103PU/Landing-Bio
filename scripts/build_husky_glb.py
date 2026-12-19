"""
Production GLB Master Orchestrator & Validator for 103_PU Landing-Bio Mascot (`assets/husky.glb`).

Dual-mode execution:
  1. Invoked via Python 3.14 (`python scripts/build_husky_glb.py [--out assets/husky.glb]`):
       - Spawns Blender 5.2.0 LTS headless to assemble Phase 3 head + suit geometry,
         author & bake all 14 Phase 4 PBR materials/textures, and export `assets/husky.glb`
         with WebP textures and `"Blink"` morph target (no Draco).
       - Validates the exported GLB using `trimesh` + raw GLB JSON inspection.
  2. Invoked inside Blender (`blender -b --python-exit-code 1 -P scripts/build_husky_glb.py -- --out ...`):
       - Executes the full Blender build, Cycles baking, pre-export assertions, and glTF 2.0 export.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import os
import struct
import subprocess
from pathlib import Path
from typing import Any, Dict, List


ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_GLB = ROOT_DIR / "assets" / "husky.glb"
DEFAULT_BLENDER_EXE = Path(r"D:\Funtional Apps\Blender\blender.exe")
MAX_GLB_BYTES = int(3.5 * 1024 * 1024)  # 3.5 MB

EXPECTED_NODES = [
    "MascotRoot",
    "HeadGroup",
    "BodyGroup",
    "HeadFace",
    "HeadEars",
    "HeadNose",
    "HeadEyes",
    "HeadCornea",
    "HeadEyelids",
    "BodySuitWool",
    "BodySuitVest",
    "BodySuitLapels",
    "BodySuitShirt",
    "BodySuitTie",
    "BodySuitMetal",
    "BodySuitPaws",
    "BodySuitShoes",
]


def _inside_blender() -> bool:
    try:
        import bpy  # type: ignore
        return hasattr(bpy, "ops") and hasattr(bpy.ops, "export_scene")
    except Exception:
        return False


# ============================================================================
# BLENDER BUILD & GLB EXPORT
# ============================================================================

def run_blender_build(out_glb: Path) -> None:
    import bpy  # type: ignore

    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))

    from husky_blocking import Y_NECK  # noqa: E402
    from husky_head_detail import build_husky_head  # noqa: E402
    from husky_suit_detail import build_husky_suit  # noqa: E402
    from husky_materials import apply_and_bake_all_materials  # noqa: E402

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = scene.collection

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

    head_objs = build_husky_head(head_group)
    suit_objs = build_husky_suit(body_group)
    mats = apply_and_bake_all_materials(head_objs, suit_objs)

    # Pre-export validations
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    assert len(armatures) == 0, f"Unexpected Armature objects found: {armatures}"

    eyelids = head_objs["HeadEyelids"]
    assert eyelids.data.shape_keys is not None, "HeadEyelids missing shape keys"
    assert "Blink" in eyelids.data.shape_keys.key_blocks, "HeadEyelids missing Blink shape key"
    eyelids.data.shape_keys.key_blocks["Blink"].value = 0.0

    bpy.context.view_layer.update()
    face_pts = [head_objs["HeadFace"].matrix_world @ v.co for v in head_objs["HeadFace"].data.vertices]
    fx = max(p.x for p in face_pts) - min(p.x for p in face_pts)
    fz = max(-p.y for p in face_pts) - min(-p.y for p in face_pts)
    face_zx = fz / max(fx, 1e-6)

    wool_pts = [suit_objs["BodySuitWool"].matrix_world @ v.co for v in suit_objs["BodySuitWool"].data.vertices]
    sh_pts = [p for p in wool_pts if 0.28 <= p.z <= 0.45]
    w_shoulder = max(p.x for p in sh_pts) - min(p.x for p in sh_pts)
    sh_head_ratio = w_shoulder / max(fx, 1e-6)

    print(
        f"[blender] HeadFace Z/X = {fz:.4f} / {fx:.4f} = {face_zx:.4f} | "
        f"W_shoulder/W_head = {w_shoulder:.4f} / {fx:.4f} = {sh_head_ratio:.4f} | "
        f"Materials = {len(mats)}"
    )
    if face_zx < 1.15:
        print(f"[blender][WARN] HeadFace Z/X {face_zx:.4f} < 1.15 target (hard gate >= 1.12)", file=sys.stderr)
    assert face_zx >= 1.12, f"HeadFace Z/X ratio {face_zx:.4f} < 1.12!"
    assert 1.35 <= sh_head_ratio <= 1.60, f"W_shoulder/W_head {sh_head_ratio:.4f} outside [1.35, 1.60]!"

    for obj in list(head_objs.values()) + list(suit_objs.values()):
        assert len(obj.data.uv_layers) >= 1, f"{obj.name} missing UVMap"
        assert tuple(round(s, 5) for s in obj.scale) == (1.0, 1.0, 1.0), f"{obj.name} unapplied scale"

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")

    for quality in (86, 75, 65):
        bpy.ops.export_scene.gltf(
            filepath=str(out_glb),
            export_format="GLB",
            export_yup=True,
            export_apply=False,
            export_morph=True,
            export_morph_normal=True,
            export_draco_mesh_compression_enable=False,
            export_image_format="WEBP",
            export_image_quality=quality,
            export_materials="EXPORT",
            export_unused_images=False,
        )
        size_bytes = out_glb.stat().st_size
        print(f"[blender] Exported {out_glb} (quality={quality}) -> {size_bytes:,} bytes ({size_bytes / (1024*1024):.3f} MB)")
        if size_bytes <= MAX_GLB_BYTES:
            break
    else:
        raise RuntimeError(f"Exported GLB {out_glb} exceeds 3.5 MB limit even at quality=65")


# ============================================================================
# PYTHON 3.14 VALIDATOR (TRIMESH + GLTF JSON)
# ============================================================================

def _parse_glb_json(glb_path: Path) -> Dict[str, Any]:
    raw = glb_path.read_bytes()
    magic, version, _ = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"Invalid GLB header in {glb_path}: magic={magic!r}, version={version}")
    offset = 12
    while offset + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<I4s", raw, offset)
        offset += 8
        chunk_data = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == b"JSON":
            return json.loads(chunk_data.decode("utf-8"))
    raise ValueError(f"No JSON chunk found in {glb_path}")


def validate_glb(glb_path: Path) -> Dict[str, Any]:
    import numpy as np
    import trimesh

    if not glb_path.is_file():
        raise FileNotFoundError(f"Missing GLB output: {glb_path}")

    size_bytes = glb_path.stat().st_size
    assert size_bytes <= MAX_GLB_BYTES, f"GLB size {size_bytes} exceeds {MAX_GLB_BYTES} bytes"

    gltf = _parse_glb_json(glb_path)
    nodes = gltf.get("nodes", [])
    node_names = [n.get("name", "") for n in nodes]
    node_set = set(node_names)

    missing = [n for n in EXPECTED_NODES if n not in node_set]
    assert not missing, f"Missing required GLB nodes: {missing}"

    skins = gltf.get("skins", [])
    assert len(skins) == 0, f"Expected zero skins/bones, found {len(skins)}"
    assert not any("skin" in n for n in nodes), "Found node with skin binding"

    # Verify Blink morph target on HeadEyelids
    meshes_json = gltf.get("meshes", [])
    eyelid_node = next(n for n in nodes if n.get("name") == "HeadEyelids")
    eyelid_mesh = meshes_json[eyelid_node["mesh"]]
    morph_names: List[str] = list((eyelid_mesh.get("extras") or {}).get("targetNames") or [])
    for prim in eyelid_mesh.get("primitives", []):
        for tn in (prim.get("extras") or {}).get("targetNames") or []:
            if tn not in morph_names:
                morph_names.append(tn)
    assert "Blink" in morph_names, f'HeadEyelids missing "Blink" morph target (found: {morph_names})'

    # Verify PBR material contracts
    mats_by_name = {m.get("name", ""): m for m in gltf.get("materials", [])}
    cornea = mats_by_name.get("Mat_HeadCornea")
    assert cornea is not None, "Missing Mat_HeadCornea"
    assert cornea.get("alphaMode") == "BLEND", f"Mat_HeadCornea alphaMode={cornea.get('alphaMode')} != BLEND"
    cornea_alpha = (cornea.get("pbrMetallicRoughness") or {}).get("baseColorFactor", [1, 1, 1, 1])[3]
    assert cornea_alpha < 0.2, f"Mat_HeadCornea baseColorFactor[3]={cornea_alpha} >= 0.2"

    wool = mats_by_name.get("Mat_SuitWool")
    assert wool is not None, "Missing Mat_SuitWool"
    wool_metal = (wool.get("pbrMetallicRoughness") or {}).get("metallicFactor", 1.0)
    assert wool_metal == 0.0, f"Mat_SuitWool metallicFactor={wool_metal} != 0.0"

    # Verify trimesh bounds & HeadFace Z/X >= 1.12 (target >= 1.15) and W_shoulder/W_head in [1.35, 1.60]
    scene = trimesh.load(str(glb_path), force="scene")

    def world_verts(node_name: str) -> np.ndarray:
        matrix, geom_name = scene.graph[node_name]
        verts = np.asarray(scene.geometry[geom_name].vertices)
        homog = np.ones((len(verts), 4), dtype=np.float64)
        homog[:, :3] = verts
        return (matrix @ homog.T).T[:, :3]

    wverts = world_verts("HeadFace")
    ext = wverts.max(axis=0) - wverts.min(axis=0)
    w_head = float(ext[0])
    head_zx = float(ext[2] / max(w_head, 1e-6))
    assert head_zx >= 1.12, f"HeadFace Z/X={head_zx:.4f} < 1.12"

    wool_wverts = world_verts("BodySuitWool")
    sh_mask = (wool_wverts[:, 1] >= 0.28) & (wool_wverts[:, 1] <= 0.45)
    sh_verts = wool_wverts[sh_mask]
    w_shoulder = float(sh_verts[:, 0].max() - sh_verts[:, 0].min())
    sh_head_ratio = w_shoulder / max(w_head, 1e-6)
    assert 1.35 <= sh_head_ratio <= 1.60, f"W_shoulder/W_head={sh_head_ratio:.4f} outside [1.35, 1.60]"

    total_verts = sum(int(len(g.vertices)) for g in scene.geometry.values())
    total_tris = sum(int(len(g.faces)) for g in scene.geometry.values())

    report = {
        "glb_path": str(glb_path),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 4),
        "node_count": len(nodes),
        "material_count": len(mats_by_name),
        "texture_count": len(gltf.get("textures", [])),
        "extensions_used": gltf.get("extensionsUsed", []),
        "total_vertices": total_verts,
        "total_triangles": total_tris,
        "head_face_z_over_x": round(head_zx, 4),
        "head_face_z_over_x_target_115": bool(head_zx >= 1.15),
        "w_shoulder_over_w_head": round(sh_head_ratio, 4),
        "eyelid_morphs": morph_names,
        "cornea_alpha": round(float(cornea_alpha), 4),
        "wool_metallic": float(wool_metal),
    }
    return report


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if ("--" in sys.argv and _inside_blender()) else sys.argv[1:]
    parser = argparse.ArgumentParser(description="Build & validate 103_PU Husky Mascot production GLB")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_GLB, help="Output GLB path")
    parser.add_argument("--blender", type=Path, default=DEFAULT_BLENDER_EXE, help="Blender executable path")
    args = parser.parse_args(argv)
    out_glb = args.out.resolve()

    if _inside_blender():
        run_blender_build(out_glb)
        return 0

    blender_exe = Path(os.environ.get("BLENDER_EXE", str(args.blender)))
    if not blender_exe.is_file():
        raise FileNotFoundError(f"Blender executable not found: {blender_exe}")

    cmd = [
        str(blender_exe),
        "-b",
        "--python-exit-code",
        "1",
        "-P",
        str(Path(__file__).resolve()),
        "--",
        "--out",
        str(out_glb),
    ]
    print("[build] Running Blender 5.2.0 LTS master build...")
    res = subprocess.run(cmd, cwd=str(ROOT_DIR))
    if res.returncode != 0:
        print(f"[build] Blender build failed with exit code {res.returncode}", file=sys.stderr)
        return res.returncode

    report = validate_glb(out_glb)
    print("[build] GLB Validation PASSED:")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
