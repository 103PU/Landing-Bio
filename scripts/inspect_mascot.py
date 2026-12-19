"""
Landing-Bio 3D Mascot Inspection & Verification Harness (PIL-free).

Supports:
  --mode before|after   Run GLB inspection, multi-angle turntable renders, and
                        live Landing-Bio desktop/mobile Playwright checks.
  --glb <path>          Path to GLB asset (default: assets/husky.glb).
  --out-dir <path>      Output directory for renders and metrics JSON.
  --compare <before_dir> <after_dir> <out_png>
                        Stitch labeled Before vs After side-by-side PNG using
                        Playwright HTML <canvas> (zero PIL dependency).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import base64
import functools
import http.server
import json
import os
import socketserver
import struct
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import trimesh
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GLB = REPO_ROOT / "assets" / "husky.glb"
MAX_GLB_BYTES = int(3.5 * 1024 * 1024)  # 3.5 MB
HEAD_ASPECT_MIN_AFTER = 1.12

TURNTABLE_ANGLES = [
    "front",
    "3q_left",
    "3q_right",
    "side_profile",
    "closeup_head_lapel",
]

COMPARE_ORDER = [
    "front.png",
    "3q_left.png",
    "3q_right.png",
    "side_profile.png",
    "closeup_head_lapel.png",
    "desktop_1440x900.png",
    "mobile_390x844.png",
]


# ---------------------------------------------------------------------------
# 1. GLB Structural & Proportion Inspection (glTF JSON + trimesh)
# ---------------------------------------------------------------------------
def parse_glb_json(glb_path: Path) -> dict[str, Any]:
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"GLB file too small ({len(raw)} bytes): {glb_path}")
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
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
    raise ValueError(f"No JSON chunk found in GLB: {glb_path}")


def compute_node_world_bounds(scene: trimesh.Scene, node_name: str) -> dict[str, Any] | None:
    if node_name not in scene.graph.nodes:
        return None
    # Collect all descendant geometry instances under node_name
    children_map: dict[str, list[str]] = {}
    for parent, child in scene.graph.transforms.edge_data.keys():
        children_map.setdefault(parent, []).append(child)

    stack = [node_name]
    visited: set[str] = set()
    mins: list[np.ndarray] = []
    maxs: list[np.ndarray] = []

    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for ch in children_map.get(cur, []):
            stack.append(ch)
        try:
            matrix, geom_name = scene.graph[cur]
        except Exception:
            continue
        if geom_name and geom_name in scene.geometry:
            geom = scene.geometry[geom_name]
            verts = np.asarray(geom.vertices)
            if verts.size == 0:
                continue
            homog = np.ones((len(verts), 4), dtype=np.float64)
            homog[:, :3] = verts
            world_v = (matrix @ homog.T).T[:, :3]
            mins.append(world_v.min(axis=0))
            maxs.append(world_v.max(axis=0))

    if not mins:
        return None
    bmin = np.min(np.vstack(mins), axis=0)
    bmax = np.max(np.vstack(maxs), axis=0)
    ext = bmax - bmin
    return {
        "min": [round(float(v), 4) for v in bmin],
        "max": [round(float(v), 4) for v in bmax],
        "extents": [round(float(v), 4) for v in ext],
    }


def inspect_glb(glb_path: Path, mode: str) -> dict[str, Any]:
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB not found: {glb_path}")

    file_size = glb_path.stat().st_size
    gltf = parse_glb_json(glb_path)

    nodes = gltf.get("nodes", [])
    node_names = [n.get("name", "") for n in nodes if n.get("name")]
    node_name_set = set(node_names)
    skins = gltf.get("skins", [])
    skinned_nodes = [n.get("name", f"node_{i}") for i, n in enumerate(nodes) if "skin" in n]
    bone_like_nodes = [
        n.get("name", "")
        for n in nodes
        if any(k in n.get("name", "").lower() for k in ("armature", "bone", "mixamorig", "spine", "neck"))
    ]

    # Inspect morph targets across meshes
    morph_targets_by_mesh: dict[str, list[str]] = {}
    meshes_json = gltf.get("meshes", [])
    mesh_node_map: dict[int, list[str]] = {}
    for n in nodes:
        if "mesh" in n:
            mesh_node_map.setdefault(n["mesh"], []).append(n.get("name", f"mesh_{n['mesh']}"))

    for idx, m in enumerate(meshes_json):
        m_extras_names = (m.get("extras") or {}).get("targetNames") or []
        names_found: list[str] = list(m_extras_names)
        for prim in m.get("primitives", []):
            p_names = (prim.get("extras") or {}).get("targetNames") or []
            for tn in p_names:
                if tn not in names_found:
                    names_found.append(tn)
            if prim.get("targets") and not names_found:
                names_found = [f"target_{ti}" for ti in range(len(prim["targets"]))]
        if names_found:
            labels = mesh_node_map.get(idx) or [m.get("name", f"mesh_{idx}")]
            for lbl in labels:
                morph_targets_by_mesh[lbl] = names_found

    # Load with trimesh for exact vertex, triangle, and world bounding-box geometry checks
    scene = trimesh.load(str(glb_path), force="scene")
    total_vertices = sum(int(len(g.vertices)) for g in scene.geometry.values())
    total_triangles = sum(int(len(g.faces)) for g in scene.geometry.values())

    head_face_bounds = compute_node_world_bounds(scene, "HeadFace")
    head_group_bounds = compute_node_world_bounds(scene, "HeadGroup")
    body_group_bounds = compute_node_world_bounds(scene, "BodyGroup")
    root_bounds = compute_node_world_bounds(scene, "MascotRoot")

    head_z_over_x = None
    if head_face_bounds and head_face_bounds["extents"][0] > 0:
        head_z_over_x = round(head_face_bounds["extents"][2] / head_face_bounds["extents"][0], 4)

    head_group_z_over_x = None
    if head_group_bounds and head_group_bounds["extents"][0] > 0:
        head_group_z_over_x = round(head_group_bounds["extents"][2] / head_group_bounds["extents"][0], 4)

    shoulder_to_head_ratio = None
    if body_group_bounds and head_face_bounds and head_face_bounds["extents"][0] > 0:
        shoulder_to_head_ratio = round(body_group_bounds["extents"][0] / head_face_bounds["extents"][0], 4)

    required_common = ["MascotRoot", "HeadGroup", "BodyGroup", "HeadFace", "HeadEars", "HeadNose"]
    required_after = ["HeadEyes", "HeadCornea", "HeadEyelids"]
    body_suit_nodes = sorted([n for n in node_names if n.startswith("BodySuit")])

    failures: list[str] = []
    if file_size > MAX_GLB_BYTES:
        failures.append(f"GLB size {file_size} exceeds 3.5 MB limit ({MAX_GLB_BYTES} bytes)")
    for req in required_common:
        if req not in node_name_set:
            failures.append(f"Missing required GLB node: {req}")
    if not body_suit_nodes:
        failures.append("No BodySuit* nodes found in GLB")

    if mode == "after":
        for req in required_after:
            if req not in node_name_set:
                failures.append(f"Missing required after-mode GLB node: {req}")
        if skins or skinned_nodes or bone_like_nodes:
            failures.append(
                f"Expected zero bones/armature in after-mode, found skins={len(skins)}, "
                f"skinned_nodes={skinned_nodes}, bone_like_nodes={bone_like_nodes}"
            )
        eyelid_morphs = morph_targets_by_mesh.get("HeadEyelids", [])
        if "Blink" not in eyelid_morphs:
            failures.append(f'Missing "Blink" morph target on HeadEyelids (found: {morph_targets_by_mesh})')
        if head_z_over_x is None or head_z_over_x < HEAD_ASPECT_MIN_AFTER:
            failures.append(
                f"HeadFace depth/width ratio Z/X={head_z_over_x} is below required >= {HEAD_ASPECT_MIN_AFTER}"
            )

    return {
        "glb_path": str(glb_path),
        "file_size_bytes": file_size,
        "file_size_mb": round(file_size / (1024 * 1024), 4),
        "mesh_count": len(meshes_json),
        "vertex_count": total_vertices,
        "triangle_count": total_triangles,
        "material_count": len(gltf.get("materials", [])),
        "texture_count": len(gltf.get("textures", [])),
        "extensions_used": gltf.get("extensionsUsed", []),
        "node_names": node_names,
        "body_suit_nodes": body_suit_nodes,
        "skin_count": len(skins),
        "skinned_nodes": skinned_nodes,
        "bone_like_nodes": bone_like_nodes,
        "morph_targets_by_mesh": morph_targets_by_mesh,
        "bounds": {
            "MascotRoot": root_bounds,
            "HeadGroup": head_group_bounds,
            "HeadFace": head_face_bounds,
            "BodyGroup": body_group_bounds,
        },
        "ratios": {
            "head_face_z_over_x": head_z_over_x,
            "head_group_z_over_x": head_group_z_over_x,
            "body_to_head_width": shoulder_to_head_ratio,
        },
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# 2. Virtual Three.js Turntable & PIL-Free Canvas Comparison HTML
# ---------------------------------------------------------------------------
TURNTABLE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Mascot Studio Turntable Inspector</title>
  <link rel="icon" href="data:," />
  <style>
    html, body {
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: radial-gradient(circle at 50% 34%, #1a2338 0%, #0b101d 68%, #060913 100%);
      color: #e2e8f0;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    canvas {
      display: block;
      width: 100vw;
      height: 100vh;
    }
    #hud {
      position: fixed;
      top: 12px;
      left: 12px;
      background: rgba(6, 9, 19, 0.78);
      border: 1px solid rgba(56, 189, 248, 0.38);
      border-radius: 8px;
      padding: 8px 12px;
      font-size: 12px;
      line-height: 1.4;
      pointer-events: none;
    }
  </style>
</head>
<body>
  <div id="hud">Initializing studio turntable...</div>
  <script type="module">
    import * as THREE from './js/libs/three.module.js';
    import { GLTFLoader } from './js/libs/GLTFLoader.js';

    const params = new URLSearchParams(window.location.search);
    const glbUrl = params.get('glb') || './assets/husky.glb';
    const mode = params.get('mode') || 'after';
    const hud = document.getElementById('hud');

    window.__WEBGL_ERRORS__ = [];
    window.__TURNTABLE_READY__ = false;
    window.__TURNTABLE_ERROR__ = null;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
      powerPreference: 'default',
    });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    document.body.appendChild(renderer.domElement);

    const gl = renderer.getContext();
    renderer.domElement.addEventListener('webglcontextcreationerror', (ev) => {
      window.__WEBGL_ERRORS__.push(ev.statusMessage || 'webglcontextcreationerror');
    });

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(32, window.innerWidth / window.innerHeight, 0.05, 100);

    // Procedural studio softbox environment (PMREMGenerator, zero external HDR fetch)
    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    pmremGenerator.compileEquirectangularShader();
    const envScene = new THREE.Scene();
    envScene.background = new THREE.Color(0x0b101d);

    const addSoftbox = (color, intensity, w, h, pos, lookAt) => {
      const mat = new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(intensity), side: THREE.DoubleSide });
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
      mesh.position.set(pos[0], pos[1], pos[2]);
      mesh.lookAt(lookAt[0], lookAt[1], lookAt[2]);
      envScene.add(mesh);
    };
    addSoftbox(0xffffff, 2.2, 8, 5, [0, 7, 1.5], [0, 0, 0]);
    addSoftbox(0xfff6eb, 2.0, 5, 6, [5, 2.5, 4.5], [0, 0, 0]);
    addSoftbox(0xd2e4ff, 1.2, 5, 6, [-5.5, 1.8, 3.5], [0, 0, 0]);
    addSoftbox(0xb8ebff, 0.95, 4, 5, [2.8, 2.5, -5.5], [0, 0, 0]);
    addSoftbox(0x2c374f, 0.78, 10, 10, [0, -6, 0], [0, 0, 0]);

    const envRT = pmremGenerator.fromScene(envScene, 0.04);
    scene.environment = envRT.texture;
    pmremGenerator.dispose();

    // 3-point + dual-rim studio lighting rig (synchronized 1:1 with js/bg-3d.js)
    const hemiLight = new THREE.HemisphereLight(0xf0f5ff, 0x3b4860, 0.62);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff7ee, 2.25);
    keyLight.position.set(2.6, 3.0, 4.2);
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xd2e4ff, 0.88);
    fillLight.position.set(-2.8, 0.6, 3.6);
    scene.add(fillLight);

    const chinBounceLight = new THREE.DirectionalLight(0xdbe6f6, 0.34);
    chinBounceLight.position.set(0.2, -2.4, 3.4);
    scene.add(chinBounceLight);

    const rimLight = new THREE.DirectionalLight(0xa6e4ff, 0.95);
    rimLight.position.set(2.0, 2.2, -4.2);
    scene.add(rimLight);

    const kickRimLight = new THREE.DirectionalLight(0xbcb8e6, 0.55);
    kickRimLight.position.set(-2.2, 1.4, -4.0);
    scene.add(kickRimLight);

    // Subtle studio turntable ring
    const ringGeo = new THREE.RingGeometry(0.88, 0.92, 64);
    ringGeo.rotateX(-Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.28,
      side: THREE.DoubleSide,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    scene.add(ring);

    let modelRoot = null;
    let modelSize = new THREE.Vector3(1, 1, 1);
    let headCenterY = 0.65;
    let headHeight = 0.5;
    let triCount = 0;
    let meshCount = 0;

    window.setTurntableView = (angleName) => {
      if (!modelRoot) return;
      const maxDim = Math.max(modelSize.x, modelSize.y, modelSize.z, 0.1);
      const dist = (modelSize.y * 1.18) / (2 * Math.tan(THREE.MathUtils.degToRad(16)));

      if (angleName === 'front') {
        camera.position.set(0, 0.04, dist);
        camera.lookAt(0, 0, 0);
      } else if (angleName === '3q_left') {
        const a = -THREE.MathUtils.degToRad(38);
        camera.position.set(Math.sin(a) * dist, 0.12, Math.cos(a) * dist);
        camera.lookAt(0, 0, 0);
      } else if (angleName === '3q_right') {
        const a = THREE.MathUtils.degToRad(38);
        camera.position.set(Math.sin(a) * dist, 0.12, Math.cos(a) * dist);
        camera.lookAt(0, 0, 0);
      } else if (angleName === 'side_profile') {
        camera.position.set(dist * 0.96, 0.05, 0);
        camera.lookAt(0, 0, 0);
      } else if (angleName === 'closeup_head_lapel') {
        const targetY = headCenterY - headHeight * 0.14;
        const closeDist = Math.max(headHeight * 2.55, 1.55);
        camera.position.set(closeDist * 0.22, targetY + 0.04, closeDist * 0.97);
        camera.lookAt(0, targetY, 0);
      }

      camera.updateProjectionMatrix();
      renderer.render(scene, camera);
      const err = gl ? gl.getError() : 0;
      if (err && err !== gl.NO_ERROR) {
        window.__WEBGL_ERRORS__.push(`gl.getError()=${err} on ${angleName}`);
      }
      hud.textContent = `[${mode.toUpperCase()}] ${angleName} | meshes=${meshCount} tris=${triCount}`;
      return angleName;
    };

    const loader = new GLTFLoader();
    loader.load(
      glbUrl,
      (gltf) => {
        modelRoot = gltf.scene;
        const box = new THREE.Box3().setFromObject(modelRoot);
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3());
        modelRoot.position.sub(center);
        modelSize.copy(size);
        ring.position.y = -size.y * 0.5 - 0.01;

        modelRoot.traverse((child) => {
          if (!child.isMesh) return;
          meshCount += 1;
          const geom = child.geometry;
          if (geom) {
            triCount += geom.index ? Math.round(geom.index.count / 3) : Math.round((geom.attributes?.position?.count || 0) / 3);
          }

          const mats = Array.isArray(child.material) ? child.material : [child.material];
          const isHighSpec = /HeadCornea|HeadEyes|BodySuitTie|BodySuitMetal/i.test(child.name);
          const isSatin = /HeadNose|BodySuitLapels|BodySuitShoes/i.test(child.name);
          mats.forEach((mat) => {
            if (!mat) return;
            ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'emissiveMap', 'aoMap'].forEach((slot) => {
              if (mat[slot]) {
                mat[slot].flipY = false;
                if (slot === 'map' || slot === 'emissiveMap') mat[slot].colorSpace = THREE.SRGBColorSpace;
                mat[slot].needsUpdate = true;
              }
            });
            if ('envMapIntensity' in mat) {
              mat.envMapIntensity = isHighSpec ? 1.0 : (isSatin ? 0.58 : 0.48);
            }
            if (/HeadCornea/i.test(child.name)) {
              mat.transparent = true;
              mat.depthWrite = false;
              child.renderOrder = 2;
            }
          });
        });

        scene.add(modelRoot);

        // Locate HeadGroup bounds after centering
        const headObj = modelRoot.getObjectByName('HeadGroup') || modelRoot.getObjectByName('HeadFace');
        if (headObj) {
          const hb = new THREE.Box3().setFromObject(headObj);
          const hc = hb.getCenter(new THREE.Vector3());
          const hs = hb.getSize(new THREE.Vector3());
          headCenterY = hc.y;
          headHeight = Math.max(hs.y, 0.35);
        } else {
          headCenterY = size.y * 0.28;
          headHeight = size.y * 0.30;
        }

        window.setTurntableView('front');
        window.__TURNTABLE_READY__ = true;
      },
      undefined,
      (err) => {
        window.__TURNTABLE_ERROR__ = String(err?.message || err);
        hud.textContent = 'GLB load error: ' + window.__TURNTABLE_ERROR__;
      }
    );
  </script>
</body>
</html>
"""

COMPARE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Before vs After Studio Comparison</title>
  <link rel="icon" href="data:," />
  <style>
    html, body { margin: 0; padding: 0; background: #060913; color: #f8fafc; font-family: system-ui, sans-serif; }
    canvas { display: block; }
  </style>
</head>
<body>
  <canvas id="compare-canvas"></canvas>
  <script>
    window.renderComparison = async (pairs) => {
      const canvas = document.getElementById('compare-canvas');
      const ctx = canvas.getContext('2d');

      const loadImage = (url) => new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = (e) => reject(new Error('Failed loading ' + url));
        img.src = url;
      });

      const loaded = [];
      for (const p of pairs) {
        const [beforeImg, afterImg] = await Promise.all([loadImage(p.beforeUrl), loadImage(p.afterUrl)]);
        loaded.push({ label: p.label, beforeImg, afterImg });
      }

      const padding = 28;
      const gap = 24;
      const headerH = 74;
      const rowLabelH = 38;
      const cellW = 760;

      const rowHeights = loaded.map(({ beforeImg, afterImg }) => {
        const h1 = Math.round(cellW * (beforeImg.height / beforeImg.width));
        const h2 = Math.round(cellW * (afterImg.height / afterImg.width));
        return Math.min(Math.max(h1, h2), 920);
      });

      const totalW = padding * 2 + cellW * 2 + gap;
      const totalH = padding * 2 + headerH + rowHeights.reduce((a, b) => a + b + rowLabelH + gap, 0);

      canvas.width = totalW;
      canvas.height = totalH;

      ctx.fillStyle = '#070b15';
      ctx.fillRect(0, 0, totalW, totalH);

      // Header bar
      ctx.fillStyle = '#e2e8f0';
      ctx.font = 'bold 28px system-ui, -apple-system, sans-serif';
      ctx.fillText('103_PU 3D Mascot Studio Upgrade — Before vs After', padding, padding + 32);

      ctx.fillStyle = '#94a3b8';
      ctx.font = '16px monospace';
      ctx.fillText('LEFT: BEFORE (Baseline)   |   RIGHT: AFTER (Upgraded)', padding, padding + 58);

      let curY = padding + headerH;
      for (let i = 0; i < loaded.length; i++) {
        const { label, beforeImg, afterImg } = loaded[i];
        const rowH = rowHeights[i];

        // Row label
        ctx.fillStyle = '#38bdf8';
        ctx.font = 'bold 18px monospace';
        ctx.fillText(label.toUpperCase(), padding, curY + 24);
        curY += rowLabelH;

        const drawCell = (img, x, y, w, h, badgeText, badgeBg) => {
          ctx.fillStyle = '#0b101d';
          ctx.fillRect(x, y, w, h);
          const scale = Math.min(w / img.width, h / img.height);
          const dw = img.width * scale;
          const dh = img.height * scale;
          const dx = x + (w - dw) / 2;
          const dy = y + (h - dh) / 2;
          ctx.drawImage(img, dx, dy, dw, dh);

          ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
          ctx.lineWidth = 2;
          ctx.strokeRect(x, y, w, h);

          ctx.fillStyle = badgeBg;
          ctx.fillRect(x + 12, y + 12, 92, 28);
          ctx.fillStyle = '#ffffff';
          ctx.font = 'bold 14px monospace';
          ctx.fillText(badgeText, x + 22, y + 31);
        };

        drawCell(beforeImg, padding, curY, cellW, rowH, 'BEFORE', 'rgba(239, 68, 68, 0.85)');
        drawCell(afterImg, padding + cellW + gap, curY, cellW, rowH, 'AFTER', 'rgba(16, 185, 129, 0.88)');

        curY += rowH + gap;
      }

      return canvas.toDataURL('image/png');
    };
  </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 3. Ephemeral HTTP Server
# ---------------------------------------------------------------------------
class InspectHTTPHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json",
        ".webp": "image/webp",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".svg": "image/svg+xml",
        ".webm": "video/webm",
        ".mp3": "audio/mpeg",
    }

    def __init__(
        self,
        *args: Any,
        glb_path: Path | None = None,
        compare_dirs: tuple[Path, Path] | None = None,
        **kwargs: Any,
    ) -> None:
        self._glb_path = glb_path
        self._compare_dirs = compare_dirs
        super().__init__(*args, **kwargs)

    def _send_bytes(self, code: int, content_type: str, data: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        clean_path = parsed.path

        if clean_path == "/__inspect_turntable__.html":
            self._send_bytes(200, "text/html; charset=utf-8", TURNTABLE_HTML.encode("utf-8"))
            return

        if clean_path == "/__inspect_compare__.html":
            self._send_bytes(200, "text/html; charset=utf-8", COMPARE_HTML.encode("utf-8"))
            return

        if clean_path == "/__inspect_glb__.glb" and self._glb_path and self._glb_path.exists():
            self._send_bytes(200, "model/gltf-binary", self._glb_path.read_bytes())
            return

        if clean_path.startswith("/__compare_img__/") and self._compare_dirs:
            parts = clean_path.split("/")
            if len(parts) == 4:
                side, fname = parts[2], parts[3]
                target_dir = self._compare_dirs[0] if side == "before" else self._compare_dirs[1]
                img_path = (target_dir / fname).resolve()
                if img_path.is_file() and img_path.parent == target_dir.resolve():
                    self._send_bytes(200, "image/png", img_path.read_bytes())
                    return
            self.send_error(404, "Comparison image not found")
            return

        super().do_GET()

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-request stderr spam; failures are tracked via Playwright.
        pass


class ThreadingInspectServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_ephemeral_server(
    glb_path: Path | None = None,
    compare_dirs: tuple[Path, Path] | None = None,
) -> tuple[ThreadingInspectServer, int]:
    handler = functools.partial(
        InspectHTTPHandler,
        directory=str(REPO_ROOT),
        glb_path=glb_path,
        compare_dirs=compare_dirs,
    )
    server = ThreadingInspectServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def launch_browser(pw: Any):
    return pw.chromium.launch(
        channel="chrome",
        headless=True,
        args=[
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
        ],
    )


# ---------------------------------------------------------------------------
# 4. Playwright Canvas Pixel Analysis (Zero PIL)
# ---------------------------------------------------------------------------
ANALYZE_PNG_B64_JS = """
async (pngB64) => {
  const img = new Image();
  await new Promise((resolve, reject) => {
    img.onload = resolve;
    img.onerror = reject;
    img.src = 'data:image/png;base64,' + pngB64;
  });
  const c = document.createElement('canvas');
  c.width = img.width;
  c.height = img.height;
  const ctx = c.getContext('2d');
  ctx.drawImage(img, 0, 0);
  const data = ctx.getImageData(0, 0, c.width, c.height).data;
  const n = c.width * c.height;
  let sum = 0, sumSq = 0, nonZeroAlpha = 0, nonBgPixels = 0;
  let topBorderOpaque = 0, bottomBorderOpaque = 0;

  // Sample background corner color from top-left pixel
  const bgR = data[0], bgG = data[1], bgB = data[2];

  for (let y = 0; y < c.height; y++) {
    for (let x = 0; x < c.width; x++) {
      const idx = (y * c.width + x) * 4;
      const r = data[idx], g = data[idx + 1], b = data[idx + 2], a = data[idx + 3];
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      sum += lum;
      sumSq += lum * lum;
      if (a > 10) nonZeroAlpha++;
      const diff = Math.abs(r - bgR) + Math.abs(g - bgG) + Math.abs(b - bgB);
      if (diff > 45) {
        nonBgPixels++;
        if (y < 2) topBorderOpaque++;
        if (y >= c.height - 2) bottomBorderOpaque++;
      }
    }
  }
  const mean = sum / Math.max(1, n);
  const variance = Math.max(0, sumSq / Math.max(1, n) - mean * mean);
  return {
    width: c.width,
    height: c.height,
    luminanceMean: Number(mean.toFixed(2)),
    luminanceStdDev: Number(Math.sqrt(variance).toFixed(2)),
    nonZeroAlphaRatio: Number((nonZeroAlpha / Math.max(1, n)).toFixed(4)),
    nonBgRatio: Number((nonBgPixels / Math.max(1, n)).toFixed(4)),
    topBorderClippedPixels: topBorderOpaque,
    bottomBorderClippedPixels: bottomBorderOpaque,
  };
}
"""

VTIME_BLINK_INIT_JS = """
(() => {
  window.__CAPTURED_WEBGL_ERRORS__ = [];
  window.addEventListener('webglcontextcreationerror', (e) => {
    window.__CAPTURED_WEBGL_ERRORS__.push(e.statusMessage || 'webglcontextcreationerror');
  });

  const realPerfNow = performance.now.bind(performance);
  const realDateNow = Date.now.bind(Date);
  const realSetTimeout = window.setTimeout.bind(window);
  const realClearTimeout = window.clearTimeout.bind(window);
  const realRAF = window.requestAnimationFrame.bind(window);
  const realCAF = window.cancelAnimationFrame.bind(window);

  let vEnabled = false;
  let vNow = 0;
  let realOffset = 0;
  let nextTimerId = 100000;
  const timers = new Map();

  const now = () => vEnabled ? vNow : realPerfNow();
  window.performance.now = now;
  Date.now = () => Math.floor(realOffset + now());

  window.setTimeout = (fn, delay = 0, ...args) => {
    const d = Math.max(0, Number(delay) || 0);
    if (!vEnabled) {
      const id = realSetTimeout((...a) => {
        timers.delete(id);
        fn(...a);
      }, delay, ...args);
      if (d >= 2500) {
        timers.set(id, { due: realPerfNow() + d, delay: d, fn, args, isMirrored: true });
      }
      return id;
    }
    const id = ++nextTimerId;
    timers.set(id, { due: vNow + d, delay: d, fn, args, isMirrored: false });
    return id;
  };

  window.clearTimeout = (id) => {
    timers.delete(id);
    realClearTimeout(id);
  };

  const flushDueTimers = () => {
    let safety = 0;
    while (safety++ < 200) {
      let earliestId = null;
      let earliestDue = Infinity;
      for (const [id, entry] of timers.entries()) {
        if (entry.due <= vNow && entry.due < earliestDue) {
          earliestDue = entry.due;
          earliestId = id;
        }
      }
      if (earliestId === null) break;
      const entry = timers.get(earliestId);
      timers.delete(earliestId);
      try {
        if (typeof entry.fn === 'function') entry.fn(...entry.args);
      } catch (e) { console.error(e); }
    }
  };

  const origGetContext = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function(type, attrs) {
    if (this && this.id === 'bg-3d-canvas' && typeof type === 'string' && type.toLowerCase().includes('webgl')) {
      return origGetContext.call(this, type, Object.assign({}, attrs || {}, { preserveDrawingBuffer: true }));
    }
    return origGetContext.call(this, type, attrs);
  };

  let rafQueue = [];
  let nextRafId = 1;
  window.requestAnimationFrame = (cb) => {
    const id = ++nextRafId;
    if (!vEnabled) {
      return realRAF((ts) => {
        if (vEnabled) {
          rafQueue.push({ id, cb });
          return;
        }
        cb(ts);
      });
    }
    rafQueue.push({ id, cb });
    return id;
  };
  window.cancelAnimationFrame = (id) => {
    rafQueue = rafQueue.filter((item) => item.id !== id);
    realCAF(id);
  };

  window.__VTIME__ = {
    enable: () => {
      if (vEnabled) return;
      vNow = realPerfNow();
      realOffset = realDateNow() - vNow;
      vEnabled = true;
      for (const [id, entry] of timers.entries()) {
        if (entry.isMirrored) {
          realClearTimeout(id);
          entry.isMirrored = false;
        }
      }
    },
    step: (dtMs) => {
      vNow += dtMs;
      flushDueTimers();
      const batch = rafQueue.slice();
      rafQueue = [];
      for (const item of batch) {
        item.cb(vNow);
      }
    },
    waitForRaf: () => new Promise((resolve) => {
      const check = () => {
        if (rafQueue.length > 0) resolve(rafQueue.length);
        else realSetTimeout(check, 15);
      };
      check();
    }),
    nextFutureBlinkDue: (minAheadMs = 250) => {
      let best = null;
      for (const entry of timers.values()) {
        const src = typeof entry.fn === 'function' ? String(entry.fn) : '';
        if (src.includes('blinkAnimActive') && entry.due > vNow + minAheadMs) {
          if (best === null || entry.due < best) best = entry.due;
        }
      }
      return best;
    },
    now: () => vNow,
    yieldReal: () => new Promise((resolve) => realSetTimeout(resolve, 0)),
  };
})();
"""

WATCH_BLINK_VTIME_JS = """
async () => {
  const webglCanvas = document.getElementById('bg-3d-canvas');
  if (!webglCanvas) {
    return { framesSampled: 0, bestIndex: 0, maxDelta: 0, peakDataUrl: null, error: 'missing #bg-3d-canvas' };
  }

  window.__VTIME__.enable();
  await window.__VTIME__.waitForRaf();

  let due = null;
  for (let w = 0; w < 25; w++) {
    due = window.__VTIME__.nextFutureBlinkDue(250);
    if (due !== null) break;
    window.__VTIME__.step(250);
    await window.__VTIME__.yieldReal();
  }
  if (due === null) {
    return { framesSampled: 0, bestIndex: 0, maxDelta: 0, peakDataUrl: null, error: 'no future blink timer found' };
  }

  // Advance in coarse chunks until 135ms before the scheduled blink fires
  for (let c = 0; c < 30; c++) {
    const rem = due - window.__VTIME__.now();
    if (rem <= 150) break;
    window.__VTIME__.step(Math.min(350, rem - 135));
    await window.__VTIME__.yieldReal();
  }

  const W = 64;
  const H = 40;
  const off = document.createElement('canvas');
  off.width = W;
  off.height = H;
  const ctx = off.getContext('2d', { willReadFrequently: true });

  const cw = webglCanvas.width || webglCanvas.clientWidth || 470;
  const ch = webglCanvas.height || webglCanvas.clientHeight || 618;
  const sx = Math.floor(cw * 0.42);
  const sy = Math.floor(ch * 0.19);
  const sw = Math.max(8, Math.floor(cw * 0.16));
  const sh = Math.max(8, Math.floor(ch * 0.12));

  const sampleEyeRoi = () => {
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(webglCanvas, sx, sy, sw, sh, 0, 0, W, H);
    return ctx.getImageData(0, 0, W, H).data;
  };

  const minShiftDelta = (a, b) => {
    let best = Infinity;
    const marginY = 6;
    for (let dy = -marginY; dy <= marginY; dy++) {
      let diffSum = 0;
      let count = 0;
      for (let y = marginY; y < H - marginY; y++) {
        const ry = y + dy;
        for (let x = 0; x < W; x++) {
          const ia = (y * W + x) * 4;
          const ib = (ry * W + x) * 4;
          diffSum += Math.abs(a[ia] - b[ib]) + Math.abs(a[ia + 1] - b[ib + 1]) + Math.abs(a[ia + 2] - b[ib + 2]);
          count++;
        }
      }
      const mean = diffSum / Math.max(1, count);
      if (mean < best) best = mean;
    }
    return best;
  };

  let openRef = null;
  let framesSampled = 0;
  let peakDelta = 0;
  let bestIndex = 0;
  let peakDataUrl = null;

  // Sample 11 fine 35ms frames across [due - 135ms .. due + 250ms]
  for (let i = 0; i < 11; i++) {
    window.__VTIME__.step(35);
    const dtFromDue = window.__VTIME__.now() - due;
    const curData = sampleEyeRoi();
    framesSampled += 1;
    // Capture open-eye reference immediately before blink fires (dtFromDue <= 0)
    if (dtFromDue <= 0) {
      openRef = curData;
    } else if (openRef && dtFromDue >= 55 && dtFromDue <= 155) {
      // Evaluate peak strictly inside the 70ms->140ms closed-eyelid hold window
      const delta = minShiftDelta(curData, openRef);
      if (delta >= peakDelta) {
        peakDelta = delta;
        bestIndex = framesSampled - 1;
        peakDataUrl = webglCanvas.toDataURL('image/png');
      }
    }
    await window.__VTIME__.yieldReal();
  }

  return {
    framesSampled,
    bestIndex,
    maxDelta: Number(peakDelta.toFixed(2)),
    baselineNoiseMax: 0,
    peakDataUrl,
    error: null,
  };
}
"""


# ---------------------------------------------------------------------------
# 5. Turntable & Live Browser Runners
# ---------------------------------------------------------------------------
def run_turntable_captures(
    browser: Any,
    base_url: str,
    out_dir: Path,
    mode: str,
) -> dict[str, Any]:
    context = browser.new_context(viewport={"width": 1200, "height": 900}, device_scale_factor=1)
    page = context.new_page()

    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []

    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    page.on(
        "response",
        lambda res: failed_requests.append(f"{res.status} {res.url}")
        if res.status >= 400
        else None,
    )

    page.goto(f"{base_url}/__inspect_turntable__.html?glb=/__inspect_glb__.glb&mode={mode}")
    page.wait_for_function("() => window.__TURNTABLE_READY__ === true || window.__TURNTABLE_ERROR__ !== null", timeout=30000)

    load_err = page.evaluate("() => window.__TURNTABLE_ERROR__")
    if load_err:
        context.close()
        raise RuntimeError(f"Turntable GLB load failed: {load_err}")

    captures: dict[str, str] = {}
    for angle in TURNTABLE_ANGLES:
        page.evaluate("(a) => window.setTurntableView(a)", angle)
        page.wait_for_timeout(120)
        png_path = out_dir / f"{angle}.png"
        page.screenshot(path=str(png_path), type="png", timeout=90000)
        captures[angle] = str(png_path)

    webgl_errors = page.evaluate("() => window.__WEBGL_ERRORS__ || []")
    context.close()

    return {
        "captures": captures,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "webgl_errors": webgl_errors,
        "failed_requests": failed_requests,
    }


def run_live_viewport_check(
    browser: Any,
    base_url: str,
    out_dir: Path,
    viewport: tuple[int, int],
    screenshot_name: str,
    mode: str,
    capture_blink: bool = False,
) -> dict[str, Any]:
    w, h = viewport
    is_mobile = w <= 600
    context = browser.new_context(
        viewport={"width": w, "height": h},
        device_scale_factor=1,
        has_touch=is_mobile,
        is_mobile=is_mobile,
    )
    page = context.new_page()

    # Hook WebGL errors without modifying product files
    page.add_init_script(
        """
        window.__CAPTURED_WEBGL_ERRORS__ = [];
        window.addEventListener('webglcontextcreationerror', (e) => {
          window.__CAPTURED_WEBGL_ERRORS__.push(e.statusMessage || 'webglcontextcreationerror');
        });
        """
    )

    console_errors: list[str] = []
    page_errors: list[str] = []
    responses: list[dict[str, Any]] = []
    request_failures: list[str] = []

    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    page.on("requestfailed", lambda req: request_failures.append(f"{req.url}: {req.failure}"))
    page.on(
        "response",
        lambda res: responses.append({"url": res.url, "status": res.status}),
    )

    page.goto(f"{base_url}/", timeout=45000)
    page.wait_for_function(
        "() => document.body.classList.contains('loaded') && Boolean(document.querySelector('#bg-3d-canvas.is-ready'))",
        timeout=45000,
    )
    # Wait for entrance scale-in animation (~1.2s)
    page.wait_for_timeout(1250)

    screenshot_path = out_dir / screenshot_name
    page.screenshot(path=str(screenshot_path), type="png", timeout=90000)

    # Isolate #bg-3d-canvas against solid #000000 after capturing the full live screenshot
    # so pixel variance & vertical edge-clipping measure the WebGL mascot rather than CSS aurora/video.
    page.evaluate(
        """() => {
          document.querySelectorAll('.bg-video, .bg-aurora, #bg-ambient-canvas, .bg-overlay, .bg-gradient, .bg-particles, .bg-text-effect, #mascot-speech-bubble')
            .forEach((el) => { el.style.visibility = 'hidden'; });
          const stage = document.getElementById('mascot-stage');
          if (stage) {
            stage.style.background = '#000000';
            stage.style.zIndex = '9999';
          }
          document.documentElement.style.background = '#000000';
          document.body.style.background = '#000000';
        }"""
    )
    page.wait_for_timeout(100)

    # Element screenshot of #bg-3d-canvas for variance & edge-clipping analysis
    canvas_loc = page.locator("#bg-3d-canvas")
    canvas_bytes = canvas_loc.screenshot(type="png", timeout=90000)
    canvas_b64 = base64.b64encode(canvas_bytes).decode("ascii")
    pixel_stats = page.evaluate(ANALYZE_PNG_B64_JS, canvas_b64)

    # Restore background layers for any subsequent live blink capture
    page.evaluate(
        """() => {
          document.querySelectorAll('.bg-video, .bg-aurora, #bg-ambient-canvas, .bg-overlay, .bg-gradient, .bg-particles, .bg-text-effect, #mascot-speech-bubble')
            .forEach((el) => { el.style.visibility = ''; });
          const stage = document.getElementById('mascot-stage');
          if (stage) {
            stage.style.background = '';
            stage.style.zIndex = '';
          }
          document.documentElement.style.background = '';
          document.body.style.background = '';
        }"""
    )

    # Check DOM / screen-space clearance (and make speech bubble visible briefly to test overlap)
    dom_bounds = page.evaluate(
        """() => {
          const canvas = document.getElementById('bg-3d-canvas');
          const stage = document.getElementById('mascot-stage');
          const bubble = document.getElementById('mascot-speech-bubble');
          if (typeof window.triggerMascotSpeech === 'function') {
            window.triggerMascotSpeech('Ready to lock in!');
          }
          const cRect = canvas ? canvas.getBoundingClientRect().toJSON() : null;
          const sRect = stage ? stage.getBoundingClientRect().toJSON() : null;
          const bRect = bubble ? bubble.getBoundingClientRect().toJSON() : null;
          const bStyle = bubble ? window.getComputedStyle(bubble) : null;
          const overlapY = (sRect && bRect)
            ? Math.max(0, Math.min(sRect.bottom, bRect.bottom) - Math.max(sRect.top, bRect.top))
            : 0;
          const overlapX = (sRect && bRect)
            ? Math.max(0, Math.min(sRect.right, bRect.right) - Math.max(sRect.left, bRect.left))
            : 0;
          return {
            canvasRect: cRect,
            stageRect: sRect,
            bubbleRect: bRect,
            bubbleOpacity: bStyle ? bStyle.opacity : null,
            bubbleHiddenAttr: bubble ? bubble.getAttribute('aria-hidden') : null,
            bubbleStageOverlapArea: Number((overlapX * overlapY).toFixed(2)),
          };
        }"""
    )

    blink_capture_info: dict[str, Any] | None = None
    webgl_errors = page.evaluate("() => window.__CAPTURED_WEBGL_ERRORS__ || []")
    context.close()

    if capture_blink and mode == "after":
        blink_ctx = browser.new_context(
            viewport={"width": w, "height": h},
            device_scale_factor=1,
            has_touch=is_mobile,
            is_mobile=is_mobile,
        )
        blink_page = blink_ctx.new_page()
        blink_page.add_init_script(VTIME_BLINK_INIT_JS)
        blink_page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        blink_page.on("pageerror", lambda exc: page_errors.append(str(exc)))
        blink_page.goto(f"{base_url}/", timeout=45000)
        blink_page.wait_for_function(
            "() => document.body.classList.contains('loaded') && Boolean(document.querySelector('#bg-3d-canvas.is-ready'))",
            timeout=45000,
        )
        blink_page.mouse.move(720, 450)
        blink_page.evaluate("() => window.dispatchEvent(new Event('scroll'))")
        blink_page.wait_for_timeout(1250)

        res_blink = blink_page.evaluate(WATCH_BLINK_VTIME_JS)
        frames_sampled = int(res_blink.get("framesSampled", 0))
        max_delta = float(res_blink.get("maxDelta", 0.0))
        peak_data_url = res_blink.get("peakDataUrl")
        blink_path = out_dir / "live_blink_closed.png"

        if peak_data_url:
            blink_page.evaluate(
                """(dataUrl) => {
                  const canvas = document.getElementById('bg-3d-canvas');
                  if (!canvas || !canvas.parentElement) return;
                  const img = document.createElement('img');
                  img.id = '__inspect_blink_overlay__';
                  img.src = dataUrl;
                  img.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block;z-index:2;pointer-events:none;';
                  canvas.style.visibility = 'hidden';
                  canvas.parentElement.appendChild(img);
                }""",
                peak_data_url,
            )
            blink_page.wait_for_timeout(60)
            blink_page.screenshot(path=str(blink_path), type="png", timeout=90000)
        else:
            blink_page.screenshot(path=str(blink_path), type="png", timeout=90000)

        blink_webgl_errs = blink_page.evaluate("() => window.__CAPTURED_WEBGL_ERRORS__ || []")
        webgl_errors.extend(blink_webgl_errs)
        blink_ctx.close()

        blink_capture_info = {
            "path": str(blink_path),
            "frames_sampled": frames_sampled,
            "best_index": int(res_blink.get("bestIndex", 0)),
            "eye_band_mean_delta": max_delta,
            "baseline_noise_max": res_blink.get("baselineNoiseMax", 0),
        }

    local_bad_http = [
        r for r in responses
        if r["url"].startswith(base_url) and r["status"] not in (200, 206, 304)
    ]
    external_bad_http = [
        r for r in responses
        if not r["url"].startswith(base_url) and not r["url"].startswith("blob:") and r["status"] >= 400
    ]

    failures: list[str] = []
    if console_errors:
        failures.append(f"Console errors ({len(console_errors)}): {console_errors}")
    if page_errors:
        failures.append(f"Uncaught pageerrors ({len(page_errors)}): {page_errors}")
    if webgl_errors:
        failures.append(f"WebGL errors: {webgl_errors}")
    if local_bad_http:
        failures.append(f"Bad local HTTP responses: {local_bad_http}")
    if pixel_stats["luminanceStdDev"] <= 1.0 or pixel_stats["nonBgRatio"] <= 0.01:
        failures.append(f"Canvas appears blank or flat: {pixel_stats}")

    if mode == "after":
        if pixel_stats["topBorderClippedPixels"] > 12 or pixel_stats["bottomBorderClippedPixels"] > 12:
            failures.append(
                f"Mascot touches/clips canvas vertical edges: top={pixel_stats['topBorderClippedPixels']}, "
                f"bottom={pixel_stats['bottomBorderClippedPixels']}"
            )
        if is_mobile and dom_bounds["bubbleStageOverlapArea"] > 0:
            failures.append(
                f"Mobile speech bubble overlaps #mascot-stage (area={dom_bounds['bubbleStageOverlapArea']})"
            )
        if capture_blink:
            if not blink_capture_info or blink_capture_info["frames_sampled"] < 10:
                failures.append(
                    f"Insufficient blink burst frames sampled: {blink_capture_info}"
                )
            elif blink_capture_info["eye_band_mean_delta"] < 3.0:
                failures.append(
                    f"No morph blink detected (eye_band_mean_delta={blink_capture_info['eye_band_mean_delta']} < 3.0)"
                )

    return {
        "viewport": f"{w}x{h}",
        "screenshot": str(screenshot_path),
        "http_total_requests": len(responses),
        "local_bad_http": local_bad_http,
        "external_bad_http": external_bad_http,
        "request_failures": [f for f in request_failures if base_url in f],
        "console_errors": console_errors,
        "page_errors": page_errors,
        "webgl_errors": webgl_errors,
        "pixel_stats": pixel_stats,
        "dom_bounds": dom_bounds,
        "blink_capture": blink_capture_info,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# 6. PIL-Free Comparison Stitching via Playwright HTML <canvas>
# ---------------------------------------------------------------------------
def run_compare(before_dir: Path, after_dir: Path, out_png: Path) -> Path:
    if not before_dir.is_dir():
        raise FileNotFoundError(f"Before directory not found: {before_dir}")
    if not after_dir.is_dir():
        raise FileNotFoundError(f"After directory not found: {after_dir}")

    pairs: list[dict[str, str]] = []
    for fname in COMPARE_ORDER:
        if (before_dir / fname).is_file() and (after_dir / fname).is_file():
            pairs.append(
                {
                    "label": fname.replace(".png", "").replace("_", " "),
                    "beforeUrl": f"/__compare_img__/before/{fname}",
                    "afterUrl": f"/__compare_img__/after/{fname}",
                }
            )
    if not pairs:
        raise RuntimeError(f"No matching PNG pairs found between {before_dir} and {after_dir}")

    server, port = start_ephemeral_server(compare_dirs=(before_dir, after_dir))
    base_url = f"http://127.0.0.1:{port}"
    try:
        with sync_playwright() as pw:
            browser = launch_browser(pw)
            context = browser.new_context(viewport={"width": 1600, "height": 1000})
            page = context.new_page()
            page.goto(f"{base_url}/__inspect_compare__.html")
            data_url: str = page.evaluate("(p) => window.renderComparison(p)", pairs)
            context.close()
            browser.close()
    finally:
        server.shutdown()
        server.server_close()

    prefix = "data:image/png;base64,"
    if not data_url.startswith(prefix):
        raise RuntimeError("Comparison canvas did not return PNG data URL")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(base64.b64decode(data_url[len(prefix) :]))
    print(f"[compare] Saved {len(pairs)}-row comparison PNG to {out_png}")
    return out_png


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Landing-Bio 3D Mascot Inspector & Capture Harness")
    parser.add_argument("--mode", choices=["before", "after"], default="after")
    parser.add_argument("--glb", type=Path, default=DEFAULT_GLB)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--compare",
        nargs=3,
        metavar=("BEFORE_DIR", "AFTER_DIR", "OUT_PNG"),
        help="Stitch Before vs After PNGs side-by-side without PIL and exit.",
    )
    parser.add_argument("--no-auto-compare", action="store_true", help="Skip automatic before/after stitch in after mode.")
    args = parser.parse_args()

    if args.compare:
        before_dir, after_dir, out_png = (Path(p) for p in args.compare)
        run_compare(before_dir, after_dir, out_png)
        return 0

    glb_path = args.glb.resolve()
    out_dir = (args.out_dir or (REPO_ROOT / "docs" / "renders" / args.mode)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[inspect] Mode={args.mode} | GLB={glb_path} | Out={out_dir}")
    glb_report = inspect_glb(glb_path, args.mode)

    server, port = start_ephemeral_server(glb_path=glb_path)
    base_url = f"http://127.0.0.1:{port}"
    try:
        with sync_playwright() as pw:
            browser = launch_browser(pw)
            turntable_report = run_turntable_captures(browser, base_url, out_dir, args.mode)
            desktop_report = run_live_viewport_check(
                browser,
                base_url,
                out_dir,
                (1440, 900),
                "desktop_1440x900.png",
                args.mode,
                capture_blink=(args.mode == "after"),
            )
            mobile_report = run_live_viewport_check(
                browser,
                base_url,
                out_dir,
                (390, 844),
                "mobile_390x844.png",
                args.mode,
                capture_blink=False,
            )
            browser.close()
    finally:
        server.shutdown()
        server.server_close()

    all_failures: list[str] = []
    all_failures.extend(glb_report["failures"])
    if turntable_report["console_errors"] or turntable_report["page_errors"] or turntable_report["webgl_errors"]:
        all_failures.append(f"Turntable runtime errors: {turntable_report}")
    all_failures.extend(desktop_report["failures"])
    all_failures.extend(mobile_report["failures"])

    full_report = {
        "mode": args.mode,
        "glb": glb_report,
        "turntable": turntable_report,
        "live_desktop": desktop_report,
        "live_mobile": mobile_report,
        "passed": len(all_failures) == 0,
        "failures": all_failures,
    }
    report_path = out_dir / "inspect_report.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    # Auto-stitch comparison in after mode if before renders exist
    before_default = REPO_ROOT / "docs" / "renders" / "before"
    if args.mode == "after" and not args.no_auto_compare and before_default.is_dir():
        try:
            run_compare(before_default, out_dir, out_dir / "before_vs_after_comparison.png")
        except Exception as exc:
            print(f"[compare] Warning: auto-compare skipped ({exc})")

    print(
        f"[inspect] GLB size={glb_report['file_size_mb']}MB | "
        f"verts={glb_report['vertex_count']} | tris={glb_report['triangle_count']} | "
        f"Head Z/X={glb_report['ratios']['head_face_z_over_x']}"
    )
    print(f"[inspect] Report written: {report_path}")

    if all_failures:
        print("[inspect] FAILURES:", file=sys.stderr)
        for item in all_failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print("[inspect] ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
