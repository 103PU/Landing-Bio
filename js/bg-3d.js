// ==========================================================================
// 103_PU BIO — 3D MASCOT INTEGRATION ENGINE (Three.js WebGL)
// Supports GLB models: stage-bound frustum framing, ResizeObserver scaling,
// delta-normalized physics, cursor tracking, mobile gyro,
// procedural emotes (Dance, Peek, Idle Look, 360 Spin + Confetti),
// smooth GPU shader blink, and WebGL context recovery.
// ==========================================================================

import * as THREE from './libs/three.module.js';
import { GLTFLoader } from './libs/GLTFLoader.js';

(async function init3DMascotEngine() {
    const canvas = document.getElementById('bg-3d-canvas');
    if (!canvas) return;
    const stageEl = document.getElementById('mascot-stage') || canvas.parentElement || document.body;

    const yieldToMain = () => new Promise((resolve) => setTimeout(resolve, 0));

    const motionQuery = typeof window.matchMedia === 'function'
        ? window.matchMedia('(prefers-reduced-motion: reduce)')
        : null;
    let isReducedMotion = motionQuery ? motionQuery.matches : false;
    let isVisible = !document.hidden;

    const hoverMediaQuery = typeof window.matchMedia === 'function'
        ? window.matchMedia('(hover: hover)')
        : null;
    let canHoverDesktop = hoverMediaQuery ? hoverMediaQuery.matches : false;
    if (hoverMediaQuery) {
        const handleHoverChange = (e) => {
            canHoverDesktop = e.matches;
            if (!canHoverDesktop) document.body.style.cursor = '';
        };
        if (typeof hoverMediaQuery.addEventListener === 'function') {
            hoverMediaQuery.addEventListener('change', handleHoverChange);
        } else if (typeof hoverMediaQuery.addListener === 'function') {
            hoverMediaQuery.addListener(handleHoverChange);
        }
    }
    let lastCursorCheck = 0;

    const clock = new THREE.Clock();
    const damp = (cur, tgt, lambda, dt) => cur + (tgt - cur) * (1 - Math.exp(-lambda * dt));

    const getStageSize = () => {
        const w = Math.max(1, stageEl.clientWidth || canvas.clientWidth || window.innerWidth);
        const h = Math.max(1, stageEl.clientHeight || canvas.clientHeight || window.innerHeight);
        return { w, h };
    };

    // --- 1. SCENE, CAMERA, RENDERER (CHUNKED / YIELDING INIT) ---
    const scene = new THREE.Scene();

    // Portrait focal length (32 deg FOV) prevents wide-angle fisheye distortion on the 3D face
    const FOV_DEG = 32;
    const FOV_RAD = THREE.MathUtils.degToRad(FOV_DEG);
    const initialSize = getStageSize();
    const isCompactViewport = () => window.innerWidth < 1180;
    const camera = new THREE.PerspectiveCamera(
        FOV_DEG,
        initialSize.w / initialSize.h,
        0.1,
        100
    );

    const getCameraZ = () => (isCompactViewport() ? 4.85 : 4.55);

    const updateCameraPosition = () => {
        camera.position.set(0, 0.0, getCameraZ());
    };
    updateCameraPosition();

    const renderer = new THREE.WebGLRenderer({
        canvas,
        alpha: true,
        antialias: !isCompactViewport(),
        powerPreference: 'default',
        precision: 'highp'
    });
    renderer.setSize(initialSize.w, initialSize.h);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isCompactViewport() ? 1.5 : 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;

    await yieldToMain();

    const getMaxAnisotropy = () => {
        const hwMax = (renderer.capabilities && typeof renderer.capabilities.getMaxAnisotropy === 'function')
            ? renderer.capabilities.getMaxAnisotropy()
            : 1;
        return Math.min(isCompactViewport() ? 2 : 4, hwMax);
    };

    const configureSmoothTexture = (tex, isSrgb = false) => {
        if (!tex) return;
        if (isSrgb) tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = getMaxAnisotropy();
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.generateMipmaps = true;
        tex.needsUpdate = true;
    };

    // --- 2. STUDIO PMREM ENVIRONMENT & 3-POINT + DUAL-RIM LIGHTING ---
    // Lightweight offline studio softbox cubemap (no external .hdr fetch; calibrated for r160)
    const buildStudioEnvironment = () => {
        const pmremGenerator = new THREE.PMREMGenerator(renderer);
        const envScene = new THREE.Scene();
        envScene.background = new THREE.Color(0x0b101d);

        const tempDisposables = [];
        const addSoftboxCard = (colorHex, intensity, w, h, pos, lookAt) => {
            const geo = new THREE.PlaneGeometry(w, h);
            const mat = new THREE.MeshBasicMaterial({
                color: new THREE.Color(colorHex).multiplyScalar(intensity),
                side: THREE.DoubleSide
            });
            const mesh = new THREE.Mesh(geo, mat);
            mesh.position.set(pos[0], pos[1], pos[2]);
            mesh.lookAt(lookAt[0], lookAt[1], lookAt[2]);
            envScene.add(mesh);
            tempDisposables.push(geo, mat);
        };

        // Overhead softbox, warm key card, cool fill card, subtle cool-ice rim card, soft studio floor bounce
        addSoftboxCard(0xffffff, 2.2, 8, 5, [0, 7, 1.5], [0, 0, 0]);
        addSoftboxCard(0xfff6eb, 2.0, 5, 6, [5, 2.5, 4.5], [0, 0, 0]);
        addSoftboxCard(0xd2e4ff, 1.2, 5, 6, [-5.5, 1.8, 3.5], [0, 0, 0]);
        addSoftboxCard(0xb8ebff, 0.95, 4, 5, [2.8, 2.5, -5.5], [0, 0, 0]);
        addSoftboxCard(0x2c374f, 0.78, 10, 10, [0, -6, 0], [0, 0, 0]);

        const envRT = pmremGenerator.fromScene(envScene, 0.04);
        scene.environment = envRT.texture;

        for (let i = 0; i < tempDisposables.length; i++) {
            tempDisposables[i].dispose();
        }
        pmremGenerator.dispose();
    };
    buildStudioEnvironment();

    const hemiLight = new THREE.HemisphereLight(0xf0f5ff, 0x3b4860, 0.62);
    hemiLight.position.set(0, 4, 1.8);
    scene.add(hemiLight);

    // Key Light: Warm-Neutral Portrait Key (~2.6:1 key-to-fill ratio to carve planes cleanly)
    const keyLight = new THREE.DirectionalLight(0xfff7ee, 2.25);
    keyLight.position.set(2.6, 3.0, 4.2);
    scene.add(keyLight);

    // Cool Fill Light (lifts shadow detail & chin underside without flattening facial/lapel planes)
    const fillLight = new THREE.DirectionalLight(0xd2e4ff, 0.88);
    fillLight.position.set(-2.8, 0.6, 3.6);
    scene.add(fillLight);

    // Subtle Portrait Silver Reflector Bounce (softens under-chin & lapel roll shadows like studio photography)
    const chinBounceLight = new THREE.DirectionalLight(0xdbe6f6, 0.34);
    chinBounceLight.position.set(0.2, -2.4, 3.4);
    scene.add(chinBounceLight);

    // Rim Light 1: Subtle Studio Cool-Ice Back Rim (separates dark tailored suit & ears without neon leather glare)
    const rimLight = new THREE.DirectionalLight(0xa6e4ff, 0.95);
    rimLight.position.set(2.0, 2.2, -4.2);
    scene.add(rimLight);

    let kickRimLight = null;
    let cursorLight = null;
    if (!isCompactViewport()) {
        // Rim Light 2: Soft Lavender-Slate Back Rim
        kickRimLight = new THREE.DirectionalLight(0xbcb8e6, 0.55);
        kickRimLight.position.set(-2.2, 1.4, -4.0);
        scene.add(kickRimLight);

        // Subtle interactive cursor follow light
        cursorLight = new THREE.PointLight(0xffffff, 0.45, 7.5, 2);
        cursorLight.position.set(0, 0.15, 2.9);
        scene.add(cursorLight);
    }

    // --- 3. MASCOT CONTAINER ---
    const mascotGroup = new THREE.Group();
    scene.add(mascotGroup);

    let targetScale = 1.0;
    let currentScale = 0.75;
    mascotGroup.scale.setScalar(currentScale);

    // --- 4. FLOATING CYBER EMBER PARTICLES (STRICTLY REAR HALO — NEVER OCCLUDES MASCOT FACE/SUIT) ---
    const particleCount = isCompactViewport() ? 48 : 110;
    const particleGeo = new THREE.BufferGeometry();
    const particlePos = new Float32Array(particleCount * 3);
    const particleColors = new Float32Array(particleCount * 3);

    const cCyan = new THREE.Color(0x00f5ff);
    const cPurple = new THREE.Color(0xa855f7);
    const cWhite = new THREE.Color(0xffffff);

    for (let i = 0; i < particleCount; i++) {
        // Place particles in a soft backdrop halo behind the mascot (z in [-2.7, -0.85])
        // strictly inside the stage frustum (accounting for rotation.z and ±0.17 drift)
        // so glowing orbs frame the silhouette without overlapping the Husky or clipping borders.
        const angle = Math.random() * Math.PI * 2;
        const radius = 0.66 + Math.random() * 0.60;
        const xPos = Math.cos(angle) * radius * 0.82;
        const yPos = Math.sin(angle) * radius * 0.88;
        const zPos = -0.85 - Math.random() * 1.85;

        particlePos[i * 3] = xPos;
        particlePos[i * 3 + 1] = yPos;
        particlePos[i * 3 + 2] = zPos;

        const randC = Math.random();
        const col = randC < 0.45 ? cCyan : randC < 0.8 ? cPurple : cWhite;
        particleColors[i * 3] = col.r;
        particleColors[i * 3 + 1] = col.g;
        particleColors[i * 3 + 2] = col.b;
    }

    particleGeo.setAttribute('position', new THREE.BufferAttribute(particlePos, 3));
    particleGeo.setAttribute('color', new THREE.BufferAttribute(particleColors, 3));

    const createParticleAlphaMap = () => {
        const pCanvas = document.createElement('canvas');
        pCanvas.width = 64;
        pCanvas.height = 64;
        const ctx = pCanvas.getContext('2d');
        if (ctx) {
            const grad = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
            grad.addColorStop(0.0, 'rgba(255, 255, 255, 1)');
            grad.addColorStop(0.35, 'rgba(255, 255, 255, 0.85)');
            grad.addColorStop(0.7, 'rgba(255, 255, 255, 0.25)');
            grad.addColorStop(1.0, 'rgba(255, 255, 255, 0)');
            ctx.fillStyle = grad;
            ctx.fillRect(0, 0, 64, 64);
        }
        const tex = new THREE.CanvasTexture(pCanvas);
        tex.needsUpdate = true;
        return tex;
    };

    const particleMat = new THREE.PointsMaterial({
        size: 0.065,
        alphaMap: createParticleAlphaMap(),
        alphaTest: 0.01,
        depthWrite: false,
        vertexColors: true,
        transparent: true,
        opacity: 0.78,
        blending: THREE.AdditiveBlending
    });
    const particles = new THREE.Points(particleGeo, particleMat);
    scene.add(particles);

    await yieldToMain();

    // --- 5. CLICK SHOCKWAVE EFFECT ---
    const shockwaveGeo = new THREE.RingGeometry(0.1, 0.16, 48);
    const shockwaveMat = new THREE.MeshBasicMaterial({
        color: 0x00f5ff,
        transparent: true,
        opacity: 0.0,
        side: THREE.DoubleSide
    });
    const shockwaveMesh = new THREE.Mesh(shockwaveGeo, shockwaveMat);
    shockwaveMesh.position.z = 0.5;
    mascotGroup.add(shockwaveMesh);
    let shockwaveActive = false;
    let shockwaveScale = 0.2;
    let shockwaveOpacity = 0.85;

    // Physical nod spring (rad & rad/s)
    let nodOffset = 0;
    let nodVelocity = 0;

    const triggerShockwave = () => {
        if (isReducedMotion) return;
        shockwaveActive = true;
        shockwaveScale = 0.2;
        shockwaveOpacity = 0.85;
        nodVelocity = -2.6;
    };

    // --- 6. LAZY TEXTURES & MASCOT GEOMETRY (GATED BY !isReducedMotion) ---
    const texLoader = new THREE.TextureLoader();
    let mascotColorTex = null;
    let mascotColorTexGltf = null;
    let mascotOpenFaceTex = null;
    let mascotNormalTex = null;
    let mascotBlinkTex = null;
    let mascotBlinkTexGltf = null;
    let assetsRequested = false;

    let mixer = null;
    let headBone = null;
    let headGroup = null;
    let bodyGroup = null;
    let currentModelObject = null;
    let baseSize = new THREE.Vector3(1, 1, 1);
    let baseMaxDim = 0;
    let isGltfMascot = false;
    let mascotMeshes = [];
    let faceMeshes = [];
    let blinkMorphMeshes = [];
    let hasMorphBlink = false;

    const blinkUniforms = {
        uBlink: { value: 0.0 },
        tBlinkMap: { value: null }
    };

    const applyResponsiveModelScale = () => {
        if (!currentModelObject || baseMaxDim <= 0) return;
        const { w, h } = getStageSize();
        const aspect = w / h;
        const camZ = getCameraZ();
        const visH = 2 * Math.tan(FOV_RAD * 0.5) * camZ;
        const visW = visH * aspect;
        // Axis-aware frustum fit with headroom margin for hover (1.05x), bob, scroll & dance bounce
        const fillRatio = 0.76;
        const scaleY = (visH * fillRatio) / Math.max(baseSize.y, 0.001);
        const scaleX = (visW * 0.86) / Math.max(baseSize.x, 0.001);
        const fitScale = Math.min(scaleY, scaleX, 1.32);
        currentModelObject.scale.setScalar(fitScale);
    };

    const attachBlinkShaderToMaterial = (mat) => {
        if (!mat || !mat.map || mat.userData?.blinkShaderAttached) return;
        blinkUniforms.tBlinkMap.value = mascotBlinkTexGltf || mat.map;
        mat.userData = mat.userData || {};
        mat.userData.blinkShaderAttached = true;
        mat.customProgramCacheKey = () => 'husky-headface-blink-v1';
        mat.onBeforeCompile = (shader) => {
            shader.uniforms.uBlink = blinkUniforms.uBlink;
            shader.uniforms.tBlinkMap = blinkUniforms.tBlinkMap;
            shader.fragmentShader = shader.fragmentShader
                .replace(
                    '#include <map_pars_fragment>',
                    `#include <map_pars_fragment>
                    uniform float uBlink;
                    uniform sampler2D tBlinkMap;`
                )
                .replace(
                    '#include <map_fragment>',
                    `#ifdef USE_MAP
                        vec4 sampledOpenColor = texture2D( map, vMapUv );
                        vec4 sampledBlinkColor = texture2D( tBlinkMap, vMapUv );
                        vec4 sampledDiffuseColor = mix( sampledOpenColor, sampledBlinkColor, uBlink );
                        diffuseColor *= sampledDiffuseColor;
                    #endif`
                )
                .replace(
                    '#include <emissivemap_fragment>',
                    `#ifdef USE_EMISSIVEMAP
                        vec4 openEmissive = texture2D( emissiveMap, vEmissiveMapUv );
                        vec4 blinkEmissive = texture2D( tBlinkMap, vEmissiveMapUv );
                        vec4 emissiveColor = mix( openEmissive, blinkEmissive, uBlink );
                        totalEmissiveRadiance *= emissiveColor.rgb;
                    #endif`
                );
        };
        mat.needsUpdate = true;
    };

    const disposeMaterialSafely = (mat) => {
        if (!mat) return;
        const sharedTextures = new Set([
            mascotColorTex,
            mascotColorTexGltf,
            mascotOpenFaceTex,
            mascotNormalTex,
            mascotBlinkTex,
            mascotBlinkTexGltf
        ]);
        ['map', 'emissiveMap', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap'].forEach((slot) => {
            const tex = mat[slot];
            if (tex && !sharedTextures.has(tex) && typeof tex.dispose === 'function') {
                tex.dispose();
            }
        });
        if (typeof mat.dispose === 'function') {
            mat.dispose();
        }
    };

    const createCanonicalMascotMaterial = () => {
        return new THREE.MeshStandardMaterial({
            map: mascotColorTex,
            normalMap: mascotNormalTex,
            normalScale: new THREE.Vector2(0.85, 0.85),
            roughness: 0.52,
            metalness: 0.1,
            emissive: new THREE.Color(0x1a2436),
            emissiveMap: mascotColorTex,
            emissiveIntensity: 0.2,
            transparent: true,
            alphaTest: 0.25,
            side: THREE.DoubleSide
        });
    };

    const setupMascotGeometry = (obj, animations = []) => {
        if (currentModelObject) {
            mascotGroup.remove(currentModelObject);
        }

        currentModelObject = obj;
        isGltfMascot = true;
        mascotMeshes = [];
        faceMeshes = [];
        blinkMorphMeshes = [];
        hasMorphBlink = false;
        mascotOpenFaceTex = null;

        // Auto-center pivot to (0, 0, 0)
        const box = new THREE.Box3().setFromObject(obj);
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3());
        obj.position.sub(center);

        // Cache unscaled base dimensions and apply axis-aware frustum responsive scale
        baseSize.copy(size);
        baseMaxDim = Math.max(size.x, size.y, size.z);
        applyResponsiveModelScale();

        let canonicalMat = null;
        const faceMatCandidates = [];

        // Search for named HeadGroup / BodyGroup (Object3D or Bone) and preserve GLB materials
        headBone = null;
        headGroup = null;
        bodyGroup = null;
        obj.traverse((child) => {
            if (child.isBone && /head|neck/i.test(child.name)) {
                if (!headBone) headBone = child;
            }
            if ((child.isBone || child.isObject3D) && /^HeadGroup$/i.test(child.name)) {
                if (!headGroup) headGroup = child;
            }
            if ((child.isBone || child.isObject3D) && /^BodyGroup$/i.test(child.name)) {
                if (!bodyGroup) bodyGroup = child;
            }

            if (child.isMesh) {
                child.castShadow = false;
                child.receiveShadow = false;

                if (
                    child.morphTargetDictionary &&
                    child.morphTargetDictionary.Blink !== undefined &&
                    Array.isArray(child.morphTargetInfluences)
                ) {
                    blinkMorphMeshes.push({
                        mesh: child,
                        index: child.morphTargetDictionary.Blink
                    });
                }

                const geom = child.geometry;
                if (geom) {
                    if (!geom.attributes.uv) {
                        geom.computeBoundingBox();
                        const bbox = geom.boundingBox;
                        const pos = geom.attributes.position;
                        const count = pos.count;
                        const uvs = new Float32Array(count * 2);
                        const minX = bbox.min.x, maxX = bbox.max.x;
                        const minY = bbox.min.y, maxY = bbox.max.y;

                        // Exact [-1.5, +1.5] trimesh relief calibration (fixes 70px vertical UV shift)
                        const isTrimeshReliefPlane = (
                            minX >= -1.52 && maxX <= 1.52 &&
                            minY >= -1.52 && maxY <= 1.52 &&
                            (maxX - minX) > 1.8
                        );

                        if (isTrimeshReliefPlane) {
                            for (let i = 0; i < count; i++) {
                                uvs[i * 2] = (pos.getX(i) + 1.5) / 3.0;
                                uvs[i * 2 + 1] = (pos.getY(i) + 1.5) / 3.0;
                            }
                        } else {
                            const rangeX = maxX - minX || 1;
                            const rangeY = maxY - minY || 1;
                            const maxRange = Math.max(rangeX, rangeY);
                            const offsetX = minX + (rangeX - maxRange) * 0.5;
                            const offsetY = minY + (rangeY - maxRange) * 0.5;
                            for (let i = 0; i < count; i++) {
                                uvs[i * 2] = (pos.getX(i) - offsetX) / maxRange;
                                uvs[i * 2 + 1] = (pos.getY(i) - offsetY) / maxRange;
                            }
                        }
                        geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
                    }
                    if (!geom.attributes.normal) {
                        geom.computeVertexNormals();
                    }
                }

                const mats = Array.isArray(child.material)
                    ? child.material
                    : (child.material ? [child.material] : []);
                const hasValidGltfMat = mats.length > 0 && mats.some((m) => Boolean(m && (m.map || m.name)));
                const isFaceSubmesh = /HeadFace|FaceFront/i.test(child.name);

                if (hasValidGltfMat) {
                    const isHighSpecMesh = /HeadCornea|HeadEyes|BodySuitMetal|BodySuitTie/i.test(child.name || '');
                    const isSatinMesh = /HeadNose|BodySuitLapels|BodySuitShoes/i.test(child.name || '');
                    const isCorneaMesh = /HeadCornea/i.test(child.name || '');

                    mats.forEach((mat) => {
                        if (!mat) return;
                        if (mat.map) {
                            mat.map.flipY = false;
                            configureSmoothTexture(mat.map, true);
                        }
                        if (mat.emissiveMap) {
                            mat.emissiveMap.flipY = false;
                            configureSmoothTexture(mat.emissiveMap, true);
                        }
                        if (mat.normalMap) {
                            mat.normalMap.flipY = false;
                            configureSmoothTexture(mat.normalMap, false);
                        }
                        if (mat.roughnessMap) {
                            mat.roughnessMap.flipY = false;
                            configureSmoothTexture(mat.roughnessMap, false);
                        }
                        if (mat.metalnessMap && mat.metalnessMap !== mat.roughnessMap) {
                            mat.metalnessMap.flipY = false;
                            configureSmoothTexture(mat.metalnessMap, false);
                        }
                        if (mat.aoMap) {
                            mat.aoMap.flipY = false;
                            configureSmoothTexture(mat.aoMap, false);
                        }

                        const matName = mat.name || '';
                        const isHighSpecMat = isHighSpecMesh || /Mat_HeadCornea|Mat_HeadEyes|Mat_SuitMetal|Mat_SuitTie/i.test(matName);
                        const isSatinMat = isSatinMesh || /Mat_HeadNose|Mat_SuitSatin|Mat_SuitShoes/i.test(matName);
                        if ('envMapIntensity' in mat) {
                            mat.envMapIntensity = isHighSpecMat ? 1.0 : (isSatinMat ? 0.58 : 0.48);
                        }

                        if (isCorneaMesh || /Mat_HeadCornea/i.test(matName)) {
                            mat.transparent = true;
                            mat.depthWrite = false;
                            mat.side = THREE.FrontSide;
                            child.renderOrder = 2;
                            mat.needsUpdate = true;
                        }
                    });

                    if (isFaceSubmesh) {
                        mats.forEach((mat) => {
                            if (mat) faceMatCandidates.push(mat);
                        });
                        faceMeshes.push(child);
                        mascotMeshes.unshift(child);
                    } else {
                        mascotMeshes.push(child);
                    }
                } else {
                    if (Array.isArray(child.material)) {
                        child.material.forEach(disposeMaterialSafely);
                    } else {
                        disposeMaterialSafely(child.material);
                    }
                    if (!canonicalMat) canonicalMat = createCanonicalMascotMaterial();
                    child.material = canonicalMat;
                    faceMeshes.push(child);
                    mascotMeshes.push(child);
                }
            }
        });

        hasMorphBlink = blinkMorphMeshes.length > 0;
        if (!hasMorphBlink) {
            for (let i = 0; i < faceMatCandidates.length; i++) {
                const mat = faceMatCandidates[i];
                if (mat.map) {
                    mat.map.wrapS = THREE.RepeatWrapping;
                    mat.map.wrapT = THREE.ClampToEdgeWrapping;
                    if (!mascotOpenFaceTex) mascotOpenFaceTex = mat.map;
                }
                attachBlinkShaderToMaterial(mat);
            }
        }

        if (faceMeshes.length === 0 && mascotMeshes.length > 0) {
            faceMeshes.push(mascotMeshes[0]);
        }

        // Initialize AnimationMixer if Blender model includes animation tracks
        if (animations && animations.length > 0) {
            mixer = new THREE.AnimationMixer(obj);
            const clip = animations.find((c) => /idle|float|loop/i.test(c.name)) || animations[0];
            mixer.clipAction(clip).play();
        }

        mascotGroup.add(obj);
        canvas.classList.add('is-ready');
    };

    // Fallback: 3D Relief Mesh (ONLY called if husky.glb fails to load)
    const setupFallbackDepthMesh = () => {
        if (!mascotColorTex) {
            mascotColorTex = texLoader.load('./assets/husky_cutout.png', (tex) => {
                tex.flipY = true;
                tex.colorSpace = THREE.SRGBColorSpace;
                if (renderer) renderer.initTexture(tex);
            });
            mascotColorTex.flipY = true;
            mascotColorTex.colorSpace = THREE.SRGBColorSpace;
        }
        if (!mascotNormalTex) {
            mascotNormalTex = texLoader.load('./assets/husky_normal.png', (tex) => {
                tex.flipY = true;
                if (renderer) renderer.initTexture(tex);
            });
            mascotNormalTex.flipY = true;
        }
        if (!mascotBlinkTex) {
            texLoader.load(
                './assets/husky_cutout_blink.png',
                (tex) => {
                    tex.flipY = true;
                    tex.colorSpace = THREE.SRGBColorSpace;
                    mascotBlinkTex = tex;
                    if (renderer) renderer.initTexture(tex);
                    if (isRunning && !isReducedMotion && isVisible) scheduleNextBlink();
                },
                undefined,
                () => {
                    mascotBlinkTex = null;
                }
            );
        }

        const depthTex = texLoader.load('./assets/husky_depth.png');
        depthTex.flipY = true;

        const planeGeo = new THREE.PlaneGeometry(2.7, 2.7, 128, 128);
        const planeMat = createCanonicalMascotMaterial();
        planeMat.displacementMap = depthTex;
        planeMat.displacementScale = 0.75;

        const fallbackMesh = new THREE.Mesh(planeGeo, planeMat);
        fallbackMesh.position.z = 0;
        if (currentModelObject) mascotGroup.remove(currentModelObject);
        currentModelObject = fallbackMesh;
        baseSize.set(2.7, 2.7, 0.75);
        baseMaxDim = 2.7;
        applyResponsiveModelScale();
        isGltfMascot = false;
        headBone = null;
        headGroup = null;
        bodyGroup = null;
        blinkMorphMeshes = [];
        hasMorphBlink = false;
        mascotMeshes = [fallbackMesh];
        faceMeshes = [fallbackMesh];
        mascotGroup.add(fallbackMesh);
        canvas.classList.add('is-ready');
    };

    const gltfLoader = new GLTFLoader();

    const loadHeadBlinkTexture = () => {
        texLoader.load(
            './assets/husky_head_blink.webp',
            (tex) => {
                tex.flipY = false;
                tex.wrapS = THREE.RepeatWrapping;
                tex.wrapT = THREE.ClampToEdgeWrapping;
                configureSmoothTexture(tex, true);
                mascotBlinkTexGltf = tex;
                blinkUniforms.tBlinkMap.value = tex;
                if (renderer) {
                    renderer.initTexture(tex);
                }
                if (isRunning && !isReducedMotion && isVisible) {
                    scheduleNextBlink();
                }
            },
            undefined,
            (err) => {
                console.warn('[3D Mascot] Equirect head blink WebP load failed:', err);
                mascotBlinkTexGltf = null;
            }
        );
    };

    const ensureAssetsLoaded = () => {
        if (assetsRequested || isReducedMotion) return;
        assetsRequested = true;

        gltfLoader.load(
            './assets/husky.glb',
            async (gltf) => {
                await yieldToMain();
                setupMascotGeometry(gltf.scene, gltf.animations);
                await yieldToMain();
                if (typeof renderer.compileAsync === 'function') {
                    await renderer.compileAsync(scene, camera);
                }
                await yieldToMain();
                if (!hasMorphBlink) {
                    loadHeadBlinkTexture();
                }
                if (!isReducedMotion && isVisible) {
                    startLoop();
                }
            },
            undefined,
            async (err) => {
                console.warn('[3D Mascot] GLB load failed, using 2.5D fallback:', err);
                await yieldToMain();
                setupFallbackDepthMesh();
                if (!isReducedMotion && isVisible) {
                    startLoop();
                }
            }
        );
    };

    // --- 7. SMOOTH GPU BLINK CONTROLLER (SCOPED TO HEADFACE) ---
    let blinkTimer = null;
    let blinkRestoreTimer = null;
    let blinkAnimActive = false;
    let blinkAnimStart = 0;

    const getActiveOpenTexture = () => {
        if (isGltfMascot) return mascotOpenFaceTex || mascotColorTexGltf || mascotColorTex;
        return mascotColorTex;
    };

    const applyMascotFaceTexture = (tex) => {
        if (!tex) return false;
        const targets = faceMeshes.length > 0 ? faceMeshes : mascotMeshes;
        for (let i = 0; i < targets.length; i++) {
            const mat = targets[i].material;
            if (mat) {
                mat.map = tex;
                if (mat.emissiveMap) {
                    mat.emissiveMap = tex;
                }
            }
        }
        return targets.length > 0;
    };

    const scheduleNextBlink = () => {
        if (blinkTimer) clearTimeout(blinkTimer);
        if (isGltfMascot && !hasMorphBlink && !mascotBlinkTexGltf) return;
        const delay = 3000 + Math.random() * 2000; // 3 - 5 seconds
        blinkTimer = setTimeout(() => {
            if (!isVisible || isReducedMotion || (faceMeshes.length === 0 && blinkMorphMeshes.length === 0)) {
                scheduleNextBlink();
                return;
            }
            if (isGltfMascot) {
                if (!hasMorphBlink && !mascotBlinkTexGltf) return;
                blinkAnimActive = true;
                blinkAnimStart = performance.now();
                return;
            }
            if (!mascotBlinkTex) {
                scheduleNextBlink();
                return;
            }
            applyMascotFaceTexture(mascotBlinkTex);
            blinkRestoreTimer = setTimeout(() => {
                applyMascotFaceTexture(getActiveOpenTexture());
                scheduleNextBlink();
            }, 120);
        }, delay);
    };

    // --- 8. PROCEDURAL EMOTES, UI FILTERING & SCROLL PARALLAX ---
    const INTERACTIVE_UI_SELECTOR = 'a, button, input, [role="button"], .card, .card--profile, #discord-modal, #cinematic-intro, #mascot-speech-bubble';
    const isEventOnInteractiveUI = (e) => {
        const modal = document.getElementById('discord-modal');
        if (modal && (modal.classList.contains('is-open') || modal.style.display === 'flex')) return true;
        if (document.body.classList.contains('is-loading')) return true;
        const target = e.target instanceof Element ? e.target : null;
        return Boolean(target && target.closest(INTERACTIVE_UI_SELECTOR));
    };

    // Raycaster for hit-testing mascot
    const raycaster = new THREE.Raycaster();
    const pointerVec = new THREE.Vector2();

    const isPointerOverMascot = (clientX, clientY) => {
        if (!currentModelObject) return false;
        const rect = canvas.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) return false;
        if (clientX < rect.left || clientX > rect.right || clientY < rect.top || clientY > rect.bottom) {
            return false;
        }
        pointerVec.x = ((clientX - rect.left) / rect.width) * 2 - 1;
        pointerVec.y = -((clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointerVec, camera);
        const hits = raycaster.intersectObject(currentModelObject, true);
        return hits.length > 0;
    };

    // Emote State Variables
    let danceStartTime = 0;
    let isDancing = false;
    let danceRotZ = 0;
    let danceBounceY = 0;

    let isPeeking = false;
    let holdTimeout = null;
    let holdStartX = 0, holdStartY = 0;
    let peekRotZ = 0, peekRotX = 0, peekGazeY = 0, peekGazeX = 0;

    let lastScrollTime = performance.now();
    let isIdleLooking = false;
    let nextIdleLookTime = 0;
    let idleTargetRotY = 0, idleTargetRotX = 0;
    let headShakeActive = false;
    let headShakeStartTime = 0;
    let headShakeOffset = 0;

    let comboCount = 0;
    let comboResetTimer = null;
    let isSpinning360 = false;
    let spinStartTime = 0;

    let tapSpeechTimer = null;
    let lastMascotTapTime = 0;
    let lastMascotTapX = 0;
    let lastMascotTapY = 0;

    let scrollProgress = 0;
    let lastScrollY = window.scrollY;
    let scrollPitchImpulse = 0;

    const updateScrollMetrics = () => {
        const currentY = window.scrollY;
        const dy = currentY - lastScrollY;
        lastScrollY = currentY;

        const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
        scrollProgress = Math.min(1, Math.max(0, currentY / maxScroll));
        scrollPitchImpulse = Math.max(-0.10, Math.min(0.10, scrollPitchImpulse + dy * 0.00045));
    };

    const cancelPeek = () => {
        clearTimeout(holdTimeout);
        holdTimeout = null;
        if (isPeeking) {
            isPeeking = false;
            targetScale = 1.0;
            peekRotZ = 0;
            peekRotX = 0;
            peekGazeY = 0;
            peekGazeX = 0;
        }
    };

    // D. Easter Egg 360 Spin + Confetti
    const triggerEasterEgg360 = () => {
        if (isReducedMotion) return;
        isSpinning360 = true;
        spinStartTime = performance.now();

        if (typeof window.confetti === 'function') {
            window.confetti({
                particleCount: 80,
                spread: 80,
                origin: { y: 0.6 },
                colors: ['#00f5ff', '#a855f7', '#ff4655', '#ffffff', '#ffd700'],
                disableForReducedMotion: true
            });
            setTimeout(() => {
                window.confetti({
                    particleCount: 50,
                    angle: 60,
                    spread: 60,
                    origin: { x: 0.2, y: 0.7 },
                    colors: ['#00f5ff', '#a855f7', '#ffffff'],
                    disableForReducedMotion: true
                });
                window.confetti({
                    particleCount: 50,
                    angle: 120,
                    spread: 60,
                    origin: { x: 0.8, y: 0.7 },
                    colors: ['#00f5ff', '#ff4655', '#ffd700'],
                    disableForReducedMotion: true
                });
            }, 250);
        }
    };

    // A. Double-Click -> Dance 2.0s (idempotent desktop fallback)
    window.addEventListener('dblclick', (e) => {
        if (isReducedMotion || isSpinning360 || isEventOnInteractiveUI(e)) return;
        if (!isPointerOverMascot(e.clientX, e.clientY)) return;
        if (!isDancing) {
            isDancing = true;
            danceStartTime = performance.now();
        }
    });

    // B. Hold 800ms -> Peek + Double-Tap Dance + 5-Click Combo 360 & Confetti
    window.addEventListener('pointerdown', (e) => {
        if (isReducedMotion || isEventOnInteractiveUI(e)) return;
        if (e.pointerType === 'mouse' && e.button !== 0) return;

        const hitMascot = isPointerOverMascot(e.clientX, e.clientY);
        if (!hitMascot) return;

        triggerShockwave();

        const now = performance.now();
        comboCount++;
        clearTimeout(comboResetTimer);
        comboResetTimer = setTimeout(() => { comboCount = 0; }, 900);

        // Mobile + Desktop Double-Tap detection for Dance emote (<= 320ms, < 24px drift)
        const dtTap = now - lastMascotTapTime;
        const tapDrift = Math.hypot(e.clientX - lastMascotTapX, e.clientY - lastMascotTapY);
        lastMascotTapTime = now;
        lastMascotTapX = e.clientX;
        lastMascotTapY = e.clientY;

        if (comboCount === 2 && dtTap <= 320 && tapDrift < 24 && !isSpinning360) {
            isDancing = true;
            danceStartTime = now;
        }

        if (comboCount >= 5) {
            comboCount = 0;
            isDancing = false;
            clearTimeout(tapSpeechTimer);
            cancelPeek();
            triggerEasterEgg360();
            window.dispatchEvent(new CustomEvent('mascot:easter-egg'));
            return;
        }

        // Debounced mascot:tap prevents 5 rapid bubble resets during 5-click combo
        clearTimeout(tapSpeechTimer);
        tapSpeechTimer = setTimeout(() => {
            window.dispatchEvent(new CustomEvent('mascot:tap'));
        }, 180);

        holdStartX = e.clientX;
        holdStartY = e.clientY;
        clearTimeout(holdTimeout);
        holdTimeout = setTimeout(() => {
            if (isReducedMotion || isDancing || isSpinning360) return;
            isPeeking = true;
            targetScale = 1.15;
            peekRotZ = 0.22;
            peekRotX = 0.12;
            peekGazeY = 0.35;
            peekGazeX = -0.15;
        }, 800);
    }, { passive: true });

    window.addEventListener('pointerup', cancelPeek, { passive: true });
    window.addEventListener('pointercancel', cancelPeek, { passive: true });
    window.addEventListener('pointermove', (e) => {
        if (holdTimeout) {
            if (Math.hypot(e.clientX - holdStartX, e.clientY - holdStartY) > 15) {
                cancelPeek();
            }
        }
    }, { passive: true });

    // C. Scroll Idle 20s & Scroll Parallax Metrics
    window.addEventListener('scroll', () => {
        lastScrollTime = performance.now();
        updateScrollMetrics();
        if (isIdleLooking) {
            isIdleLooking = false;
            headShakeActive = false;
            headShakeOffset = 0;
        }
    }, { passive: true });

    // --- 9. MOUSE TRACKING & GYRO ---
    let mouseNormX = 0;
    let mouseNormY = 0;
    let targetRotY = 0;
    let targetRotX = 0;
    let targetRotZ = 0;
    let lastInteractionTime = performance.now();

    const markInteraction = () => {
        lastInteractionTime = performance.now();
    };

    window.addEventListener('pointerdown', markInteraction, { passive: true });
    window.addEventListener('dblclick', markInteraction, { passive: true });
    window.addEventListener('scroll', markInteraction, { passive: true });

    const onPointerMove = (e) => {
        const nowMove = performance.now();
        lastScrollTime = nowMove;
        lastInteractionTime = nowMove;
        if (isIdleLooking) {
            isIdleLooking = false;
            headShakeActive = false;
            headShakeOffset = 0;
        }
        mouseNormX = Math.max(-1, Math.min(1, (e.clientX / window.innerWidth - 0.5) * 2));
        mouseNormY = Math.max(-1, Math.min(1, (e.clientY / window.innerHeight - 0.5) * 2));

        targetRotY = mouseNormX * 0.44;
        targetRotX = mouseNormY * 0.32;
        targetRotZ = -mouseNormX * 0.08;

        if (cursorLight) {
            cursorLight.position.x = mouseNormX * 3.5;
            cursorLight.position.y = -mouseNormY * 3.0;
        }

        if (canHoverDesktop && nowMove - lastCursorCheck > 80) {
            lastCursorCheck = nowMove;
            const overMascot = !isReducedMotion && !isEventOnInteractiveUI(e) && isPointerOverMascot(e.clientX, e.clientY);
            document.body.style.cursor = overMascot ? 'pointer' : '';
        }
    };

    window.addEventListener('pointermove', onPointerMove, { passive: true });

    // Gyroscope for Mobile / Non-Hover Touch Devices (guarded against iOS permission prompt error)
    if (window.DeviceOrientationEvent && typeof window.DeviceOrientationEvent.requestPermission !== 'function') {
        window.addEventListener('deviceorientation', (e) => {
            if (canHoverDesktop || e.gamma === null || e.beta === null) return;
            const gammaNorm = Math.min(Math.max(e.gamma / 45, -1), 1);
            const betaNorm = Math.min(Math.max((e.beta - 45) / 45, -1), 1);
            targetRotY = gammaNorm * 0.5;
            targetRotX = betaNorm * 0.35;
        }, { passive: true });
    }

    // Card hover interaction
    const cards = document.querySelectorAll('.card');
    cards.forEach((card) => {
        card.addEventListener('mouseenter', () => {
            if (!isPeeking) targetScale = 1.05;
        });
        card.addEventListener('mouseleave', () => {
            if (!isPeeking) targetScale = 1.0;
        });
    });

    // --- 10. RESIZE, CONTEXT LOSS, MOTION & VISIBILITY ---
    const onResize = () => {
        const { w, h } = getStageSize();
        camera.aspect = w / h;
        updateCameraPosition();
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isCompactViewport() ? 1.5 : 2));
        applyResponsiveModelScale();
    };
    window.addEventListener('resize', onResize);
    if (typeof ResizeObserver === 'function' && stageEl) {
        const stageObserver = new ResizeObserver(onResize);
        stageObserver.observe(stageEl);
    }

    let animationFrameId = null;
    let isRunning = false;
    let lastRenderTime = 0;

    const stopLoop = () => {
        isRunning = false;
        if (animationFrameId !== null) {
            cancelAnimationFrame(animationFrameId);
            animationFrameId = null;
        }
        if (blinkTimer) clearTimeout(blinkTimer);
        if (blinkRestoreTimer) clearTimeout(blinkRestoreTimer);
        blinkAnimActive = false;
        blinkUniforms.uBlink.value = 0.0;
        for (let i = 0; i < blinkMorphMeshes.length; i++) {
            const entry = blinkMorphMeshes[i];
            if (entry.mesh && entry.mesh.morphTargetInfluences) {
                entry.mesh.morphTargetInfluences[entry.index] = 0.0;
            }
        }
        if (!isGltfMascot) {
            applyMascotFaceTexture(getActiveOpenTexture());
        }
    };

    const startLoop = () => {
        if (isRunning || isReducedMotion || !isVisible) return;
        if (!assetsRequested) {
            ensureAssetsLoaded();
            return;
        }
        if (!currentModelObject) return;
        isRunning = true;
        lastRenderTime = 0;
        clock.start();
        animationFrameId = requestAnimationFrame(animate);
        if ((isGltfMascot && (hasMorphBlink || mascotBlinkTexGltf)) || (!isGltfMascot && mascotBlinkTex)) {
            scheduleNextBlink();
        }
    };

    canvas.addEventListener('webglcontextlost', (e) => {
        e.preventDefault();
        stopLoop();
    }, false);
    canvas.addEventListener('webglcontextrestored', () => {
        startLoop();
    }, false);

    const updateMotionState = (reduced) => {
        isReducedMotion = reduced;
        if (isReducedMotion) {
            canvas.style.display = 'none';
            document.body.style.cursor = '';
            stopLoop();
        } else {
            canvas.style.display = '';
            startLoop();
        }
    };

    if (motionQuery) {
        const handleMotionChange = (e) => updateMotionState(e.matches);
        if (typeof motionQuery.addEventListener === 'function') {
            motionQuery.addEventListener('change', handleMotionChange);
        } else if (typeof motionQuery.addListener === 'function') {
            motionQuery.addListener(handleMotionChange);
        }
    }

    document.addEventListener('visibilitychange', () => {
        isVisible = !document.hidden;
        if (isVisible && !isReducedMotion) {
            startLoop();
        } else {
            stopLoop();
        }
    });

    if (isReducedMotion) {
        canvas.style.display = 'none';
    }

    // --- 11. RENDER LOOP ---
    const animate = () => {
        if (!isRunning || isReducedMotion || !isVisible) {
            isRunning = false;
            animationFrameId = null;
            return;
        }
        animationFrameId = requestAnimationFrame(animate);

        const now = performance.now();
        const hasActiveMotion = isDancing || isPeeking || isSpinning360 || shockwaveActive || blinkAnimActive
            || Math.abs(nodOffset) > 0.002 || Math.abs(nodVelocity) > 0.01
            || Math.abs(currentScale - targetScale) > 0.002
            || (!isCompactViewport() && (now - lastInteractionTime) < 600);
        const minFrameMs = (isCompactViewport() || !hasActiveMotion) ? 32 : 0;
        if (minFrameMs > 0 && lastRenderTime > 0 && (now - lastRenderTime) < minFrameMs) {
            return;
        }
        lastRenderTime = now;

        const delta = Math.min(clock.getDelta(), 0.1);
        const time = clock.getElapsedTime();

        // Smooth blink curve: 70ms close -> 70ms hold -> 90ms open
        if (blinkAnimActive) {
            const bElapsed = now - blinkAnimStart;
            let blinkVal = 0.0;
            if (bElapsed < 70) {
                const t = bElapsed / 70;
                blinkVal = t * t * (3 - 2 * t);
            } else if (bElapsed < 140) {
                blinkVal = 1.0;
            } else if (bElapsed < 230) {
                const t = (bElapsed - 140) / 90;
                blinkVal = 1.0 - t * t * (3 - 2 * t);
            } else {
                blinkVal = 0.0;
                blinkAnimActive = false;
                scheduleNextBlink();
            }

            if (hasMorphBlink) {
                for (let i = 0; i < blinkMorphMeshes.length; i++) {
                    const entry = blinkMorphMeshes[i];
                    if (entry.mesh && entry.mesh.morphTargetInfluences) {
                        entry.mesh.morphTargetInfluences[entry.index] = blinkVal;
                    }
                }
            } else {
                blinkUniforms.uBlink.value = blinkVal;
            }
        }

        // Update Blender animation mixer
        if (mixer) {
            mixer.update(delta);
        }

        // Delta-normalized smooth two-way scale damping
        if (Math.abs(currentScale - targetScale) > 0.0005) {
            currentScale = damp(currentScale, targetScale, 8.5, delta);
            mascotGroup.scale.setScalar(currentScale);
        }

        // Emote 1: Dance (2.0s duration, clearly legible 0.32 rad swing)
        if (isDancing) {
            const elapsed = (now - danceStartTime) / 1000;
            if (elapsed >= 2.0) {
                isDancing = false;
                danceRotZ = 0;
                danceBounceY = 0;
            } else {
                const envelope = Math.sin((elapsed / 2.0) * Math.PI);
                danceRotZ = Math.sin(elapsed * 22.0) * 0.32 * envelope;
                danceBounceY = Math.abs(Math.sin(elapsed * 14.0)) * 0.14 * envelope;
            }
        } else {
            danceRotZ = 0;
            danceBounceY = 0;
        }

        // Emote 2: Scroll Idle (20s)
        if (!isDancing && !isPeeking && !isSpinning360 && (now - lastScrollTime > 20000)) {
            if (!isIdleLooking) {
                isIdleLooking = true;
                nextIdleLookTime = now;
            }
            if (now >= nextIdleLookTime) {
                idleTargetRotY = (Math.random() - 0.5) * 0.8;
                idleTargetRotX = (Math.random() - 0.5) * 0.4;
                nextIdleLookTime = now + 2500 + Math.random() * 1500;
                if (Math.random() < 0.35) {
                    headShakeActive = true;
                    headShakeStartTime = now;
                }
            }
            if (headShakeActive) {
                const shakeElapsed = (now - headShakeStartTime) / 1000;
                if (shakeElapsed >= 0.8) {
                    headShakeActive = false;
                    headShakeOffset = 0;
                } else {
                    const env = Math.sin((shakeElapsed / 0.8) * Math.PI);
                    headShakeOffset = Math.sin(shakeElapsed * 28.0) * 0.16 * env;
                }
            }
        } else {
            isIdleLooking = false;
            headShakeActive = false;
            idleTargetRotY = 0;
            idleTargetRotX = 0;
            headShakeOffset = 0;
        }

        // Emote 3: 360 Spin on currentModelObject (prevents Euler angle flipping on mascotGroup)
        if (isSpinning360 && currentModelObject) {
            const spinElapsed = (now - spinStartTime) / 900; // 0.9s duration
            if (spinElapsed >= 1.0) {
                isSpinning360 = false;
                currentModelObject.rotation.y = 0;
            } else {
                const t = spinElapsed;
                const ease = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
                currentModelObject.rotation.y = ease * Math.PI * 2;
            }
        }

        // Delta-normalized damping towards mouse / idle target with emote & scroll-pitch offsets
        const activeTargetRotY = (isIdleLooking ? idleTargetRotY : targetRotY) + peekGazeY + headShakeOffset;
        const activeTargetRotX = (isIdleLooking ? idleTargetRotX : targetRotX) + nodOffset + peekRotX + peekGazeX + scrollPitchImpulse;
        const activeTargetRotZ = targetRotZ + danceRotZ + peekRotZ;
        scrollPitchImpulse *= Math.exp(-2.5 * delta);

        const clampAngle = (val, limit) => Math.max(-limit, Math.min(limit, val));

        if (headGroup || bodyGroup) {
            // Natural full-bust split rotation: subtle root/body sway + expressive neck-pivoted head
            const rootLambda = isDancing ? 12.0 : 3.5;
            const bodyLambda = isDancing ? 16.0 : 4.8;
            const headLambda = isDancing ? 16.0 : 6.5;

            const rootRotY = clampAngle(activeTargetRotY * 0.14, 0.08);
            const rootRotX = clampAngle(activeTargetRotX * 0.14, 0.06);
            const rootRotZ = isDancing
                ? clampAngle(activeTargetRotZ * 0.35, 0.14)
                : clampAngle(activeTargetRotZ * 0.55, 0.16);

            mascotGroup.rotation.y = damp(mascotGroup.rotation.y, rootRotY, rootLambda, delta);
            mascotGroup.rotation.x = damp(mascotGroup.rotation.x, rootRotX, rootLambda, delta);
            mascotGroup.rotation.z = damp(mascotGroup.rotation.z, rootRotZ, rootLambda, delta);

            if (bodyGroup) {
                const bodyRotY = clampAngle(activeTargetRotY * 0.28, 0.15);
                const bodyRotX = clampAngle(activeTargetRotX * 0.24, 0.10);
                const bodyRotZ = isDancing
                    ? clampAngle(activeTargetRotZ, 0.32)
                    : clampAngle(activeTargetRotZ * 0.30, 0.06);
                bodyGroup.rotation.y = damp(bodyGroup.rotation.y, bodyRotY, bodyLambda, delta);
                bodyGroup.rotation.x = damp(bodyGroup.rotation.x, bodyRotX, bodyLambda, delta);
                bodyGroup.rotation.z = damp(bodyGroup.rotation.z, bodyRotZ, bodyLambda, delta);
            }

            if (headGroup) {
                const headRotY = clampAngle(activeTargetRotY * 0.72, 0.36);
                const headRotX = clampAngle(activeTargetRotX * 0.70, 0.24);
                const headRotZ = isDancing
                    ? clampAngle(activeTargetRotZ, 0.34)
                    : clampAngle(activeTargetRotZ * 0.45, 0.14);
                headGroup.rotation.y = damp(headGroup.rotation.y, headRotY, headLambda, delta);
                headGroup.rotation.x = damp(headGroup.rotation.x, headRotX, headLambda, delta);
                headGroup.rotation.z = damp(headGroup.rotation.z, headRotZ, headLambda, delta);
            }
        } else {
            mascotGroup.rotation.y = damp(mascotGroup.rotation.y, activeTargetRotY, 3.5, delta);
            mascotGroup.rotation.x = damp(mascotGroup.rotation.x, activeTargetRotX, 3.5, delta);
            mascotGroup.rotation.z = damp(mascotGroup.rotation.z, activeTargetRotZ, 3.5, delta);
        }

        // If rigged head bone also exists, apply fine gaze tracking
        if (headBone && headBone !== headGroup) {
            headBone.rotation.y = damp(headBone.rotation.y, clampAngle(activeTargetRotY * 0.6, 0.36), 6.5, delta);
            headBone.rotation.x = damp(headBone.rotation.x, clampAngle(activeTargetRotX * 0.6, 0.24), 6.5, delta);
        }

        // Delta-normalized spring nod physics (rad/s)
        nodVelocity += (-nodOffset * 48.0) * delta;
        nodVelocity *= Math.exp(-9.0 * delta);
        nodOffset += nodVelocity * delta;

        // Gentle breathing float + scroll parallax + dance bounce (stage-safe basePosY = 0)
        const basePosY = 0;
        const scrollParallaxY = (0.5 - scrollProgress) * 0.06;
        mascotGroup.position.y = basePosY + scrollParallaxY + Math.sin(time * 1.5) * 0.05 + danceBounceY;

        // Drift Rear Halo Ember Particles smoothly behind mascot (keep Z strictly behind torso/face!)
        particles.rotation.z = time * 0.045;
        particles.position.x = Math.sin(time * 0.22) * 0.14;
        particles.position.y = (scrollProgress - 0.5) * 0.18 + Math.cos(time * 0.18) * 0.08;

        // Animate Shockwave
        if (shockwaveActive) {
            shockwaveScale += delta * 4.5;
            shockwaveOpacity -= delta * 1.6;
            shockwaveMesh.scale.set(shockwaveScale, shockwaveScale, 1);
            shockwaveMat.opacity = Math.max(0, shockwaveOpacity);
            if (shockwaveOpacity <= 0) {
                shockwaveActive = false;
            }
        }

        renderer.render(scene, camera);
    };

    if (!isReducedMotion) {
        ensureAssetsLoaded();
    }

    // Export public pulse hook (production debug/test globals removed)
    window.pulse3DMascot = triggerShockwave;
})();
