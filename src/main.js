import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";

/* ------------------------------------------------------------------ *
 * Settings. Override in the URL:
 *   ?dir=export        folder with manifest.json, chunks and turf/turf.json
 *   &r=1500            render radius in metres around Grote Markt
 *   &bloom=0           turn off the glow
 *   &spin=0.06         spin speed in radians per second
 *   &stage=660         radius of the visible hologram disc, in metres
 *   &pitch=48          camera elevation in degrees (fixed camera)
 *   &orbit=1           let the mouse orbit the camera (off by default: fixed camera)
 *   &now=2026-11-27T22:00:00+01:00   pretend it is this moment (for testing)
 * ------------------------------------------------------------------ */
const q = new URLSearchParams(location.search);
const DIR = (q.get("dir") || "export").replace(/\/*$/, "/");
const RENDER_RADIUS = parseFloat(q.get("r") ?? "1500");
const USE_BLOOM = q.get("bloom") !== "0";
const PIXEL_SIZE = 1;
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const SPIN = parseFloat(q.get("spin") ?? (reduceMotion ? "0" : "0.06")); // radians per second
const CONCURRENCY = 4;
const STAGE_RADIUS = parseFloat(q.get("stage") ?? "260"); // the visible disc, world metres
const PITCH = THREE.MathUtils.degToRad(parseFloat(q.get("pitch") ?? "48"));
const ORBIT = q.get("orbit") === "1";
const nowMs = () => (q.get("now") ? Date.parse(q.get("now")) : Date.now());

const $ = (id) => document.getElementById(id);
const statusEl = $("status"), barEl = $("bar"), msgEl = $("msg");

function fail(html) {
    statusEl.classList.add("error");
    msgEl.innerHTML = html;
}

let toastTimer = 0;
function toast(text) {
    const el = $("toast");
    el.textContent = text;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 3600);
}

/* ------------------------------------------------------------------ *
 * RD New <-> WGS84 (polynomial approximation, millimetre level)
 * ------------------------------------------------------------------ */
// <rd>
const RD0 = { x: 155000, y: 463000, lat: 52.1551744, lon: 5.38720621 };
const RD_K = [[0, 1, 3235.65389], [2, 0, -32.58297], [0, 2, -0.2475], [2, 1, -0.84978], [0, 3, -0.0655],
[2, 2, -0.01709], [1, 0, -0.00738], [4, 0, 0.0053], [2, 3, -0.00039], [4, 1, 0.00033], [1, 1, -0.00012]];
const RD_L = [[1, 0, 5260.52916], [1, 1, 105.94684], [1, 2, 2.45656], [3, 0, -0.81885], [1, 3, 0.05594],
[3, 1, -0.05607], [0, 1, 0.01199], [3, 2, -0.00256], [1, 4, 0.00128], [0, 2, 0.00022], [2, 0, -0.00022], [5, 0, 0.00026]];
const RD_R = [[0, 1, 190094.945], [1, 1, -11832.228], [2, 1, -114.221], [0, 3, -32.391], [1, 0, -0.705],
[3, 1, -2.34], [1, 3, -0.608], [0, 2, -0.008], [2, 3, 0.148]];
const RD_S = [[1, 0, 309056.544], [0, 2, 3638.893], [2, 0, 73.077], [1, 2, -157.984], [3, 0, 59.788],
[0, 1, 0.433], [2, 2, -6.439], [1, 1, -0.032], [0, 4, 0.092], [1, 4, -0.054]];
const poly = (terms, a, b) => terms.reduce((s, [p, q, c]) => s + c * a ** p * b ** q, 0);
function rdToLL(x, y) {
    const dx = (x - RD0.x) * 1e-5, dy = (y - RD0.y) * 1e-5;
    return [RD0.lat + poly(RD_K, dx, dy) / 3600, RD0.lon + poly(RD_L, dx, dy) / 3600]; // [lat, lon]
}
function llToRd(lat, lon) {
    const dp = 0.36 * (lat - RD0.lat), dl = 0.36 * (lon - RD0.lon);
    return [RD0.x + poly(RD_R, dp, dl), RD0.y + poly(RD_S, dp, dl)];
}
// </rd>

/* ------------------------------------------------------------------ *
 * Renderer, camera, controls
 * ------------------------------------------------------------------ */
const renderer = new THREE.WebGLRenderer({
    antialias: true,
    powerPreference: "high-performance",
});
const pixelWidth = Math.floor(innerWidth / PIXEL_SIZE);
const pixelHeight = Math.floor(innerHeight / PIXEL_SIZE);

renderer.setPixelRatio(1);
renderer.setSize(pixelWidth, pixelHeight, false);
renderer.setClearColor(0x000000, 1);
renderer.domElement.style.width = "100%";
renderer.domElement.style.height = "100%";
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x000000);

const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 1, 60000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.maxPolarAngle = Math.PI * 0.495; // keep the camera above the ground plane

let dragging = false;
controls.enabled = ORBIT; // a hologram has a fixed viewpoint; the map moves, not the camera
controls.addEventListener("start", () => { dragging = true; });
controls.addEventListener("end", () => (dragging = false));

/* ------------------------------------------------------------------ *
 * The stage
 *
 * The camera and the visible disc (the "vignette") are fixed in world
 * space, so the fade never moves on screen. Instead the map moves under
 * them: `focus` is the map point (model-local metres) that sits in the
 * centre of the stage, `theta` is the spin around it and `s` is the scale
 * (shrunk when a route needs more room). All three ease with one
 * smoothing curve, so a selection is a single movement.
 * ------------------------------------------------------------------ */
const model = new THREE.Group();
scene.add(model);
const focus = { x: 0, z: 0, s: 1, theta: 0 };
const focusTarget = { x: 0, z: 0, s: 1 };
const FOCUS_RATE = 3.2;           // 1/s; higher is snappier
const chunkObjs = [];             // loaded chunk objects, culled against the stage

/* ------------------------------------------------------------------ *
 * Hologram shaders
 * ------------------------------------------------------------------ */
const shared = {
    uTime: { value: 0 },
    uRadius: { value: RENDER_RADIUS },
    uBase: { value: 0 },
    uStage: { value: STAGE_RADIUS },
};

const COMMON_GLSL = /* glsl */ `
	uniform float uRadius;   // edge of the loaded map, model metres
	uniform float uBase;
	uniform float uStage;    // radius of the visible disc, world metres
	varying vec3 vWorld;

	// The disc is a circle in WORLD space around the fixed camera target,
	// so it stays put on screen however the map moves or spins.
	float edgeFade(vec3 p) {
		float stage = 1.0 - smoothstep(uStage * 0.55, uStage, length(vWorld.xz));
		// soft end for the loaded map itself (only seen if a venue is near its edge)
		float content = 1.0 - smoothstep(uRadius * 0.85, uRadius, length(p.xz));
		return stage * content;
	}
`;

const SURFACE_VERT = /* glsl */ `
  varying vec3 vPos;
  varying vec3 vWorld;
  varying vec3 vN;
  varying vec3 vView;
  void main() {
    vPos = position;
    vWorld = (modelMatrix * vec4(position, 1.0)).xyz;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vN = normalize(normalMatrix * normal);
    vView = -mv.xyz;
    gl_Position = projectionMatrix * mv;
  }
`;

const SURFACE_FRAG = /* glsl */ `
    ${COMMON_GLSL}

    uniform vec3 uColor;
    uniform float uAlpha;
    uniform float uRim;

    varying vec3 vPos;
    varying vec3 vN;
    varying vec3 vView;

    void main() {
        if (length(vPos.xz) > uRadius || length(vWorld.xz) > uStage) discard;

        vec3 n = normalize(vN);
        vec3 v = normalize(vView);

        float fres = pow(1.0 - abs(dot(n, v)), 2.5);
        float h = clamp((vPos.y - uBase) / 45.0, 0.0, 1.0);

        float a = (uAlpha * (0.55 + 0.8 * h) + fres * uRim)
                  * edgeFade(vPos);

        vec3 col = uColor * (0.7 + 0.9 * fres + 0.6 * h);

        gl_FragColor = vec4(col, a);
    }
`;

/* Event venues: drawn on top with normal blending so they read as solid colour. */
const VENUE_FRAG = /* glsl */ `
    ${COMMON_GLSL}

    uniform float uTime;
    uniform vec3 uColor;
    uniform float uAlpha;
    uniform float uBoost;   // 1 when selected
    uniform float uPulse;   // 1 when an event is on right now

    varying vec3 vPos;
    varying vec3 vN;
    varying vec3 vView;

    void main() {
        if (length(vPos.xz) > uRadius || length(vWorld.xz) > uStage) discard;

        vec3 n = normalize(vN);
        vec3 v = normalize(vView);
        float fres = pow(1.0 - abs(dot(n, v)), 2.0);
        float h = clamp((vPos.y - uBase) / 30.0, 0.0, 1.0);
        float beat = 0.5 + 0.5 * sin(uTime * 4.0);
        float glow = uBoost * (0.55 + 0.45 * beat) + uPulse * 0.35 * beat;

        float a = clamp((uAlpha + fres * 0.4 + glow * 0.3) * edgeFade(vPos), 0.0, 1.0);
        vec3 col = uColor * (0.8 + 0.7 * fres + 0.3 * h) + vec3(glow * 0.35);
        gl_FragColor = vec4(col, a);
    }
`;

const LINE_VERT = /* glsl */ `
  varying vec3 vPos;
  varying vec3 vWorld;
  void main() {
    vPos = position;
    vWorld = (modelMatrix * vec4(position, 1.0)).xyz;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const LINE_FRAG = /* glsl */ `
    ${COMMON_GLSL}

    uniform vec3 uColor;
    uniform float uAlpha;

    varying vec3 vPos;

    void main() {
        if (length(vPos.xz) > uRadius || length(vWorld.xz) > uStage) discard;
        float a = uAlpha * edgeFade(vPos);
        gl_FragColor = vec4(uColor, a);
    }
`;

/* Style per Blender material name. Tweak these to taste. */
const SURFACE_STYLE = {
    bld_wall: { color: 0x2a9dff, alpha: 0.99, rim: 0.55 },
    bld_roof: { color: 0x6fd0ff, alpha: 0.16, rim: 0.45 },
    road: { color: 0xff1f1f, alpha: 0.1, rim: 0.15 },
    path: { color: 0x2a8bff, alpha: 0.08, rim: 0.15 },
    rail: { color: 0x7a7dff, alpha: 0.12, rim: 0.2 },
    parking: { color: 0x1f5fd0, alpha: 0.07, rim: 0.1 },
    road_other: { color: 0x1f6fff, alpha: 0.07, rim: 0.1 },
};
const FALLBACK_STYLE = SURFACE_STYLE.bld_wall;

const surfaceCache = new Map();
function surfaceMaterial(name) {
    const key = SURFACE_STYLE[name] ? name : "_fallback";
    if (!surfaceCache.has(key)) {
        const s = SURFACE_STYLE[name] || FALLBACK_STYLE;
        surfaceCache.set(
            key,
            new THREE.ShaderMaterial({
                uniforms: {
                    ...shared,
                    uColor: { value: new THREE.Color(s.color) },
                    uAlpha: { value: s.alpha },
                    uRim: { value: s.rim },
                },
                vertexShader: SURFACE_VERT,
                fragmentShader: SURFACE_FRAG,
                transparent: true,
                depthWrite: false,
                side: THREE.DoubleSide,
                blending: THREE.AdditiveBlending,
            }),
        );
    }
    return surfaceCache.get(key);
}

function lineMaterial(color, alpha) {
    return new THREE.ShaderMaterial({
        uniforms: {
            ...shared,
            uColor: { value: new THREE.Color(color) },
            uAlpha: { value: alpha },
        },
        vertexShader: LINE_VERT,
        fragmentShader: LINE_FRAG,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
    });
}
const BUILDING_LINES = lineMaterial(0x4db8ff, 0.6);
const ROAD_LINES = lineMaterial(0x1f7bff, 0.65);

/* ------------------------------------------------------------------ *
 * Loaders
 * ------------------------------------------------------------------ */
const draco = new DRACOLoader();
draco.setDecoderPath("https://www.gstatic.com/draco/versioned/decoders/1.5.6/");
const gltfLoader = new GLTFLoader();
gltfLoader.setDRACOLoader(draco);
gltfLoader.setMeshoptDecoder(MeshoptDecoder);

const loadedBuildingMeshes = [];
const loadedBuildingLines = [];

async function loadGLB(url) {
    const gltf = await gltfLoader.loadAsync(url);
    gltf.scene.traverse((o) => {
        if (!o.isMesh) return;
        if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        const isBuilding = mats.some((m) => m && m.name && m.name.startsWith("bld_"));
        if (isBuilding) {
            o.updateMatrixWorld(true);
            loadedBuildingMeshes.push(o);
        }
        o.material = Array.isArray(o.material)
            ? o.material.map((m) => surfaceMaterial(m.name))
            : surfaceMaterial(o.material.name);
        o.renderOrder = 1;
    });
    return gltf.scene;
}

async function loadLines(url, material) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${res.status} ${url}`);
    const buf = await res.arrayBuffer();
    if (buf.byteLength % 24 !== 0) throw new Error(`Unexpected size for ${url}`);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buf), 3));
    const lines = new THREE.LineSegments(geo, material);
    lines.renderOrder = 2;
    if (material === BUILDING_LINES) {
        loadedBuildingLines.push(geo);
    }
    return lines;
}

/* ------------------------------------------------------------------ *
 * Base: range rings
 * ------------------------------------------------------------------ */
function addBase(radius, y) {
    const mat = new THREE.LineBasicMaterial({
        color: 0x1b5fa8, transparent: true, opacity: 0.45,
        blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const step = radius > 2500 ? 1000 : 500;
    for (let r = step; r <= radius; r += step) {
        const pts = [];
        for (let i = 0; i <= 192; i++) {
            const a = (i / 192) * Math.PI * 2;
            pts.push(new THREE.Vector3(Math.cos(a) * r, y, Math.sin(a) * r));
        }
        model.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat));
    }
    const spokes = [];
    for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2;
        spokes.push(new THREE.Vector3(0, y, 0),
            new THREE.Vector3(Math.cos(a) * radius, y, Math.sin(a) * radius));
    }
    const spokeMat = mat.clone();
    spokeMat.opacity = 0.18;
    model.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(spokes), spokeMat));
}

/* ------------------------------------------------------------------ *
 * Post-processing
 * ------------------------------------------------------------------ */
let composer = null;
if (USE_BLOOM) {
    const target = new THREE.WebGLRenderTarget(innerWidth, innerHeight, {
        type: THREE.HalfFloatType,
        samples: 4,
    });
    composer = new EffectComposer(renderer, target);
    composer.addPass(new RenderPass(scene, camera));
    composer.addPass(new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.2, 0.1, 0.0));
    composer.addPass(new OutputPass());
}

addEventListener("resize", () => {
    const w = Math.floor(innerWidth / PIXEL_SIZE);
    const h = Math.floor(innerHeight / PIXEL_SIZE);
    renderer.setSize(w, h, false);
    if (composer) composer.setSize(w, h);
    layoutStage();
    updateRouteResolution();
});

/* ================================================================== *
 * TURF venues
 * ================================================================== */
const TYPES = {
    live: { label: "Live", hex: 0xff3fa4, css: "#ff3fa4" },
    night: { label: "By night", hex: 0x9b5cff, css: "#9b5cff" },
    talks: { label: "Talks", hex: 0xff9a2e, css: "#ff9a2e" },
    popup: { label: "Popups", hex: 0xffffff, css: "#ffffff" },
};

const state = {
    day: "all",
    types: new Set(Object.keys(TYPES)),
    selected: null,
    start: { x: 0, z: 0, custom: false },
    route: null,
    routeText: "",
    userPaused: false,
};

let venues = [];
let buildingsIndex = [];
let origin = [0, 0];     // RD of Grote Markt (model origin)
let base = 0;            // terrain height used for rings, markers and routes

const venueMeshes = () => venues.filter((v) => v.visible).map((v) => v.mesh);

function matchBuildings(v) {
    if (!Array.isArray(v.pand_ids) || v.pand_ids.length === 0) {
        console.error(`Venue has no BAG pand_ids: ${v.name}`);
        return [];
    }

    if (!buildingsByPandId.size) {
        console.error("Buildings index is empty.");
        return [];
    }

    const matches = [];
    const missingIds = [];

    for (const rawId of v.pand_ids) {
        const id = String(rawId);
        const bld = buildingsByPandId.get(id);
        if (bld) {
            matches.push(bld);
        } else {
            missingIds.push(id);
        }
    }

    if (missingIds.length) {
        console.error(`BAG buildings not found for ${v.name}:`, missingIds);
    }

    if (!matches.length) {
        console.error(`No BAG building matches for ${v.name}`);
    }

    return matches;
}

/* ---- build venue geometry directly from BAG buildings ---- */
function extractBuildingGeometry(v) {
    const buildings = matchBuildings(v);

    if (!buildings.length) {
        return null;
    }

    let totalTriLen = 0;
    let totalLineLen = 0;

    for (const bld of buildings) {
        if (Array.isArray(bld.triangles) && bld.triangles.length >= 9) {
            totalTriLen += bld.triangles.length;
        }
        if (Array.isArray(bld.lines) && bld.lines.length >= 6) {
            totalLineLen += bld.lines.length;
        }
    }

    const triArr = new Float32Array(totalTriLen);
    const lineArr = new Float32Array(totalLineLen);

    let triOffset = 0;
    let lineOffset = 0;
    let minZ = Infinity;
    let maxZ = -Infinity;

    for (const bld of buildings) {
        if (!Array.isArray(bld.triangles) || bld.triangles.length < 9) {
            console.warn(
                `Building has no usable triangle geometry: ${bld.pand_id}`
            );
            continue;
        }

        triArr.set(bld.triangles, triOffset);
        triOffset += bld.triangles.length;

        if (Array.isArray(bld.lines) && bld.lines.length >= 6) {
            lineArr.set(bld.lines, lineOffset);
            lineOffset += bld.lines.length;
        }

        if (Number.isFinite(bld.min_z)) {
            minZ = Math.min(minZ, bld.min_z);
        }

        if (Number.isFinite(bld.max_z)) {
            maxZ = Math.max(maxZ, bld.max_z);
        }
    }

    if (triOffset < 9 || !Number.isFinite(minZ) || !Number.isFinite(maxZ)) {
        console.error(`No usable BAG geometry for venue: ${v.name}`);
        return null;
    }

    const geo = new THREE.BufferGeometry();

    geo.setAttribute(
        "position",
        new THREE.BufferAttribute(triArr.subarray(0, triOffset), 3)
    );

    geo.computeVertexNormals();
    geo.computeBoundingBox();
    geo.computeBoundingSphere();

    const bounds = geo.boundingBox;

    v.local = [
        (bounds.min.x + bounds.max.x) / 2,
        minZ,
        (bounds.min.z + bounds.max.z) / 2
    ];

    v.ground = minZ;
    v.top = maxZ;

    v.matchedBuildingIds = buildings.map(b => b.id);
    v.matchedPandIds = buildings.map(b => String(b.pand_id));

    const lg = new THREE.BufferGeometry();

    if (lineOffset >= 6) {
        lg.setAttribute(
            "position",
            new THREE.BufferAttribute(lineArr.subarray(0, lineOffset), 3)
        );
    } else {
        const edges = new THREE.EdgesGeometry(geo, 25);
        lg.setAttribute("position", edges.attributes.position);
    }

    console.log(
        `BAG geometry loaded for ${v.name}:`,
        v.matchedPandIds
    );

    return { geo, lg };
}

/* ---- creating venue objects ---- */
function createVenue(v) {
    if (!Array.isArray(v.events)) {
        console.error(`Venue has no events array: ${v.name}`);
        return;
    }

    v.events.forEach(e => {
        e._s = Date.parse(e.start);
        e._e = Date.parse(e.end);
    });

    const result = extractBuildingGeometry(v);

    // Never fall back to coordinates or guessed geometry.
    if (!result) {
        console.error(`Skipping venue without BAG geometry: ${v.name}`);
        return;
    }

    const { geo, lg } = result;

    v.dist = Math.hypot(v.local[0], v.local[2]);
    v.ground = v.local[1];

    v.mat = new THREE.ShaderMaterial({
        uniforms: {
            ...shared,
            uColor: { value: new THREE.Color(0xffffff) },
            uAlpha: { value: 0.5 },
            uBoost: { value: 0 },
            uPulse: { value: 0 },
        },
        vertexShader: SURFACE_VERT,
        fragmentShader: VENUE_FRAG,
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
    });

    v.mesh = new THREE.Mesh(geo, v.mat);
    v.mesh.renderOrder = 3;
    v.mesh.userData.venue = v;

    v.lineMat = lineMaterial(0xffffff, 1.0);

    const lines = new THREE.LineSegments(lg, v.lineMat);
    lines.renderOrder = 4;
    lines.frustumCulled = false;

    // Beam above the building.
    const h = v.top - v.ground + 90;

    const bg = new THREE.CylinderGeometry(
        1.2, 1.2, h, 6, 1, true
    );

    bg.translate(0, h / 2, 0);

    v.beamMat = new THREE.MeshBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0.4,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
    });

    const beam = new THREE.Mesh(bg, v.beamMat);

    beam.position.set(
        v.local[0],
        v.ground,
        v.local[2]
    );

    // Selection ring.
    const rg = new THREE.RingGeometry(14, 16, 48);
    rg.rotateX(-Math.PI / 2);

    v.ring = new THREE.Mesh(
        rg,
        new THREE.MeshBasicMaterial({
            color: 0xffffff,
            transparent: true,
            opacity: 0.9,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
            side: THREE.DoubleSide,
        })
    );

    v.ring.position.set(
        v.local[0],
        v.ground + 0.4,
        v.local[2]
    );

    v.ring.visible = false;

    v.group = new THREE.Group();
    v.group.add(
        v.mesh,
        lines,
        // beam, 
        v.ring
    );

    model.add(v.group);
}

/* ---- filters ---- */
const dayKey = (e) => e.startLocal.slice(0, 10);
const visibleEvents = (v) => v.events.filter((e) =>
    (state.day === "all" || dayKey(e) === state.day) && state.types.has(e.type));

function primaryEvent(evs, t) {
    const live = evs.find((e) => e._s <= t && t < e._e);
    if (live) return { e: live, live: true };
    const next = evs.filter((e) => e._s > t).sort((a, b) => a._s - b._s)[0];
    return { e: next || evs[0], live: false };
}

function applyStyles() {
    const t = nowMs();
    for (const v of venues) {
        const evs = visibleEvents(v);
        v.visible = evs.length > 0 && v.dist <= RENDER_RADIUS * 0.95;
        v.group.visible = v.visible;
        if (!v.visible) continue;
        const { e, live } = primaryEvent(evs, t);
        v.primary = e;
        const col = new THREE.Color(TYPES[e.type].hex);
        v.mat.uniforms.uColor.value.copy(col);
        v.lineMat.uniforms.uColor.value.copy(col);
        v.beamMat.color.copy(col);
        v.ring.material.color.copy(col);
        const sel = v === state.selected;
        v.mat.uniforms.uPulse.value = live ? 1 : 0;
        v.mat.uniforms.uBoost.value = sel ? 1 : 0;
        v.mat.uniforms.uAlpha.value = sel ? 0.75 : 0.5;
        v.beamMat.opacity = sel ? 0.9 : 0.4;
        v.ring.visible = sel;
    }
    if (state.selected && !state.selected.visible) clearSelection();
    renderCard();
}

function buildFilterUI() {
    const dayBox = $("days");
    const keys = [...new Set(venues.flatMap((v) => v.events.map(dayKey)))].sort();
    const mk = (key, label) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = label;
        b.setAttribute("aria-pressed", String(state.day === key));
        b.addEventListener("click", () => {
            state.day = key;
            dayBox.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
            applyStyles();
            b.blur();
        });
        dayBox.append(b);
    };
    mk("all", "All days");
    for (const k of keys) {
        mk(k, new Date(k + "T12:00:00").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" }));
    }

    const legend = $("legend");
    for (const [type, t] of Object.entries(TYPES)) {
        const b = document.createElement("button");
        b.type = "button";
        b.setAttribute("aria-pressed", "true");
        b.style.setProperty("--c", t.css);
        b.append(document.createElement("i"), t.label);
        b.addEventListener("click", () => {
            if (state.types.has(type)) state.types.delete(type); else state.types.add(type);
            b.setAttribute("aria-pressed", String(state.types.has(type)));
            applyStyles();
            b.blur();
        });
        legend.append(b);
    }
}

/* ---- card ---- */
const fmtTime = (iso) => iso.slice(11, 16);
function renderCard() {
    const v = state.selected;
    const card = $("card");
    if (!v || !v.primary) { card.hidden = true; return; }
    card.hidden = false;
    card.style.setProperty("--accent", TYPES[v.primary.type].css);
    $("cardName").textContent = v.name;
    $("cardAddr").textContent = v.address;
    const ul = $("cardEvents");
    ul.replaceChildren();
    const t = nowMs();
    for (const e of visibleEvents(v)) {
        const li = document.createElement("li");
        li.style.setProperty("--c", TYPES[e.type].css);
        const dot = document.createElement("i");
        const body = document.createElement("div");
        const day = new Date(e.startLocal.slice(0, 10) + "T12:00:00")
            .toLocaleDateString("en-GB", { weekday: "short" });
        const on = e._s <= t && t < e._e ? ", on now" : "";
        body.textContent = e.title;
        const small = document.createElement("small");
        small.textContent = `${day} ${fmtTime(e.startLocal)} to ${fmtTime(e.endLocal)}, ${TYPES[e.type].label}${e.venue ? ", " + e.venue : ""}${on}`;
        body.append(small);
        li.append(dot, body);
        ul.append(li);
    }
    $("cardRoute").textContent = state.routeText || "";
}

/* ---- selection and keyboard navigation ---- */
const venueWorld = (v) => model.localToWorld(
    new THREE.Vector3(v.local[0], (v.ground + v.top) / 2, v.local[2]));

function screenPos(v) {
    const p = venueWorld(v).project(camera);
    if (p.z > 1) return null;
    return { x: (p.x * 0.5 + 0.5) * innerWidth, y: (-p.y * 0.5 + 0.5) * innerHeight };
}
function select(v) {
    state.selected = v;
    clearRoute();
    if (v && v.local) {
        focusTarget.x = v.local[0];
        focusTarget.z = v.local[2];
        focusTarget.s = 1;
    }
    applyStyles();
}

function clearSelection() {
    state.selected = null;
    clearRoute();
    focusTarget.x = 0;
    focusTarget.z = 0;
    focusTarget.s = 1;
    applyStyles();
}

function navigate(dir) {
    const list = venues.filter((v) => v.visible);
    if (!list.length) { toast("No venues match the current filters."); return; }
    if (!state.selected) {
        const sc = stageScreen();
        let best = null, bd = Infinity;
        for (const v of list) {
            const s = screenPos(v);
            if (!s) continue;
            const d = Math.hypot(s.x - sc.x, s.y - sc.y);
            if (d < bd) { bd = d; best = v; }
        }
        select(best || list[0]);
        return;
    }
    const cur = screenPos(state.selected);
    let best = null, bestScore = Infinity;
    if (cur) {
        for (const v of list) {
            if (v === state.selected) continue;
            const s = screenPos(v);
            if (!s) continue;
            const dx = s.x - cur.x, dy = s.y - cur.y;
            const along = dx * dir[0] + dy * dir[1];
            if (along <= 0) continue;
            const perp = Math.abs(-dx * dir[1] + dy * dir[0]);
            const score = along + 2 * perp;
            if (score < bestScore) { bestScore = score; best = v; }
        }
    }
    if (!best) {   // nothing further that way: step through the list instead
        const order = [...list].sort((a, b) => a.local[0] - b.local[0] || a.local[2] - b.local[2]);
        const i = order.indexOf(state.selected);
        const step = dir[0] + dir[1] > 0 ? 1 : -1;
        best = order[(i + step + order.length) % order.length];
    }
    if (best !== state.selected) select(best);
}

/* ---- fixed camera and stage ---- */
const _p = new THREE.Vector3();

/**
 * Place the camera once so the whole disc is visible, tilted to PITCH, with the
 * disc shifted off-centre: to the right on wide screens (text column on the
 * left stays clear), to the top on tall ones (text goes underneath).
 */
function layoutStage() {
    const aspect = innerWidth / innerHeight;
    camera.aspect = aspect;
    camera.clearViewOffset();
    camera.updateProjectionMatrix();

    const wide = aspect >= 1.2;
    const xc = wide ? 0.3 : 0;          // disc centre in NDC (-1..1)
    const yTarget = wide ? 0 : 0.3;
    const limit = 0.92;                 // keep the disc this far inside the screen edge
    let yc = yTarget;

    const dir = new THREE.Vector3(0, Math.sin(PITCH), Math.cos(PITCH));
    let D = STAGE_RADIUS * 1.2;
    for (let i = 0; i < 120; i++) {
        camera.position.copy(dir).multiplyScalar(D);
        camera.lookAt(0, 0, 0);
        camera.updateMatrixWorld();
        let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
        for (let k = 0; k < 96; k++) {
            const a = (k / 96) * Math.PI * 2;
            _p.set(Math.cos(a) * STAGE_RADIUS, 0, Math.sin(a) * STAGE_RADIUS).project(camera);
            minX = Math.min(minX, _p.x); maxX = Math.max(maxX, _p.x);
            minY = Math.min(minY, _p.y); maxY = Math.max(maxY, _p.y);
        }
        yc = yTarget - (minY + maxY) / 2;   // a tilted disc is not symmetric on screen: centre it
        if (maxX + xc <= limit && minX + xc >= -limit && maxY + yc <= limit && minY + yc >= -limit) break;
        D *= 1.02;
    }
    // A view offset translates the image without changing the perspective.
    camera.setViewOffset(innerWidth, innerHeight, -xc * innerWidth / 2, yc * innerHeight / 2, innerWidth, innerHeight);
}

function stageScreen() {
    const p = _p.set(0, 0, 0).project(camera);
    return { x: (p.x * 0.5 + 0.5) * innerWidth, y: (-p.y * 0.5 + 0.5) * innerHeight };
}

/** Ease the map toward its target and keep the focus point on the stage axis. */
function stepStage(dt, spinning) {
    const k = 1 - Math.exp(-FOCUS_RATE * dt);
    focus.x += (focusTarget.x - focus.x) * k;
    focus.z += (focusTarget.z - focus.z) * k;
    focus.s += (focusTarget.s - focus.s) * k;
    if (spinning) focus.theta += SPIN * dt;

    const c = Math.cos(focus.theta), sn = Math.sin(focus.theta);
    model.rotation.y = focus.theta;
    model.scale.setScalar(focus.s);
    // world = s * R_y(theta) * local + position; put the focus point at the origin
    model.position.set(
        -focus.s * (c * focus.x + sn * focus.z),
        -focus.s * base,
        -focus.s * (-sn * focus.x + c * focus.z),
    );
    model.updateWorldMatrix(true, false);
}

/** Only draw chunks that touch the visible disc. */
function cullChunks() {
    const r = (STAGE_RADIUS / focus.s) * 1.08;
    for (const o of chunkObjs) {
        const [x0, y0, x1, y1] = o.userData.bounds;      // east/north offsets from Grote Markt
        const zMin = -y1, zMax = -y0;                     // model z = -north
        const dx = Math.max(x0 - focus.x, 0, focus.x - x1);
        const dz = Math.max(zMin - focus.z, 0, focus.z - zMax);
        o.visible = Math.hypot(dx, dz) <= r;
    }
}

/* ---- start marker ---- */
const startMarker = new THREE.Group();
function buildStartMarker() {
    const mat = new THREE.MeshBasicMaterial({
        color: 0x9ff4ff, transparent: true, opacity: 0.85,
        blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
    });
    const bg = new THREE.CylinderGeometry(0.9, 0.9, 60, 6, 1, true);
    bg.translate(0, 30, 0);
    const rg = new THREE.RingGeometry(7, 9, 40);
    rg.rotateX(-Math.PI / 2);
    startMarker.add(new THREE.Mesh(bg, mat), new THREE.Mesh(rg, mat));
    model.add(startMarker);
    placeStart();
}
function placeStart() {
    startMarker.position.set(state.start.x, base + 0.5, state.start.z);
}

const localToLL = (x, z) => rdToLL(origin[0] + x, origin[1] - z);

function setStart(x, z, custom = true) {
    state.start = { x, z, custom };
    placeStart();
    if (state.selected && state.route) {
        clearTimeout(setStart.t);
        setStart.t = setTimeout(requestRoute, 250);
    }
}

/* ---- routing (OSRM foot profile, FOSSGIS public server) ---- */
let routeLine = null, routeDot = null, routePts = null, routeLen = 0, routeCum = null, routeAbort = null;

function clearRoute() {
    routeAbort?.abort();
    state.route = null;
    state.routeText = "";
    if (routeLine) { model.remove(routeLine); routeLine.geometry.dispose(); routeLine.material.dispose(); routeLine = null; }
    if (routeDot) { model.remove(routeDot); routeDot = null; }
    routePts = null;
    $("cardRoute").textContent = "";
}

function updateRouteResolution() {
    if (!routeLine) return;
    const s = renderer.getDrawingBufferSize(new THREE.Vector2());
    routeLine.material.resolution.set(s.x, s.y);
}

function drawRoute(points, info) {
    if (routeLine) { model.remove(routeLine); routeLine.geometry.dispose(); routeLine.material.dispose(); }
    if (routeDot) model.remove(routeDot);
    const flat = points.flatMap((p) => [p.x, base + 0.8, p.z]);
    const g = new LineGeometry();
    g.setPositions(flat);
    const m = new LineMaterial({
        color: 0xFF0000, linewidth: 10, transparent: false, opacity: 0.95,
        dashed: true, dashSize: 16, gapSize: 9, depthWrite: false, depthTest: false,
        // blending: THREE.AdditiveBlending,
    });
    routeLine = new Line2(g, m);
    routeLine.computeLineDistances();
    routeLine.renderOrder = 6;
    model.add(routeLine);
    updateRouteResolution();

    routePts = points;
    routeCum = [0];
    for (let i = 1; i < points.length; i++) {
        routeCum.push(routeCum[i - 1] + Math.hypot(points[i].x - points[i - 1].x, points[i].z - points[i - 1].z));
    }
    routeLen = routeCum[routeCum.length - 1];
    routeDot = null;
    // if (!reduceMotion) {
    //     routeDot = new THREE.Mesh(
    //         new THREE.SphereGeometry(3.2, 12, 12),
    //         new THREE.MeshBasicMaterial({ color: 0xFF0000, transparent: true, opacity: 0.95, blending: THREE.AdditiveBlending, depthTest: false }));
    //     routeDot.renderOrder = 7;
    //     model.add(routeDot);
    // }

    const mins = Math.max(1, Math.round(info.duration / 60));
    const dist = info.distance >= 1000 ? (info.distance / 1000).toFixed(1) + " km" : Math.round(info.distance) + " m";
    state.routeText = info.approx
        ? `About ${mins} min on foot, ${dist} in a straight line (routing service unavailable)`
        : `${mins} min on foot, ${dist}`;
    $("cardRoute").textContent = state.routeText;

    // Bring the whole route onto the stage: centre it and, if it is longer than
    // the disc, shrink the map so it fits.
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const p of points) { minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minZ = Math.min(minZ, p.z); maxZ = Math.max(maxZ, p.z); }
    const cx = (minX + maxX) / 2, cz = (minZ + maxZ) / 2;
    let reach = 0;
    for (const p of points) reach = Math.max(reach, Math.hypot(p.x - cx, p.z - cz));
    focusTarget.x = cx;
    focusTarget.z = cz;
    focusTarget.s = Math.max(0.15, Math.min(1, (STAGE_RADIUS * 0.8) / (reach + 25)));
}

async function requestRoute() {
    const v = state.selected;
    if (!v || !v.local) return;
    routeAbort?.abort();
    const ctrl = new AbortController();
    routeAbort = ctrl;

    const [slat, slon] = localToLL(state.start.x, state.start.z);
    const [elat, elon] = localToLL(v.local[0], v.local[2]);

    state.route = { pending: true };
    state.routeText = "Finding the walking route";
    $("cardRoute").textContent = state.routeText;

    const startPt = { x: state.start.x, z: state.start.z };
    const endPt = { x: v.local[0], z: v.local[2] };

    try {
        const url =
            `https://routing.openstreetmap.de/routed-foot/route/v1/driving/${slon},${slat};${elon},${elat}` +
            `?alternatives=false&geometries=geojson&steps=false&overview=full`;
        const res = await fetch(url, { signal: ctrl.signal });
        const data = await res.json();
        if (data.code !== "Ok" || !data.routes?.length) throw new Error(data.code || "no route");
        const r = data.routes[0];
        const pts = [
            startPt,
            ...r.geometry.coordinates.map(([lon, lat]) => {
                const [rx, ry] = llToRd(lat, lon);
                return { x: rx - origin[0], z: -(ry - origin[1]) };
            }),
            endPt,
        ];
        state.route = { ok: true };
        drawRoute(pts, { distance: r.distance, duration: r.duration, approx: false });
    } catch (err) {
        if (err.name === "AbortError") return;
        console.warn("Routing failed, drawing a straight line:", err);
        const d = Math.hypot(endPt.x - startPt.x, endPt.z - startPt.z);
        state.route = { ok: true, approx: true };
        drawRoute([startPt, endPt], { distance: d, duration: d / 1.35, approx: true });
    }
}

/* ---- start position: click the ground, or use the device location ---- */
const raycaster = new THREE.Raycaster();
let downAt = null;
renderer.domElement.addEventListener("pointerdown", (e) => { downAt = { x: e.clientX, y: e.clientY, t: performance.now() }; });
renderer.domElement.addEventListener("pointerup", (e) => {
    if (!downAt) return;
    const moved = Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y);
    const quick = performance.now() - downAt.t < 400;
    downAt = null;
    if (moved > 5 || !quick) return;
    const ndc = new THREE.Vector2((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    const hit = raycaster.intersectObjects(venueMeshes(), false)[0];
    if (hit) { select(hit.object.userData.venue); return; }
    const p = new THREE.Vector3();
    if (!raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), p)) return;
    model.worldToLocal(p);
    if (Math.hypot(p.x, p.z) > RENDER_RADIUS * 0.95) { toast("Pick a spot inside the map circle."); return; }
    setStart(p.x, p.z);
});

$("btnReset").addEventListener("click", (e) => { setStart(0, 0, false); e.currentTarget.blur(); });
$("btnLoc").addEventListener("click", (e) => {
    e.currentTarget.blur();
    if (!navigator.geolocation) { toast("This browser cannot share your location."); return; }
    navigator.geolocation.getCurrentPosition((pos) => {
        const [rx, ry] = llToRd(pos.coords.latitude, pos.coords.longitude);
        const x = rx - origin[0], z = -(ry - origin[1]);
        if (Math.hypot(x, z) > RENDER_RADIUS * 0.95) { toast("You are outside the map area, so the start stays where it is."); return; }
        setStart(x, z);
    }, (err) => toast("Could not get your location: " + err.message), { enableHighAccuracy: true, timeout: 10000 });
});

/* ---- keys ---- */
const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (ARROWS[e.key]) {
        e.preventDefault();
        $("help").classList.add("fade");
        navigate(ARROWS[e.key]);
    } else if (e.key === "Enter" || e.code === "Space") {
        e.preventDefault();
        if (state.selected) requestRoute();
        else toast("Choose a venue with the arrow keys first.");
    } else if (e.key === "Escape") {
        clearSelection();
    } else if (e.key === "p" || e.key === "P") {
        state.userPaused = !state.userPaused;
    }
});

/* ------------------------------------------------------------------ *
 * Boot: manifest, chunks inside the render radius, then TURF data
 * ------------------------------------------------------------------ */
const DATA_CACHE_NAME = "breda-turf-data-v1";

async function fetchJsonCached(url, { forceRefresh = false } = {}) {
    if (!("caches" in window)) {
        const res = await fetch(url, { cache: forceRefresh ? "reload" : "default" });
        if (!res.ok) throw new Error(`${res.status} ${url}`);
        return res.json();
    }

    const cache = await caches.open(DATA_CACHE_NAME);
    const req = new Request(url);

    if (!forceRefresh) {
        const cached = await cache.match(req);
        if (cached) {
            return cached.json();
        }
    }

    const res = await fetch(req, { cache: forceRefresh ? "reload" : "default" });
    if (!res.ok) throw new Error(`${res.status} ${url}`);
    await cache.put(req, res.clone());
    return res.json();
}

let buildingsByPandId = new Map();
async function loadBuildingsIndex(manifest) {
    if (!manifest.buildings) return;
    msgEl.textContent = "Loading buildings index...";
    try {
        const doc = await fetchJsonCached(DIR + manifest.buildings);
        buildingsIndex = Array.isArray(doc.buildings) ? doc.buildings : [];
        buildingsByPandId.clear();
        for (const bld of buildingsIndex) {
            if (bld && bld.pand_id != null) {
                buildingsByPandId.set(String(bld.pand_id), bld);
            }
        }
    } catch (err) {
        console.warn("Could not load buildings index:", err);
    }
}

async function loadTurf() {
    let data;
    msgEl.textContent = "Loading venues...";
    try {
        data = await fetchJsonCached(DIR + "turf/turf.json");
    } catch {
        return 0;
    }
    venues = data.venues || [];

    venues.forEach(createVenue);
    buildFilterUI();
    applyStyles();
    return venues.filter((v) => v.visible).length;
}
async function boot() {
    let manifest;
    try {
        const res = await fetch(DIR + "manifest.json");
        if (!res.ok) throw new Error(res.status);
        manifest = await res.json();
    } catch (err) {
        fail(
            `Could not load < code > ${DIR} manifest.json</code >.Put this page next to your export folder ` +
            `and open it through a local server, for example < code > python3 - m http.server</code > ` +
            `in this folder, then visit < code > http://localhost:8000/breda_hologram.html</code>. ` +
            `Use <code>?dir=folder-name</code> if the export folder has another name.`,
        );
        return;
    }

    origin = manifest.origin_rd || [0, 0];
    base = manifest.terrain_median_nap || 0;
    shared.uBase.value = base;
    // addBase(RENDER_RADIUS, base);
    buildStartMarker();

    // Fixed camera, disc fully visible and off to the side.
    controls.target.set(0, 0, 0);
    layoutStage();

    // Only load chunks that touch the render circle.
    const inRange = (c) => {
        const [x0, y0, x1, y1] = c.bounds;
        const dx = x0 <= 0 && 0 <= x1 ? 0 : Math.min(Math.abs(x0), Math.abs(x1));
        const dy = y0 <= 0 && 0 <= y1 ? 0 : Math.min(Math.abs(y0), Math.abs(y1));
        return Math.hypot(dx, dy) <= RENDER_RADIUS;
    };
    const centreDist = (c) => {
        const [x0, y0, x1, y1] = c.bounds;
        return Math.hypot((x0 + x1) / 2, (y0 + y1) / 2);
    };
    const queue = manifest.chunks.filter(inRange).sort((a, b) => centreDist(a) - centreDist(b));
    const total = queue.length;
    let done = 0, failed = 0;

    const tick = () => {
        barEl.style.width = (done / total) * 100 + "%";
        msgEl.textContent = `Loading chunks ${done} of ${total}`;
    };
    tick();

    async function loadChunk(c) {
        const jobs = [];
        if (c.glb) jobs.push(loadGLB(DIR + c.glb));
        if (c.building_lines) jobs.push(loadLines(DIR + c.building_lines, BUILDING_LINES));
        if (c.road_lines) jobs.push(loadLines(DIR + c.road_lines, ROAD_LINES));
        const parts = await Promise.allSettled(jobs);
        for (const p of parts) {
            if (p.status === "fulfilled") { p.value.userData.bounds = c.bounds; chunkObjs.push(p.value); model.add(p.value); }
            else { failed++; console.warn(`${c.id}:`, p.reason); }
        }
    }

    async function worker() {
        while (queue.length) {
            const c = queue.shift();
            await loadChunk(c);
            done++;
            tick();
        }
    }
    await Promise.all(Array.from({ length: CONCURRENCY }, worker));

    if (total && failed === total * 3) {
        fail(`No chunk files could be loaded from <code>${DIR}</code>. Check the browser console for details.`);
        return;
    }
    await loadBuildingsIndex(manifest);
    const shown = await loadTurf();
    setInterval(applyStyles, 30000);
    msgEl.textContent = venues.length
        ? `Ready, ${shown} venue${shown === 1 ? "" : "s"} in view`
        : "Ready. Run turf_data.py to add TURF venues.";
    setTimeout(() => statusEl.classList.add("done"), 1600);
    setTimeout(() => $("help").classList.add("fade"), 18000);
}

/* ------------------------------------------------------------------ *
 * Render loop
 * ------------------------------------------------------------------ */
const clock = new THREE.Clock();

function frame() {
    const dt = Math.min(clock.getDelta(), 0.1);
    const t = clock.elapsedTime;
    shared.uTime.value = t;
    const spinning = !dragging && !state.userPaused;
    stepStage(dt, spinning);
    cullChunks();

    if (state.selected && state.selected.ring.visible) {
        state.selected.ring.scale.setScalar(1 + 0.15 * Math.sin(t * 4));
    }
    if (routeLine && !reduceMotion) routeLine.material.dashOffset -= dt * 22;
    if (routeDot && routePts && routeLen > 0) {
        const s = (t * 140) % routeLen;
        let i = 1;
        while (i < routeCum.length - 1 && routeCum[i] < s) i++;
        const seg = routeCum[i] - routeCum[i - 1] || 1;
        const k = (s - routeCum[i - 1]) / seg;
        routeDot.position.set(
            routePts[i - 1].x + (routePts[i].x - routePts[i - 1].x) * k,
            base + 1.5,
            routePts[i - 1].z + (routePts[i].z - routePts[i - 1].z) * k);
    }

    // the start marker is not faded by a shader, so hide it when it is off the disc
    _p.copy(startMarker.position);
    model.localToWorld(_p);
    startMarker.visible = Math.hypot(_p.x, _p.z) <= STAGE_RADIUS * 0.97;

    if (ORBIT) controls.update();

    if (composer) composer.render();
    else renderer.render(scene, camera);

    requestAnimationFrame(frame);
}

frame();
boot();