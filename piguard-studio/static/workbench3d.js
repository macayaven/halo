import { getBreakoutSlot } from "./wiring-layout.js";
import { FEEDBACK_STATES, LCD_BACKLIGHT, feedbackLedMode } from "./feedback-console.js";

// Retry the renderer dependency graph with the same fresh suffix as this
// module. A successful graph is shared between the guide, Step 3 and export.
const revision = new URL(import.meta.url).search;
const [THREE, { OrbitControls }, { RoomEnvironment }, { buildRaspberryPi4B }, { buildGpioRibbonAndBreakout }] = await Promise.all([
  import(`./vendor/three.module.min.js${revision}`),
  import(`./vendor/OrbitControls.js${revision}`),
  import(`./vendor/RoomEnvironment.js${revision}`),
  import(`./raspberry-pi-4b.js${revision}`),
  import(`./gpio-breakout.js${revision}`),
]);


import { buildKitLcdHeader, renderKit } from "./freenove3d.js";
const consolePlan = JSON.parse(globalThis.document?.getElementById("kit-plan")?.textContent || "null");
const north = consolePlan ? "jihgf" : "abcde";
const south = consolePlan ? "edcba" : "fghij";
let focusedTerminals = [];

// Single source of truth for 830-tie-point MB-102 breadboard geometry and hole coordinates
const BB_ORIGIN_X = 2.8;
const BB_ORIGIN_Z = -0.25;
const BB_W = 5.8;
const BB_TOP_Y = 0.34;
const BB_CVS_W = 2048;
const BB_CVS_H = 512;
const BB_COL_START = 112;
const BB_COL_PITCH = 29.2;
const BB_TOP_ROW_START = 104;
const BB_BOT_ROW_START = 58;
const BB_ROW_PITCH = 78;
const BB_COL_STEP_WORLD = (BB_COL_PITCH / BB_CVS_W) * BB_W;
// Square 2.54 mm hole pitch, 7.62 mm across the DIP channel.
const BB_BANK_D = consolePlan ? BB_COL_STEP_WORLD * BB_CVS_H / BB_ROW_PITCH : 0.88;
const BB_BANK_OFFSET_Z = consolePlan ? (3 * BB_COL_STEP_WORLD +
  (BB_TOP_ROW_START + 4*BB_ROW_PITCH - BB_BOT_ROW_START) * BB_BANK_D / BB_CVS_H)/2 : 0.54;
const WIRING_VIEW_POSITION = [4.6, 6.95, 8.15];
const WIRING_VIEW_TARGET = [0.06, 0.35, 0.38];
const SETUP_VIEW_POSITION = [3.85, 7.3, 8.75];
const SETUP_VIEW_TARGET = [0.62, 0.35, 0.52];


export function breadboardHoleWorldPos(col, rowLetter) {
  const safeCol = Math.max(1, Math.min(63, Number(col) || 1));
  const rChar = String(rowLetter || "c").toLowerCase();
  const topRows = north;
  const botRows = south;
  const isTop = topRows.includes(rChar);
  const rIdx = isTop ? topRows.indexOf(rChar) : Math.max(0, botRows.indexOf(rChar));
  const cx = BB_COL_START + (safeCol - 1) * BB_COL_PITCH + 8;
  const cy = (isTop ? BB_TOP_ROW_START : BB_BOT_ROW_START) + rIdx * BB_ROW_PITCH + 8;
  const wx = (BB_ORIGIN_X - BB_W / 2) + (cx / BB_CVS_W) * BB_W;
  const bankCenterZ = BB_ORIGIN_Z + (isTop ? -BB_BANK_OFFSET_Z : BB_BANK_OFFSET_Z);
  const wz = (bankCenterZ - BB_BANK_D / 2) + (cy / BB_CVS_H) * BB_BANK_D;
  return new THREE.Vector3(wx, BB_TOP_Y, wz);
}

let renderer = null;
let scene = null;
let camera = null;
let controls = null;
let resizeObserver = null;
let pmremEnvRT = null;
let redrawWorkbench = () => {};

let pinRingMesh = null;
let bbPinRingMesh = null;
let ledDomeMesh = null;
let ledHaloLight = null;
let lcdTex = null;
let lcdCtx = null;
let dynamicGroup = null;
let studioWallMat = null;
let studioWallLightTex = null;
let studioWallDarkTex = null;
let currentThemeDark = false;
let sharedBrushedBrassMat = null;
let sharedBrushedSteelMat = null;
let sharedBrushedDarkSteelMat = null;
let cachedCatalog = [];
let cachedState = null;

const textures = {
  silicone: "/static/textures/esd_silicone_grain.jpg",
  steel: "/static/textures/brushed_steel.jpg",
  pcb: "/static/textures/green_pcb_macro.jpg",
  plastic: "/static/textures/matte_abs_plastic.jpg",
  wallLight: "/static/textures/studio_wall_light.jpg",
  wallDark: "/static/textures/studio_wall_dark.jpg",
  desk: "/static/textures/oak_desk.jpg",
};
const imageAssets = new Map();

function getImageAsset(url) {
  if (!imageAssets.has(url)) {
    const asset = { image: null, ready: null };
    asset.ready = new Promise((resolve) => {
      const image = new Image();
      image.onload = () => {
        asset.image = image;
        resolve(image);
      };
      image.onerror = () => resolve(null);
      image.src = url;
    });
    imageAssets.set(url, asset);
  }
  return imageAssets.get(url);
}

function loadImageAsset(url, onReady) {
  const asset = getImageAsset(url);
  if (asset.image) {
    onReady(asset.image);
    return;
  }
  asset.ready.then((image) => {
    if (!image) return; // Procedural textures remain available if a local image is missing.
    onReady(image);
    redrawWorkbench();
    redrawSetup();
  }).catch(() => { /* Keep the procedural texture if decoding or drawing fails. */ });
}

function loadTextureAsset(url, onReady) {
  loadImageAsset(url, (image) => {
    const texture = new THREE.Texture(image);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 4;
    texture.needsUpdate = true;
    onReady(texture);
  });
}

function renderVisibleFrames(canvas, draw) {
  let inViewport = false;
  let frame = null;

  function requestFrame() {
    if (!inViewport || document.hidden || frame !== null) return;
    frame = requestAnimationFrame(() => {
      frame = null;
      // A pane can be hidden before its IntersectionObserver notification is delivered.
      if (!inViewport || document.hidden || !canvas.getClientRects().length) return;
      try {
        draw();
      } catch (_) {
        canvas.dispatchEvent(new Event("piguard-render-error"));
      }
    });
  }

  function syncFrame() {
    if (inViewport && !document.hidden) requestFrame();
    else if (frame !== null) {
      cancelAnimationFrame(frame);
      frame = null;
    }
  }

  const observer = new IntersectionObserver(([entry]) => {
    inViewport = entry.isIntersecting;
    syncFrame();
  });
  observer.observe(canvas);
  document.addEventListener("visibilitychange", syncFrame);
  requestFrame.dispose = () => {
    observer.disconnect();
    document.removeEventListener("visibilitychange", syncFrame);
    if (frame !== null) cancelAnimationFrame(frame);
  };
  return requestFrame;
}

function disposeGroup(grp) {
  while (grp.children.length > 0) {
    const child = grp.children.pop();
    child.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => {
          if (m.userData && m.userData.shared) return;
          if (m.map) m.map.dispose();
          if (m.bumpMap) m.bumpMap.dispose();
          if (m.emissiveMap) m.emissiveMap.dispose();
          m.dispose();
        });
      }
    });
  }
}

function release3DView(webgl, world, orbit, sizeObserver, redraw, environment) {
  redraw.dispose?.();
  sizeObserver?.disconnect();
  orbit?.dispose();
  if (world) disposeGroup(world);
  environment?.dispose();
  if (webgl) {
    webgl.dispose();
    if (!webgl.getContext().isContextLost()) webgl.forceContextLoss();
  }
}

function makeWoodDeskTexture() {
  const cvs = document.createElement("canvas");
  cvs.width = 1024;
  cvs.height = 512;
  const ctx = cvs.getContext("2d");
  ctx.fillStyle = "#b48a5a";
  ctx.fillRect(0, 0, cvs.width, cvs.height);
  for (let i = 0; i < 180; i++) {
    const y = (i / 180) * cvs.height;
    const h = 2 + (i % 5);
    const tone = i % 3 === 0 ? "rgba(120, 82, 42, 0.16)" : "rgba(214, 178, 128, 0.12)";
    ctx.fillStyle = tone;
    ctx.fillRect(0, y, cvs.width, h);
  }
  for (let p = 0; p < 5; p++) {
    ctx.fillStyle = "rgba(84, 54, 24, 0.25)";
    ctx.fillRect(0, p * 102, cvs.width, 2);
  }
  const tex = new THREE.CanvasTexture(cvs);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function makeEsdMatTextures() {
  const w = 1536;
  const h = 896;
  const cvs = document.createElement("canvas");
  cvs.width = w;
  cvs.height = h;
  const ctx = cvs.getContext("2d");

  const drawMat = (grainImg = null) => {
    if (grainImg) {
      ctx.drawImage(grainImg, 0, 0, w, h);
      ctx.fillStyle = "rgba(18, 54, 72, 0.35)";
      ctx.fillRect(0, 0, w, h);
    } else {
      ctx.fillStyle = "#1c495e";
      ctx.fillRect(0, 0, w, h);
      for (let i = 0; i < 6500; i++) {
        const x = (i * 197) % w;
        const y = (i * 353) % h;
        ctx.fillStyle = i % 2 === 0 ? "rgba(255,255,255,0.024)" : "rgba(0,0,0,0.035)";
        ctx.fillRect(x, y, 2, 2);
      }
    }

    // Printed work area border & 25mm crosshair matrix
    ctx.strokeStyle = "rgba(186, 230, 253, 0.22)";
    ctx.lineWidth = 2;
    ctx.strokeRect(48, 48, w - 96, h - 96);

    ctx.strokeStyle = "rgba(186, 230, 253, 0.11)";
    ctx.lineWidth = 1;
    for (let x = 96; x < w - 96; x += 48) {
      ctx.beginPath();
      ctx.moveTo(x, 60);
      ctx.lineTo(x, h - 94);
      ctx.stroke();
    }
    for (let y = 96; y < h - 94; y += 48) {
      ctx.beginPath();
      ctx.moveTo(60, y);
      ctx.lineTo(w - 60, y);
      ctx.stroke();
    }

    // Precision front-edge 0..30 cm metric ruler: strictly ordered evenly spaced 2 cm numerals
    const rulerY = h - 78;
    const rulerLeft = 112;
    const cmStep = 38.5;
    const rulerRight = rulerLeft + 30 * cmStep;
    ctx.fillStyle = "rgba(10, 30, 44, 0.56)";
    ctx.fillRect(rulerLeft - 24, rulerY, (rulerRight - rulerLeft) + 96, 36);
    ctx.strokeStyle = "rgba(224, 242, 254, 0.72)";
    ctx.fillStyle = "rgba(240, 249, 255, 0.88)";
    ctx.lineWidth = 1.5;
    ctx.font = "bold 16px ui-monospace, monospace";
    ctx.textAlign = "center";
    for (let mm = 0; mm <= 300; mm += 5) {
      const x = rulerLeft + (mm / 10) * cmStep;
      const isCm = mm % 10 === 0;
      const isMajor5 = mm % 50 === 0;
      const tickH = isMajor5 ? 16 : isCm ? 11 : 6;
      ctx.beginPath();
      ctx.moveTo(x, rulerY);
      ctx.lineTo(x, rulerY + tickH);
      ctx.stroke();
      if (mm % 20 === 0) {
        ctx.fillText(String(mm / 10), x, rulerY + 30);
      }
    }
    ctx.textAlign = "left";
    ctx.fillText("cm", rulerRight + 30, rulerY + 26);

    ctx.fillStyle = "rgba(224, 242, 254, 0.72)";
    ctx.font = "bold 18px ui-sans-serif, system-ui, sans-serif";
    ctx.fillText("PIGUARD ESD-SAFE WORKSTATION MAT  |  500C HEAT RESISTANT", 72, 80);
  };

  drawMat();

  const bumpCvs = document.createElement("canvas");
  bumpCvs.width = 512;
  bumpCvs.height = 256;
  const bCtx = bumpCvs.getContext("2d");
  bCtx.fillStyle = "#808080";
  bCtx.fillRect(0, 0, 512, 256);
  for (let i = 0; i < 4000; i++) {
    const v = 122 + (i % 13);
    bCtx.fillStyle = `rgb(${v},${v},${v})`;
    bCtx.fillRect((i * 89) % 512, (i * 151) % 256, 2, 2);
  }

  const map = new THREE.CanvasTexture(cvs);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  loadImageAsset(textures.silicone, (img) => {
    drawMat(img);
    map.needsUpdate = true;
  });
  const bumpMap = new THREE.CanvasTexture(bumpCvs);
  return { map, bumpMap };
}

function makeSiliconeWallTexture() {
  const w = 512;
  const h = 256;
  const cvs = document.createElement("canvas");
  cvs.width = w;
  cvs.height = h;
  const ctx = cvs.getContext("2d");

  const drawWall = (grainImg = null) => {
    if (grainImg) {
      ctx.drawImage(grainImg, 0, 0, w, h);
      ctx.fillStyle = "rgba(6, 20, 32, 0.56)";
      ctx.fillRect(0, 0, w, h);
    } else {
      ctx.fillStyle = "#0e2c3d";
      ctx.fillRect(0, 0, w, h);
      for (let i = 0; i < 6000; i++) {
        const x = (i * 137) % w;
        const y = (i * 251) % h;
        ctx.fillStyle = i % 2 === 0 ? "rgba(255,255,255,0.025)" : "rgba(0,0,0,0.045)";
        ctx.fillRect(x, y, 2, 2);
      }
    }
    ctx.fillStyle = "rgba(186, 230, 253, 0.12)";
    ctx.fillRect(0, 0, w, 12);
    ctx.fillStyle = "rgba(0, 0, 0, 0.24)";
    ctx.fillRect(0, h - 14, w, 14);
  };
  drawWall();

  const bCvs = document.createElement("canvas");
  bCvs.width = w;
  bCvs.height = h;
  const bCtx = bCvs.getContext("2d");
  bCtx.fillStyle = "#808080";
  bCtx.fillRect(0, 0, w, h);
  for (let i = 0; i < 6000; i++) {
    const x = (i * 137) % w;
    const y = (i * 251) % h;
    const v = 114 + (i % 26);
    bCtx.fillStyle = `rgb(${v},${v},${v})`;
    bCtx.fillRect(x, y, 2, 2);
  }

  const map = new THREE.CanvasTexture(cvs);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(3, 1);
  map.anisotropy = 4;
  loadImageAsset(textures.silicone, (img) => {
    drawWall(img);
    map.needsUpdate = true;
  });

  const bumpMap = new THREE.CanvasTexture(bCvs);
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.RepeatWrapping;
  bumpMap.repeat.set(3, 1);
  return { map, bumpMap };
}

function makeStudioWallTexture(isDark) {
  const w = 1024;
  const h = 512;
  const cvs = document.createElement("canvas");
  cvs.width = w;
  cvs.height = h;
  const ctx = cvs.getContext("2d");

  ctx.fillStyle = isDark ? "#1a2332" : "#ddd7ce";
  ctx.fillRect(0, 0, w, h);

  // Subtle architectural panel grid + warm concrete / plaster mineral grain
  for (let i = 0; i < 9000; i++) {
    const x = (i * 173) % w;
    const y = (i * 317) % h;
    ctx.fillStyle = isDark
      ? i % 2 === 0 ? "rgba(255,255,255,0.018)" : "rgba(0,0,0,0.04)"
      : i % 2 === 0 ? "rgba(255,255,255,0.045)" : "rgba(110,98,84,0.032)";
    ctx.fillRect(x, y, 2, 2);
  }

  // Acoustic / architectural horizontal and vertical wall panel seams
  ctx.strokeStyle = isDark ? "rgba(148, 163, 184, 0.14)" : "rgba(120, 108, 92, 0.18)";
  ctx.lineWidth = 2;
  for (let x = 128; x < w; x += 256) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  for (let y = 128; y < h; y += 160) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  // Subtle top vignette gradient
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, isDark ? "rgba(10,15,24,0.28)" : "rgba(120,110,98,0.12)");
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  const map = new THREE.CanvasTexture(cvs);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;

  const bCvs = document.createElement("canvas");
  bCvs.width = 512;
  bCvs.height = 256;
  const bCtx = bCvs.getContext("2d");
  bCtx.fillStyle = "#808080";
  bCtx.fillRect(0, 0, 512, 256);
  for (let i = 0; i < 4000; i++) {
    const v = 120 + (i % 17);
    bCtx.fillStyle = `rgb(${v},${v},${v})`;
    bCtx.fillRect((i * 97) % 512, (i * 193) % 256, 2, 2);
  }
  const bumpMap = new THREE.CanvasTexture(bCvs);
  return { map, bumpMap };
}

function makeBrushedMetalTextures(baseHex = "#d1d9e4", grainStrength = 1, isBrass = false) {
  const size = 512;
  const cvs = document.createElement("canvas");
  cvs.width = size;
  cvs.height = size;
  const ctx = cvs.getContext("2d");
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, size, size);

  const rCvs = document.createElement("canvas");
  rCvs.width = size;
  rCvs.height = size;
  const rCtx = rCvs.getContext("2d");
  rCtx.fillStyle = isBrass ? "rgb(66,66,66)" : "rgb(72,72,72)";
  rCtx.fillRect(0, 0, size, size);

  const bCvs = document.createElement("canvas");
  bCvs.width = size;
  bCvs.height = size;
  const bCtx = bCvs.getContext("2d");
  bCtx.fillStyle = "#808080";
  bCtx.fillRect(0, 0, size, size);

  const drawMetalBase = (steelImg = null) => {
    if (steelImg && !isBrass) {
      ctx.drawImage(steelImg, 0, 0, size, size);
      ctx.fillStyle = baseHex === "#9aa5b5" ? "rgba(30, 41, 59, 0.25)" : "rgba(255, 255, 255, 0.08)";
      ctx.fillRect(0, 0, size, size);
    } else {
      ctx.fillStyle = baseHex;
      ctx.fillRect(0, 0, size, size);
      for (let y = 0; y < size; y++) {
        const wave = Math.sin(y * 0.43) * 0.5 + Math.cos(y * 1.17) * 0.5;
        const alpha = (0.04 + Math.abs(wave) * 0.06) * grainStrength;
        ctx.fillStyle = wave >= 0 ? `rgba(255,255,255,${alpha})` : `rgba(15,23,42,${alpha * 0.9})`;
        ctx.fillRect(0, y, size, 1);
      }
      for (let i = 0; i < 1800; i++) {
        const sx = (i * 193) % size;
        const sy = (i * 311) % size;
        const sw = 18 + (i % 64);
        ctx.fillStyle = i % 2 === 0 ? "rgba(255,255,255,0.05)" : "rgba(0,0,0,0.05)";
        ctx.fillRect(sx, sy, sw, 1);
      }
    }
  };
  drawMetalBase();

  for (let y = 0; y < size; y++) {
    const wave = Math.sin(y * 0.43) * 0.5 + Math.cos(y * 1.17) * 0.5;
    const rv = Math.max(36, Math.min(130, Math.round((isBrass ? 68 : 74) + wave * 28 * grainStrength)));
    rCtx.fillStyle = `rgb(${rv},${rv},${rv})`;
    rCtx.fillRect(0, y, size, 1);

    const bv = Math.max(96, Math.min(160, Math.round(128 + wave * 20 * grainStrength)));
    bCtx.fillStyle = `rgb(${bv},${bv},${bv})`;
    bCtx.fillRect(0, y, size, 1);
  }

  const map = new THREE.CanvasTexture(cvs);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  if (!isBrass) {
    loadImageAsset(textures.steel, (img) => {
      drawMetalBase(img);
      map.needsUpdate = true;
    });
  }
  const roughnessMap = new THREE.CanvasTexture(rCvs);
  const bumpMap = new THREE.CanvasTexture(bCvs);
  return { map, roughnessMap, bumpMap };
}

function makePortCageTexture(isEthernet = false) {
  const w = 256;
  const h = 256;
  const cvs = document.createElement("canvas");
  cvs.width = w;
  cvs.height = h;
  const ctx = cvs.getContext("2d");

  const drawCage = (steelImg = null) => {
    if (steelImg) {
      ctx.drawImage(steelImg, 0, 0, w, h);
      ctx.fillStyle = isEthernet ? "rgba(241, 245, 249, 0.14)" : "rgba(15, 23, 42, 0.12)";
      ctx.fillRect(0, 0, w, h);
    } else {
      ctx.fillStyle = isEthernet ? "#cfd8e3" : "#bcc6d4";
      ctx.fillRect(0, 0, w, h);
      for (let x = 0; x < w; x += 2) {
        ctx.fillStyle = x % 4 === 0 ? "rgba(255,255,255,0.06)" : "rgba(15,23,42,0.05)";
        ctx.fillRect(x, 0, 1, h);
      }
    }
    // Folded stamped sheet-metal seams & spring-tab cutouts
    ctx.strokeStyle = "rgba(51, 65, 85, 0.62)";
    ctx.lineWidth = 4;
    ctx.strokeRect(14, 14, w - 28, h - 28);
    ctx.fillStyle = "#334155";
    ctx.fillRect(68, 22, 42, 12);
    ctx.fillRect(146, 22, 42, 12);
    ctx.fillRect(118, h - 42, 20, 26);
  };
  drawCage();

  const bCvs = document.createElement("canvas");
  bCvs.width = w;
  bCvs.height = h;
  const bCtx = bCvs.getContext("2d");
  bCtx.fillStyle = "#808080";
  bCtx.fillRect(0, 0, w, h);
  bCtx.strokeStyle = "#484848";
  bCtx.lineWidth = 5;
  bCtx.strokeRect(14, 14, w - 28, h - 28);
  bCtx.fillStyle = "#303030";
  bCtx.fillRect(68, 22, 42, 12);
  bCtx.fillRect(146, 22, 42, 12);

  const map = new THREE.CanvasTexture(cvs);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  loadImageAsset(textures.steel, (img) => {
    drawCage(img);
    map.needsUpdate = true;
  });
  const bumpMap = new THREE.CanvasTexture(bCvs);
  return { map, bumpMap };
}

function makeRfShieldTexture() {
  const w = 256;
  const h = 256;
  const cvs = document.createElement("canvas");
  cvs.width = w;
  cvs.height = h;
  const ctx = cvs.getContext("2d");

  const drawRf = (steelImg = null) => {
    if (steelImg) {
      ctx.drawImage(steelImg, 0, 0, w, h);
      ctx.fillStyle = "rgba(226, 232, 240, 0.14)";
      ctx.fillRect(0, 0, w, h);
    } else {
      ctx.fillStyle = "#cbd5e1";
      ctx.fillRect(0, 0, w, h);
      for (let y = 0; y < h; y += 2) {
        ctx.fillStyle = y % 4 === 0 ? "rgba(255,255,255,0.06)" : "rgba(15,23,42,0.04)";
        ctx.fillRect(0, y, w, 1);
      }
    }
    ctx.strokeStyle = "rgba(51, 65, 85, 0.65)";
    ctx.lineWidth = 5;
    ctx.strokeRect(14, 14, w - 28, h - 28);
    [[28, 28], [w - 28, 28], [28, h - 28], [w - 28, h - 28]].forEach(([dx, dy]) => {
      ctx.fillStyle = "#475569";
      ctx.beginPath();
      ctx.arc(dx, dy, 8, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.fillStyle = "#1e293b";
    ctx.font = "bold 20px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText("CYW43455", w / 2, 110);
    ctx.font = "16px ui-monospace, monospace";
    ctx.fillText("Wi-Fi / BT", w / 2, 144);
  };
  drawRf();

  const map = new THREE.CanvasTexture(cvs);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  loadImageAsset(textures.steel, (img) => {
    drawRf(img);
    map.needsUpdate = true;
  });
  return map;
}

function makeLcdPcbTexture() {
  const w = 1024;
  const h = 420;
  const cvs = document.createElement("canvas");
  cvs.width = w;
  cvs.height = h;
  const ctx = cvs.getContext("2d");

  const drawLcdPcb = (pcbImg = null) => {
    if (pcbImg) {
      ctx.drawImage(pcbImg, 0, 0, w, h);
    } else {
      ctx.fillStyle = "#146c35";
      ctx.fillRect(0, 0, w, h);
    }

    // White silkscreen border + I2C LCD1602 legend
    ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
    ctx.lineWidth = 3;
    ctx.strokeRect(14, 14, w - 28, h - 28);

    // Copper traces from 16 top header pads downward toward LCD bezel + SMD resistor array
    ctx.strokeStyle = "#22a054";
    ctx.lineWidth = 3;
    const labels = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16"];
    const names = ["VSS", "VDD", "V0", "RS", "RW", "E", "D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "A", "K"];
    for (let i = 0; i < 16; i++) {
      const px = 162 + i * 36.2;
      ctx.beginPath();
      ctx.moveTo(px, 34);
      ctx.lineTo(px, 95);
      ctx.stroke();

      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 12px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(labels[i], px, 58);
      ctx.fillText(names[i], px, 74);
    }

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 18px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.fillText(consolePlan ? "1602IIC" : "1602A-I2C v2.0", 780, 44);
    ctx.fillText("J1", 118, 42);

    // SMD resistors R1..R7 along bottom-right margin + corner brass pads
    for (let r = 0; r < 6; r++) {
      const rx = 760 + r * 34;
      ctx.fillStyle = "#eab308";
      ctx.fillRect(rx, 370, 22, 12);
      ctx.fillStyle = "#111827";
      ctx.fillRect(rx + 4, 370, 14, 12);
    }
    [[44, 44], [w - 44, 44], [44, h - 44], [w - 44, h - 44]].forEach(([cx, cy]) => {
      ctx.fillStyle = "#eab308";
      ctx.beginPath();
      ctx.arc(cx, cy, 18, 0, Math.PI * 2);
      ctx.fill();
    });
  };
  drawLcdPcb();

  const tex = new THREE.CanvasTexture(cvs);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  loadImageAsset(textures.pcb, (img) => {
    drawLcdPcb(img);
    tex.needsUpdate = true;
  });
  return tex;
}

function makeRgbLedPcbTexture() {
  const w = 256;
  const h = 224;
  const cvs = document.createElement("canvas");
  cvs.width = w;
  cvs.height = h;
  const ctx = cvs.getContext("2d");

  const drawLedPcb = (pcbImg = null) => {
    if (pcbImg) {
      ctx.drawImage(pcbImg, 0, 0, w, h);
    } else {
      ctx.fillStyle = "#146c35";
      ctx.fillRect(0, 0, w, h);
    }
    ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
    ctx.lineWidth = 4;
    ctx.strokeRect(10, 10, w - 20, h - 20);

    // Copper traces under the physical lead and resistor models.
    ctx.strokeStyle = "#22a054";
    ctx.lineWidth = 5;
    [54, 103, 153, 202].forEach((lx) => {
      ctx.beginPath();
      ctx.moveTo(lx, 21);
      ctx.lineTo(lx, 148);
      ctx.stroke();
    });

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 20px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("RGB LED", w / 2, 197);
    ctx.font = "bold 18px ui-monospace, monospace";
    [["R", 54], ["G", 103], ["B", 153], ["-", 202]].forEach(([lbl, x]) => {
      ctx.fillText(lbl, x, 166);
      ctx.fillStyle = "#eab308";
      ctx.beginPath();
      ctx.arc(x, 148, 9, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
    });
  };
  drawLedPcb();

  const tex = new THREE.CanvasTexture(cvs);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  loadImageAsset(textures.pcb, (img) => {
    drawLedPcb(img);
    tex.needsUpdate = true;
  });
  return tex;
}

function makeSocLabelTexture() {
  const cvs = document.createElement("canvas");
  cvs.width = 256;
  cvs.height = 256;
  const ctx = cvs.getContext("2d");

  const drawSoc = (steelImg = null) => {
    if (steelImg) {
      ctx.drawImage(steelImg, 0, 0, 256, 256);
    } else {
      ctx.fillStyle = "#c2ccd8";
      ctx.fillRect(0, 0, 256, 256);
      for (let y = 0; y < 256; y += 2) {
        ctx.fillStyle = y % 4 === 0 ? "rgba(255,255,255,0.09)" : "rgba(0,0,0,0.045)";
        ctx.fillRect(0, y, 256, 1);
      }
    }
    ctx.strokeStyle = "rgba(71, 85, 105, 0.55)";
    ctx.lineWidth = 6;
    ctx.strokeRect(10, 10, 236, 236);
    ctx.fillStyle = "#1e293b";
    ctx.font = "bold 22px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText("BROADCOM", 128, 104);
    ctx.font = "bold 21px ui-monospace, monospace";
    ctx.fillText("BCM2711", 128, 138);
    ctx.font = "15px ui-monospace, monospace";
    ctx.fillText("ARM Cortex-A72", 128, 172);
  };
  drawSoc();

  const tex = new THREE.CanvasTexture(cvs);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  loadImageAsset(textures.steel, (img) => {
    drawSoc(img);
    tex.needsUpdate = true;
  });
  return tex;
}

function makeBreadboardBlockTexture(isRail, labels, isTopBank = true) {
  const cvs = document.createElement("canvas");
  cvs.width = BB_CVS_W;
  cvs.height = isRail ? 220 : BB_CVS_H;
  const ctx = cvs.getContext("2d");
  const holes = [];
  if (isRail) {
    for (let group = 0; group < 10; group++) {
      for (let index = 0; index < 5; index++) holes.push([122 + group * 184 + index * 32, 80], [122 + group * 184 + index * 32, 146]);
    }
  } else {
    const rowStart = isTopBank ? BB_TOP_ROW_START : BB_BOT_ROW_START;
    for (let col = 0; col < 63; col++) {
      for (let row = 0; row < 5; row++) holes.push([BB_COL_START + col * BB_COL_PITCH + 8, rowStart + row * BB_ROW_PITCH + 8]);
    }
  }

  const drawBoard = (absImg = null) => {
    ctx.fillStyle = "#ece6d8";
    ctx.fillRect(0, 0, cvs.width, cvs.height);
    if (absImg) {
      ctx.globalAlpha = 0.21;
      ctx.drawImage(absImg, 0, 0, cvs.width, cvs.height);
      ctx.globalAlpha = 1;
    }

    // A soft shade around each drilled aperture describes the chamfer in the ABS.
    for (const [x, y] of holes) {
      const railYScale = isRail ? 1 : 1.24;
      const shade = ctx.createLinearGradient(x, y - 15 * railYScale, x, y + 15 * railYScale);
      shade.addColorStop(0, "#e1ddcf");
      shade.addColorStop(0.5, "#a9a495");
      shade.addColorStop(1, "#faf5e8");
      ctx.fillStyle = shade;
      ctx.fillRect(x - 10, y - 15 * railYScale, 20, 30 * railYScale);
    }

    ctx.textAlign = "center";
    if (isRail) {
      ctx.strokeStyle = "#b93c37";
      ctx.lineWidth = 9;
      ctx.beginPath();
      ctx.moveTo(88, 30);
      ctx.lineTo(cvs.width - 88, 30);
      ctx.stroke();
      ctx.strokeStyle = "#315b91";
      ctx.beginPath();
      ctx.moveTo(88, cvs.height - 30);
      ctx.lineTo(cvs.width - 88, cvs.height - 30);
      ctx.stroke();
      ctx.font = "bold 44px ui-sans-serif, sans-serif";
      for (const x of [42, cvs.width - 42]) {
        ctx.fillStyle = "#b93c37";
        ctx.fillText("+", x, 47);
        ctx.fillStyle = "#315b91";
        ctx.fillText("−", x, cvs.height - 15);
      }
    } else {
      const rowStart = isTopBank ? BB_TOP_ROW_START : BB_BOT_ROW_START;
      const numberPositions = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 63];
      ctx.strokeStyle = "rgba(44, 60, 63, 0.27)";
      ctx.lineWidth = 3;
      ctx.setLineDash([12, 12]);
      for (const col of numberPositions) {
        const x = BB_COL_START + (col - 1) * BB_COL_PITCH + 8;
        ctx.beginPath();
        ctx.moveTo(x, isTopBank ? 70 : 34);
        ctx.lineTo(x, isTopBank ? cvs.height - 16 : cvs.height - 62);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      ctx.fillStyle = "#25292d";
      ctx.font = "bold 46px ui-monospace, monospace";
      const numberY = isTopBank ? 57 : cvs.height - 20;
      for (const col of numberPositions) {
        ctx.fillText(String(col), BB_COL_START + (col - 1) * BB_COL_PITCH + 8, numberY);
      }
      ctx.font = "bold 46px ui-monospace, monospace";
      labels.forEach((label, index) => {
        const y = rowStart + index * BB_ROW_PITCH + 22;
        ctx.fillText(label, 45, y);
        ctx.fillText(label, cvs.width - 45, y);
      });
    }
  };
  drawBoard();

  const map = new THREE.CanvasTexture(cvs);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  loadImageAsset(textures.plastic, (img) => {
    drawBoard(img);
    map.needsUpdate = true;
  });
  return { map, holes };
}

function addBreadboardStrip(parent, texture, depth, center, plastic, socket, jaw) {
  const hX = BB_W / 2;
  const hZ = depth / 2;
  const profile = new THREE.Shape();
  profile.moveTo(-hX + 0.035, -hZ);
  profile.lineTo(hX - 0.035, -hZ);
  profile.quadraticCurveTo(hX, -hZ, hX, -hZ + 0.035);
  profile.lineTo(hX, hZ - 0.035);
  profile.quadraticCurveTo(hX, hZ, hX - 0.035, hZ);
  profile.lineTo(-hX + 0.035, hZ);
  profile.quadraticCurveTo(-hX, hZ, -hX, hZ - 0.035);
  profile.lineTo(-hX, -hZ + 0.035);
  profile.quadraticCurveTo(-hX, -hZ, -hX + 0.035, -hZ);

  const holeDepth = 0.083;
  const darkInserts = new THREE.InstancedMesh(new THREE.BoxGeometry(0.052, 0.010, 0.064), socket, texture.holes.length);
  const springContacts = new THREE.InstancedMesh(new THREE.BoxGeometry(0.012, 0.010, 0.031), jaw, texture.holes.length * 2);
  const matrix = new THREE.Matrix4();
  texture.holes.forEach(([px, py], index) => {
    const x = (px / texture.map.image.width - 0.5) * BB_W;
    const z = (py / texture.map.image.height - 0.5) * depth;
    const hole = new THREE.Path();
    hole.moveTo(x - 0.023, -z - 0.028);
    hole.lineTo(x - 0.023, -z + 0.028);
    hole.lineTo(x + 0.023, -z + 0.028);
    hole.lineTo(x + 0.023, -z - 0.028);
    hole.closePath();
    profile.holes.push(hole);
    darkInserts.setMatrixAt(index, matrix.makeTranslation(x, BB_TOP_Y - holeDepth, center + z));
    springContacts.setMatrixAt(index * 2, matrix.makeTranslation(x - 0.015, BB_TOP_Y - 0.056, center + z));
    springContacts.setMatrixAt(index * 2 + 1, matrix.makeTranslation(x + 0.015, BB_TOP_Y - 0.056, center + z));
  });

  const geometry = new THREE.ExtrudeGeometry(profile, { depth: 0.14, bevelEnabled: false, curveSegments: 4 });
  geometry.rotateX(-Math.PI / 2);
  const position = geometry.getAttribute("position");
  const uv = geometry.getAttribute("uv");
  const face = geometry.groups[0];
  for (let i = face.start; i < face.start + face.count; i++) {
    uv.setXY(i, 0.5 + position.getX(i) / BB_W, 0.5 - position.getZ(i) / depth);
  }
  // Shade the inside walls of the bores without tinting the outside walls of the strip.
  const sides = geometry.groups[1];
  const colors = new Float32Array(position.count * 3).fill(1);
  for (let i = sides.start; i < sides.start + sides.count; i++) {
    if (Math.abs(position.getX(i)) < hX - 0.065 && Math.abs(position.getZ(i)) < hZ - 0.035) {
      const value = position.getY(i) > 0.13 ? 0.54 : 0.044;
      colors.fill(value, i * 3, i * 3 + 3);
    }
  }
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  const faceMat = new THREE.MeshStandardMaterial({ map: texture.map, roughness: 0.65 });
  const strip = new THREE.Mesh(geometry, [faceMat, plastic]);
  strip.position.set(0, BB_TOP_Y - 0.14, center);
  strip.castShadow = true;
  strip.receiveShadow = true;
  parent.add(strip, darkInserts, springContacts);
}

function buildProjectBreadboard(parent) {
  const bbGroup = new THREE.Group();
  bbGroup.name = "830-point breadboard";
  bbGroup.position.set(BB_ORIGIN_X, 0, BB_ORIGIN_Z);
  parent.add(bbGroup);
  const bbSide = new THREE.MeshStandardMaterial({ color: "#d8d0bb", roughness: 0.64, vertexColors: true });
  const bbTrench = new THREE.MeshStandardMaterial({ color: "#b1aa9b", roughness: 0.73 });
  const bbSocket = new THREE.MeshStandardMaterial({ color: "#26272a", roughness: 0.82 });
  const bbJaw = new THREE.MeshStandardMaterial({ color: "#898b89", metalness: 0.51, roughness: 0.46 });
  const bbFloor = new THREE.Mesh(new THREE.BoxGeometry(BB_W, 0.194, consolePlan ? 1.87 : 3.0), bbTrench);
  bbFloor.position.y = 0.097;
  bbFloor.castShadow = true;
  bbFloor.receiveShadow = true;
  bbGroup.add(bbFloor);
  const rail = makeBreadboardBlockTexture(true, []);
  addBreadboardStrip(bbGroup, rail, consolePlan ? .31 : .46, consolePlan ? -.78 : -1.24, bbSide, bbSocket, bbJaw);
  addBreadboardStrip(bbGroup, rail, consolePlan ? .31 : .46, consolePlan ? .78 : 1.24, bbSide, bbSocket, bbJaw);
  addBreadboardStrip(bbGroup, makeBreadboardBlockTexture(false, [...north]), BB_BANK_D, -BB_BANK_OFFSET_Z, bbSide, bbSocket, bbJaw);
  addBreadboardStrip(bbGroup, makeBreadboardBlockTexture(false, [...south], false), BB_BANK_D, BB_BANK_OFFSET_Z, bbSide, bbSocket, bbJaw);
}

function breakoutHoleWorldPos(physicalPin, connection) {
  const { col, row } = getBreakoutSlot(physicalPin, connection);
  return breadboardHoleWorldPos(col, row);
}

function buildPiAndBreadboard(parent) {
  const piPinTips = buildRaspberryPi4B(parent, getPiModelMaterials());
  buildProjectBreadboard(parent);
  const breakoutPins = Array.from({ length: 40 }, (_, index) => breakoutHoleWorldPos(index + 1, "breakout"));
  buildGpioRibbonAndBreakout(THREE, parent, piPinTips, breakoutPins);
  if (consolePlan && parent === scene) {
    buildGpioRibbonAndBreakout(THREE, parent, piPinTips, breakoutPins, true).visible = false;
  }
}

function makeSpriteLabel(text, bgColor = "rgba(15, 23, 42, 0.90)", fgColor = "#f8fafc") {
  const cvs = document.createElement("canvas");
  const ctx = cvs.getContext("2d");
  ctx.font = "bold 24px ui-sans-serif, system-ui, sans-serif";
  const padX = 16;
  const tw = Math.ceil(ctx.measureText(text).width);
  cvs.width = tw + padX * 2;
  cvs.height = 42;
  ctx.fillStyle = bgColor;
  ctx.beginPath();
  ctx.roundRect(0, 0, cvs.width, cvs.height, 10);
  ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,0.24)";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = fgColor;
  ctx.font = "bold 24px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, cvs.width / 2, cvs.height / 2 + 1);
  const tex = new THREE.CanvasTexture(cvs);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set((cvs.width / cvs.height) * 0.34, 0.34, 1);
  sprite.renderOrder = 10;
  return sprite;
}

function drawLcdToCanvas(ctx, tex, line0, line1) {
  if (!ctx || !tex) return;
  ctx.fillStyle = LCD_BACKLIGHT;
  ctx.fillRect(0, 0, 512, 160);

  // Authentic 16x2 character matrix grid cells
  const cellW = 28;
  const cellH = 48;
  const startX = 24;
  for (let row = 0; row < 2; row++) {
    const cy = row === 0 ? 22 : 88;
    const str = ((row === 0 ? line0 : line1) || "").padEnd(16, " ").slice(0, 16);
    for (let col = 0; col < 16; col++) {
      const cx = startX + col * (cellW + 1.2);
      ctx.fillStyle = "rgba(96,165,250,0.22)";
      ctx.fillRect(cx, cy, cellW - 2, cellH);
      ctx.fillStyle = "#f0f9ff";
      ctx.font = "bold 36px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(str[col], cx + (cellW - 2) / 2, cy + cellH / 2 + 2);
    }
  }
  tex.needsUpdate = true;
}

function updateLcdScreen(line0, line1) {
  drawLcdToCanvas(lcdCtx, lcdTex, line0, line1);
}

function buildFeedbackConsole(parent, initialLedColor) {
  const feedback = new THREE.Group();
  feedback.name = "Feedback console";
  parent.add(feedback);
  const metal = new THREE.MeshStandardMaterial({ color: "#bfc7d1", metalness: 0.8, roughness: 0.35 });
  const brass = new THREE.MeshStandardMaterial({ color: "#d0a958", metalness: 0.72, roughness: 0.33 });
  const pcbEdge = new THREE.MeshStandardMaterial({ color: "#146c35", roughness: 0.42 });
  const resistorBody = new THREE.MeshStandardMaterial({ color: "#d6c5a3", roughness: 0.55 });
  const bands = ["#ac201f", "#ac201f", "#65401e", "#c5a537"]
    .map(color => new THREE.MeshStandardMaterial({ color, roughness: 0.49 }));

  const lcd = new THREE.Group();
  lcd.name = "I2C LCD1602";
  lcd.position.set(-2.3, 0.14, 2.42);
  feedback.add(lcd);
  const lcdTop = new THREE.MeshPhysicalMaterial({
    map: makeLcdPcbTexture(), roughness: 0.26, clearcoat: 0.6, clearcoatRoughness: 0.2,
  });
  const lcdPcb = new THREE.Mesh(new THREE.BoxGeometry(3.95, 0.11, 1.62),
    [pcbEdge, pcbEdge, lcdTop, pcbEdge, pcbEdge, pcbEdge]);
  lcdPcb.castShadow = true;
  lcdPcb.receiveShadow = true;
  lcd.add(lcdPcb);
  for (let i = 0; i < 16; i++) {
    const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.036, 0.12, 12), brass);
    pad.position.set(-1.35 + i * 0.14, 0.01, -0.71);
    lcd.add(pad);
  }
  for (const [x, z] of [[-1.82, -0.68], [1.82, -0.68], [-1.82, 0.68], [1.82, 0.68]]) {
    const standoff = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.24, 6), brass);
    standoff.position.set(x, -0.02, z);
    lcd.add(standoff);
  }
  const bezel = new THREE.Mesh(new THREE.BoxGeometry(3.45, 0.19, 1.18),
    new THREE.MeshStandardMaterial({ color: "#1a202c", roughness: 0.38, metalness: 0.45 }));
  bezel.position.set(0, 0.13, 0.03);
  bezel.castShadow = true;
  lcd.add(bezel);

  const screen = document.createElement("canvas");
  screen.width = 512;
  screen.height = 160;
  const lcdContext = screen.getContext("2d");
  const lcdTexture = new THREE.CanvasTexture(screen);
  lcdTexture.colorSpace = THREE.SRGBColorSpace;
  const face = new THREE.Mesh(new THREE.PlaneGeometry(3.12, 0.94), new THREE.MeshStandardMaterial({
    map: lcdTexture, emissive: "#0ea5e9", emissiveMap: lcdTexture, emissiveIntensity: 0.7,
    roughness: 0.64, envMapIntensity: 0.22,
  }));
  face.rotation.x = -Math.PI / 2;
  face.position.set(0, 0.23, 0.03);
  lcd.add(face);

  if (consolePlan) {
    buildKitLcdHeader(THREE, lcd, consolePlan);
    const setup = parent === setupScene
      ? renderKit(THREE, feedback, consolePlan, null, breadboardHoleWorldPos, addDuPontCable, initialLedColor, lcd)
      : null;
    return {lcdCtx:lcdContext, lcdTex:lcdTexture, ledDome:setup?.led, ledHalo:setup?.halo};
  }

  const backpack = new THREE.Group();
  backpack.name = "PCF8574 I²C backpack";
  backpack.position.set(0.65, -0.018, -0.875);
  lcd.add(backpack);
  const backpackTop = new THREE.MeshStandardMaterial({ map: makeSimpleSilkscreenTex("#194a3b", "I2C"), roughness: 0.53 });
  const daughterboard = new THREE.Mesh(new THREE.BoxGeometry(1.34, 0.075, 0.48),
    [pcbEdge, pcbEdge, backpackTop, pcbEdge, pcbEdge, pcbEdge]);
  const ioExpander = new THREE.Mesh(new THREE.BoxGeometry(0.35, 0.068, 0.155),
    new THREE.MeshStandardMaterial({ color: "#24272c", roughness: 0.62 }));
  ioExpander.position.set(-0.30, 0.067, 0.01);
  const i2cHeader = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.046, 0.12),
    new THREE.MeshStandardMaterial({ color: "#161b20", roughness: 0.57 }));
  i2cHeader.position.set(0.035, 0.057, -0.146);
  backpack.add(daughterboard, ioExpander, i2cHeader);

  const lcdConnections = [
    { x: -0.30, pin: 6, color: "#24262d" },
    { x: -0.076, pin: 2, color: "#dc2626" },
    { x: 0.148, pin: 3, color: "#2563eb" },
    { x: 0.372, pin: 5, color: "#eab308" },
  ];
  lcdConnections.forEach(({ x, pin, color }, index) => {
    const socket = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.077, 12), brass);
    socket.position.set(x, 0.090, -0.146);
    backpack.add(socket);
    const start = breakoutHoleWorldPos(pin, "console");
    const lane = index * 0.064;
    addDuPontCable(start,
      lcd.position.clone().add(backpack.position).add(new THREE.Vector3(x, 0.124, -0.146)), color, {
        targetGroup: feedback, physicalPin: pin, startName: "Console breakout plug", endName: "LCD module plug",
        // Bring the bundle around the front of the Pi without crossing its I/O ports.
        waypoints: [
          new THREE.Vector3(0.135 + lane, 0.61, start.z + 0.23),
          new THREE.Vector3(0.16 + lane, 0.48, 1.30 + lane),
          new THREE.Vector3(-0.30, 0.45, 1.54 + lane),
          new THREE.Vector3(-1.78, 0.47, 1.32 + lane),
        ],
      });
  });

  const led = new THREE.Group();
  led.name = "RGB LED resistor module";
  led.position.set(0.47, 0, 2.36);
  feedback.add(led);
  const ledTop = new THREE.MeshPhysicalMaterial({ map: makeRgbLedPcbTexture(), roughness: 0.28, clearcoat: 0.55 });
  const ledPcb = new THREE.Mesh(new THREE.BoxGeometry(0.83, 0.08, 1.12),
    [pcbEdge, pcbEdge, ledTop, pcbEdge, pcbEdge, pcbEdge]);
  ledPcb.position.y = 0.04;
  ledPcb.castShadow = true;
  led.add(ledPcb);

  const rgbConnections = [
    { x: -0.24, pin: 29, color: "#ef4444", resistor: true },
    { x: -0.08, pin: 31, color: "#22c55e", resistor: true },
    { x: 0.08, pin: 33, color: "#3b82f6", resistor: true },
    { x: 0.24, pin: 9, color: "#24262d", resistor: false },
  ];
  for (const { x, pin, color, resistor } of rgbConnections) {
    const lead = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, 0.64, 8), metal);
    lead.rotation.x = Math.PI / 2;
    lead.position.set(x, 0.124, -0.142);
    const ledLeg = new THREE.Mesh(new THREE.CylinderGeometry(0.013, 0.013, 0.20, 8), metal);
    ledLeg.position.set(x, 0.183, 0.178);
    const header = new THREE.Mesh(new THREE.BoxGeometry(0.059, 0.106, 0.059), brass);
    header.position.set(x, 0.11, -0.46);
    led.add(lead, ledLeg, header);
    if (resistor) {
      const body = new THREE.Mesh(new THREE.CylinderGeometry(0.047, 0.047, 0.22, 16), resistorBody);
      body.name = "220Ω series resistor";
      body.userData.physicalPin = pin;
      body.rotation.x = Math.PI / 2;
      body.position.set(x, 0.126, -0.173);
      led.add(body);
      bands.forEach((material, index) => {
        const band = new THREE.Mesh(new THREE.CylinderGeometry(0.049, 0.049, 0.024, 16), material);
        band.rotation.x = Math.PI / 2;
        band.position.set(x, 0.126, -0.252 + index * 0.048);
        led.add(band);
      });
    }
    addDuPontCable(breakoutHoleWorldPos(pin, "console"),
      led.position.clone().add(new THREE.Vector3(x, 0.14, -0.46)), color, {
        targetGroup: feedback, physicalPin: pin, startName: "Console breakout plug", endName: "RGB module plug",
        arcHeight: 0.82,
      });
  }

  const ledMat = new THREE.MeshPhysicalMaterial({
    color: initialLedColor, emissive: initialLedColor, emissiveIntensity: 0.75,
    roughness: 0.22, transmission: 0.35, transparent: true, opacity: 0.94,
  });
  const flange = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, 0.08, 24), ledMat);
  flange.position.set(0, 0.28, 0.178);
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.2, 0.22, 24), ledMat);
  body.position.set(0, 0.42, 0.178);
  const dome = new THREE.Mesh(new THREE.SphereGeometry(0.2, 24, 16), ledMat);
  dome.position.set(0, 0.53, 0.178);
  const halo = new THREE.PointLight(initialLedColor, 2.4, 4.2);
  halo.position.set(0, 0.9, 0.178);
  led.add(flange, body, dome, halo);
  return { lcdCtx: lcdContext, lcdTex: lcdTexture, ledDome: dome, ledHalo: halo };
}

function makeSimpleSilkscreenTex(bgColor, title, accentLine = "#ffffff") {
  const cvs = document.createElement("canvas");
  cvs.width = 256;
  cvs.height = 192;
  const ctx = cvs.getContext("2d");
  ctx.fillStyle = bgColor;
  ctx.fillRect(0, 0, 256, 192);
  ctx.strokeStyle = accentLine;
  ctx.lineWidth = 4;
  ctx.strokeRect(10, 10, 236, 172);
  ctx.fillStyle = accentLine;
  ctx.font = "bold 28px ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(title, 128, 96);
  const tex = new THREE.CanvasTexture(cvs);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

let piModelMaterials;
function getPiModelMaterials() {
  if (piModelMaterials) return piModelMaterials;
  const steel = makeBrushedMetalTextures("#d1d9e4", 1.0, false);
  const gold = makeBrushedMetalTextures("#c49b4e", 0.9, true);
  const cage = makePortCageTexture(true);
  piModelMaterials = {
    steel: new THREE.MeshStandardMaterial({
      map: steel.map, bumpMap: steel.bumpMap, bumpScale: 0.003,
      metalness: 0.88, roughness: 0.34,
    }),
    cage: new THREE.MeshStandardMaterial({
      map: cage.map, bumpMap: cage.bumpMap, bumpScale: 0.003,
      metalness: 0.83, roughness: 0.4,
    }),
    contact: new THREE.MeshStandardMaterial({
      color: "#eac67b", map: gold.map, metalness: 0.68, roughness: 0.32,
    }),
    socTop: new THREE.MeshStandardMaterial({
      map: makeSocLabelTexture(), metalness: 0.76, roughness: 0.39,
    }),
    rfTop: new THREE.MeshStandardMaterial({
      map: makeRfShieldTexture(), metalness: 0.8, roughness: 0.41,
    }),
  };
  Object.values(piModelMaterials).forEach((mat) => { mat.userData.shared = true; });
  return piModelMaterials;
}

function buildStaticWorkbench() {
  const steelTex = makeBrushedMetalTextures("#d1d9e4", 1.0, false);
  const darkSteelTex = makeBrushedMetalTextures("#9aa5b5", 1.15, false);
  const brassTex = makeBrushedMetalTextures("#eab308", 0.9, true);
  sharedBrushedSteelMat = new THREE.MeshStandardMaterial({
    color: "#ffffff",
    map: steelTex.map,
    roughnessMap: steelTex.roughnessMap,
    bumpMap: steelTex.bumpMap,
    bumpScale: 0.004,
    metalness: 0.88,
    roughness: 0.32,
  });
  sharedBrushedSteelMat.userData.shared = true;
  sharedBrushedDarkSteelMat = new THREE.MeshStandardMaterial({
    color: "#ffffff",
    map: darkSteelTex.map,
    roughnessMap: darkSteelTex.roughnessMap,
    bumpMap: darkSteelTex.bumpMap,
    bumpScale: 0.005,
    metalness: 0.84,
    roughness: 0.38,
  });
  sharedBrushedDarkSteelMat.userData.shared = true;
  sharedBrushedBrassMat = new THREE.MeshStandardMaterial({
    color: "#ffffff",
    map: brassTex.map,
    roughnessMap: brassTex.roughnessMap,
    bumpMap: brassTex.bumpMap,
    bumpScale: 0.004,
    metalness: 0.88,
    roughness: 0.28,
  });
  sharedBrushedBrassMat.userData.shared = true;

  // 0. Textured Studio Lab Backdrop Wall & Baseboard behind the desk (Gemini-generated panels + async swap)
  const lightWall = makeStudioWallTexture(false);
  const darkWall = makeStudioWallTexture(true);
  studioWallLightTex = lightWall.map;
  studioWallDarkTex = darkWall.map;
  studioWallMat = new THREE.MeshStandardMaterial({
    map: studioWallLightTex,
    bumpMap: lightWall.bumpMap,
    bumpScale: 0.008,
    roughness: 0.9,
    metalness: 0.02,
  });
  loadTextureAsset(textures.wallLight, (tex) => {
    studioWallLightTex = tex;
    if (!currentThemeDark && studioWallMat) {
      studioWallMat.map = tex;
      studioWallMat.needsUpdate = true;
    }
  });
  loadTextureAsset(textures.wallDark, (tex) => {
    studioWallDarkTex = tex;
    if (currentThemeDark && studioWallMat) {
      studioWallMat.map = tex;
      studioWallMat.needsUpdate = true;
    }
  });
  const wallMesh = new THREE.Mesh(new THREE.PlaneGeometry(30, 11), studioWallMat);
  wallMesh.position.set(0, 4.4, -5.55);
  wallMesh.receiveShadow = true;
  scene.add(wallMesh);

  const baseboard = new THREE.Mesh(
    new THREE.BoxGeometry(30, 0.34, 0.14),
    new THREE.MeshStandardMaterial({ color: "#334155", roughness: 0.72, metalness: 0.1 })
  );
  baseboard.position.set(0, -0.18, -5.48);
  baseboard.receiveShadow = true;
  scene.add(baseboard);

  // 1. Warm Natural Oak Studio Tabletop below the ESD mat
  const deskMat = new THREE.MeshStandardMaterial({
    map: makeWoodDeskTexture(),
    roughness: 0.72,
    metalness: 0.02,
  });
  loadTextureAsset(textures.desk, (tex) => {
    deskMat.map = tex;
    deskMat.needsUpdate = true;
  });
  const desk = new THREE.Mesh(new THREE.BoxGeometry(19.0, 0.28, 11.5), deskMat);
  desk.position.set(0, -0.25, 0.25);
  desk.receiveShadow = true;
  scene.add(desk);

  const deskFrontRail = new THREE.Mesh(
    new THREE.BoxGeometry(19.04, 0.34, 0.14),
    new THREE.MeshStandardMaterial({ color: "#4b3621", roughness: 0.65, metalness: 0.05 })
  );
  deskFrontRail.position.set(0, -0.26, 6.02);
  scene.add(deskFrontRail);

  // 2. Realistic Molded Silicone ESD Soldering Mat (S-160 style) with Distinct Elastomer Perimeter Walls
  const { map: esdMap, bumpMap: esdBump } = makeEsdMatTextures();
  const esdBaseMat = new THREE.MeshStandardMaterial({
    map: esdMap,
    bumpMap: esdBump,
    bumpScale: 0.012,
    roughness: 0.86,
    metalness: 0.04,
  });
  const wallSilicone = makeSiliconeWallTexture();
  const esdLipMat = new THREE.MeshStandardMaterial({
    color: "#ffffff",
    map: wallSilicone.map,
    bumpMap: wallSilicone.bumpMap,
    bumpScale: 0.014,
    roughness: 0.9,
    metalness: 0.02,
  });

  const matW = 13.4;
  const matD = 7.9;
  const matZ = 0.25;
  const matBase = new THREE.Mesh(new THREE.BoxGeometry(matW, 0.12, matD), esdBaseMat);
  matBase.position.set(0, -0.06, matZ);
  matBase.receiveShadow = true;
  matBase.castShadow = true;
  scene.add(matBase);

  // Raised molded silicone perimeter lip walls (noticeably darker textured elastomer border)
  [
    [0, matZ - matD / 2 + 0.08, matW, 0.16],
    [0, matZ + matD / 2 - 0.08, matW, 0.16],
  ].forEach(([lx, lz, lw, ld]) => {
    const lip = new THREE.Mesh(new THREE.BoxGeometry(lw, 0.085, ld), esdLipMat);
    lip.position.set(lx, 0.042, lz);
    lip.castShadow = true;
    lip.receiveShadow = true;
    scene.add(lip);
  });
  [
    [-matW / 2 + 0.08, matZ, 0.16, matD - 0.32],
    [matW / 2 - 0.08, matZ, 0.16, matD - 0.32],
  ].forEach(([lx, lz, lw, ld]) => {
    const lip = new THREE.Mesh(new THREE.BoxGeometry(lw, 0.085, ld), esdLipMat);
    lip.position.set(lx, 0.042, lz);
    lip.castShadow = true;
    lip.receiveShadow = true;
    scene.add(lip);
  });

  // Molded rear-right organizer trays + textured brushed ESD grounding snap stud
  const trayFloorMat = new THREE.MeshStandardMaterial({ color: "#0c2533", roughness: 0.92 });
  [4.3, 5.15, 6.0].forEach((tx) => {
    const rim = new THREE.Mesh(new THREE.BoxGeometry(0.76, 0.055, 0.62), esdLipMat);
    rim.position.set(tx, 0.027, -3.15);
    const floor = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.06, 0.48), trayFloorMat);
    floor.position.set(tx, 0.027, -3.15);
    scene.add(rim, floor);
  });
  const snapMetal = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.2, 0.05, 24), sharedBrushedSteelMat);
  snapMetal.position.set(6.1, 0.025, 3.6);
  const snapStud = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 0.08, 16), sharedBrushedSteelMat);
  snapStud.position.set(6.1, 0.04, 3.6);
  scene.add(snapMetal, snapStud);

  buildPiAndBreadboard(scene);

  pinRingMesh = new THREE.Mesh(
    new THREE.TorusGeometry(0.049, 0.014, 12, 24),
    new THREE.MeshBasicMaterial({ color: "#f59e0b" })
  );
  pinRingMesh.rotation.x = Math.PI / 2;
  pinRingMesh.visible = false;
  pinRingMesh.name = "Breakout pin highlight";
  scene.add(pinRingMesh);

  const piSprite = makeSpriteLabel("Raspberry Pi 4B GPIO");
  piSprite.position.set(-2.95, 0.72, -2.08);
  piSprite.name = "Pi connection label";
  scene.add(piSprite);

  bbPinRingMesh = new THREE.Mesh(
    new THREE.TorusGeometry(0.08, 0.018, 10, 22),
    new THREE.MeshBasicMaterial({ color: "#f59e0b" })
  );
  bbPinRingMesh.rotation.x = Math.PI / 2;
  bbPinRingMesh.visible = false;
  scene.add(bbPinRingMesh);

  const feedback = buildFeedbackConsole(scene, FEEDBACK_STATES.YELLOW.led);
  ({ lcdCtx, lcdTex, ledDome: ledDomeMesh, ledHalo: ledHaloLight } = feedback);
  updateLcdScreen("PIGUARD STUDIO", "SELECT STEP...");

  dynamicGroup = new THREE.Group();
  scene.add(dynamicGroup);
}

function buildComponent3D(deviceType, ghost, slot, routes) {
  const grp = new THREE.Group();
  const op = ghost ? 0.34 : 1.0;
  const tp = Boolean(ghost);
  const mkMat = (color, opts = {}) =>
    new THREE.MeshStandardMaterial({
      color,
      map: opts.map || null,
      roughness: opts.roughness ?? 0.38,
      metalness: opts.metalness ?? 0.1,
      transparent: tp,
      opacity: op,
    });

  const silverPin = ghost
    ? mkMat("#cbd5e1", { metalness: 0.88, roughness: 0.26 })
    : (sharedBrushedSteelMat || mkMat("#cbd5e1", { metalness: 0.88, roughness: 0.26 }));
  const goldPin = ghost
    ? mkMat("#eab308", { metalness: 0.88, roughness: 0.26 })
    : (sharedBrushedBrassMat || mkMat("#eab308", { metalness: 0.88, roughness: 0.26 }));
  const darkIc = mkMat("#111827", { roughness: 0.45 });

  routes.forEach(({ signal, destination }) => {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.22, 0.03), goldPin);
    leg.name = `${signal.name} signal terminal`;
    leg.position.set((destination.col - slot.col) * BB_COL_STEP_WORLD, 0.05, 0);
    grp.add(leg);
  });

  const bodyGrp = new THREE.Group();
  grp.add(bodyGrp);

  if (deviceType === "button") {
    const frame = new THREE.Mesh(new THREE.BoxGeometry(0.54, 0.06, 0.54), silverPin);
    frame.position.y = 0.14;
    const housing = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.14, 0.48), darkIc);
    housing.position.y = 0.22;
    const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.17, 0.18, 24), mkMat("#f59e0b", { roughness: 0.28 }));
    cap.position.y = 0.35;
    bodyGrp.add(frame, housing, cap);
  } else if (deviceType === "dht11") {
    const grilleCanvas = document.createElement("canvas");
    grilleCanvas.width = 128;
    grilleCanvas.height = 160;
    const gCtx = grilleCanvas.getContext("2d");
    gCtx.fillStyle = "#0ea5e9";
    gCtx.fillRect(0, 0, 128, 160);
    gCtx.fillStyle = "#082f49";
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 3; c++) {
        gCtx.fillRect(20 + c * 32, 20 + r * 30, 22, 18);
      }
    }
    const gTex = new THREE.CanvasTexture(grilleCanvas);
    gTex.colorSpace = THREE.SRGBColorSpace;
    const sideBlue = mkMat("#0284c7", { roughness: 0.35 });
    const cage = new THREE.Mesh(
      new THREE.BoxGeometry(0.52, 0.72, 0.28),
      [sideBlue, sideBlue, sideBlue, sideBlue, mkMat("#ffffff", { map: gTex }), sideBlue]
    );
    cage.position.y = 0.46;
    bodyGrp.add(cage);
  } else if (deviceType === "hcsr04") {
    const pcbTex = makeSimpleSilkscreenTex("#1d4ed8", "HC-SR04", "#93c5fd");
    const pcb = new THREE.Mesh(new THREE.BoxGeometry(0.98, 0.44, 0.07), mkMat("#ffffff", { map: pcbTex }));
    pcb.position.y = 0.38;
    const chrome = ghost ? mkMat("#e2e8f0", { metalness: 0.9, roughness: 0.24 }) : (sharedBrushedSteelMat || mkMat("#e2e8f0", { metalness: 0.9, roughness: 0.24 }));
    [-0.27, 0.27].forEach((ex) => {
      const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.17, 0.28, 24), chrome);
      barrel.rotation.x = Math.PI / 2;
      barrel.position.set(ex, 0.38, 0.15);
      const meshDark = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.12, 0.3, 18), darkIc);
      meshDark.rotation.x = Math.PI / 2;
      meshDark.position.set(ex, 0.38, 0.16);
      bodyGrp.add(barrel, meshDark);
    });
    const xtal = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.07, 0.07), chrome);
    xtal.position.set(0, 0.52, 0.06);
    bodyGrp.add(pcb, xtal);
  } else if (deviceType === "servo_sg90") {
    const sgMat = new THREE.MeshPhysicalMaterial({
      color: "#2563eb",
      roughness: 0.25,
      transmission: tp ? 0 : 0.25,
      transparent: true,
      opacity: tp ? op : 0.88,
    });
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.58, 0.34), sgMat);
    body.position.y = 0.4;
    const ears = new THREE.Mesh(new THREE.BoxGeometry(0.86, 0.06, 0.34), sgMat);
    ears.position.y = 0.52;
    const gear = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, 0.13, 18), sgMat);
    gear.position.set(-0.14, 0.74, 0);
    const horn = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.05, 0.12), mkMat("#f8fafc", { roughness: 0.3 }));
    horn.position.set(-0.02, 0.84, 0);
    bodyGrp.add(body, ears, gear, horn);
  } else if (deviceType === "motor_l293d") {
    const motorMat = ghost ? mkMat("#cbd5e1", { metalness: 0.86, roughness: 0.28 }) : (sharedBrushedDarkSteelMat || mkMat("#cbd5e1", { metalness: 0.86, roughness: 0.28 }));
    const can = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, 0.62, 24), motorMat);
    can.rotation.z = Math.PI / 2;
    can.position.set(-0.16, 0.39, 0);
    const bell = new THREE.Mesh(new THREE.CylinderGeometry(0.23, 0.23, 0.1, 24), darkIc);
    bell.rotation.z = Math.PI / 2;
    bell.position.set(0.16, 0.39, 0);
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 0.28, 12), silverPin);
    shaft.rotation.z = Math.PI / 2;
    shaft.position.set(-0.56, 0.39, 0);
    const l293d = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.12, 0.26), darkIc);
    l293d.position.set(0.3, 0.22, 0);
    bodyGrp.add(can, bell, shaft, l293d);
  } else if (deviceType === "stepper_28byj48") {
    const drum = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.28, 24), silverPin);
    drum.position.set(-0.2, 0.32, 0);
    const cap = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.2, 0.22), mkMat("#2563eb"));
    cap.position.set(-0.2, 0.32, -0.3);
    const brass = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.16, 16), goldPin);
    brass.position.set(-0.2, 0.5, 0.08);
    const driver = new THREE.Mesh(new THREE.BoxGeometry(0.33, 0.07, 0.46), mkMat("#2563eb"));
    driver.name = "ULN2003 driver board";
    driver.position.set(0.36, 0.16, 0);
    const driverChip = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.1, 0.2), darkIc);
    driverChip.position.set(0.36, 0.23, 0);
    bodyGrp.add(drum, cap, brass, driver, driverChip);
  } else if (deviceType === "relay") {
    const pcb = new THREE.Mesh(new THREE.BoxGeometry(0.88, 0.07, 0.58), mkMat("#15803d"));
    pcb.position.y = 0.17;
    const cubeTex = makeSimpleSilkscreenTex("#0284c7", "SRD-05V", "#e0f2fe");
    const cube = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.4, 0.42), mkMat("#ffffff", { map: cubeTex }));
    cube.position.set(-0.14, 0.4, 0);
    const term = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.25, 0.46), mkMat("#15803d"));
    term.position.set(0.28, 0.31, 0);
    [-0.13, 0, 0.13].forEach((tz) => {
      const screw = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 0.04, 12), silverPin);
      screw.position.set(0.28, 0.45, tz);
      bodyGrp.add(screw);
    });
    bodyGrp.add(pcb, cube, term);
  } else if (deviceType === "pir") {
    const pcb = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.07, 0.64), mkMat("#15803d"));
    pcb.position.y = 0.17;
    const dome = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.28, 1),
      mkMat("#f8fafc", { roughness: 0.22 })
    );
    dome.position.y = 0.25;
    bodyGrp.add(pcb, dome);
  } else if (deviceType === "mpu6050" || deviceType === "mfrc522" || deviceType === "adc") {
    const bg = deviceType === "mpu6050" ? "#1e3a8a" : deviceType === "adc" ? "#0f766e" : "#1d4ed8";
    const lbl = deviceType === "mpu6050" ? "GY-521" : deviceType === "adc" ? "ADS7830" : "RC522";
    const pcbTex = makeSimpleSilkscreenTex(bg, lbl, deviceType === "mfrc522" ? "#fbbf24" : "#e0f2fe");
    const pcb = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.07, 0.56), mkMat("#ffffff", { map: pcbTex }));
    pcb.position.y = 0.2;
    const chip = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.07, 0.22), darkIc);
    chip.position.y = 0.26;
    bodyGrp.add(pcb, chip);
    if (deviceType === "adc") {
      const knob = new THREE.Mesh(new THREE.CylinderGeometry(0.13, 0.14, 0.22, 18), darkIc);
      knob.position.set(-0.18, 0.32, 0);
      bodyGrp.add(knob);
    }
  } else if (deviceType === "led") {
    const ledM = mkMat("#ef4444", { roughness: 0.2 });
    const flange = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.06, 18), ledM);
    flange.position.y = 0.18;
    const cyl = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 0.2, 18), ledM);
    cyl.position.y = 0.31;
    const top = new THREE.Mesh(new THREE.SphereGeometry(0.11, 18, 12), ledM);
    top.position.y = 0.41;
    bodyGrp.add(flange, cyl, top);
  } else if (deviceType === "buzzer") {
    const bzTex = makeSimpleSilkscreenTex("#1e293b", "+ BUZZ", "#f8fafc");
    const drum = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.25, 0.25, 24), mkMat("#ffffff", { map: bzTex }));
    drum.position.y = 0.28;
    bodyGrp.add(drum);
  } else {
    const mod = new THREE.Mesh(new THREE.BoxGeometry(0.64, 0.28, 0.42), mkMat("#15803d"));
    mod.position.y = 0.3;
    bodyGrp.add(mod);
  }

  const outline = new THREE.Box3().setFromObject(bodyGrp);
  const width = outline.max.x - outline.min.x;
  const centerX = (outline.max.x + outline.min.x) / 2;
  const span = (slot.width - 0.2) * BB_COL_STEP_WORLD;
  bodyGrp.scale.setScalar(Math.min(1, span / width));
  bodyGrp.position.x = (slot.width - 1) * BB_COL_STEP_WORLD / 2 - centerX * bodyGrp.scale.x;

  grp.traverse((o) => {
    if (o.isMesh && !ghost) {
      o.castShadow = true;
      o.receiveShadow = true;
    }
  });
  return grp;
}

function addDuPontCable(startVec, endVec, colorHex, {
  physicalPin, thick = false, ghost = false, targetGroup = dynamicGroup,
  startName = "Project breakout plug", endName = "Breadboard jumper plug",
  arcHeight = thick ? 0.94 : 0.67, waypoints, kit = false, maleStart = true, maleEnd, endDirection,
}) {
  const opacity = ghost ? 0.25 : 1;
  const isProject = targetGroup === dynamicGroup;
  const bootMat = new THREE.MeshStandardMaterial({
    color: "#222731", roughness: 0.69, transparent: ghost, opacity,
  });
  const shoulderMat = new THREE.MeshStandardMaterial({
    color: "#424b58", roughness: 0.59, transparent: ghost, opacity,
  });
  const contactMat = new THREE.MeshStandardMaterial({
    color: "#cdb47c", metalness: 0.62, roughness: 0.4, transparent: ghost, opacity,
  });
  const collarMat = new THREE.MeshStandardMaterial({
    color: colorHex, roughness: 0.46, transparent: ghost, opacity,
  });
  const addPlug = (point, name, male, direction) => {
    const width = male ? 0.068 : 0.078;
    const plug = new THREE.Group();
    plug.name = name;
    plug.userData.physicalPin = physicalPin;
    plug.position.copy(point);
    if (direction) plug.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
    const shell = new THREE.Mesh(new THREE.BoxGeometry(width, 0.111, width), bootMat);
    shell.position.y = male ? 0.063 : 0.041;
    const foot = new THREE.Mesh(new THREE.BoxGeometry(width * 0.8, 0.024, width * 0.8), shoulderMat);
    foot.position.y = male ? 0.013 : -0.01;
    const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.026, width * 0.44, 0.031, 8), collarMat);
    collar.position.y = 0.124;
    plug.add(shell, foot, collar);
    if (male) {
      const pin = new THREE.Mesh(new THREE.BoxGeometry(0.018, 0.066, 0.018), contactMat);
      pin.position.y = -0.029;
      plug.add(pin);
    }
    targetGroup.add(plug);
  };
  addPlug(startVec, startName, maleStart);
  addPlug(endVec, endName, maleEnd ?? isProject, endDirection);

  const mid1 = new THREE.Vector3().lerpVectors(startVec, endVec, 0.24);
  const mid2 = new THREE.Vector3().lerpVectors(startVec, endVec, 0.74);
  const arcPeak = Math.max(startVec.y, endVec.y) + arcHeight;
  mid1.y = arcPeak;
  mid2.y = arcPeak * 0.94;

  const curve = new THREE.CatmullRomCurve3([
    startVec.clone().add(new THREE.Vector3(0, 0.14, 0)),
    ...(waypoints || [mid1, mid2]),
    endVec.clone().addScaledVector(endDirection ?? new THREE.Vector3(0, 1, 0), 0.13),
  ]);
  const radius = kit ? (thick ? .019 : .012) : (thick ? 0.042 : 0.026);
  const tubeGeo = new THREE.TubeGeometry(curve, 32, radius, 12, false);
  const tubeMat = new THREE.MeshPhysicalMaterial({
    color: colorHex,
    roughness: 0.28,
    clearcoat: 0.45,
    emissive: thick ? colorHex : "#000000",
    emissiveIntensity: thick ? 0.22 : 0,
    transparent: Boolean(ghost),
    opacity,
  });
  const tube = new THREE.Mesh(tubeGeo, tubeMat);
  if (!ghost) tube.castShadow = true;
  targetGroup.add(tube);
}

function showDisconnectedBench(detached) {
  // The assembly preview follows the reference photo. The observation view shows the paired target.
  scene.getObjectByName("Disconnected ribbon and breakout").visible = detached;
  scene.getObjectByName("GPIO ribbon and breakout").visible = !detached;
  scene.getObjectByName("Pi connection label").visible = !detached;
  const pi = scene.getObjectByName("Raspberry Pi 4 Model B");
  pi.userData.pairedPosition ??= pi.position.clone();
  pi.position.copy(detached ? new THREE.Vector3(-2.41,.08,-2.62) : pi.userData.pairedPosition);
  pi.scale.setScalar(detached ? .61 : 1);
  pi.rotation.y = detached ? -Math.PI/2 : 0;
}

function renderDynamicState(st, catalogParts, { compactLabels = false } = {}) {
  if (!dynamicGroup || !st) return;
  disposeGroup(dynamicGroup);
  if (consolePlan) showDisconnectedBench(Boolean(st.assembly && Number.isInteger(st.preview)));

  const labelByType = {};
  (catalogParts || []).forEach((p) => { labelByType[p.id] = p.label; });

  const statusColor = FEEDBACK_STATES[feedbackLedMode(st.status)].led;

  if (ledDomeMesh && ledHaloLight) {
    ledDomeMesh.material.color.set(statusColor);
    ledDomeMesh.material.emissive.set(statusColor);
    ledHaloLight.color.set(statusColor);
  }
  updateLcdScreen(st.lcd_line0, st.lcd_line1);

  const steps = st.steps || [];
  const verifiedSet = new Set(st.verified_indices || []);
  const curIdx = st.current_step ? st.current_step.index : -1;

  if (pinRingMesh) pinRingMesh.visible = false;
  if (bbPinRingMesh) bbPinRingMesh.visible = false;

  if (st.assembly) {
    const building = Number.isInteger(st.preview);
    const lcd = scene.getObjectByName("I2C LCD1602");
    const parked = building && st.assembly.actions[st.preview].chapter !== "lcd1602";
    lcd.position.set(...(parked ? [-4.03,.095,-2.62] : [-2.3,.14,2.42]));
    lcd.scale.setScalar(parked ? .64 : 1);
    lcd.rotation.y = parked ? -Math.PI/2 : 0;
    if (building) {
      lcdCtx.fillStyle = "#080e20";
      lcdCtx.fillRect(0,0,512,160);
      lcdTex.needsUpdate = true;
    }
    const kit = renderKit(THREE, dynamicGroup, st.assembly, st.preview, breadboardHoleWorldPos, addDuPontCable,
      building || compactLabels ? null : statusColor, lcd);
    focusedTerminals = st.overview ? [] : kit.focus;
    return;
  }
  if (consolePlan) scene.getObjectByName("I2C LCD1602").visible = true;

  steps.forEach((step) => {
    const isRegressed = st.regressed_step === step.index;
    const isDone = verifiedSet.has(step.index) && !isRegressed;
    const isCur = step.index === curIdx && !isDone;
    const isError = isRegressed || (isCur && st.status === "RED");
    const isPending = !isDone && !isCur && !isRegressed;

    if (step.shared_with === "console.lcd") {
      if (isCur || isDone) {
        const text = compactLabels ? `S${step.index}` : "Operator display · shared console LCD";
        const label = makeSpriteLabel(text, "rgba(15, 23, 42, 0.92)");
        label.position.set(-2.3, 1.0, 2.42);
        dynamicGroup.add(label);
      }
      return;
    }
    const { slot, routes } = step.breadboard || {};
    if (!slot) return;
    const pin0Pos = breadboardHoleWorldPos(slot.col, slot.compRow);

    const comp = buildComponent3D(step.device_type, isPending, slot, routes);
    comp.position.set(pin0Pos.x, BB_TOP_Y, pin0Pos.z);
    dynamicGroup.add(comp);

    const shortName = (labelByType[step.device_type] || step.device_type).split(" ")[0];
    if (isCur || isDone || isRegressed) {
      const spriteBg = isError
        ? "rgba(185, 28, 28, 0.92)"
        : isDone
          ? "rgba(21, 128, 61, 0.88)"
          : "rgba(15, 23, 42, 0.9)";
      const key = `S${step.index}`;
      const text = compactLabels ? key : `${key} ${shortName} (${slot.compRow.toUpperCase()}${slot.col})`;
      const lbl = makeSpriteLabel(text, spriteBg);
      if (compactLabels) {
        const footprint = (slot.width - 0.2) * BB_COL_STEP_WORLD;
        lbl.scale.multiplyScalar(Math.min(1, footprint / lbl.scale.x));
      }
      lbl.position.set(pin0Pos.x + (slot.width - 1) * BB_COL_STEP_WORLD / 2, 1.42, pin0Pos.z);
      dynamicGroup.add(lbl);
    }

    const wireHex = isError ? "#ef4444" : isCur ? "#f59e0b" : isDone ? "#22c55e" : "#94a3b8";
    routes.forEach(({ signal, source, sourceKind, destination }, wireIndex) => {
      const startPt = breadboardHoleWorldPos(source.col, source.row);
      const endPt = breadboardHoleWorldPos(destination.col, destination.row);
      addDuPontCable(startPt, endPt, wireHex, {
        physicalPin: signal.physPin, thick: isCur || isError, ghost: isPending,
        startName: sourceKind === "breakout" ? "Project breakout plug" : "Project daisy-chain plug",
        endName: `${signal.name} breadboard jumper plug`,
      });

      if ((isCur || isRegressed) && wireIndex === 0) {
        if (pinRingMesh) {
          pinRingMesh.position.copy(startPt).add(new THREE.Vector3(0, 0.135, 0));
          pinRingMesh.material.color.set(isError ? "#ef4444" : "#f59e0b");
          pinRingMesh.visible = true;
        }
        if (bbPinRingMesh) {
          bbPinRingMesh.position.copy(endPt).add(new THREE.Vector3(0, 0.015, 0));
          bbPinRingMesh.material.color.set(isError ? "#ef4444" : "#f59e0b");
          bbPinRingMesh.visible = true;
        }
      }
    });
  });
}

function sizeCameraForCanvas(view, width, height, minHorizontalHalfTan = 0.60) {
  view.aspect = width / height;
  // Retain a wide enough horizontal field to keep connector and tie-point targets visible on phones.
  view.fov = Math.max(34, 2 * THREE.MathUtils.radToDeg(Math.atan(minHorizontalHalfTan / view.aspect)));
  view.updateProjectionMatrix();
}

function resizeRenderer() {
  if (!renderer || !camera) return;
  const canvas = renderer.domElement;
  const w = Math.max(320, canvas.clientWidth || 720);
  const h = Math.max(240, canvas.clientHeight || 380);
  sizeCameraForCanvas(camera, w, h);
  const ratio = renderer.getPixelRatio();
  if (canvas.width !== Math.floor(w * ratio) || canvas.height !== Math.floor(h * ratio)) {
    renderer.setSize(w, h, false);
    redrawWorkbench();
  }
}

export function initWorkbench3D(canvasEl) {
  if (!canvasEl) return false;
  if (renderer) {
    if (renderer.getContext().isContextLost()) return false;
    resizeRenderer();
    return true;
  }
  try {
    buildWorkbench3D(canvasEl);
    return !renderer.getContext().isContextLost();
  } catch (_) {
    disposeWorkbench3D();
    return false;
  }
}

export function disposeWorkbench3D() {
  release3DView(renderer, scene, controls, resizeObserver, redrawWorkbench, pmremEnvRT);
  renderer = scene = camera = controls = resizeObserver = pmremEnvRT = null;
  pinRingMesh = bbPinRingMesh = ledDomeMesh = ledHaloLight = lcdTex = lcdCtx = null;
  dynamicGroup = studioWallMat = studioWallLightTex = studioWallDarkTex = null;
  cachedState = null;
  redrawWorkbench = () => {};
}

function buildWorkbench3D(canvasEl) {
  renderer = new THREE.WebGLRenderer({
    canvas: canvasEl,
    antialias: true,
    powerPreference: "high-performance",
    preserveDrawingBuffer: true,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.98;

  scene = new THREE.Scene();
  scene.background = new THREE.Color("#c7d2df");

  // Studio Image-Based Lighting via RoomEnvironment + Soft Sky/Desk Hemisphere Fill
  pmremEnvRT = createRoomEnvironment(renderer);
  scene.environment = pmremEnvRT.texture;
  scene.environmentIntensity = 0.85;

  const hemiLight = new THREE.HemisphereLight("#f8fafc", "#334155", 0.38);
  scene.add(hemiLight);

  const w = Math.max(320, canvasEl.clientWidth || 720);
  const h = Math.max(240, canvasEl.clientHeight || 380);
  camera = new THREE.PerspectiveCamera(34, w / h, 0.1, 100);
  camera.position.set(...WIRING_VIEW_POSITION);

  controls = new OrbitControls(camera, canvasEl);
  controls.target.set(...WIRING_VIEW_TARGET);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minPolarAngle = consolePlan ? .02 : .2;
  controls.maxPolarAngle = Math.PI * 0.45;
  controls.minDistance = consolePlan ? 1.5 : 5.5;
  controls.maxDistance = 17.5;
  controls.update();

  // Warm key directional light + 2048x2048 crisp shadows across breadboard holes
  const keyLight = new THREE.DirectionalLight("#fffbeb", 1.48);
  keyLight.position.set(5.8, 9.5, 6.2);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.width = 2048;
  keyLight.shadow.mapSize.height = 2048;
  keyLight.shadow.camera.near = 2;
  keyLight.shadow.camera.far = 28;
  keyLight.shadow.camera.left = -8.5;
  keyLight.shadow.camera.right = 8.5;
  keyLight.shadow.camera.top = 6.5;
  keyLight.shadow.camera.bottom = -6.5;
  keyLight.shadow.bias = -0.0005;
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight("#bae6fd", 0.45);
  fillLight.position.set(-6.0, 5.0, -5.0);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight("#e0f2fe", 0.55);
  rimLight.position.set(-4.5, 4.0, 6.5);
  scene.add(rimLight);

  buildStaticWorkbench();
  resizeRenderer();

  if (typeof ResizeObserver !== "undefined") {
    resizeObserver = new ResizeObserver(resizeRenderer);
    resizeObserver.observe(canvasEl);
  }

  redrawWorkbench = renderVisibleFrames(canvasEl, () => {
    if (pinRingMesh?.visible) {
      const scale = 1.0 + 0.18 * Math.sin(performance.now() * 0.007);
      pinRingMesh.scale.set(scale, scale, 1);
    }
    if (bbPinRingMesh?.visible) {
      const scale = 1.0 + 0.2 * Math.sin(performance.now() * 0.007 + 1.1);
      bbPinRingMesh.scale.set(scale, scale, 1);
    }
    controls.update();
    renderer.render(scene, camera);
    if (pinRingMesh?.visible || bbPinRingMesh?.visible) redrawWorkbench();
  });
  controls.addEventListener("change", redrawWorkbench);
}

export function renderWorkbench3D(state, catalogParts, isDark = false) {
  const catalog = catalogParts || cachedCatalog;
  const reframe = state?.assembly && (!cachedState?.assembly || state.preview!==cachedState.preview || state.overview!==cachedState.overview);
  const wiringChanged = state !== cachedState || catalog !== cachedCatalog;
  cachedState = state;
  cachedCatalog = catalog;
  currentThemeDark = Boolean(isDark);
  if (!renderer) return;
  scene.background.set(isDark ? "#070b14" : "#c7d2df");
  if (studioWallMat && studioWallLightTex && studioWallDarkTex) {
    const nextTex = isDark ? studioWallDarkTex : studioWallLightTex;
    if (studioWallMat.map !== nextTex) {
      studioWallMat.map = nextTex;
      studioWallMat.needsUpdate = true;
    }
  }
  if (wiringChanged && cachedState) renderDynamicState(cachedState, cachedCatalog);
  if (reframe) resetWorkbench3D();
  redrawWorkbench();
}

export function zoomWorkbench3D(scaleFactor) {
  if (!camera || !controls) return;
  const offset = new THREE.Vector3().subVectors(camera.position, controls.target);
  const newLen = Math.max(controls.minDistance, Math.min(controls.maxDistance, offset.length() * scaleFactor));
  offset.setLength(newLen);
  camera.position.copy(controls.target).add(offset);
  controls.update();
}

export function resetWorkbench3D() {
  if (!camera || !controls) return;
  if (cachedState?.assembly) {
    const bounds = new THREE.Box3().setFromPoints(focusedTerminals);
    const placingLCD = cachedState.assembly.actions[cachedState.preview]?.chapter === "lcd1602";
    if (placingLCD && focusedTerminals.length) {
      bounds.expandByObject(scene.getObjectByName("I2C LCD1602"));
      bounds.min.x -= 0.9; // Include the bend past the side header.
    }
    const size = bounds.getSize(new THREE.Vector3());
    const center = bounds.getCenter(new THREE.Vector3());
    if (!focusedTerminals.length) center.set(.25,.32,placingLCD ? -.23 : Number.isInteger(cachedState.preview) ? -.54 : .38);
    const height = focusedTerminals.length
      ? Math.max(2.15,(size.x+1.12)*2/camera.aspect,(size.z+1.05)*1.92)
      : Math.max(placingLCD ? 13.4 : Number.isInteger(cachedState.preview) ? 12.2 : 11.6,20/camera.aspect);
    controls.target.copy(center);
    camera.position.copy(center).add(new THREE.Vector3(0,height,height*(focusedTerminals.length===16?.045:.235)));
    controls.update();
    return;
  }
  camera.position.set(...WIRING_VIEW_POSITION);
  controls.target.set(...WIRING_VIEW_TARGET);
  controls.update();
}

function buildFinalAssemblyCamera(aspect) {
  const hardware = ["Raspberry Pi 4 Model B", "830-point breadboard", "GPIO ribbon and breakout", "Feedback console"];
  const bounds = new THREE.Box3().setFromObject(dynamicGroup);
  hardware.forEach((name) => bounds.expandByObject(scene.getObjectByName(name)));

  const view = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);
  const center = bounds.getCenter(new THREE.Vector3());
  view.position.copy(center).add(new THREE.Vector3(0, 9, consolePlan ? 2 : 8));
  view.lookAt(center);
  view.updateMatrixWorld();

  bounds.applyMatrix4(view.matrixWorldInverse);
  const size = bounds.getSize(new THREE.Vector3());
  const halfHeight = Math.max(size.y, size.x / aspect) * 0.56;
  view.left = -halfHeight * aspect;
  view.right = halfHeight * aspect;
  view.top = halfHeight;
  view.bottom = -halfHeight;
  view.updateProjectionMatrix();
  return view;
}

export async function renderFinalAssemblyDataUrl(bringupState, catalogParts, signal) {
  await Promise.all(Object.values(textures).map((url) => getImageAsset(url).ready));
  if (signal?.aborted) return null;
  if (!renderer) {
    const canvasEl = document.getElementById("bringup-3d-canvas");
    if (!canvasEl || !initWorkbench3D(canvasEl)) return null;
  }
  const prevState = cachedState;
  const prevCatalog = cachedCatalog;
  const prevSize = renderer.getSize(new THREE.Vector2());
  const prevBackground = scene.background.clone();
  const prevWallTexture = studioWallMat?.map;

  try {
    const allSteps = (bringupState && bringupState.steps) || (prevState && prevState.steps) || [];
    const completeState = {
      status: "COMPLETE",
      verified_indices: allSteps.map((s) => s.index),
      regressed_step: null,
      current_step: null,
      lcd_line0: "WIRING PREVIEW",
      lcd_line1: "TARGET LAYOUT",
      steps: allSteps,
      assembly: bringupState?.assembly || prevState?.assembly,
    };
    scene.background.set("#dbe4ee");
    if (studioWallMat && studioWallLightTex) {
      studioWallMat.map = studioWallLightTex;
      studioWallMat.needsUpdate = true;
    }
    renderDynamicState(completeState, catalogParts || prevCatalog, { compactLabels: true });
    const width = 1280;
    const height = 720;
    const exportView = buildFinalAssemblyCamera(width / height);
    renderer.setSize(width, height, false);
    renderer.render(scene, exportView);
    return renderer.domElement.toDataURL("image/png");
  } catch (_) {
    return null;
  } finally {
    scene.background.copy(prevBackground);
    if (studioWallMat) {
      studioWallMat.map = prevWallTexture;
      studioWallMat.needsUpdate = true;
    }
    renderer.setSize(prevSize.x, prevSize.y, false);
    renderDynamicState(prevState || {
      status: "YELLOW", lcd_line0: "PIGUARD STUDIO", lcd_line1: "SELECT STEP...",
    }, prevCatalog);
    redrawWorkbench();
  }
}

let setupRenderer = null;
let setupScene = null;
let setupCamera = null;
let setupControls = null;
let setupLedMat = null;
let setupLedHalo = null;
let setupLcdCtx = null;
let setupLcdTex = null;
let setupEnvironment = null;
let setupStatus = null;
let redrawSetup = () => {};
let setupResizeObs = null;
let setupCallouts = [];

function createRoomEnvironment(webgl) {
  const pmrem = new THREE.PMREMGenerator(webgl);
  const room = new RoomEnvironment();
  try {
    return pmrem.fromScene(room, 0.04);
  } finally {
    room.dispose();
    pmrem.dispose();
  }
}

function resizeSetupRenderer() {
  if (!setupRenderer || !setupCamera) return;
  const cvs = setupRenderer.domElement;
  const w = cvs.clientWidth || 720;
  const h = Math.max(240, cvs.clientHeight || 360);
  sizeCameraForCanvas(setupCamera, w, h, 0.59);
  // Keep the labels legible when the camera widens to fit the hardware on a phone.
  const halfFieldOfView = THREE.MathUtils.degToRad(setupCamera.fov / 2);
  const fieldScale = Math.tan(halfFieldOfView) / Math.tan(THREE.MathUtils.degToRad(17));
  const calloutHeight = 0.34 * Math.min(fieldScale, 1.6);
  for (const callout of setupCallouts) {
    const { width, height } = callout.material.map.image;
    callout.scale.set(calloutHeight * width / height, calloutHeight, 1);
  }
  const ratio = setupRenderer.getPixelRatio();
  if (cvs.width !== Math.floor(w * ratio) || cvs.height !== Math.floor(h * ratio)) {
    setupRenderer.setSize(w, h, false);
    redrawSetup();
  }
}

export function setSetup3DStatus(status) {
  if (!setupRenderer) return;
  const requested = String(status || "BLUE").toUpperCase();
  const mode = Object.hasOwn(FEEDBACK_STATES, requested) ? requested : "BLUE";
  if (mode === setupStatus) return;
  const { led, lcd } = FEEDBACK_STATES[mode];
  setupStatus = mode;

  if (setupLedMat) {
    setupLedMat.color.set(led);
    setupLedMat.emissive.set(led);
  }
  if (setupLedHalo) setupLedHalo.color.set(led);
  drawLcdToCanvas(setupLcdCtx, setupLcdTex, ...lcd);
  redrawSetup();
}

export function resetSetup3D() {
  if (!setupCamera || !setupControls) return;
  // Finish any pending orbit movement before restoring the guide's home view.
  setupControls.enableDamping = false;
  setupControls.update();
  setupCamera.position.set(...SETUP_VIEW_POSITION);
  setupControls.target.set(...SETUP_VIEW_TARGET);
  setupControls.enableDamping = true;
  setupControls.update();
}

export function initSetup3D(canvasEl, initialDark = false, initialStatus = setupStatus || "BLUE") {
  if (!canvasEl) return false;
  if (setupRenderer) {
    if (setupRenderer.getContext().isContextLost()) return false;
    setupScene.background.set(initialDark ? "#070b14" : "#c7d2df");
    resizeSetupRenderer();
    setSetup3DStatus(initialStatus);
    redrawSetup();
    return true;
  }
  try {
    buildSetup3D(canvasEl, initialDark, initialStatus);
    return !setupRenderer.getContext().isContextLost();
  } catch (_) {
    disposeSetup3D();
    return false;
  }
}

export function disposeSetup3D() {
  release3DView(setupRenderer, setupScene, setupControls, setupResizeObs, redrawSetup, setupEnvironment);
  setupRenderer = setupScene = setupCamera = setupControls = setupResizeObs = setupEnvironment = null;
  setupLedMat = setupLedHalo = setupLcdCtx = setupLcdTex = setupStatus = null;
  setupCallouts = [];
  redrawSetup = () => {};
}

function buildSetup3D(canvasEl, initialDark, initialStatus) {
  setupRenderer = new THREE.WebGLRenderer({
    canvas: canvasEl,
    antialias: true,
    powerPreference: "high-performance",
    preserveDrawingBuffer: true,
  });
  setupRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  setupRenderer.shadowMap.enabled = true;
  setupRenderer.shadowMap.type = THREE.PCFSoftShadowMap;
  setupRenderer.toneMapping = THREE.ACESFilmicToneMapping;
  setupRenderer.toneMappingExposure = 0.98;

  setupScene = new THREE.Scene();
  setupScene.background = new THREE.Color(initialDark ? "#070b14" : "#c7d2df");

  setupEnvironment = createRoomEnvironment(setupRenderer);
  setupScene.environment = setupEnvironment.texture;
  setupScene.environmentIntensity = 0.85;

  const w = canvasEl.clientWidth || 720;
  const h = Math.max(240, canvasEl.clientHeight || 360);
  setupCamera = new THREE.PerspectiveCamera(34, w / h, 0.1, 100);
  setupCamera.position.set(...SETUP_VIEW_POSITION);

  setupControls = new OrbitControls(setupCamera, canvasEl);
  setupControls.target.set(...SETUP_VIEW_TARGET);
  setupControls.enableDamping = true;
  setupControls.dampingFactor = 0.08;
  setupControls.minPolarAngle = 0.2;
  setupControls.maxPolarAngle = Math.PI * 0.45;
  setupControls.minDistance = 5.5;
  setupControls.maxDistance = 17.5;
  setupControls.update();

  const keyLight = new THREE.DirectionalLight("#fffbeb", 1.48);
  keyLight.position.set(5.8, 9.5, 6.2);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  Object.assign(keyLight.shadow.camera, { near: 2, far: 28, left: -8.5, right: 8.5, top: 6.5, bottom: -6.5 });
  keyLight.shadow.bias = -0.0005;
  setupScene.add(
    keyLight,
    new THREE.HemisphereLight("#f8fafc", "#334155", 0.38),
    new THREE.DirectionalLight("#bae6fd", 0.45)
  );

  // Exact Step 3 backdrop wall, oak desk, and molded S-160 ESD soldering mat
  const wallObj = makeStudioWallTexture(initialDark);
  const wallMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(30, 11),
    new THREE.MeshStandardMaterial({ map: wallObj.map, bumpMap: wallObj.bumpMap, bumpScale: 0.008, roughness: 0.9 })
  );
  wallMesh.position.set(0, 4.4, -5.55);
  wallMesh.receiveShadow = true;
  setupScene.add(wallMesh);

  const desk = new THREE.Mesh(
    new THREE.BoxGeometry(19.0, 0.28, 11.5),
    new THREE.MeshStandardMaterial({ map: makeWoodDeskTexture(), roughness: 0.72 })
  );
  desk.position.set(0, -0.25, 0.25);
  desk.receiveShadow = true;
  setupScene.add(desk);

  const matW = 13.4;
  const matD = 7.9;
  const matZ = 0.25;
  const esd = makeEsdMatTextures();
  const mat = new THREE.Mesh(
    new THREE.BoxGeometry(matW, 0.12, matD),
    new THREE.MeshStandardMaterial({ map: esd.map, bumpMap: esd.bumpMap, bumpScale: 0.012, roughness: 0.86 })
  );
  mat.position.set(0, -0.06, matZ);
  mat.receiveShadow = true;
  setupScene.add(mat);

  const wallSil = makeSiliconeWallTexture();
  const lipMat = new THREE.MeshStandardMaterial({
    color: "#ffffff",
    map: wallSil.map,
    bumpMap: wallSil.bumpMap,
    bumpScale: 0.014,
    roughness: 0.9,
  });
  [
    [0, matZ - matD / 2 + 0.08, matW, 0.16],
    [0, matZ + matD / 2 - 0.08, matW, 0.16],
    [-matW / 2 + 0.08, matZ, 0.16, matD - 0.32],
    [matW / 2 - 0.08, matZ, 0.16, matD - 0.32],
  ].forEach(([lx, lz, lw, ld]) => {
    const lip = new THREE.Mesh(new THREE.BoxGeometry(lw, 0.085, ld), lipMat);
    lip.position.set(lx, 0.042, lz);
    setupScene.add(lip);
  });

  buildPiAndBreadboard(setupScene);
  const feedback = buildFeedbackConsole(setupScene, FEEDBACK_STATES.BLUE.led);
  ({ lcdCtx: setupLcdCtx, lcdTex: setupLcdTex, ledHalo: setupLedHalo } = feedback);
  setupLedMat = feedback.ledDome.material;

  const piLbl = makeSpriteLabel("Raspberry Pi 4B GPIO");
  piLbl.position.set(-2.95, 0.84, -2.05);
  const lcdLbl = makeSpriteLabel(consolePlan ? "1 · 1602IIC · GND / VCC / SDA / SCL" : "1 · LCD1602 · Pins 2/3/5/6 · 0x27", "rgba(15, 23, 42, 0.92)");
  lcdLbl.position.set(-0.50, 0.11, 3.85);
  const rgbLbl = makeSpriteLabel(consolePlan ? "2 · Common anode · 17/29/31/33" : "2 · RGB LED + 3× 220Ω · Pins 9/29/31/33", "rgba(30, 58, 138, 0.92)");
  rgbLbl.position.set(2.16, 0.11, 3.40);
  setupScene.add(piLbl, lcdLbl, rgbLbl);

  const breadboardLabel = makeSpriteLabel("3 · Project breadboard");
  breadboardLabel.position.set(BB_ORIGIN_X, 0.2, BB_ORIGIN_Z - 2.35);
  setupScene.add(breadboardLabel);
  setupCallouts = [piLbl, lcdLbl, rgbLbl, breadboardLabel];

  setSetup3DStatus(initialStatus);
  resizeSetupRenderer();

  if (typeof ResizeObserver !== "undefined") {
    setupResizeObs = new ResizeObserver(resizeSetupRenderer);
    setupResizeObs.observe(canvasEl);
  }
  redrawSetup = renderVisibleFrames(canvasEl, () => {
    setupControls.update();
    setupRenderer.render(setupScene, setupCamera);
  });
  setupControls.addEventListener("change", redrawSetup);
}

window.PiGuard3D = {
  initWorkbench3D,
  renderWorkbench3D,
  zoomWorkbench3D,
  resetWorkbench3D,
  renderFinalAssemblyDataUrl,
  initSetup3D,
  setSetup3DStatus,
  resetSetup3D,
};
window.dispatchEvent(new CustomEvent("piguard-3d-ready"));
