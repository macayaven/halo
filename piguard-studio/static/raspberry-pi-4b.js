const THREE = await import(`./vendor/three.module.min.js${new URL(import.meta.url).search}`);

// Outline and port placement follow Raspberry Pi's Pi 4 Model B mechanical drawing.
const BOARD_WIDTH = 4.6;
const BOARD_DEPTH = 3.0;
const BOARD_TOP = 0.055;
const BOARD_ORIGIN = [-2.95, 0.08, -0.35];
const MOUNTING_HOLES = [[-2.11, -1.30], [1.03, -1.30], [-2.11, 1.30], [1.03, 1.30]];

function material(color, roughness = 0.55, metalness = 0) {
  return new THREE.MeshStandardMaterial({ color, roughness, metalness });
}

function block(parent, shader, x, y, z, width, height, depth, castsShadow = false) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(width, height, depth), shader);
  mesh.position.set(x, y, z);
  mesh.castShadow = castsShadow;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

function roundedFootprint(width, depth, radius) {
  const x = width / 2;
  const z = depth / 2;
  const shape = new THREE.Shape();
  shape.moveTo(-x + radius, -z);
  shape.lineTo(x - radius, -z);
  shape.quadraticCurveTo(x, -z, x, -z + radius);
  shape.lineTo(x, z - radius);
  shape.quadraticCurveTo(x, z, x - radius, z);
  shape.lineTo(-x + radius, z);
  shape.quadraticCurveTo(-x, z, -x, z - radius);
  shape.lineTo(-x, -z + radius);
  shape.quadraticCurveTo(-x, -z, -x + radius, -z);
  return shape;
}

function makeBoardFace() {
  const canvas = document.createElement("canvas");
  canvas.width = 1472;
  canvas.height = 960;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const x = (boardX) => (boardX / BOARD_WIDTH + 0.5) * width;
  const z = (boardZ) => (boardZ / BOARD_DEPTH + 0.5) * height;

  const lacquer = ctx.createLinearGradient(0, 0, width, height);
  lacquer.addColorStop(0, "#0b3e29");
  lacquer.addColorStop(0.52, "#196037");
  lacquer.addColorStop(1, "#165135");
  ctx.fillStyle = lacquer;
  ctx.fillRect(0, 0, width, height);

  // The trace lanes run between packages and into their through-hole/contact pads.
  const path = (points) => {
    ctx.beginPath();
    points.forEach(([px, pz]) => ctx.lineTo(x(px), z(pz)));
    ctx.stroke();
  };
  ctx.lineWidth = 2.4;
  for (let lane = 0; lane < 11; lane++) {
    const shift = lane * 0.034;
    ctx.strokeStyle = lane % 3 === 0 ? "#328454" : "#286c45";
    path([[-0.58 + shift, -0.28], [-0.58 + shift, -0.47], [-0.49 + shift, -0.56],
      [-0.49 + shift, -0.86], [-0.69 + shift, -1.06], [-0.69 + shift, -1.13]]);
    path([[0.08, 0.19 + shift], [0.09, 0.19 + shift], [0.25, 0.35 + shift],
      [0.56, 0.35 + shift], [0.74, 0.17 + shift], [1.18, 0.17 + shift]]);
    path([[-0.55 + shift, 0.44], [-0.55 + shift, 0.74], [-0.66 + shift, 0.85],
      [-0.66 + shift, 1.28]]);
  }
  ctx.strokeStyle = "#5b905d";
  ctx.lineWidth = 2;
  ctx.strokeRect(x(-0.74), z(-0.42), 314, 308);
  ctx.strokeRect(x(0.29), z(-0.33), 205, 255);
  ctx.strokeRect(x(-1.77), z(-1.15), 177, 174);
  ctx.strokeRect(x(-1.34), z(-1.36), 992, 113);

  // Reference designators, solder mask openings, and exposed test points.
  const word = (label, px, pz, size = 17, color = "#dee7c9") => {
    ctx.font = `600 ${size}px ui-monospace, monospace`;
    ctx.fillStyle = color;
    ctx.fillText(label, x(px), z(pz));
  };
  word("Raspberry Pi", -1.28, 0.69, 39);
  word("4 MODEL B", -1.28, 0.85, 32);
  word("J8   GPIO", -0.74, -0.86, 20);
  word("1", -1.47, -0.79, 45, "#fff6cb");
  word("2", -1.28, -1.39, 20);
  word("39", 1.59, -0.94, 20);
  word("40", 1.59, -1.39, 20);
  word("U1", -0.68, 0.54);
  word("U2", 0.36, 0.58);
  word("ETH", 1.30, -0.49, 18);
  word("USB 3", 1.38, 0.35, 18);
  word("USB 2", 1.37, 1.18, 18);
  word("PWR IN", -1.91, 1.17);
  word("HDMI 0", -1.27, 1.17);
  word("HDMI 1", -0.72, 1.17);
  word("CAMERA", -0.02, 0.92);
  ctx.fillStyle = "#fff6cb";
  ctx.beginPath();
  ctx.moveTo(x(-1.31), z(-0.82));
  ctx.lineTo(x(-1.19), z(-0.82));
  ctx.lineTo(x(-1.24), z(-1.015));
  ctx.fill();

  for (const [px, pz, count] of [[-1.09, -0.56, 11], [0.29, -0.53, 12], [0.20, 0.68, 10], [-1.66, 0.36, 8]]) {
    for (let i = 0; i < count; i++) {
      const pxOffset = (i % 6) * 0.076;
      const pzOffset = Math.floor(i / 6) * 0.11;
      ctx.fillStyle = i % 3 ? "#96a69a" : "#a48c44";
      ctx.fillRect(x(px + pxOffset) - 7, z(pz + pzOffset), 14, 11);
      ctx.fillStyle = i % 4 ? "#5d513e" : "#252b29";
      ctx.fillRect(x(px + pxOffset) - 4, z(pz + pzOffset) + 1, 8, 9);
    }
  }
  ctx.fillStyle = "#a9aa70";
  for (let via = 0; via < 46; via++) {
    const px = -1.85 + ((via * 89) % 310) / 100;
    const pz = -0.79 + ((via * 53) % 186) / 100;
    ctx.fillRect(x(px), z(pz), 2.8, 2.8);
  }

  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  return map;
}

function makePcb() {
  const outline = roundedFootprint(BOARD_WIDTH, BOARD_DEPTH, 0.15);
  for (const [x, z] of MOUNTING_HOLES) {
    const hole = new THREE.Path();
    hole.absarc(x, -z, 0.075, 0, Math.PI * 2, true);
    outline.holes.push(hole);
  }
  const geometry = new THREE.ExtrudeGeometry(outline, { depth: BOARD_TOP * 2, bevelEnabled: false, curveSegments: 13 });
  geometry.rotateX(-Math.PI / 2);
  geometry.translate(0, -BOARD_TOP, 0);
  const position = geometry.getAttribute("position");
  const uv = geometry.getAttribute("uv");
  const face = geometry.groups[0];
  for (let i = face.start; i < face.start + face.count; i++) {
    uv.setXY(i, 0.5 + position.getX(i) / BOARD_WIDTH, 0.5 - position.getZ(i) / BOARD_DEPTH);
  }
  const top = new THREE.MeshPhysicalMaterial({
    map: makeBoardFace(), roughness: 0.41, clearcoat: 0.36, clearcoatRoughness: 0.48,
  });
  const pcb = new THREE.Mesh(geometry, [top, material("#7f8260", 0.72)]);
  pcb.castShadow = true;
  pcb.receiveShadow = true;
  return pcb;
}

function stampedPanel(parent, steel, shadow, y, width, depth) {
  block(parent, steel, -0.20, y, 0, width, 0.045, depth, true);
  // Tinted slots and lap seams in the metal top panel are distinct from the face openings.
  for (const offset of [-0.17, 0.17]) {
    block(parent, shadow, -0.01, y + 0.023, offset, 0.11, 0.005, 0.065);
    block(parent, steel, -0.018, y + 0.027, offset, 0.065, 0.006, 0.048);
  }
  block(parent, shadow, -0.40, y + 0.023, 0, 0.008, 0.004, depth - 0.14);
}

function portFrame(parent, metal, y, depth, high, lip = 0.044) {
  for (const side of [-1, 1]) {
    block(parent, metal, -0.19, y + side * (high - lip) / 2, 0, 0.40, lip, depth, true);
    block(parent, metal, -0.19, y, side * (depth - lip) / 2, 0.40, high, lip, true);
  }
}

function addUsbStack(parent, name, z, usb3, materials) {
  const { steel, cage, black, contact } = materials;
  const stack = new THREE.Group();
  stack.name = name;
  stack.position.set(2.42, 0.48, z);
  parent.add(stack);
  const tongue = material(usb3 ? "#1c61bc" : "#151b25", 0.42);
  const dark = material("#0a1019", 0.86);
  const width = 0.71;
  for (const y of [-0.19, 0.19]) {
    portFrame(stack, steel, y, width, 0.376);
    block(stack, black, -0.39, y, 0, 0.48, 0.355, width - 0.045, true);
    block(stack, dark, -0.156, y, 0, 0.025, 0.287, width - 0.11);
    block(stack, tongue, -0.152, y - 0.069, 0, 0.243, 0.075, 0.54);
    for (let i = 0; i < 4; i++) {
      block(stack, contact, -0.111, y - 0.029, -0.168 + i * 0.112, 0.118, 0.009, 0.025);
    }
    if (usb3) {
      for (let i = 0; i < 5; i++) {
        block(stack, contact, -0.186, y + 0.045, -0.186 + i * 0.093, 0.057, 0.012, 0.022);
      }
    }
  }
  stampedPanel(stack, cage, dark, 0.374, 0.82, width);
}

function addEthernet(parent, materials) {
  const { steel, cage, black, contact } = materials;
  const jack = new THREE.Group();
  jack.name = "Gigabit Ethernet";
  jack.position.set(2.43, 0.472, -0.90);
  parent.add(jack);
  const dark = material("#0a1119", 0.87);
  portFrame(jack, steel, 0, 0.89, 0.75, 0.049);
  block(jack, black, -0.48, 0, 0, 0.66, 0.73, 0.87, true);
  block(jack, dark, -0.161, 0.012, 0, 0.026, 0.61, 0.75);
  for (const side of [-1, 1]) {
    block(jack, black, -0.041, 0.12, side * 0.36, 0.12, 0.48, 0.075);
    block(jack, black, -0.041, -0.22, side * 0.247, 0.12, 0.18, 0.27);
    block(jack, material(side === -1 ? "#83ad62" : "#d6a245", 0.46),
      0.005, -0.276, side * 0.339, 0.022, 0.073, 0.072);
  }
  for (let i = 0; i < 8; i++) {
    const spring = block(jack, contact, -0.082, 0.213, -0.238 + i * 0.068, 0.178, 0.020, 0.028);
    spring.rotation.z = Math.PI / 9;
  }
  stampedPanel(jack, cage, dark, 0.374, 0.96, 0.89);
}

function addFrontConnectors(parent, steel, black, contact) {
  const cavity = material("#101620", 0.88);
  for (const [name, x, width, y] of [
    ["USB-C power", -1.64, 0.45, 0.15], ["Micro HDMI 0", -1.02, 0.36, 0.145], ["Micro HDMI 1", -0.47, 0.36, 0.145],
  ]) {
    const shell = new THREE.Group();
    shell.name = name;
    shell.position.set(x, y, 1.48);
    shell.rotation.y = -Math.PI / 2;
    parent.add(shell);
    portFrame(shell, steel, 0, width, 0.155, 0.025);
    block(shell, cavity, -0.096, 0, 0, 0.045, 0.12, width - 0.041);
    block(shell, black, -0.052, -0.012, 0, 0.112, 0.028, width - 0.092);
    for (let i = -3; i <= 3; i++) {
      block(shell, contact, -0.050, 0.005, i * (width - 0.1) / 8, 0.041, 0.005, 0.012);
    }
  }
  block(parent, black, 0.77, 0.158, 1.34, 0.33, 0.25, 0.47, true);
  const audioCollar = new THREE.Mesh(new THREE.RingGeometry(0.072, 0.105, 24), steel);
  audioCollar.position.set(0.77, 0.158, 1.581);
  parent.add(audioCollar);
  const audioFace = new THREE.Mesh(new THREE.CircleGeometry(0.072, 24), cavity);
  audioFace.position.set(0.77, 0.158, 1.58);
  parent.add(audioFace);
}

function addRibbon(parent, ceramic, black, contact, x, z, angle) {
  const connector = new THREE.Group();
  connector.position.set(x, 0, z);
  connector.rotation.y = angle;
  parent.add(connector);
  block(connector, ceramic, 0, 0.108, 0, 0.88, 0.106, 0.185, true);
  block(connector, black, 0, 0.167, 0.039, 0.88, 0.035, 0.10);
  for (let i = -7; i <= 7; i++) {
    block(connector, contact, i * 0.05, 0.152, -0.087, 0.022, 0.018, 0.046);
  }
}

function addHeader(parent, black, contact, pad) {
  const shroud = new THREE.Group();
  shroud.name = "J8 40-pin GPIO header";
  parent.add(shroud);
  block(shroud, black, 0.204, 0.126, -1.18, 3.05, 0.14, 0.31, true);
  const pinGeometry = new THREE.BoxGeometry(0.044, 0.28, 0.044);
  const collars = new THREE.InstancedMesh(new THREE.BoxGeometry(0.085, 0.025, 0.085), black, 40);
  const pinTips = {};
  for (let pinNumber = 1; pinNumber <= 40; pinNumber++) {
    const x = -1.24 + Math.floor((pinNumber - 1) / 2) * 0.152;
    const z = pinNumber % 2 ? -1.10 : -1.26;
    const pin = new THREE.Mesh(pinGeometry, contact);
    pin.name = `GPIO ${pinNumber}`;
    pin.position.set(x, 0.27, z);
    shroud.add(pin);
    collars.setMatrixAt(pinNumber - 1, new THREE.Matrix4().makeTranslation(x, 0.201, z));
    pinTips[pinNumber] = new THREE.Vector3(x, 0.41, z).add(parent.position);
  }
  shroud.add(collars);
  // The square pad and the silkscreen triangle identify pin 1 independently of cable color.
  block(shroud, pad, -1.24, 0.207, -1.10, 0.105, 0.023, 0.107);
  return pinTips;
}

export function buildRaspberryPi4B(parent, { steel, cage, contact, socTop, rfTop }) {
  const pi = new THREE.Group();
  pi.name = "Raspberry Pi 4 Model B";
  pi.position.set(...BOARD_ORIGIN);
  parent.add(pi);
  pi.add(makePcb());

  const black = material("#151923", 0.53);
  const packageMat = material("#242b32", 0.54, 0.12);
  const ceramic = material("#e2dcc7", 0.48);
  const plated = material("#c8a651", 0.38, 0.62);
  for (const [x, z] of MOUNTING_HOLES) {
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.077, 0.132, 28), plated);
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(x, BOARD_TOP + 0.002, z);
    pi.add(ring);
  }
  block(pi, black, -0.28, 0.085, 0.04, 0.93, 0.065, 0.88, true);
  block(pi, [steel, steel, socTop, steel, steel, steel], -0.28, 0.149, 0.04, 0.81, 0.10, 0.77, true);
  block(pi, packageMat, 0.62, 0.112, 0.09, 0.61, 0.11, 0.73, true);
  block(pi, [steel, steel, rfTop, steel, steel, steel], -1.48, 0.109, -0.87, 0.55, 0.105, 0.54, true);
  block(pi, packageMat, 1.06, 0.09, 0.61, 0.38, 0.07, 0.40, true);
  block(pi, packageMat, -1.38, 0.092, 0.36, 0.25, 0.073, 0.22, true);
  block(pi, black, -2.208, -0.064, 0.15, 0.24, 0.047, 0.64);
  block(pi, cage, -2.199, -0.088, 0.15, 0.26, 0.016, 0.64);

  // Low-profile passives catch light as relief, with their solder joints and vias in the PCB finish.
  const passiveGeometry = new THREE.BoxGeometry(0.068, 0.038, 0.035);
  const passives = new THREE.InstancedMesh(passiveGeometry, [ceramic, ceramic, packageMat, packageMat, ceramic, ceramic], 36);
  let index = 0;
  for (const [x, z] of [[-1.15, -0.45], [0.30, -0.55], [0.42, 0.54], [1.15, -0.02], [-1.03, 0.38], [-1.87, -0.50]]) {
    for (let i = 0; i < 6; i++) {
      passives.setMatrixAt(index++, new THREE.Matrix4().makeTranslation(x + (i % 3) * 0.094, 0.075, z + Math.floor(i / 3) * 0.088));
    }
  }
  pi.add(passives);

  const ports = { steel, cage, black, contact };
  addEthernet(pi, ports);
  addUsbStack(pi, "USB 3.0", -0.011, true, ports);
  addUsbStack(pi, "USB 2.0", 0.80, false, ports);
  addFrontConnectors(pi, steel, black, contact);
  addRibbon(pi, ceramic, black, contact, -1.97, -0.08, Math.PI / 2);
  addRibbon(pi, ceramic, black, contact, 0.47, 0.90, Math.PI / 2);
  return addHeader(pi, black, contact, plated);
}
