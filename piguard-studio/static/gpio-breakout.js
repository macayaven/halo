const PIN_MARKINGS = [
  "3V3", "5V", "SDA1", "5V", "SCL1", "GND", "GPIO4", "TXD0", "GND", "RXD0",
  "GPIO17", "GPIO18", "GPIO27", "GND", "GPIO22", "GPIO23", "3V3", "GPIO24", "MOSI", "GND",
  "MISO", "GPIO25", "SCK", "CE0", "GND", "CE1", "SDA0", "SCL0", "GPIO5", "GND",
  "GPIO6", "GPIO12", "GPIO13", "GND", "GPIO19", "GPIO16", "GPIO26", "GPIO20", "GND", "GPIO21",
];

function box(THREE, parent, material, center, size) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), material);
  mesh.position.copy(center);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

function addIdcSocket(THREE, parent, center, width, depth, name, materials, rotation = 0) {
  const socket = new THREE.Group();
  socket.name = name;
  socket.position.copy(center);
  socket.rotation.y = rotation;
  parent.add(socket);
  const piece = (material, x, y, z, w, h, d) =>
    box(THREE, socket, material, new THREE.Vector3(x, y, z), [w, h, d]);

  piece(materials.housing, 0, 0.115, 0, width - 0.08, 0.23, depth);
  piece(materials.clamp, 0, 0.26, 0, width, 0.075, depth + 0.048);
  piece(materials.clamp, 0, 0.315, 0, width - 0.12, 0.032, depth * 0.55);
  piece(materials.housing, 0, 0.158, -depth / 2, 0.22, 0.14, 0.095);

  // The keyed housings have small keeper tabs on their two ends.
  for (const sign of [-1, 1]) {
    const x = sign * (width / 2 - 0.045);
    piece(materials.clamp, x, 0.185, 0, 0.092, 0.16, depth - 0.048);
    piece(materials.recess, x, 0.184, depth / 2 - 0.014, 0.052, 0.065, 0.035);
  }
  piece(materials.pinOne, 0.085 - width / 2, 0.297, depth * 0.36, 0.065, 0.008, 0.060);

  // The band begins inside the cable clamp so it appears captured at both ends.
  return center.clone().add(new THREE.Vector3(0, 0.300, 0));
}

function makeSilkscreen(THREE, pins, center, width, depth) {
  const canvas = document.createElement("canvas");
  canvas.width = 1536;
  canvas.height = 1536;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#203a77";
  ctx.fillRect(0, 0, w, h);
  ctx.textAlign = "center";

  pins.forEach((pin, index) => {
    const number = index + 1;
    const x = (0.5 + (pin.x - center.x) / width) * w;
    const y = (0.5 + (pin.z - center.z) / depth) * h;
    const inward = pin.z < center.z ? 1 : -1;
    ctx.strokeStyle = number === 1 ? "#ed624e" : "#c7a86c";
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.arc(x, y, 9, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = number === 1 ? "#ffac94" : "#e4ece9";
    ctx.font = "bold 21px ui-monospace, monospace";
    ctx.fillText(String(number), x, y + (inward > 0 ? -17 : 30));
    ctx.save();
    ctx.translate(x + 5, y + inward * 65);
    ctx.rotate(-Math.PI / 2);
    ctx.font = "bold 22px ui-monospace, monospace";
    ctx.fillText(PIN_MARKINGS[index], 0, 0);
    ctx.restore();
  });

  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  return map;
}

function makeRibbon(THREE, piClasp, breakoutClasp, width, loose) {
  const path = new THREE.CatmullRomCurve3(loose ? [
    piClasp,
    piClasp.clone().add(new THREE.Vector3(.48,.25,0)),
    new THREE.Vector3(-2.9,1.12,.41),
    new THREE.Vector3(-1.75,1.13,-.11),
    breakoutClasp.clone().add(new THREE.Vector3(-.43,.2,0)),
    breakoutClasp,
  ] : [
    piClasp,
    piClasp.clone().add(new THREE.Vector3(0, 0.10, -0.48)),
    new THREE.Vector3(piClasp.x + 0.40, 1.13, -2.65),
    new THREE.Vector3(-1.40, 1.34, -2.56),
    new THREE.Vector3(-1.07, 1.36, -1.78),
    new THREE.Vector3(-1.00, 1.28, -1.01),
    breakoutClasp.clone().add(new THREE.Vector3(-0.44, 0.19, -0.12)),
    breakoutClasp,
  ]);

  const lengthSegments = 64;
  const acrossSegments = 40 * 4;
  const sectionSize = acrossSegments + 1;
  const faceSize = (lengthSegments + 1) * sectionSize;
  const positions = [];
  const colors = [];
  const indices = [];
  const grey = new THREE.Color("#797b7c");
  const stripe = new THREE.Color("#c9252a");
  for (const face of [1, -1]) {
    for (let ring = 0; ring <= lengthSegments; ring++) {
      const t = ring / lengthSegments;
      const center = path.getPointAt(t);
      const tangent = path.getTangentAt(t);
      // Gradually turn the ribbon's width through its slack along the back of the Pi.
      const turn = loose ? 1 : THREE.MathUtils.smoothstep(t, 0.12, 0.97);
      const yaw = Math.PI / 2 * turn;
      const bank = 0.24 * Math.sin(Math.PI * turn);
      const side = new THREE.Vector3(Math.cos(yaw), bank, Math.sin(yaw)).normalize();
      const normal = new THREE.Vector3().crossVectors(side, tangent).normalize();
      for (let cross = 0; cross <= acrossSegments; cross++) {
        const ridge = Math.sin(Math.PI * (cross % 4) / 4) ** 2;
        const across = cross / acrossSegments - 0.5;
        const point = center.clone().addScaledVector(side, across * width)
          .addScaledVector(normal, face * (0.013 + 0.005 * ridge));
        positions.push(point.x, point.y, point.z);
        const color = cross < 4 ? stripe : grey;
        const shade = 0.90 + ridge * 0.10;
        colors.push(color.r * shade, color.g * shade, color.b * shade);
      }
    }
  }

  for (let ring = 0; ring < lengthSegments; ring++) {
    const row = ring * sectionSize;
    for (let cross = 0; cross < acrossSegments; cross++) {
      const a = row + cross;
      const b = a + sectionSize;
      indices.push(a, b, a + 1, b, b + 1, a + 1);
      indices.push(a + faceSize, a + 1 + faceSize, b + faceSize, b + faceSize, a + 1 + faceSize, b + 1 + faceSize);
    }
    for (const edge of [row, row + acrossSegments]) {
      const next = edge + sectionSize;
      indices.push(edge, edge + faceSize, next, next, edge + faceSize, next + faceSize);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const ribbon = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    roughness: 0.72, metalness: 0.02, vertexColors: true, side: THREE.DoubleSide,
  }));
  ribbon.name = "40-conductor GPIO ribbon";
  ribbon.castShadow = true;
  ribbon.receiveShadow = true;
  return ribbon;
}

export function buildGpioRibbonAndBreakout(THREE, parent, piPinTips, breakoutPins, loose = false) {
  const assembly = new THREE.Group();
  assembly.name = loose ? "Disconnected ribbon and breakout" : "GPIO ribbon and breakout";
  parent.add(assembly);

  const materials = {
    housing: new THREE.MeshStandardMaterial({ color: "#20242a", roughness: 0.63 }),
    clamp: new THREE.MeshStandardMaterial({ color: "#41454a", roughness: 0.6 }),
    recess: new THREE.MeshStandardMaterial({ color: "#13181d", roughness: 0.79 }),
    pinOne: new THREE.MeshStandardMaterial({ color: "#c93730", roughness: 0.64 }),
  };
  const contact = new THREE.MeshStandardMaterial({ color: "#d1a96b", metalness: 0.73, roughness: 0.36 });
  const circuitBoard = new THREE.MeshStandardMaterial({ color: "#0b2937", roughness: 0.68 });

  const first = breakoutPins[0];
  const last = breakoutPins[39];
  const center = first.clone().lerp(last, 0.5);
  const piCenter = piPinTips[1].clone().lerp(piPinTips[40], 0.5);
  piCenter.y -= 0.153;
  if (loose) piCenter.set(-4.23, .08, .68);
  const socketWidth = loose ? breakoutPins[39].x-breakoutPins[0].x + .19 : piPinTips[40].x - piPinTips[1].x + 0.247;
  const socketDepth = 0.351;
  const piClasp = addIdcSocket(THREE, assembly, piCenter, socketWidth, socketDepth, "Pi IDC socket", materials, loose ? -Math.PI / 2 : 0);

  const boardHeight = 0.060;
  const boardBottom = first.y + 0.132;
  const crosspieceCenter = first.x - 0.515;
  const crosspieceLeft = crosspieceCenter - 0.21;
  const crosspieceRight = crosspieceCenter + 0.21;
  const crosspieceHalfSpan = (socketWidth + 0.12) / 2;
  const stemTop = Math.min(first.z, last.z) - 0.102;
  const stemBottom = Math.max(first.z, last.z) + 0.102;
  const stemRight = last.x + 0.10;
  const crosspieceTop = center.z - crosspieceHalfSpan;
  const crosspieceBottom = center.z + crosspieceHalfSpan;
  const profile = new THREE.Shape();
  profile.moveTo(crosspieceLeft, -crosspieceTop);
  for (const [x, z] of [
    [crosspieceRight, crosspieceTop],
    [crosspieceRight, stemTop], [stemRight, stemTop], [stemRight, stemBottom],
    [crosspieceRight, stemBottom], [crosspieceRight, crosspieceBottom], [crosspieceLeft, crosspieceBottom],
  ]) {
    profile.lineTo(x, -z);
  }
  profile.closePath();
  const geometry = new THREE.ExtrudeGeometry(profile, { depth: boardHeight, bevelEnabled: false });
  geometry.rotateX(-Math.PI / 2);
  geometry.translate(0, boardBottom, 0);
  const textureCenter = new THREE.Vector3((crosspieceLeft + stemRight) / 2, 0, center.z);
  const width = stemRight - crosspieceLeft;
  const depth = crosspieceHalfSpan * 2;
  const positions = geometry.getAttribute("position");
  const uv = geometry.getAttribute("uv");
  for (let vertex = 0; vertex < positions.count; vertex++) {
    uv.setXY(vertex, 0.5 + (positions.getX(vertex) - textureCenter.x) / width,
      0.5 - (positions.getZ(vertex) - textureCenter.z) / depth);
  }
  const top = new THREE.MeshStandardMaterial({
    map: makeSilkscreen(THREE, breakoutPins, textureCenter, width, depth), roughness: 0.46,
  });
  const pcb = new THREE.Mesh(geometry, [top, circuitBoard]);
  pcb.name = "GPIO breakout PCB";
  pcb.castShadow = true;
  pcb.receiveShadow = true;
  assembly.add(pcb);

  breakoutPins.forEach((anchor, index) => {
    const leg = box(THREE, assembly, contact, anchor.clone().add(new THREE.Vector3(0, 0.088, 0)),
      [0.024, 0.289, 0.024]);
    leg.name = `Breakout physical pin ${index + 1}`;
  });

  const breakoutCenter = new THREE.Vector3(crosspieceCenter, boardBottom + boardHeight, center.z);
  const breakoutClasp = addIdcSocket(THREE, assembly, breakoutCenter, socketWidth, socketDepth,
    "Breakout IDC socket", materials, -Math.PI / 2);
  assembly.add(makeRibbon(THREE, piClasp, breakoutClasp, socketWidth - 0.12, loose));
  return assembly;
}
