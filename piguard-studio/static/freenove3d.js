// The integrated 1602IIC has a side header. Use the actual contact positions for the cables.
export function buildKitLcdHeader(THREE, lcd, plan) {
  const header = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, 0.52),
    new THREE.MeshStandardMaterial({ color: "#161b20" }));
  header.position.set(-2.01, 0, 0);
  header.name = "1602IIC";
  lcd.add(header);
  const contact = new THREE.MeshStandardMaterial({ color: "#d1a96b", metalness: 0.68 });
  for (const a of plan.actions.filter((a) => a.chapter === "lcd1602")) {
    const pin = new THREE.Mesh(new THREE.BoxGeometry(0.21, 0.028, 0.028), contact);
    pin.name = a.points[1];
    pin.position.set(-0.15, 0, (a.header_pin - 2.5) * 0.13);
    header.add(pin);
  }
}

// An FNK0025 action owns its 3-D part and every leg position. There are no inferred jumper endpoints.
export function renderKit(THREE, parent, plan, index, hole, cable, statusColor, lcd) {
  const V = (x, y, z) => new THREE.Vector3(x, y, z);
  const x = (c) => hole(c, "a").x;
  const pitch = x(2) - x(1);
  const colors = {
    red: "#d52523",
    blue: "#174ed4",
    green: "#157357",
    orange: "#ef7d20",
    black: "#24232b",
    yellow: "#f3ca20",
    brown: "#824120",
    white: "#f0efe8",
  };
  const ports = {};
  const metal = "#a9b5b9";
  let group, led, halo;
  const add = (geometry, color, pos, props = {}) => {
    const m = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color, roughness: 0.48, ...props }));
    m.position.copy(pos);
    m.castShadow = true;
    m.receiveShadow = true;
    group.add(m);
    return m;
  };
  const box = (p, w, h, d, c) => add(new THREE.BoxGeometry(w, h, d), c, p);
  const cyl = (p, r, h, c, opts) => add(new THREE.CylinderGeometry(r, r, h, 18), c, p, opts);
  const offset = (p, ...v) => p.clone().add(V(...v));
  const lead = (p, q, r = 0.009, c = metal) => {
    const shaft = cyl(p.clone().lerp(q, 0.5), r, p.distanceTo(q), c, { metalness: 0.38 });
    shaft.quaternion.setFromUnitVectors(V(0, 1, 0), q.clone().sub(p).normalize());
    return shaft;
  };
  function letters(pos, text, w, d) {
    const canvas = document.createElement("canvas");
    canvas.width = 512;
    canvas.height = 120;
    const ctx = canvas.getContext("2d");
    ctx.font = "bold 80px monospace";
    ctx.textAlign = "center";
    ctx.fillStyle = "#eef0ec";
    ctx.fillText(text, 256, 89);
    const map = new THREE.CanvasTexture(canvas);
    map.colorSpace = THREE.SRGBColorSpace;
    const top = add(new THREE.PlaneGeometry(w, d), "white", pos, { map, transparent: true, depthWrite: false });
    top.rotation.x = -Math.PI / 2;
  }
  function port(name, p) {
    ports[name] = p;
    cyl(p, 0.018, 0.045, "#d1a96b", { metalness: 0.68 }).name = name;
  }
  const visible = plan.actions.slice(0, index == null ? undefined : index + 1);
  const chapter = (id) => visible.some((a) => a.chapter === id);
  function subgroup(name) {
    group = new THREE.Group();
    group.name = name;
    parent.add(group);
  }
  if (chapter("hcsr04")) {
    subgroup("HC-SR04");
    const cx = 4.96,
      z = -2.0;
    box(V(cx, 0.067, z), 1.44, 0.064, 0.67, "#104785");
    for (const dx of [-0.4, 0.4]) {
      cyl(V(cx + dx, 0.272, z - 0.04), 0.243, 0.35, metal, { metalness: 0.6 });
      cyl(V(cx + dx, 0.454, z - 0.04), 0.21, 0.02, "#333941");
      for (let i = -3; i <= 3; i++) {
        const half = Math.sqrt(0.2 ** 2 - (i * 0.049) ** 2);
        lead(
          V(cx + dx - half, 0.47, z - 0.04 + i * 0.049),
          V(cx + dx + half, 0.47, z - 0.04 + i * 0.049),
          0.005,
          "#8d9695",
        );
      }
    }
    letters(V(cx, 0.11, z - 0.205), "HC-SR04", 0.34, 0.075);
    ["VCC", "TRIG", "ECHO", "GND"].forEach((name, i) =>
      port("SONAR." + name, V(cx + (i - 1.5) * 0.11, 0.12, z + 0.294)),
    );
  }
  if (visible.some((a) => a.points.includes("MOTOR.1"))) {
    subgroup("DC motor · disconnected supply");
    const m = V(5.14, 0.302, 1.78);
    cyl(m, 0.3, 0.81, metal, { metalness: 0.48 }).rotation.z = Math.PI / 2;
    cyl(offset(m, -0.426, 0, 0), 0.28, 0.074, "#ece4d0").rotation.z = Math.PI / 2;
    cyl(offset(m, 0.56, 0, 0), 0.037, 0.34, metal).rotation.z = Math.PI / 2;
    port("MOTOR.1", offset(m, -0.5, 0.126, -0.14));
    port("MOTOR.2", offset(m, -0.5, 0.126, 0.14));
  }
  if (chapter("lcd1602")) {
    for (const pin of lcd.getObjectByName("1602IIC").children) {
      ports[pin.name] = pin.getWorldPosition(V(0, 0, 0));
    }
  }
  function position(name) {
    return ports[name] || hole(+name.slice(1), name[0]);
  }
  for (const [i, a] of visible.entries()) {
    subgroup("FNK0025 · " + a.id);
    group.userData.terminals = a.points;
    const ps = a.points.map(position),
      [p, q] = ps;
    const center = ps.reduce((sum, v) => sum.add(v), V(0, 0, 0)).divideScalar(ps.length);
    const up = (h) => offset(center, 0, h, 0);
    const active = i === index;
    if (a.kind === "dip") {
      const w = 7 * pitch + 0.084;
      box(up(0.117), w, 0.127, 0.204, "#1b2025");
      letters(up(0.182), "L293D", 0.39, 0.097);
      cyl(offset(up(0.182), -w / 2 + 0.065, 0, 0.063), 0.016, 0.005, "#fff4cf").name = "Pin 1";
      cyl(offset(up(0.183), -w / 2 + 0.007, 0, 0), 0.033, 0.006, "#67706e").name = "Index notch";
      ps.forEach((v, k) => {
        const z = offset(v, 0, 0.102, 0);
        const pin = lead(v, z, 0.012);
        pin.name = `Pin ${k + 1} ${a.labels[k]} ${a.points[k]}`;
        lead(z, offset(z, 0, 0, k < 8 ? -0.041 : 0.041), 0.012);
      });
    } else if (a.kind === "resistor" || a.kind === "cap") {
      for (const pin of ps) {
        const top = offset(pin, 0, 0.072, 0);
        lead(pin, top);
        lead(top, up(0.072));
      }
      if (a.kind === "cap") {
        const c = add(new THREE.SphereGeometry(0.071, 18, 14), "#cf8438", up(0.124));
        c.scale.z = 0.37;
      } else {
        cyl(up(0.072), 0.031, 0.177, "#70b3d4").rotation.z = Math.PI / 2;
        const bands = {
          220: ["#ac2721", "#ac2721", "#161819", "#161819", "#71402d"],
          1000: ["#71402d", "#161819", "#161819", "#71402d", "#71402d"],
          10000: ["#71402d", "#161819", "#161819", "#ac2721", "#71402d"],
        };
        bands[a.value].forEach(
          (c, j) =>
            (cyl(offset(up(0.072), -0.063 + j * 0.03 + (j === 4 ? 0.009 : 0), 0, 0), 0.032, 0.012, c).rotation.z =
              Math.PI / 2),
        );
      }
    } else if (a.kind === "button") {
      ps.forEach((pin) => lead(pin, offset(pin, 0, 0.094, 0), 0.012));
      box(up(0.122), 0.219, 0.12, 0.246, "#23272c");
      box(up(0.191), 0.21, 0.023, 0.228, metal);
      cyl(up(0.222), 0.061, 0.064, "#262b28");
      box(up(0.274), 0.196, 0.068, 0.196, "#f8cb23");
    } else if (a.kind === "led" || a.kind === "rgb") {
      const rgb = a.kind === "rgb";
      const r = rgb ? 0.083 : 0.071;
      ps.forEach((pin, k) => {
        const top = offset(pin, 0, 0.083, 0);
        lead(pin, top);
        lead(top, offset(up(0.15), (k - (ps.length - 1) / 2) * 0.032, 0, 0));
      });
      const color = rgb ? statusColor || "#d6e2e8" : "#d52923";
      const material = {
        transparent: rgb && !statusColor,
        opacity: rgb && !statusColor ? 0.73 : 1,
        roughness: 0.23,
        emissive: rgb && statusColor ? color : "#000",
        emissiveIntensity: 0.42,
      };
      cyl(up(0.16), r * 1.14, 0.026, color, material);
      cyl(up(0.217), r, 0.114, color, material);
      const dome = add(
        new THREE.SphereGeometry(r, 24, 16, 0, Math.PI * 2, 0, Math.PI / 2),
        color,
        up(0.274),
        material,
      );
      if (rgb) {
        led = dome;
        halo = new THREE.PointLight(color, statusColor ? 0.055 : 0, 0.51);
        halo.position.copy(up(0.43));
        group.add(halo);
      }
    } else if (a.kind === "wire") {
      const opts = {
        targetGroup: group,
        startName: a.points[0],
        endName: a.points[1],
        thick: active,
        kit: true,
        maleStart: !ports[a.points[0]],
        maleEnd: !ports[a.points[1]],
        arcHeight: 0.235 + Math.min(p.distanceTo(q) * 0.136, 0.48) + (i % 4) * 0.03,
      };
      if (a.chapter === "console") {
        const lane = { red: 0.02, blue: 0.22, green: 0.54, orange: 0.71 }[a.color];
        const far = 1.38 + lane;
        opts.waypoints = [
          V(p.x - 0.09, 0.57, 0.97),
          V(p.x + 0.36, 0.24, far),
          V(q.x - 0.34, 0.24, far),
          V(q.x + 0.08, 0.57, 0.95),
        ];
      } else if (a.points[1].startsWith("MOTOR.")) {
        opts.waypoints = [V(p.x, 0.78, 1.25), V(q.x - 0.27, 0.76, q.z)];
      } else if (a.chapter === "lcd1602") {
        const lane = a.header_pin * 0.095;
        opts.endDirection = V(-1, 0, 0);
        opts.waypoints = [
          V(p.x - 0.04, 0.81, p.z + 0.25), V(-0.18, 0.58, 0.79 + lane),
          V(-2.14, 0.42, 0.98 + lane), V(q.x - 0.24 - lane, 0.31, 1.23 - lane),
          V(q.x - 0.42 - lane, 0.2, q.z - 0.18), V(q.x - 0.31, q.y, q.z),
        ];
      } else if (Math.abs(q.x - p.x) > 1.65) {
        const lane = (p.z < -0.25 ? -1.42 : 0.9) + (i % 5) * 0.057;
        opts.waypoints = [V(p.x + 0.1, 0.75, lane), V(q.x - 0.13, 0.77, lane)];
      }
      cable(p, q, colors[a.color], opts);
    }
    if (active)
      ps.forEach((v, k) => {
        const ring = add(
          new THREE.TorusGeometry(0.039, 0.008, 8, 24),
          k === 0 ? "#fa6919" : "#47ba7a",
          offset(v, 0, 0.018, 0),
          { emissive: k === 0 ? "#e85a19" : "#1dce81", emissiveIntensity: 0.7 },
        );
        ring.rotation.x = Math.PI / 2;
      });
  }
  return { led, halo, focus: index == null ? [] : visible.at(-1).points.map(position) };
}
