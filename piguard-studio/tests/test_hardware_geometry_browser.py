"""Browser-level geometry checks shared by the setup and wiring renders."""

from piguard.bringup import BringUpVerifier
from test_workbench_browser import playwright


def test_setup_and_wiring_share_the_physical_pi_and_breadboard_models(hardware_3d_page, studio_url):
    page = hardware_3d_page
    fixture_url = f"{studio_url}/test-hardware-models"
    page.route(
        fixture_url,
        lambda route: route.fulfill(
            content_type="text/html",
            body='<canvas id="setup" width="900" height="380"></canvas>'
            '<canvas id="wiring" width="900" height="380"></canvas>',
        ),
    )
    page.goto(fixture_url)
    sonar = BringUpVerifier(
        {
            "devices": [{"device_type": "hcsr04", "pins": {"trigger": 4, "echo": 17}}],
        }
    ).snapshot()
    i2c = BringUpVerifier(
        {
            "enable_i2c": True,
            "devices": [{"device_type": "mpu6050", "address": "0x68"}, {"device_type": "adc", "address": "0x48"}],
        }
    )
    i2c.evaluate_probe([], ["0x68"])
    chained = i2c.snapshot()
    multiple_leads = BringUpVerifier(
        {
            "enable_spi": True,
            "devices": [
                {"device_type": "mfrc522", "pins": {"rst": 27}},
                {"device_type": "motor_l293d", "pins": {"in1": 17, "in2": 22, "en": 25}},
                {"device_type": "stepper_28byj48", "pins": {"in1": 19, "in2": 20, "in3": 21, "in4": 26}},
            ],
        }
    ).snapshot()
    result = page.evaluate(
        """async ({ sonar, chained, multipleLeads }) => {
      const THREE = await import('/static/vendor/three.module.min.js');
      const scenes = new Set();
      const add = THREE.Scene.prototype.add;
      THREE.Scene.prototype.add = function(...children) {
        scenes.add(this);
        return add.apply(this, children);
      };
      const {initSetup3D, disposeSetup3D, initWorkbench3D, renderWorkbench3D, breadboardHoleWorldPos} =
        await import('/static/workbench3d.js');
      const round = (point) => point.toArray().map(value => Number(value.toFixed(5)));
      let plugs;
      const boards = [];
      const boardResources = [];
      const models = [];
      const breakoutAssemblies = [];
      let chainedPlugs;
      let multiLeadConnections;
      const tapPosition = (pin, oddRow, evenRow) =>
        breadboardHoleWorldPos(Math.ceil(pin / 2), pin % 2 ? oddRow : evenRow);
      const worldPosition = object => object.getWorldPosition(new THREE.Vector3());
      const localResources = (model, resources) => model.traverse(object => {
        if (object.geometry) resources.add(object.geometry);
        for (const material of [object.material].flat().filter(Boolean)) {
          resources.add(material);
          if (material.map) resources.add(material.map);
        }
      });
      const recordsFor = (scene, objectName, oddRow, evenRow) => {
        const records = [];
        scene.traverse(object => {
          if (object.name !== objectName) return;
          const pin = object.userData.physicalPin;
          records.push([pin, worldPosition(object).distanceTo(tapPosition(pin, oddRow, evenRow)) < 0.00001]);
        });
        return records.sort(([a], [b]) => a - b);
      };
      for (const [id, init] of [['setup', initSetup3D], ['wiring', initWorkbench3D]]) {
        scenes.clear();
        if (!await init(document.getElementById(id))) return {initialized: false};
        const scene = [...scenes].find(candidate => candidate.getObjectByName('Raspberry Pi 4 Model B'));
        const model = scene?.getObjectByName('Raspberry Pi 4 Model B');
        if (!model) {
          models.push(null);
          continue;
        }
        scene.updateMatrixWorld(true);
        const meshes = [];
        model.traverse(object => {
          if (object.isMesh) {
            meshes.push([object.name, object.geometry.attributes.position.count, ...round(object.position)]);
          }
        });
        const tips = [1, 2, 39, 40].map(pinNumber => {
          const pin = model.getObjectByName(`GPIO ${pinNumber}`);
          if (!pin) return null;
          pin.geometry.computeBoundingBox();
          const tip = new THREE.Vector3(0, pin.geometry.boundingBox.max.y, 0);
          return round(pin.localToWorld(tip));
        });
        const cavities = ['USB 2.0', 'USB 3.0', 'Gigabit Ethernet'].map(name => {
          const port = model.getObjectByName(name);
          if (!port) return null;
          const center = port.getWorldPosition(new THREE.Vector3());
          // The centerline of each receptacle must extend beyond its metal face.
          const probe = (y) => {
            const ray = new THREE.Raycaster(
              new THREE.Vector3(center.x + 1, y, center.z), new THREE.Vector3(-1, 0, 0),
            );
            return ray.intersectObject(port, true)[0]?.point.x;
          };
          return (name === 'Gigabit Ethernet' ? [center.y] : [center.y - 0.19, center.y + 0.19])
            .every(y => center.x - probe(y) > 0.12);
        });
        models.push({meshes, tips, cavities});
        const board = scene.getObjectByName('830-point breadboard');
        const resources = new Set();
        boardResources.push(resources);
        if (board) {
          const depth = point => {
            const origin = point.clone().add(new THREE.Vector3(0, 0.3, 0));
            const ray = new THREE.Raycaster(origin, new THREE.Vector3(0, -1, 0));
            return ray.intersectObject(board, true)[0]?.point.y;
          };
          const counts = [];
          board.traverse(object => {
            if (object.isInstancedMesh) counts.push(object.count);
          });
          localResources(board, resources);
          const bounds = new THREE.Box3().setFromObject(board);
          boards.push({
            counts: counts.sort((a, b) => a - b),
            bounds: [round(bounds.min), round(bounds.max)],
            trench: depth(new THREE.Vector3(2.8, 0.34, -0.25)),
            // Probe both terminal banks and both outer power rails.
            sockets: [
              breadboardHoleWorldPos(1, 'a'),
              breadboardHoleWorldPos(5, 'c'),
              breadboardHoleWorldPos(25, 'f'),
              breadboardHoleWorldPos(63, 'j'),
              new THREE.Vector3(0.24551, 0.34, -1.55273),
              new THREE.Vector3(5.29785, 0.34, 1.06527),
            ].map(anchor => [
              depth(anchor),
              depth(anchor.clone().add(new THREE.Vector3(0.031, 0, 0))),
            ]),
          });
        } else {
          boards.push(null);
        }
        const assembly = scene.getObjectByName('GPIO ribbon and breakout');
        if (assembly) {
          localResources(assembly, resources);
          const piSocket = assembly.getObjectByName('Pi IDC socket');
          const breakoutSocket = assembly.getObjectByName('Breakout IDC socket');
          const ribbon = assembly.getObjectByName('40-conductor GPIO ribbon');
          const pcb = assembly.getObjectByName('GPIO breakout PCB');
          const pinLegs = [];
          for (let pin = 1; pin <= 40; pin++) {
            const leg = assembly.getObjectByName(`Breakout physical pin ${pin}`);
            if (!leg) continue;
            const tap = tapPosition(pin, 'e', 'f');
            const bounds = new THREE.Box3().setFromObject(leg);
            pinLegs.push([
              pin, Math.abs(leg.position.x - tap.x) < 0.00001 && Math.abs(leg.position.z - tap.z) < 0.00001,
              bounds.min.y < tap.y - 0.03 && bounds.max.y > tap.y,
            ]);
          }
          const bounds = object => new THREE.Box3().setFromObject(object);
          const encloses = (socket, pins) => pins.every(pin => bounds(socket).containsPoint(pin));
          const piHeaderTips = Array.from({length: 40}, (_, i) => {
            const pin = model.getObjectByName(`GPIO ${i + 1}`);
            return pin.localToWorld(new THREE.Vector3(0, 0.14, 0));
          });
          const ribbonColors = ribbon.geometry.getAttribute('color');
          const ribbonPositions = ribbon.geometry.getAttribute('position');
          const pointsAcross = 40 * 4 + 1;
          const ringAt = offset => Array.from({length: pointsAcross}, (_, i) =>
            ribbon.localToWorld(new THREE.Vector3().fromBufferAttribute(ribbonPositions, offset + i)));
          const piEnd = ringAt(0);
          const breakoutEnd = ringAt(ribbonPositions.count / 2 - pointsAcross);
          const bandWidth = ring => ring[0].distanceTo(ring.at(-1));
          const socketSpans = socket => bounds(socket).getSize(new THREE.Vector3());
          const piSpan = socketSpans(piSocket);
          const breakoutSpan = socketSpans(breakoutSocket);
          const backpack = scene.getObjectByName('PCF8574 I²C backpack');
          const lcdPlugPins = scene.getObjectsByProperty('name', 'LCD module plug')
            .filter(plug => bounds(backpack).expandByScalar(0.048).containsPoint(worldPosition(plug)))
            .map(plug => plug.userData.physicalPin).sort((a, b) => a - b);
          const resistors = scene.getObjectsByProperty('name', '220Ω series resistor');
          breakoutAssemblies.push({
            pinLegs,
            pcbPresent: pcb.isMesh,
            piSocketSeated: encloses(piSocket, piHeaderTips),
            breakoutSocketSeated: bounds(breakoutSocket).min.y < bounds(pcb).max.y + 0.02
              && bounds(breakoutSocket).max.x < breadboardHoleWorldPos(1, 'e').x,
            perpendicularClamps: piSpan.x > 3 && breakoutSpan.z > 3 && Math.abs(piSpan.x - breakoutSpan.z) < 0.001,
            ribbonSeated: encloses(piSocket, piEnd) && encloses(breakoutSocket, breakoutEnd),
            constantRibbonWidth: bandWidth(piEnd) > 2.9 && Math.abs(bandWidth(piEnd) - bandWidth(breakoutEnd)) < 0.001,
            ribbedWithPinOneStripe: ribbonPositions.count > 3000
              && Array.from(ribbonColors.array).some((r, i, rgb) => i % 3 === 0 && r > 3 * rgb[i + 1]),
            lcdPlugPins,
            resistorPins: resistors.map(resistor => resistor.userData.physicalPin).sort((a, b) => a - b),
            consoleTaps: recordsFor(scene, 'Console breakout plug', 'b', 'i'),
          });
        } else {
          breakoutAssemblies.push(null);
        }
        if (id === 'wiring') {
          renderWorkbench3D(sonar, []);
          scene.updateMatrixWorld(true);
          const endpoints = [];
          scene.traverse(object => {
            if (object.name.endsWith(' breadboard jumper plug')) endpoints.push(round(worldPosition(object)));
          });
          const highlight = scene.getObjectByName('Breakout pin highlight');
          const start = tapPosition(7, 'a', 'j');
          plugs = {
            endpoints,
            taps: recordsFor(scene, 'Project breakout plug', 'a', 'j'),
            highlightAtStart: highlight?.visible && worldPosition(highlight).distanceTo(start) < 0.2
              && Math.abs(highlight.position.x - start.x) < 0.00001
              && Math.abs(highlight.position.z - start.z) < 0.00001,
            noDirectPiJumpers: !scene.getObjectsByProperty('type', 'Group').some(object =>
              object.name.endsWith('plug') && worldPosition(object).x < -1.2 && worldPosition(object).z < 0),
          };
          renderWorkbench3D(chained, []);
          scene.updateMatrixWorld(true);
          const chainHighlight = scene.getObjectByName('Breakout pin highlight');
          const daisyChain = scene.getObjectsByProperty('name', 'Project daisy-chain plug');
          const sourceContacts = [22, 24].map(col => round(breadboardHoleWorldPos(col, 'a')));
          chainedPlugs = {
            breakout: recordsFor(scene, 'Project breakout plug', 'a', 'j'),
            daisyChain: daisyChain.map(object => round(worldPosition(object))),
            sourceContacts,
            highlightAtChain: worldPosition(chainHighlight).distanceTo(worldPosition(daisyChain[0])) < 0.2,
          };

          renderWorkbench3D(multipleLeads, []);
          scene.updateMatrixWorld(true);
          const ends = [];
          const terminals = [];
          scene.traverse(object => {
            if (object.name.endsWith(' breadboard jumper plug')) ends.push(object);
            if (object.name.endsWith(' signal terminal')) terminals.push(object);
          });
          multiLeadConnections = {
            endCount: ends.length,
            terminalCount: terminals.length,
            driverPresent: Boolean(scene.getObjectByName('ULN2003 driver board')),
            matches: multipleLeads.steps.flatMap(step => step.breadboard.routes.map(route => {
              const {signal, destination} = route;
              const tiePoint = breadboardHoleWorldPos(destination.col, destination.row);
              const componentContact = breadboardHoleWorldPos(destination.col, step.breadboard.slot.compRow);
              const plug = ends.find(object => object.name === `${signal.name} breadboard jumper plug`
                && object.userData.physicalPin === signal.physPin);
              const terminal = terminals.find(object => object.name === `${signal.name} signal terminal`
                && worldPosition(object).distanceTo(componentContact) < 0.06);
              return Boolean(plug && terminal && worldPosition(plug).distanceTo(tiePoint) < 0.00001);
            })),
          };
        }
      }
      let independentlyDisposed = false;
      if (boardResources.length === 2) {
        const [setupResources, wiringResources] = boardResources;
        const disposed = new Set();
        for (const resource of [...setupResources, ...wiringResources]) {
          resource.addEventListener('dispose', () => disposed.add(resource));
        }
        disposeSetup3D();
        independentlyDisposed = [...setupResources].every(resource => disposed.has(resource))
          && [...wiringResources].every(resource => !disposed.has(resource));
      }
      return {initialized: true, models, boards, independentlyDisposed, breakoutAssemblies, plugs, chainedPlugs, multiLeadConnections, tiePoints: [
        round(breadboardHoleWorldPos(1, 'a')),
        round(breadboardHoleWorldPos(63, 'j')),
      ], projectContacts: [round(breadboardHoleWorldPos(22, 'e')), round(breadboardHoleWorldPos(24, 'e'))]};
    }""",
        {"sonar": sonar, "chained": chained, "multipleLeads": multiple_leads},
    )

    assert result["initialized"], "Both supported WebGL scenes must initialize"
    setup, wiring = result["models"]
    assert setup is not None and wiring is not None, "Both scenes must mount the full Pi 4B model"
    assert setup["meshes"] == wiring["meshes"], "The Guide and wiring must expose identical Pi geometry"
    assert wiring["cavities"] == [True, True, True], "Both USB stacks and Ethernet need real recessed openings"
    assert wiring["tips"] == [
        [-4.19, 0.49, -1.45],
        [-4.19, 0.49, -1.61],
        [-1.302, 0.49, -1.45],
        [-1.302, 0.49, -1.61],
    ]
    assert result["tiePoints"] == [[0.23984, 0.34, -1.0375], [5.36695, 0.34, 0.49969]]
    setup_board, wiring_board = result["boards"]
    assert setup_board is not None, "The Guide must render the physical project breadboard"
    assert setup_board == wiring_board, "The breadboard must have the same geometry and orientation in both scenes"
    assert wiring_board["counts"] == [100, 100, 200, 200, 315, 315, 630, 630]
    assert wiring_board["bounds"] == [[-0.1, 0, -1.75], [5.7, 0.34, 1.25]]
    assert abs(wiring_board["trench"] - 0.194) < 0.001
    for socket, lip in wiring_board["sockets"]:
        assert 0.22 < socket < 0.31, "The wire anchor should sit over a recessed tie point"
        assert abs(lip - 0.34) < 0.001, "Solid ABS separates adjacent holes"
    assert result["independentlyDisposed"], "Disposing the Guide must release only its own board and ribbon resources"
    guide_breakout, wiring_breakout = result["breakoutAssemblies"]
    assert guide_breakout is not None, "The Pi header must be covered by the same ribbon and breakout in both scenes"
    assert guide_breakout == wiring_breakout
    assert guide_breakout["pinLegs"] == [[pin, True, True] for pin in range(1, 41)]
    assert guide_breakout["pcbPresent"] and guide_breakout["piSocketSeated"] and guide_breakout["breakoutSocketSeated"]
    assert guide_breakout["perpendicularClamps"] and guide_breakout["constantRibbonWidth"]
    assert guide_breakout["ribbonSeated"] and guide_breakout["ribbedWithPinOneStripe"]
    assert guide_breakout["lcdPlugPins"] == [2, 3, 5, 6]
    assert guide_breakout["resistorPins"] == [29, 31, 33]
    assert guide_breakout["consoleTaps"] == [[pin, True] for pin in (2, 3, 5, 6, 9, 29, 31, 33)]
    assert result["plugs"]["endpoints"] == result["projectContacts"]
    assert result["plugs"]["taps"] == [[7, True], [11, True]]
    assert result["plugs"]["highlightAtStart"]
    assert result["plugs"]["noDirectPiJumpers"]
    assert result["chainedPlugs"]["breakout"] == [[3, True], [5, True]]
    assert result["chainedPlugs"]["daisyChain"] == result["chainedPlugs"]["sourceContacts"]
    assert result["chainedPlugs"]["highlightAtChain"]
    assert result["multiLeadConnections"] == {
        "endCount": 12,
        "terminalCount": 12,
        "driverPresent": True,
        "matches": [True] * 12,
    }


def test_guide_reset_restores_the_home_view_after_orbit(hardware_3d_page, studio_url):
    page = hardware_3d_page
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{studio_url}/#guides/setup-reference")
    canvas = page.locator("#setup-3d-canvas")
    canvas.scroll_into_view_if_needed()
    reset = page.get_by_role("button", name="Reset 3D View")
    playwright.expect(reset).to_be_visible()
    page.wait_for_load_state("networkidle")
    read_frame = "() => document.querySelector('#setup-3d-canvas').toDataURL()"
    home = page.evaluate(read_frame)

    bounds = canvas.bounding_box()
    x = bounds["x"] + bounds["width"] / 2
    y = bounds["y"] + bounds["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 45, y + 20)
    page.mouse.up()
    page.wait_for_function(f"home => ({read_frame})() !== home", arg=home)

    reset.evaluate("button => button.click()")
    page.wait_for_function(f"home => ({read_frame})() === home", arg=home)


def test_pdf_assembly_frames_all_wiring_and_restores_interactive_view(hardware_3d_page, studio_url):
    page = hardware_3d_page
    fixture_url = f"{studio_url}/test-pdf-assembly"
    page.route(
        fixture_url,
        lambda route: route.fulfill(
            content_type="text/html",
            body='<canvas id="bringup-3d-canvas" style="width: 760px; height: 420px"></canvas>',
        ),
    )
    page.goto(fixture_url)
    assembly = BringUpVerifier(
        {
            "enable_i2c": True,
            "enable_spi": True,
            "devices": [
                {"device_type": "button", "pins": {"pin": 23}},
                {"device_type": "lcd1602", "address": "0x27", "shared_with": "console.lcd"},
                {"device_type": "hcsr04", "pins": {"trigger": 6, "echo": 16}},
                {"device_type": "adc", "address": "0x48"},
                {"device_type": "mfrc522", "pins": {"rst": 27}},
                {"device_type": "motor_l293d", "pins": {"in1": 17, "in2": 22, "en": 25}},
            ],
        }
    ).snapshot()
    results = page.evaluate(
        """
    async state => {
      const THREE = await import('/static/vendor/three.module.min.js');
      const scenes = new Set();
      const add = THREE.Scene.prototype.add;
      THREE.Scene.prototype.add = function(...children) {
        scenes.add(this);
        return add.apply(this, children);
      };
      let activeCamera;
      const updateCamera = THREE.Camera.prototype.updateMatrixWorld;
      THREE.Camera.prototype.updateMatrixWorld = function(...args) {
        if (this.near === 0.1 && this.far === 100) activeCamera = this;
        return updateCamera.apply(this, args);
      };
      const {initWorkbench3D, renderWorkbench3D, renderFinalAssemblyDataUrl, zoomWorkbench3D} =
        await import('/static/workbench3d.js');
      const canvas = document.getElementById('bringup-3d-canvas');
      if (!initWorkbench3D(canvas)) return null;
      const scene = [...scenes].find(value => value.getObjectByName('830-point breadboard'));
      renderWorkbench3D(state, []);
      zoomWorkbench3D(0.8);
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const perspective = activeCamera;
      const imageState = () => ({
        size: [canvas.width, canvas.height],
        position: perspective.position.toArray(),
        rotation: perspective.quaternion.toArray(),
        projection: perspective.projectionMatrix.toArray(),
        highlight: scene.getObjectByName('Breakout pin highlight').visible,
        interactiveLabel: scene.getObjectByName('pin breadboard jumper plug').parent.children
          .filter(object => object.isSprite).map(sprite => sprite.scale.toArray()),
      });
      const before = imageState();
      let framed;
      const toDataUrl = canvas.toDataURL.bind(canvas);
      canvas.toDataURL = (...args) => {
        const wiring = scene.getObjectByName('en breadboard jumper plug').parent;
        const worldBoxes = [
          scene.getObjectByName('Raspberry Pi 4 Model B'),
          scene.getObjectByName('830-point breadboard'),
          scene.getObjectByName('GPIO ribbon and breakout'),
          scene.getObjectByName('Feedback console'), wiring,
        ].map(object => new THREE.Box3().setFromObject(object));
        const points = worldBoxes.flatMap(bounds =>
          [bounds.min.x, bounds.max.x].flatMap(x => [bounds.min.y, bounds.max.y].flatMap(y =>
            [bounds.min.z, bounds.max.z].map(z => new THREE.Vector3(x, y, z).project(activeCamera)))));
        const labelRects = wiring.children.filter(object => object.isSprite).map(sprite => {
          const center = sprite.position.clone().applyMatrix4(activeCamera.matrixWorldInverse);
          const upper = center.clone().add(new THREE.Vector3(sprite.scale.x / 2, sprite.scale.y / 2, 0))
            .applyMatrix4(activeCamera.projectionMatrix);
          const lower = center.clone().sub(new THREE.Vector3(sprite.scale.x / 2, sprite.scale.y / 2, 0))
            .applyMatrix4(activeCamera.projectionMatrix);
          return { upper, lower };
        });
        const overlap = labelRects.some(({ upper, lower }, i) => labelRects.slice(i + 1).some(other =>
          lower.x < other.upper.x && upper.x > other.lower.x &&
          lower.y < other.upper.y && upper.y > other.lower.y));
        framed = {
          maxExtent: Math.max(...points.flatMap(point => [Math.abs(point.x), Math.abs(point.y)])),
          width: canvas.width,
          keys: labelRects.length,
          overlap,
        };
        return toDataUrl(...args);
      };
      const png = await renderFinalAssemblyDataUrl(state, []);
      return { png: png?.startsWith('data:image/png;base64,'), framed, before, after: imageState() };
    }
    """,
        assembly,
    )
    assert results["png"]
    assert results["framed"]["width"] >= 1280
    assert results["framed"]["maxExtent"] < 0.92
    assert results["framed"]["keys"] == 6
    assert not results["framed"]["overlap"]
    assert results["before"] == results["after"]
