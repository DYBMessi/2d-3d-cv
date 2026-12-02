import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

export function mount(root) {
    const host = root.querySelector("[data-world-view]");
    const message = root.querySelector("[data-world-message]");
    const objectPicker = root.querySelector("[data-world-object-picker]");
    const objectChoice = root.querySelector("[data-world-object]");
    const referenceView = root.querySelector("[data-world-reference]");
    const detailButton = root.querySelector("[data-world-camera=detail]");
    let photograph, selectedObject;
    let renderer, scene, camera, model, metadata;
    let loadSequence = 0;
    let pointer;
    let observer;
    let frameRequest;
    let lastFrame;
    const keys = new Set();
    const up = new THREE.Vector3(0, 1, 0);
    const startRotation = new THREE.Quaternion();
    const low = new THREE.Vector3();
    const high = new THREE.Vector3();
    let size = 1;
    let pitch = 0;
    let orbitCenter;

    function orbit(azimuth, elevation) {
        const polar = new THREE.Spherical().setFromVector3(camera.position.clone().sub(orbitCenter));
        polar.theta += azimuth;
        polar.phi = THREE.MathUtils.clamp(polar.phi + elevation, .16, Math.PI-.16);
        camera.position.setFromSpherical(polar).add(orbitCenter);
        camera.lookAt(orbitCenter);
    }

    function redraw() {
        if (renderer && frameRequest === undefined) frameRequest = requestAnimationFrame(tick);
    }

    function resize() {
        if (!root.isConnected) {
            cancelAnimationFrame(frameRequest);
            observer.disconnect();
            dispose(model);
            renderer?.dispose();
            window.removeEventListener("visual-demo-world", receive);
            return;
        }
        if (!renderer || !host.clientWidth || !host.clientHeight) return;
        renderer.setSize(host.clientWidth, host.clientHeight, false);
        camera.aspect = host.clientWidth / host.clientHeight;
        camera.updateProjectionMatrix();
        const calibration = metadata?.camera.intrinsics_uv;
        if (calibration?.length === 4 && calibration.every(Number.isFinite)) {
            const [fx, fy, cx, cy] = calibration;
            const matrix = camera.projectionMatrix.elements;
            matrix[0] = 2*fx;
            matrix[5] = 2*fy;
            matrix[8] = 1-2*cx;
            matrix[9] = 2*cy-1;
            camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
        }
        redraw();
    }

    function tick(time) {
        frameRequest = undefined;
        if (!host.clientWidth || !root.isConnected) return;
        const moving = keys.size > 0 && metadata && !orbitCenter;
        if (moving) {
            const delta = Math.min(.045, (time - (lastFrame ?? time)) / 1000);
            const length = delta * size * .58;
            const forward = camera.getWorldDirection(new THREE.Vector3());
            forward.y = 0;
            forward.normalize();
            const right = forward.clone().cross(up).normalize();
            if (keys.has("w")) camera.position.addScaledVector(forward, length);
            if (keys.has("s")) camera.position.addScaledVector(forward, -length);
            if (keys.has("a")) camera.position.addScaledVector(right, -length);
            if (keys.has("d")) camera.position.addScaledVector(right, length);
            camera.position.clamp(low, high);
        }
        renderer.render(scene, camera);
        lastFrame = moving ? time : undefined;
        if (moving) redraw();
    }

    function ensureRenderer() {
        if (renderer) return;
        renderer = new THREE.WebGLRenderer({ antialias: true });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
        renderer.setClearColor(0x202834);
        renderer.outputColorSpace = THREE.SRGBColorSpace;
        host.append(renderer.domElement);
        renderer.domElement.tabIndex = 0;
        renderer.domElement.setAttribute("aria-label", "可漫游 3D 场景");
        scene = new THREE.Scene();
        scene.add(new THREE.HemisphereLight(0xffffff, 0x796e60, 2.7));
        const light = new THREE.DirectionalLight(0xfcf5e8, 1.35);
        light.position.set(-2, 3, 1);
        scene.add(light);
        camera = new THREE.PerspectiveCamera(50, 1, .01, 500);
        root.addEventListener("keydown", event => {
            const key = event.key.toLowerCase();
            if (["w", "a", "s", "d"].includes(key)) {
                keys.add(key);
                redraw();
                event.preventDefault();
            }
        });
        root.addEventListener("keyup", event => keys.delete(event.key.toLowerCase()));
        renderer.domElement.addEventListener("blur", () => keys.clear());
        renderer.domElement.addEventListener("pointerdown", event => {
            renderer.domElement.focus({ preventScroll: true });
            renderer.domElement.setPointerCapture(event.pointerId);
            pointer = [event.clientX, event.clientY];
        });
        renderer.domElement.addEventListener("pointermove", event => {
            if (!pointer) return;
            const dx = event.clientX - pointer[0], dy = event.clientY - pointer[1];
            pointer = [event.clientX, event.clientY];
            redraw();
            if (orbitCenter) {
                orbit(-dx * .005, -dy * .005);
                return;
            }
            camera.rotateOnWorldAxis(up, -dx * .004);
            const nextPitch = THREE.MathUtils.clamp(pitch - dy * .004, -1.1, 1.1);
            camera.rotateX(nextPitch - pitch);
            pitch = nextPitch;
        });
        renderer.domElement.addEventListener("pointerup", () => { pointer = undefined; });
        renderer.domElement.addEventListener("pointercancel", () => { pointer = undefined; });
    }

    function turnBehind() {
        const targets = [...(metadata.objects || [])].sort((a, b) => b.visible_faces - a.visible_faces);
        if (metadata.scene_type === "tabletop" && targets.length &&
            targets.every(item => item.bounds?.length === 2)) {
            const bounds = new THREE.Box3();
            const corners = [];
            for (const {bounds: [min, max]} of targets) {
                for (const x of [min[0], max[0]]) for (const y of [min[1], max[1]]) {
                    for (const z of [min[2], max[2]]) {
                        const point = new THREE.Vector3(x, y, z);
                        bounds.expandByPoint(point);
                        corners.push(point);
                    }
                }
            }
            const center = bounds.getCenter(new THREE.Vector3());
            const direction = new THREE.Vector3(-center.x, 0, -center.z).normalize();
            direction.applyAxisAngle(up, THREE.MathUtils.degToRad(145));
            direction.y = .38;
            direction.normalize();
            camera.position.copy(center).add(direction);
            camera.lookAt(center);
            const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
            const vertical = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
            const projection = camera.projectionMatrix.elements;
            const fx = projection[0] / Math.max(.1, .88 - Math.abs(projection[8]));
            const fy = projection[5] / Math.max(.1, .88 - Math.abs(projection[9]));
            const distance = Math.max(camera.near * 2, ...corners.map(point => {
                const relative = point.sub(center);
                const extent = Math.max(fx * Math.abs(relative.dot(right)), fy * Math.abs(relative.dot(vertical)));
                return relative.dot(direction) + extent + camera.near;
            }));
            camera.position.copy(center).addScaledVector(direction, distance);
            low.min(camera.position);
            high.max(camera.position);
            host.dataset.flankView = "rear";
            return;
        }
        const furniture = targets.filter(item => /sofa|couch|chair|table|desk|bed|cabinet|椅|桌|沙发|床|柜/i.test(item.label));
        const ray = new THREE.Raycaster();
        let best;

        for (const [rank, item] of (furniture.length ? furniture : targets).slice(0, 3).entries()) {
            const center = new THREE.Vector3().fromArray(item.center);
            const source = new THREE.Vector3(-center.x, 0, -center.z).normalize();
            const cameraDepth = Math.max(size*.2, center.length());
            const width = (item.box_uv[2] - item.box_uv[0]) * metadata.camera.aspect;
            const radius = Math.max(size*.37, width*cameraDepth*Math.tan(THREE.MathUtils.degToRad(camera.fov*.5))*1.65);
            if (source.lengthSq() === 0) continue;
            for (const angle of [115, -115, 145, -145, 170, -170, 80, -80, 56, -56]) {
                for (const multiplier of [1, 1.35]) {
                    const offset = source.clone().applyAxisAngle(up, THREE.MathUtils.degToRad(angle));
                    const proposed = center.clone().addScaledVector(offset, radius*multiplier);
                    proposed.y += Math.max(.15*size, .25*radius);
                    proposed.clamp(low, high);
                    const vector = center.clone().sub(proposed);
                    const horizontal = new THREE.Vector3(-vector.x, 0, -vector.z);
                    const distance = vector.length();
                    if (horizontal.length() < .30*size) continue;
                    const rear = horizontal.normalize().dot(source) < -.10;
                    ray.set(proposed, vector.multiplyScalar(1/distance));
                    ray.far = distance + .13*size;
                    const hit = ray.intersectObject(model, true)[0];
                    if (!hit || hit.distance < Math.max(.15*size, .46*distance)) continue;
                    const score = (rear ? 3 : 0) + Math.min(1, hit.distance/distance) +
                        Math.min(1, distance/(1.5*radius)) - .19*rank;
                    if (!best || score > best.score) best = { proposed, center, score, rear };
                }
            }
        }
        if (best) {
            camera.position.copy(best.proposed);
            camera.lookAt(best.center);
        }
        host.dataset.flankView = best ? (best.rear ? "rear" : "side") : "blocked";
        if (!best?.rear) {
            message.textContent = best ? "侧后方被遮挡，已移到可见侧面。" : "当前场景的侧后方被遮挡，可拖动和移动寻找其他角度。";
        }
    }

    function pose(name) {
        if (!metadata) return;
        redraw();
        message.textContent = orbitCenter ? "拖动环绕主体，点击原视角复位。" : "点击画面后用 WASD 移动，拖动转向。";
        camera.position.set(0, 0, 0);
        camera.quaternion.copy(startRotation);
        pitch = 0;
        if (orbitCenter) {
            if (name === "detail" && selectedObject?.bounds) {
                const [min, max] = selectedObject.bounds.map(p => new THREE.Vector3().fromArray(p));
                const radius = .5 * min.distanceTo(max);
                const p = camera.projectionMatrix.elements;
                const distance = radius * (1 + Math.max(p[0]/Math.max(.1, .88-Math.abs(p[8])),
                                                        p[5]/Math.max(.1, .88-Math.abs(p[9]))));
                const towardCamera = camera.position.clone().sub(orbitCenter).normalize();
                camera.position.copy(orbitCenter).addScaledVector(towardCamera, Math.max(camera.near*3, distance));
                camera.lookAt(orbitCenter);
            }
            const angle = { left: -Math.PI/2, right: Math.PI/2, flank: Math.PI }[name];
            if (angle) orbit(angle, 0);
            host.dataset.pose = name;
            return;
        }
        if (name === "left" || name === "right" || name === "back" || name === "front") {
            const vector = name === "left" || name === "right"
                ? new THREE.Vector3(name === "left" ? -.19 : .19, 0, 0)
                : new THREE.Vector3(0, 0, name === "front" ? -.16 : .16);
            camera.position.add(vector.multiplyScalar(size).applyQuaternion(startRotation));
        } else if (name === "flank") {
            turnBehind();
        }
        camera.position.clamp(low, high);
        host.dataset.pose = name;
    }

    function dispose(asset) {
        asset?.traverse(child => {
            child.geometry?.dispose();
            const materials = Array.isArray(child.material) ? child.material : [child.material];
            for (const material of materials) {
                material?.map?.dispose();
                material?.dispose();
            }
        });
    }

    function showReference() {
        referenceView.hidden = true;
        const source = metadata?.scene_plan?.objects?.find(item => item.id === selectedObject?.id);
        const box = source?.bbox_uv;
        if (!photograph?.naturalWidth || !Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) return;
        const [w, h] = [photograph.naturalWidth, photograph.naturalHeight];
        const [x0,y0,x1,y1] = box.map((v,i) => THREE.MathUtils.clamp(v,0,1) * (i%2 ? h : w));
        if (x1 <= x0 || y1 <= y0) return;
        const pad = .045 * Math.max(x1-x0, y1-y0);
        const x = Math.max(0, x0-pad), y = Math.max(0, y0-pad);
        const width = Math.min(w,x1+pad)-x, height = Math.min(h,y1+pad)-y;
        const canvas = referenceView.querySelector("canvas");
        const scale = Math.min(280/width, 150/height);
        canvas.width = Math.max(1, Math.round(width*scale));
        canvas.height = Math.max(1, Math.round(height*scale));
        const context = canvas.getContext("2d");
        context.drawImage(photograph, x,y,width,height, 0,0,canvas.width,canvas.height);
        const point = source.handle_uv || source.point_uv;
        const repeated = selectedObject.instance_category && metadata.objects.some(
            other => other.id !== selectedObject.id && other.instance_category === selectedObject.instance_category);
        const marked = repeated && point?.length === 2 && point.every(Number.isFinite);
        if (marked) {
            const u = (point[0]*w-x)*canvas.width/width, v = (point[1]*h-y)*canvas.height/height;
            context.beginPath();
            context.arc(u, v, 4, 0, 2*Math.PI);
            context.strokeStyle = "#183b43";
            context.lineWidth = 3.5;
            context.stroke();
            context.strokeStyle = "#7fffe1";
            context.lineWidth = 1.7;
            context.stroke();
        }
        referenceView.querySelector("figcaption").textContent = marked
            ? (source.handle_uv ? "原照局部 · 圆圈标出选中的柄" : "原照局部 · 圆圈标出选中的物体") : "原照局部";
        referenceView.hidden = false;
    }

    function showObjects() {
        if (!metadata) return;
        const id = objectChoice.value;
        const objects = metadata.objects || [];
        const target = objects.find(item => item.id === id) ?? (metadata.scene_type === "object" && objects.length === 1 ? objects[0] : undefined);
        selectedObject = target;
        detailButton.hidden = !target?.bounds;
        showReference();
        orbitCenter = target ? new THREE.Vector3().fromArray(target.center) : undefined;
        model.traverse(node => {
            if (!node.isMesh) return;
            let owner = node;
            while (owner && !owner.userData.name?.startsWith("object ")) owner = owner.parent;
            node.visible = !id || owner?.userData.name === `object ${id}`;
        });
        root.querySelectorAll("[data-world-camera=front], [data-world-camera=back]").forEach(button => {
            button.hidden = Boolean(orbitCenter);
        });
        const captions = orbitCenter
            ? {left: "左侧", right: "右侧", flank: "背面"}
            : {left: "左移", right: "右移", flank: "侧后方"};
        for (const [poseName, caption] of Object.entries(captions)) {
            root.querySelector(`[data-world-camera=${poseName}]`).textContent = caption;
        }
        pose("source");
    }

    async function receive(event) {
        const {asset, status, reference} = event.detail;
        const url = asset?.url;
        const id = ++loadSequence;
        host.dataset.ready = "false";
        photograph = selectedObject = undefined;
        referenceView.hidden = detailButton.hidden = true;
        if (!url) {
            if (model) { scene.remove(model); dispose(model); }
            model = metadata = orbitCenter = undefined;
            objectPicker.hidden = true;
            keys.clear();
            renderer?.setClearColor(0x202834);
            host.style.removeProperty("width");
            host.style.removeProperty("aspect-ratio");
            redraw();
            delete host.dataset.source;
            message.textContent = status || "上传照片生成场景，或打开已有场景。";
            return;
        }
        message.textContent = "正在加载网格…";
        try {
            ensureRenderer();
            const result = await fetch(url);
            if (!result.ok) throw new Error("文件读取失败");
            const manager = new THREE.LoadingManager();
            manager.setURLModifier(path => {
                if (path.startsWith("blob:") || path.startsWith("data:")) return path;
                throw new Error("请导入纹理内嵌的 GLB");
            });
            const gltf = await new GLTFLoader(manager).parseAsync(await result.arrayBuffer(), "");
            if (id !== loadSequence) { dispose(gltf.scene); return; }
            const document = gltf.parser.json;
            const candidate = document.scenes?.[document.scene || 0]?.extras?.world;
            if (!candidate?.camera) {
                dispose(gltf.scene);
                throw new Error("GLB 缺少原视角信息");
            }
            if (model) { scene.remove(model); dispose(model); }
            model = gltf.scene;
            metadata = candidate;
            if (reference?.url) {
                const photo = new Image();
                photo.onload = () => {
                    if (id === loadSequence) { photograph = photo; showReference(); }
                };
                photo.src = reference.url;
            }
            const objects = metadata.objects || [];
            objectPicker.hidden = !objects.length || (objects.length === 1 && metadata.scene_type === "object");
            const ordered = [...objects].sort((a,b) => a.box_uv[0]+a.box_uv[2]-b.box_uv[0]-b.box_uv[2]);
            objectChoice.replaceChildren(new Option("全部物体", ""), ...ordered.map((item, i) =>
                new Option(`${i+1}. ${item.label}${item.inferred_pixels ? "（补全遮挡）" : ""}`, item.id)));
            renderer.setClearColor(metadata.scene_type === "outdoor" ? 0xa6bed0 : 0x202834);
            model.traverse(child => {
                if (child.isMesh && child.material?.name === "source photograph") {
                    const material = child.material;
                    child.material = new THREE.MeshBasicMaterial({ map: material.map, side: material.side });
                    material.dispose();
                } else if (child.isMesh && child.material?.name?.startsWith("inferred")) {
                    child.material.side = THREE.DoubleSide;
                }
            });
            scene.add(model);
            const r = metadata.camera.rotation;
            startRotation.setFromRotationMatrix(new THREE.Matrix4().set(
                ...r[0], 0, ...r[1], 0, ...r[2], 0, 0, 0, 0, 1
            ));
            size = Math.max(.15, metadata.scale_reference);
            low.fromArray(metadata.bounds[0]).addScalar(.02 * size).min(new THREE.Vector3());
            high.fromArray(metadata.bounds[1]).addScalar(-.02 * size).max(new THREE.Vector3());
            camera.fov = metadata.camera.fov_y;
            camera.near = size * .008;
            camera.far = size * 45;
            host.style.aspectRatio = metadata.camera.aspect;
            host.style.width = `min(100%, ${560*metadata.camera.aspect}px)`;
            host.dataset.source = url;
            host.dataset.ready = "true";
            showObjects();
            resize();
        } catch (error) {
            if (id === loadSequence) message.textContent = "场景加载失败 · " + error.message;
        }
    }

    observer = new ResizeObserver(resize);
    observer.observe(host);
    window.addEventListener("visual-demo-world", receive);
    objectChoice.addEventListener("change", showObjects);
    root.querySelectorAll("[data-world-camera]").forEach(button => {
        button.addEventListener("click", () => pose(button.dataset.worldCamera));
    });
}
