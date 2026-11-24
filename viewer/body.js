// A human body on Birdseye's 24 joints (display only). Microsoft Rocketbox avatar (MIT), see models/README.md.
// Shoulders, elbows, wrists, hips, knees and neck are put exactly on the predicted joints (the skin stretches a little);
// limb twist, hands, face and clothes are the avatar's; the head looks at the shuttle; ankles are lowered to stand on the floor.
window.BirdseyeBody = (() => {
  "use strict";
  const T3 = THREE, v3 = (x, y, z) => new T3.Vector3(x, y, z);
  const wp = (o) => o.getWorldPosition(v3()), wq = (o) => o.getWorldQuaternion(new T3.Quaternion());
  const UP = v3(0, 1, 0);
  let buf = null, skinImg = null, headTex = null;
  const texCache = {}, pool = [];

  const img = (u) => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = u; });
  async function assets() {
    if (buf) return;
    const [b, s, h] = await Promise.all([fetch("models/player.fbx").then((r) => { if (!r.ok) throw r.status; return r.arrayBuffer(); }),
      img("models/player_body.jpg"), img("models/player_head.jpg")]);
    skinImg = s; headTex = new T3.Texture(h); headTex.needsUpdate = true; headTex.anisotropy = 4; buf = b;
  }
  // the avatar's blue shirt recoloured to the team colour, keeping its shading
  function shirt(color) {
    if (texCache[color]) return texCache[color];
    const c = document.createElement("canvas"); c.width = skinImg.width; c.height = skinImg.height;
    const g = c.getContext("2d"); g.drawImage(skinImg, 0, 0);
    const d = g.getImageData(0, 0, c.width, c.height), p = d.data, R = color >> 16, G = (color >> 8) & 255, B = color & 255;
    for (let i = 0; i < p.length; i += 4) {
      const r = p[i], gg = p[i + 1], b = p[i + 2];
      if (b > r + 18 && b > gg + 10) { const k = Math.min(1.5, 0.35 + (b / 255) * 1.7); p[i] = Math.min(255, R * k); p[i + 1] = Math.min(255, G * k); p[i + 2] = Math.min(255, B * k); }
    }
    g.putImageData(d, 0, 0);
    const t = new T3.CanvasTexture(c); t.anisotropy = 4; return (texCache[color] = t);
  }

  function rotWorld(o, dq) { const q = dq.clone().multiply(wq(o)); o.quaternion.copy(wq(o.parent).invert().multiply(q)); o.updateMatrixWorld(true); }
  function basis(x, up) {
    const y = up.clone().normalize(), z = x.clone().cross(y).normalize(), xx = y.clone().cross(z).normalize();
    return new T3.Quaternion().setFromRotationMatrix(new T3.Matrix4().makeBasis(xx, y, z));
  }
  function align(o, child, dir) { if (o && child && dir.lengthSq() > 1e-8) rotWorld(o, new T3.Quaternion().setFromUnitVectors(wp(child).sub(wp(o)).normalize(), dir.clone().normalize())); }
  function place(o, p) { o.position.copy(o.parent.worldToLocal(p.clone())); o.updateMatrixWorld(true); }

  class Body {
    constructor() {
      const warn = console.warn; console.warn = () => {};  // the file names its original .tga textures; ours are set below
      const root = new T3.FBXLoader().parse(buf, "models/"); console.warn = warn;
      const extra = []; root.traverse((o) => { if (o.isLight) extra.push(o); }); extra.forEach((o) => o.parent.remove(o));  // the file's own ambient light
      this.root = root; this.B = {}; this.mats = [];
      root.traverse((o) => {
        if (o.isBone) { const n = o.name.replace(/^Bip0?1_?/, ""); if (!(n in this.B)) this.B[n] = o; }
        if (o.isMesh) {
          o.frustumCulled = false; o.castShadow = true;
          const fix = (m) => { const k = new T3.MeshStandardMaterial({ map: /head/i.test(m.name) ? headTex : null, roughness: 0.85, metalness: 0, skinning: true }); k.userData.head = /head/i.test(m.name); this.mats.push(k); return k; };
          o.material = Array.isArray(o.material) ? o.material.map(fix) : fix(o.material);
        }
      });
      root.updateMatrixWorld(true);
      this.s0 = root.scale.clone(); this.p0 = root.position.clone();
      this.bind = []; root.traverse((o) => { if (o.isBone) this.bind.push([o, o.quaternion.clone(), o.position.clone()]); });
      const B = this.B, len = (a, b) => wp(a).distanceTo(wp(b));
      this.rig = len(B.L_Thigh, B.L_Calf) + len(B.L_Calf, B.L_Foot);
      this.F0 = basis(wp(B.L_UpperArm).sub(wp(B.R_UpperArm)), UP); this.H0 = wq(B.Head);
      for (const k of ["Pelvis", "Spine", "Neck", "Head", "L_Thigh", "L_Calf", "L_Foot", "L_UpperArm", "L_Forearm", "L_Hand", "R_Thigh", "R_UpperArm"]) if (!B[k]) throw "bone " + k;
      this.chest = B.Spine1 || B.Spine;
    }
    // color: team colour; joints: the player's frames (arrays of 72), for the body size and floor height
    fit(color, joints) {
      for (const m of this.mats) if (!m.userData.head) { m.map = shirt(color); m.needsUpdate = true; }
      const P = (f, j) => v3(f[3 * j], f[3 * j + 2], -f[3 * j + 1]);
      const fs = joints.filter(Boolean), legs = fs.map((f) => P(f, 1).distanceTo(P(f, 4)) + P(f, 4).distanceTo(P(f, 7))).sort((a, b) => a - b);
      const an = fs.map((f) => Math.min(f[3 * 7 + 2], f[3 * 8 + 2])).sort((a, b) => a - b);
      this.scale = (legs[legs.length >> 1] || 0.8) / this.rig;
      this.drop = Math.max(0, (an[Math.floor(an.length * 0.3)] || 0.09) - 0.085);
    }
    // J: 24 joints in scene space; look: where the head looks (or null); grip: {dir, right} racket direction and hand
    pose(J, look, grip) {
      const B = this.B, sub = (a, b) => J[a].clone().sub(J[b]);
      for (const [o, q, p] of this.bind) { o.quaternion.copy(q); o.position.copy(p); }
      this.root.scale.copy(this.s0).multiplyScalar(this.scale); this.root.position.copy(this.p0); this.root.updateMatrixWorld(true);
      rotWorld(B.Pelvis, basis(sub(1, 2), sub(6, 0)).multiply(basis(wp(B.L_Thigh).sub(wp(B.R_Thigh)), wp(B.Spine2 || this.chest).sub(wp(B.Pelvis))).invert()));
      this.root.position.add(J[1].clone().add(J[2]).sub(wp(B.L_Thigh)).sub(wp(B.R_Thigh)).multiplyScalar(0.5)); this.root.updateMatrixWorld(true);
      rotWorld(this.chest, basis(sub(16, 17), sub(12, 3)).multiply(basis(wp(B.L_UpperArm).sub(wp(B.R_UpperArm)), wp(B.Neck).sub(wp(this.chest))).invert()));
      const dn = J[12].clone().sub(wp(B.Neck)); place(this.chest, wp(this.chest).addScaledVector(dn, 0.5)); place(B.Neck, J[12]);
      const an = { L: J[7].clone(), R: J[8].clone() };
      for (const s of ["L", "R"]) an[s].y = Math.max(0.08, an[s].y - this.drop);
      for (const [s, h, k, f, a] of [["L", 1, 4, 10, 7], ["R", 2, 5, 11, 8]]) {
        place(B[s + "_Thigh"], J[h]); align(B[s + "_Thigh"], B[s + "_Calf"], sub(k, h)); place(B[s + "_Calf"], J[k]);
        align(B[s + "_Calf"], B[s + "_Foot"], an[s].clone().sub(J[k])); place(B[s + "_Foot"], an[s]);
        const d = sub(f, a), flat = Math.hypot(d.x, d.z), air = an[s].y - 0.085; d.y = -0.42 * flat - Math.min(0.5, 2 * air) * flat;
        if (B[s + "_Toe0"]) align(B[s + "_Foot"], B[s + "_Toe0"], d);
      }
      align(B.Neck, B.Head, sub(15, 12));  // before the arms: they hang off the neck in this skeleton
      for (const [s, sh, e, w] of [["L", 16, 18, 20], ["R", 17, 19, 21]]) {
        place(B[s + "_UpperArm"], J[sh]); align(B[s + "_UpperArm"], B[s + "_Forearm"], sub(e, sh)); place(B[s + "_Forearm"], J[e]);
        align(B[s + "_Forearm"], B[s + "_Hand"], sub(w, e)); place(B[s + "_Hand"], J[w]);
      }
      // the head: level, towards the shuttle, at most 70 degrees from the chest
      const cz = v3(0, 0, 1).applyQuaternion(basis(sub(16, 17), UP)), cy = Math.atan2(cz.x, cz.z); let yaw = 0, pit = 0;
      if (look) {
        const l = look.clone().sub(wp(B.Head)).normalize(); yaw = Math.atan2(l.x, l.z) - cy; yaw = Math.atan2(Math.sin(yaw), Math.cos(yaw));
        yaw = Math.abs(yaw) > 2.4 ? 0 : Math.max(-1.22, Math.min(1.22, yaw)); pit = Math.max(-0.5, Math.min(0.75, Math.asin(Math.max(-1, Math.min(1, l.y)))));
      }
      const z = v3(Math.sin(cy + yaw) * Math.cos(pit), Math.sin(pit), Math.cos(cy + yaw) * Math.cos(pit)), x = UP.clone().cross(z).normalize(), y = z.clone().cross(x);
      const F = new T3.Quaternion().setFromRotationMatrix(new T3.Matrix4().makeBasis(x, y, z));
      B.Head.quaternion.copy(wq(B.Head.parent).invert().multiply(F.multiply(this.F0.clone().invert()).multiply(this.H0))); B.Head.updateMatrixWorld(true);
      // the racket hand: palm towards the handle, fingers closed
      if (grip) {
        const s = grip.right ? "R" : "L", H = B[s + "_Hand"], fore = wp(H).sub(wp(B[s + "_Forearm"])).normalize();
        align(H, B[s + "_Finger2"], fore.add(grip.dir).normalize());
        for (const f of ["1", "2", "3", "4"]) for (const k of ["", "1", "2"]) { const b = B[s + "_Finger" + f + k]; if (b) b.rotateZ(-1.0); }
      }
      this.root.updateMatrixWorld(true);
    }
  }
  return {
    ready: assets,
    get(color, joints) { const b = pool.pop() || new Body(); b.fit(color, joints); return b; },
    free(b) { if (b.root.parent) b.root.parent.remove(b.root); pool.push(b); },
  };
})();
