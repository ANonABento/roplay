/* The robot in 3-D, posed from live joint states, all on this laptop. The model (links, joints,
   decimated official meshes) is baked once on the Mac (scripts/console_model.py) and kept by the
   browser; the robot sends only joint angles (30 Hz while the view is on screen) and odometry.
   FK is the URDF's: joint origin (xyz, rpy = Euler 'ZYX'), then the joint's turn about its axis;
   <mimic> joints follow their leader (the gripper's finger linkage). Draws only when something moved. */
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { feed } from './feed'
import { selfBoxes } from './nav'
import { shellFaces, type GateBox, type GateFile, type KeepoutView } from './planview'

interface Joint { name: string; type: string; parent: string; child: string; xyz: number[]; rpy: number[]; axis: number[]; mimic?: { joint: string; mult: number; off: number } }
interface Model { robot: string; bin: string; links: { name: string; color: string; visuals: { mesh: number; xyz: number[]; rpy: number[] }[] }[]; joints: Joint[]; meshes: any[] }
interface Built { root: THREE.Group; joints: Record<string, Joint & { motion: THREE.Group; axisV: THREE.Vector3 }> }

const HOME_EYE = new THREE.Vector3(2.4, -1.9, 1.9), HOME_AT = new THREE.Vector3(0.15, 0, 0.85)

function build(m: Model, geoms: THREE.BufferGeometry[], matFor: (l: Model['links'][0]) => THREE.Material | null): Built {
  const links: Record<string, THREE.Group> = {}, joints: Built['joints'] = {}
  for (const l of m.links) {
    const g = new THREE.Group(); g.name = l.name; links[l.name] = g
    const mt = matFor(l)
    if (!mt) continue  // the ghost draws only what the start pose moves
    for (const v of l.visuals) {
      const mesh = new THREE.Mesh(geoms[v.mesh], mt)
      mesh.position.fromArray(v.xyz); mesh.rotation.set(v.rpy[0], v.rpy[1], v.rpy[2], 'ZYX'); g.add(mesh)
    }
  }
  const children = new Set<string>()
  for (const j of m.joints) {
    const o = new THREE.Group(); o.position.fromArray(j.xyz); o.rotation.set(j.rpy[0], j.rpy[1], j.rpy[2], 'ZYX')
    const mo = new THREE.Group(); o.add(mo); mo.add(links[j.child]); links[j.parent].add(o); children.add(j.child)
    joints[j.name] = { ...j, motion: mo, axisV: new THREE.Vector3().fromArray(j.axis).normalize() }
  }
  const root = new THREE.Group()
  for (const l of m.links) if (!children.has(l.name)) root.add(links[l.name])
  return { root, joints }
}
function pose(robot: Built, q: Record<string, number>) {
  const J = robot.joints
  const ang = (n: string): number => { const j = J[n]; if (!j) return 0; if (j.mimic) return j.mimic.mult * ang(j.mimic.joint) + j.mimic.off; return q[n] ?? 0 }
  for (const n in J) {
    const j = J[n]
    if (j.type === 'revolute' || j.type === 'continuous') j.motion.quaternion.setFromAxisAngle(j.axisV, ang(n))
    else if (j.type === 'prismatic') j.motion.position.copy(j.axisV).multiplyScalar(ang(n))
  }
}

export type ViewStatus = 'model' | 'failed' | 'wait' | 'stale' | null

export class RobotView {
  readonly renderer: THREE.WebGLRenderer
  readonly scene = new THREE.Scene()
  readonly cam = new THREE.PerspectiveCamera(40, 1, 0.05, 60)
  readonly world = new THREE.Group()   // odom frame
  readonly base = new THREE.Group()    // the robot's base_link in odom
  readonly controls: OrbitControls
  follow = true
  model: Model | null = null
  failed: string | null = null
  private live: Built | null = null
  private ghost: Built | null = null
  private ghostPose: Record<string, number> | null = null
  private ghostOn = false
  private target: Record<string, number> | null = null
  private cur: Record<string, number> | null = null
  private dirty = true
  private lastQ = 0
  private odomSeen = false
  private trailPos = new Float32Array(4000 * 3)
  private trailN = 0
  private trailGeo = new THREE.BufferGeometry()
  private host: HTMLElement | null = null
  private ro = new ResizeObserver(() => this.fit())
  private raf = 0
  private last = performance.now()
  private unsub: (() => void)[] = []

  constructor() {
    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true })
    r.setPixelRatio(Math.min(devicePixelRatio || 1, 2)); r.outputColorSpace = THREE.SRGBColorSpace
    r.domElement.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block;outline:none'
    this.scene.background = new THREE.Color('#f4f4f5')
    this.cam.up.set(0, 0, 1); this.cam.position.copy(HOME_EYE)
    this.controls = new OrbitControls(this.cam, r.domElement)
    this.controls.target.copy(HOME_AT); this.controls.enableDamping = false; this.controls.update()
    this.controls.addEventListener('change', () => { this.dirty = true })
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x9ca3af, 1.6))
    const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(2, -3, 5); this.scene.add(sun)
    const grid = new THREE.GridHelper(12, 48, 0xa1a1aa, 0xd4d4d8); grid.rotation.x = Math.PI / 2; this.scene.add(grid)
    this.scene.add(this.world); this.world.add(this.base)
    this.trailGeo.setAttribute('position', new THREE.BufferAttribute(this.trailPos, 3)); this.trailGeo.setDrawRange(0, 0)
    this.world.add(new THREE.Line(this.trailGeo, new THREE.LineBasicMaterial({ color: 0x3b4fd8 })))
  }

  /** Show the view in an element (one at a time); null takes it down and stops drawing. */
  mount(el: HTMLElement | null) {
    if (this.host) { this.ro.unobserve(this.host); this.renderer.domElement.remove() }
    this.host = el
    cancelAnimationFrame(this.raf); this.unsub.forEach(f => f()); this.unsub = []
    if (!el) return
    el.prepend(this.renderer.domElement); this.ro.observe(el); this.fit()
    this.unsub.push(feed.sub('names', () => { this.target = null; this.cur = null; this.onQ() }), feed.sub('q', () => this.onQ()), feed.sub('odom', () => this.onOdom()))
    this.onQ(); if (feed.odom) this.onOdom()
    this.dirty = true; this.last = performance.now(); this.raf = requestAnimationFrame(t => this.frame(t))
  }

  async load(name: string | null) {
    if (!name || this.model || this.failed) return
    try {
      const m: Model = await (await fetch('/static/' + name)).json()
      const bin = await (await fetch('/static/' + m.bin)).arrayBuffer()
      const geoms = m.meshes.map((me: any) => {
        const q = new Uint16Array(bin, me.pos[0], me.nv * 3), p = new Float32Array(me.nv * 3)
        for (let i = 0; i < me.nv * 3; i++) { const a = i % 3; p[i] = me.lo[a] + q[i] / 65535 * me.span[a] }
        const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(p, 3))
        g.setIndex(new THREE.BufferAttribute(me.idx32 ? new Uint32Array(bin, me.idx[0], me.nf * 3) : new Uint16Array(bin, me.idx[0], me.nf * 3), 1))
        g.computeVertexNormals(); return g
      })
      const mats: Record<string, THREE.Material> = {}
      const mat = (l: Model['links'][0]) => mats[l.color] || (mats[l.color] = new THREE.MeshStandardMaterial({ color: l.color, roughness: .55, metalness: .05 }))
      const gm = this.ghostMat
      this.model = m
      this.live = build(m, geoms, mat); this.base.add(this.live.root)
      // (the head too: a gesture's plan moves it; posed where the live one is, it sits inside it)
      this.ghost = build(m, geoms, l => /^(arm_|gripper_|head_)/.test(l.name) ? gm : null); this.base.add(this.ghost.root); this.ghost.root.visible = this.ghostOn
      this.target = null; this.cur = null; this.onQ()
      this.dirty = true
    } catch (e) { this.failed = String(e) }
  }

  private ghostMat = new THREE.MeshStandardMaterial({ color: 0x3b4fd8, transparent: true, opacity: .22, depthWrite: false })
  /** The ghost's colour: blue for the start pose / a rehearsal, another for a real run's replay. */
  setGhostColor(hex: number, opacity = .22) { this.ghostMat.color.setHex(hex); this.ghostMat.opacity = opacity; this.dirty = true }
  /** The start pose drawn as a ghost (while RESET drives there, or on Setup's pose view). */
  setGhostPose(j: Record<string, number> | null) { this.ghostPose = j; this.poseGhost() }
  setGhost(on: boolean) { this.ghostOn = on; if (this.ghost) this.ghost.root.visible = on; this.poseGhost() }
  get ghostShown() { return this.ghostOn }
  private poseGhost() { if (this.ghost && this.ghostOn) pose(this.ghost, { ...(this.cur || {}), ...(this.ghostPose || {}) }); this.dirty = true }

  status(): ViewStatus {
    if (this.failed) return 'failed'
    if (!this.live) return 'model'
    if (!this.target) return 'wait'
    return performance.now() - this.lastQ > 3000 ? 'stale' : null
  }

  /** The robot's own body for Navigation's LiDAR filter: each link's box in base_link, padded (the
   *  chassis is left out: the footprint covers it). Recomputed only when new joint states came in. */
  selfBoxes(pad: number): number[][] | null {
    if (!this.live || !feed.names || !feed.q) return null
    if (this.boxes && this.boxesAt === feed.qAt) return this.boxes
    if (!this.host || !this.cur) { this.cur = Object.fromEntries(feed.names.map((n, i) => [n, feed.q![i]])); pose(this.live, this.cur) }  // not drawn: no easing, take the latest
    this.base.updateMatrixWorld(true)
    const inv = new THREE.Matrix4().copy(this.base.matrixWorld).invert(), m = new THREE.Matrix4(), b = new THREE.Box3(), out: number[][] = []
    this.live.root.traverse(o => {
      const mesh = o as THREE.Mesh
      if (!mesh.isMesh || mesh.parent!.name === 'base_link' || /wheel/.test(mesh.parent!.name)) return
      if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox()
      b.copy(mesh.geometry.boundingBox!).applyMatrix4(m.multiplyMatrices(inv, mesh.matrixWorld))
      out.push([b.min.x - pad, b.min.y - pad, b.min.z - pad, b.max.x + pad, b.max.y + pad, b.max.z + pad])
    })
    this.boxes = out; this.boxesAt = feed.qAt
    return out
  }
  private boxes: number[][] | null = null
  private boxesAt = 0

  /** What the robot believed was in front of it (a table job run's scene), drawn in the floor frame (the
   *  scene file's: the floor under base_link, so the group sits FLOOR_TO_BASE_LINK below base_link) around
   *  the live robot: the table top, the bin, each item. null takes it away. */
  setScene(sc: RunScene | null, opts: SceneOpts = {}) {
    if (this.sceneGroup) {
      this.base.remove(this.sceneGroup)
      this.sceneGroup.traverse(o => { const m = o as THREE.Mesh & THREE.Sprite; m.geometry?.dispose?.(); if ((m as any).isSprite) { (m.material as THREE.SpriteMaterial).map?.dispose(); (m.material as THREE.Material).dispose() } })
    }
    this.sceneGroup = null; this.items = {}
    if (sc) { const b = buildScene(sc, opts); this.sceneGroup = b.group; this.items = b.items; b.group.position.z = -FLOOR_TO_BASE_LINK; this.base.add(this.sceneGroup) }
    this.dirty = true
  }
  private sceneGroup: THREE.Group | null = null

  /** What the rehearsal's gate checked the robot against besides the table, bin and items (pick_place's
   *  <run>.gate.json, the scene's floor frame like setScene): the eyes' obstacles as see-through boxes (those
   *  a refused rehearsal came too close to, `flagged`, in red), the unseen space it kept out of as a faint
   *  hatched volume (`unseenHit`: the rehearsal went in, drawn stronger). null takes it away. */
  setGate(g: GateFile | null, flagged: string[] = [], unseenHit = false) {
    for (const grp of [this.obstGroup, this.unseenGroup]) if (grp) { this.base.remove(grp); grp.traverse(o => { (o as THREE.Mesh).geometry?.dispose?.(); const m = (o as THREE.Mesh).material as THREE.Material & { map?: THREE.Texture } | undefined; if (m && m !== _hatch && m !== _hatchHot) { if ((o as THREE.Sprite).isSprite) m.map?.dispose(); m.dispose() } }) }
    this.obstGroup = this.unseenGroup = null
    if (g?.obstacles?.length) { this.obstGroup = buildObstacles(g.obstacles, new Set(flagged)); this.obstGroup.position.z = -FLOOR_TO_BASE_LINK; this.base.add(this.obstGroup) }
    if (g?.keepout?.boxes?.length) { this.unseenGroup = new THREE.Group(); this.unseenGroup.add(unseenShell(g.keepout, unseenHit)); this.unseenGroup.position.z = -FLOOR_TO_BASE_LINK; this.base.add(this.unseenGroup) }
    this.showGate(this.gateShow)
  }
  /** Which of the gate's geometry is drawn (the Plan view's toggles). */
  showGate(s: { obstacles: boolean; unseen: boolean }) {
    this.gateShow = s
    if (this.obstGroup) this.obstGroup.visible = s.obstacles
    if (this.unseenGroup) this.unseenGroup.visible = s.unseen
    this.dirty = true
  }
  private gateShow = { obstacles: true, unseen: true }
  private obstGroup: THREE.Group | null = null
  private unseenGroup: THREE.Group | null = null
  private items: Record<string, { obj: THREE.Object3D; pos: THREE.Vector3; quat: THREE.Quaternion }> = {}
  /** Move an item of the drawn scene (a replay: the picked item in the hand, then in the bin);
   *  p = [x, y, z, qw, qx, qy, qz] (its centre, in the scene's floor frame, as the twin logs it), null puts it
   *  back where the scene has it. */
  setItemPose(name: string, p: number[] | null) {
    const it = this.items[name]
    if (!it) return
    if (p) { it.obj.position.set(p[0], p[1], p[2]); it.obj.quaternion.set(p[4], p[5], p[6], p[3]) }
    else { it.obj.position.copy(it.pos); it.obj.quaternion.copy(it.quat) }
    this.dirty = true
  }

  /* ---- replay (no robot): the robot held at saved joints, point clouds, paths ------------------------ */
  /** Pose the robot at saved joints (replay: there is no feed). null: back to the feed's. */
  setStill(j: Record<string, number> | null) {
    if (!j) { this.target = null; this.cur = null; this.onQ(); this.dirty = true; return }
    this.target = { ...j }; this.cur = { ...j }; this.lastQ = performance.now()
    if (this.live) pose(this.live, this.cur)
    this.poseGhost(); this.dirty = true
  }
  private layers: Record<string, THREE.Object3D> = {}
  private setLayer(key: string, o: THREE.Object3D | null) {
    const old = this.layers[key]
    if (old) { this.base.remove(old); old.traverse(x => { (x as THREE.Mesh).geometry?.dispose?.(); ((x as THREE.Mesh).material as THREE.Material | undefined)?.dispose?.() }); delete this.layers[key] }
    if (o) { this.layers[key] = o; this.base.add(o) }
    this.dirty = true
  }
  /** A point cloud (xyz float32), in base_link, or in the scene's floor frame (floor: true). Coloured by
   *  height above the floor (blue low -> red high) unless a colour is given. null takes it away. */
  setCloud(key: string, pts: Float32Array | null, opts: { floor?: boolean; color?: number; size?: number } = {}) {
    if (!pts || !pts.length) { this.setLayer(key, null); return }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pts, 3))
    let mat: THREE.PointsMaterial
    if (opts.color == null) {
      const n = pts.length / 3, col = new Float32Array(n * 3), c = new THREE.Color(), off = opts.floor ? 0 : FLOOR_TO_BASE_LINK
      for (let i = 0; i < n; i++) { const h = Math.min(1, Math.max(0, (pts[i * 3 + 2] + off) / 1.8)); c.setHSL(0.66 * (1 - h), 0.85, 0.45); col.set([c.r, c.g, c.b], i * 3) }
      g.setAttribute('color', new THREE.BufferAttribute(col, 3))
      mat = new THREE.PointsMaterial({ size: opts.size ?? 3, sizeAttenuation: false, vertexColors: true })
    } else mat = new THREE.PointsMaterial({ size: opts.size ?? 2, sizeAttenuation: false, color: opts.color })
    const p = new THREE.Points(g, mat)
    if (opts.floor) p.position.z = -FLOOR_TO_BASE_LINK
    this.setLayer(key, p)
  }
  /** A path (points in base_link), e.g. the gripper's way through a run. null takes it away. */
  setPath(key: string, pts: number[][] | null, color = 0x3b4fd8) {
    if (!pts || pts.length < 2) { this.setLayer(key, null); return }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pts.flat(), 3))
    this.setLayer(key, new THREE.Line(g, new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true, opacity: .9 })))
  }
  /** Camera presets for checking frames: over the robot's shoulder at the table, straight down, from the side. */
  viewFrom(kind: 'work' | 'top' | 'side') {
    const at = new THREE.Vector3(0.7, 0, 0.75)
    const eye = kind === 'top' ? new THREE.Vector3(0.7, 0, 4.2) : kind === 'side' ? new THREE.Vector3(0.7, -3.2, 0.9) : new THREE.Vector3(-0.9, -0.9, 2.0)
    if (kind === 'top') eye.x -= 0.001  // straight down: a hair off, so 'up' (+z) stays defined
    this.cam.position.copy(eye).applyMatrix4(this.base.matrixWorld); this.controls.target.copy(at).applyMatrix4(this.base.matrixWorld)
    this.controls.update(); this.dirty = true
  }
  showLayer(key: string, on: boolean) { const o = this.layers[key]; if (o) { o.visible = on; this.dirty = true } }
  /** Where a link of the robot model is (base_link, m) at each of these joint sets: forward kinematics on
   *  the ghost model (the URDF's chain, as drawn), the ghost put back after. */
  linkPath(samples: Record<string, number>[], link: string): number[][] {
    const g = this.ghost
    if (!g) return []
    const obj = g.root.getObjectByName(link)
    if (!obj) return []
    const inv = new THREE.Matrix4(), v = new THREE.Vector3(), out: number[][] = []
    this.base.updateMatrixWorld(true); inv.copy(this.base.matrixWorld).invert()
    for (const s of samples) {
      pose(g, { ...(this.cur || {}), ...s }); g.root.updateMatrixWorld(true)
      v.setFromMatrixPosition(obj.matrixWorld).applyMatrix4(inv); out.push([v.x, v.y, v.z])
    }
    this.poseGhost()
    return out
  }

  /* ---- console v3's hooks (additive: v2 never calls them) ----------------------------------------------- */
  /** Called each drawn frame (tab visible) before the render: v3's layers follow the live robot here. */
  onFrame: ((dt: number) => void) | null = null
  /** Draw again on the next frame (a layer changed). */
  markDirty() { this.dirty = true }
  /** A layer of v3's in base_link (added, replaced or, with null, removed and disposed). */
  addLayer(key: string, o: THREE.Object3D | null) { this.setLayer(key, o) }
  /** A link of the live robot as drawn, in base_link (FK of the eased joints), or null before the model. */
  linkInBase(name: string, out = new THREE.Matrix4()): THREE.Matrix4 | null {
    const obj = this.live?.root.getObjectByName(name)
    if (!obj) return null
    this.base.updateMatrixWorld(true)
    return out.copy(this.base.matrixWorld).invert().multiply(obj.matrixWorld)
  }
  /** Show or hide the live robot (v3's layer toggle). */
  setRobotVisible(on: boolean) { if (this.live) this.live.root.visible = on; this.dirty = true }
  /** Dark or light surroundings (v3 is dark). */
  theme(dark: boolean) {
    this.scene.background = new THREE.Color(dark ? '#0d0f13' : '#f4f4f5')
    this.scene.traverse(o => {
      const g = o as THREE.GridHelper
      if ((g as any).isGridHelper || g.type === 'GridHelper') {
        const m = g.material as THREE.LineBasicMaterial; m.vertexColors = false; m.color.set(dark ? '#262b33' : '#d4d4d8'); m.needsUpdate = true
      }
    })
    this.dirty = true
  }

  home() {
    this.cam.position.copy(HOME_EYE).add(this.base.position); this.controls.target.copy(HOME_AT).add(this.base.position)
    this.controls.update(); this.dirty = true
  }

  /* ---- solo: a page that poses the robot itself (the Library's skill bench replays twin runs) ---------- */
  private soloKeys: Set<string> | null = null
  private soloLiveOn = false
  get soloLive() { return this.soloLiveOn }
  /** Draw only the robot and these layers, and leave the feed's joints alone (the page poses the robot with
   *  setStill); null: back to normal (the live joints, every layer as its owner set it). Other pages' layers are
   *  not touched: they are only left out of the picture while solo. `live`: solo, but the robot follows the live
   *  joint feed (the skill bench while a gesture plays on the robot: the real arm, the plan as the ghost). */
  solo(keys: string[] | null, live = false) {
    this.soloKeys = keys ? new Set(keys) : null
    const was = this.soloLiveOn
    this.soloLiveOn = !!keys && live
    if (!keys || (this.soloLiveOn && !was)) { this.target = null; this.cur = null; this.onQ() }
    this.dirty = true
  }
  get soloOn() { return this.soloKeys !== null }
  /** Hide, for one render, what solo leaves out; returns what to show again. */
  private hideForSolo(): THREE.Object3D[] {
    const keep = new Set<THREE.Object3D>([this.base])
    if (this.live) keep.add(this.live.root)
    for (const k of this.soloKeys || []) if (this.layers[k]) keep.add(this.layers[k])
    const hidden: THREE.Object3D[] = []
    for (const o of [...this.base.children, ...this.world.children]) if (!keep.has(o) && o.visible) { o.visible = false; hidden.push(o) }
    return hidden
  }

  private onQ() {
    if (this.soloKeys && !this.soloLiveOn) return
    if (!feed.names || !feed.q || !this.live) return
    this.lastQ = feed.qAt
    const names = feed.names, q = feed.q
    this.target = Object.fromEntries(names.map((n, i) => [n, q[i]]))
    if (!this.cur) { this.cur = { ...this.target }; pose(this.live, this.cur) }
    this.dirty = true
  }
  private onOdom() {  // odom's pose in base_link -> base_link's pose in odom (the inverse)
    const m = feed.odom!
    const R = new THREE.Quaternion(m.q[0], m.q[1], m.q[2], m.q[3]).invert(), t = new THREE.Vector3().fromArray(m.p).applyQuaternion(R).negate()
    const moved = this.base.position.distanceTo(t), was = this.base.position.clone()
    this.base.quaternion.copy(R); this.base.position.copy(t)
    if (!this.odomSeen || moved > 0.005) {
      const max = this.trailPos.length / 3
      if (this.trailN < max) { this.trailPos.set([t.x, t.y, 0.002], this.trailN * 3); this.trailN++ }
      else { this.trailPos.copyWithin(0, 3); this.trailPos.set([t.x, t.y, 0.002], (max - 1) * 3) }
      this.trailGeo.attributes.position.needsUpdate = true; this.trailGeo.setDrawRange(0, this.trailN)
      if (this.follow && this.odomSeen) { const d = t.clone().sub(was); this.cam.position.add(d); this.controls.target.add(d) }
      this.odomSeen = true; this.dirty = true
    }
  }
  private fit() {
    const h = this.host
    if (!h) return
    const w = h.clientWidth, hh = h.clientHeight
    if (!w || !hh) return
    this.renderer.setSize(w, hh, false); this.cam.aspect = w / hh; this.cam.updateProjectionMatrix(); this.dirty = true
  }
  private frame(t: number) {
    this.raf = requestAnimationFrame(x => this.frame(x))
    const dt = Math.min(0.1, (t - this.last) / 1000); this.last = t
    if (document.visibilityState !== 'visible') return
    if (this.target && this.cur && this.live) {  // ease toward the latest 30 Hz sample
      const a = 1 - Math.exp(-dt / 0.04)
      let moving = false
      for (const n in this.target) { const d = this.target[n] - this.cur[n]; if (Math.abs(d) > 1e-5) { this.cur[n] += d * a; moving = true } }
      if (moving) { pose(this.live, this.cur); this.poseGhost(); this.dirty = true }
    }
    if (this.onFrame) this.onFrame(dt)
    if (this.dirty) {
      const hidden = this.soloKeys ? this.hideForSolo() : []
      this.renderer.render(this.scene, this.cam); this.dirty = false
      for (const o of hidden) o.visible = true
    }
  }
}

/** One renderer for the page (WebGL contexts are scarce): Operate's 3D pane and Setup share it. */
export const robotView = new RobotView()
selfBoxes.fn = pad => robotView.selfBoxes(pad)  // (nav.ts filters the robot's own points with it)

/* ---- a table job's scene (configs: table near_x/height/depth/length/y; bin x/y/z/size/yaw; items
   with shape box | cylinder | sphere, dims, x/y/yaw, rgba). Metres, the floor under base_link: +x ahead, +z up. */
export interface RunItem { name: string; kind?: string; shape?: string; dims: number[]; x: number; y: number; yaw?: number; rgba?: number[] }
export interface RunScene { table?: { near_x: number; height: number; depth: number; length: number; y: number }; bin?: { x: number; y: number; z?: number; size: number[]; yaw?: number }; items?: RunItem[]; obstacles?: GateBox[] }
/** chosen: the item the run is about (drawn solid orange, the rest see-through); labels: each item's name above it. */
export interface SceneOpts { chosen?: string | null; labels?: boolean }

function label(text: string, hot: boolean): THREE.Sprite {
  const c = document.createElement('canvas'), x = c.getContext('2d')!, px = 28
  x.font = `600 ${px}px ui-monospace, Menlo, monospace`
  const w = Math.ceil(x.measureText(text).width) + 16
  c.width = w; c.height = px + 12
  x.font = `600 ${px}px ui-monospace, Menlo, monospace`
  x.fillStyle = hot ? 'rgba(234,88,12,.92)' : 'rgba(24,24,27,.72)'; x.fillRect(0, 0, w, c.height)
  x.fillStyle = '#fff'; x.textBaseline = 'middle'; x.fillText(text, 8, c.height / 2 + 1)
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }))
  const h = 0.032; s.scale.set(h * w / c.height, h, 1); s.renderOrder = 10
  return s
}

/** A scene file's frame is the floor under base_link (sim/tabletop.py); the robot here is drawn in
 *  base_link, which sits this high above the floor in the twin (g2.xml: base_link z). Without it the
 *  table and items were drawn 4 cm too high, so a 4 cm clearance looked like contact. */
const FLOOR_TO_BASE_LINK = 0.040822

function buildScene(sc: RunScene, opts: SceneOpts = {}): { group: THREE.Group; items: Record<string, { obj: THREE.Object3D; pos: THREE.Vector3; quat: THREE.Quaternion }> } {
  const g = new THREE.Group(), T = sc.table, items: Record<string, { obj: THREE.Object3D; pos: THREE.Vector3; quat: THREE.Quaternion }> = {}
  const top = T ? T.height : 0
  if (T) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(T.depth, T.length, 0.02), new THREE.MeshStandardMaterial({ color: 0xc8b89a, transparent: true, opacity: .55, depthWrite: false }))
    m.position.set(T.near_x + T.depth / 2, T.y, top - 0.01); g.add(m)
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: 0x8a7a5c }))
    e.position.copy(m.position); g.add(e)
  }
  if (sc.bin) {
    const b = sc.bin, [sx, sy, h] = b.size, geo = new THREE.BoxGeometry(sx, sy, h)
    const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0x3b4fd8, transparent: true, opacity: .12, depthWrite: false }))
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: 0x3b4fd8 }))
    for (const o of [m, e]) { o.position.set(b.x, b.y, (b.z ?? top) + h / 2); o.rotation.z = b.yaw || 0; g.add(o) }
  }
  for (const it of sc.items || []) {
    const shape = it.shape || 'box', d = it.dims || [0.05, 0.05, 0.05]
    let geo: THREE.BufferGeometry, h: number
    if (shape === 'cylinder') { geo = new THREE.CylinderGeometry(d[0], d[0], d[1], 24); geo.rotateX(Math.PI / 2); h = d[1] }
    else if (shape === 'sphere') { geo = new THREE.SphereGeometry(d[0], 20, 14); h = 2 * d[0] }
    else { geo = new THREE.BoxGeometry(d[0], d[1] ?? d[0], d[2] ?? d[0]); h = d[2] ?? d[0] }
    const hot = opts.chosen === it.name, see = opts.chosen != null && !hot
    const c = hot ? new THREE.Color(0xf97316) : it.rgba ? new THREE.Color(it.rgba[0], it.rgba[1], it.rgba[2]) : new THREE.Color(0x71717a)
    const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: c, roughness: .6, transparent: see, opacity: see ? .45 : 1, depthWrite: !see }))
    m.position.set(it.x, it.y, top + h / 2); m.rotation.z = it.yaw || 0; g.add(m)
    if (opts.chosen != null) { const e = new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: hot ? 0xc2410c : 0x52525b })); m.add(e) }
    if (opts.labels) { const s = label(it.name, hot); s.position.set(0, 0, h / 2 + 0.03); m.add(s) }
    items[it.name] = { obj: m, pos: m.position.clone(), quat: m.quaternion.clone() }
  }
  return { group: g, items }
}

/* ---- what the rehearsal's gate checked against (setGate) ---------------------------------------------- */
/** The eyes' obstacles (walls, a pillar, things on the floor, the table the twin's rectangle left out): the
 *  twin's colour, see-through, with edges; a flagged one (a refused rehearsal came too close) red, named. */
function buildObstacles(boxes: GateBox[], flagged: Set<string>): THREE.Group {
  const g = new THREE.Group()
  const mat = new THREE.MeshStandardMaterial({ color: 0x9e5c4c, transparent: true, opacity: .28, depthWrite: false })
  const hot = new THREE.MeshStandardMaterial({ color: 0xdc2626, transparent: true, opacity: .5, depthWrite: false })
  const line = new THREE.LineBasicMaterial({ color: 0x7c3f33 }), hotLine = new THREE.LineBasicMaterial({ color: 0xb91c1c })
  for (const b of boxes) {
    const h = flagged.has(b.name), geo = new THREE.BoxGeometry(b.size[0], b.size[1], b.size[2])
    const m = new THREE.Mesh(geo, h ? hot : mat); m.position.set(b.x, b.y, b.z); m.renderOrder = 1; g.add(m)
    m.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), h ? hotLine : line))
    if (h) { const s = label(b.name, true); s.position.set(0, 0, b.size[2] / 2 + 0.03); m.add(s) }
  }
  return g
}

const HATCH_M = 0.05  // m: the hatching's period on the unseen space's surface
function hatchTex(): THREE.CanvasTexture {
  const c = document.createElement('canvas'); c.width = c.height = 32
  const x = c.getContext('2d')!
  x.fillStyle = 'rgba(255,255,255,.18)'; x.fillRect(0, 0, 32, 32)  // the faint fill (tinted by the material)
  x.strokeStyle = 'rgba(255,255,255,.9)'; x.lineWidth = 4
  for (const o of [-32, 0, 32]) { x.beginPath(); x.moveTo(o, 32); x.lineTo(o + 32, 0); x.stroke() }
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace
  return t
}
let _hatch: THREE.MeshBasicMaterial | null = null, _hatchHot: THREE.MeshBasicMaterial | null = null
const hatchMat = (): THREE.MeshBasicMaterial => _hatch || (_hatch = new THREE.MeshBasicMaterial({ color: 0x7c3aed, map: hatchTex(), transparent: true, opacity: .32, depthWrite: false, side: THREE.DoubleSide }))
const hatchHotMat = (): THREE.MeshBasicMaterial => _hatchHot || (_hatchHot = new THREE.MeshBasicMaterial({ color: 0xdc2626, map: hatchTex(), transparent: true, opacity: .45, depthWrite: false, side: THREE.DoubleSide }))

/** The unseen space's outer surface: the grid's cells (from its boxes), each face between an unseen cell and
 *  a seen one (or the grid's edge), merged into rectangles per layer (greedy meshing), hatched. One mesh. */
/** A run's scene (table, bin, items) as its own group, in base_link like setScene's: for a page that draws it in its
 *  own layer (Runs' replay, where solo leaves setScene's group out). */
export function sceneLayer(sc: RunScene): THREE.Group {
  const g = buildScene(sc).group; g.position.z = -FLOOR_TO_BASE_LINK; return g
}

export function unseenShell(k: KeepoutView, hot = false): THREE.Mesh {
  const geo = shellGeometry(k)
  const m = new THREE.Mesh(geo, hot ? hatchHotMat() : hatchMat()); m.renderOrder = 0
  return m
}
function shellGeometry(k: KeepoutView): THREE.BufferGeometry {
  const { pos, uv, idx } = shellFaces(k, HATCH_M)
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2))
  g.setIndex(pos.length / 3 > 65535 ? new THREE.Uint32BufferAttribute(idx, 1) : new THREE.Uint16BufferAttribute(idx, 1))
  return g
}
