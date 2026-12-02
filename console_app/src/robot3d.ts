/* The robot in 3-D, posed from live joint states, all on this laptop. The model (links, joints,
   decimated official meshes) is baked once on the Mac (scripts/console_model.py) and kept by the
   browser; the robot sends only joint angles (30 Hz while the view is on screen) and odometry.
   FK is the URDF's: joint origin (xyz, rpy = Euler 'ZYX'), then the joint's turn about its axis;
   <mimic> joints follow their leader (the gripper's finger linkage). Draws only when something moved. */
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { feed } from './feed'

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
      const gm = new THREE.MeshStandardMaterial({ color: 0x3b4fd8, transparent: true, opacity: .22, depthWrite: false })
      this.model = m
      this.live = build(m, geoms, mat); this.base.add(this.live.root)
      this.ghost = build(m, geoms, l => /^(arm_|gripper_)/.test(l.name) ? gm : null); this.base.add(this.ghost.root); this.ghost.root.visible = this.ghostOn
      this.target = null; this.cur = null; this.onQ()
      this.dirty = true
    } catch (e) { this.failed = String(e) }
  }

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

  /** What the robot believed was in front of it (a table job run's scene), drawn in base_link around
   *  the live robot: the table top, the bin, each item. null takes it away. */
  setScene(sc: RunScene | null) {
    if (this.sceneGroup) { this.base.remove(this.sceneGroup); this.sceneGroup.traverse(o => { const m = o as THREE.Mesh; m.geometry?.dispose?.() }) }
    this.sceneGroup = null
    if (sc) { this.sceneGroup = buildScene(sc); this.base.add(this.sceneGroup) }
    this.dirty = true
  }
  private sceneGroup: THREE.Group | null = null

  home() {
    this.cam.position.copy(HOME_EYE).add(this.base.position); this.controls.target.copy(HOME_AT).add(this.base.position)
    this.controls.update(); this.dirty = true
  }

  private onQ() {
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
    if (this.dirty) { this.renderer.render(this.scene, this.cam); this.dirty = false }
  }
}

/** One renderer for the page (WebGL contexts are scarce): Operate's 3D pane and Setup share it. */
export const robotView = new RobotView()

/* ---- a table job's scene (configs: table near_x/height/depth/length/y; bin x/y/z/size/yaw; items
   with shape box | cylinder | sphere, dims, x/y/yaw, rgba). Metres, base_link: +x ahead, +z up. */
export interface RunItem { name: string; kind?: string; shape?: string; dims: number[]; x: number; y: number; yaw?: number; rgba?: number[] }
export interface RunScene { table?: { near_x: number; height: number; depth: number; length: number; y: number }; bin?: { x: number; y: number; z?: number; size: number[]; yaw?: number }; items?: RunItem[] }

function buildScene(sc: RunScene): THREE.Group {
  const g = new THREE.Group(), T = sc.table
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
    const c = it.rgba ? new THREE.Color(it.rgba[0], it.rgba[1], it.rgba[2]) : new THREE.Color(0x71717a)
    const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: c, roughness: .6 }))
    m.position.set(it.x, it.y, top + h / 2); m.rotation.z = it.yaw || 0; g.add(m)
  }
  return g
}
