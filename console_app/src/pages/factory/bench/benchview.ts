/* The skill viewer in the console's one 3-D view (lib/robot3d.ts robotView, the renderer Operate's world and Setup use):
   while the viewer is open the view is solo (only the robot and the viewer's layer are drawn; the live joints are left
   alone) and the robot is posed from a twin run's frames or a saved tape's. The layer holds the run's scene as the twin
   had it (its bodies and geoms, the items moving), and the person's boxes: picked and dragged on the floor plane.
   Frames are the twin's floor frame; the robot is drawn in base_link, so the layer sits at minus the twin's base. */
import * as THREE from 'three'
import { robotView } from '../../../lib/robot3d'
import type { Body, Frames, Geom, Obstacle, SceneMsg } from './api'
import { frameAt, lerpRow } from './logic'

export const LAYER = 'bench'
const HOT = 0xdc2626            // a body or box the outcome names (the pair a clearance / refusal is about)
const BOX = 0xf59e0b            // the person's boxes
const PICKED = 0x38bdf8         // the box picked in the list or the view (its fields are shown)
const STATIC_OPACITY = 0.55     // the scene's fixed bodies (table, bin, the eyes' boxes): see-through, the arm behind shows
const BOX_OPACITY = 0.35
const PICK_TOLERANCE_PX = 4
const GHOST = 0x38bdf8, GHOST_OPACITY = 0.3  // the twin's plan while the real robot plays it
const GHOST_BACK = 0x3b4fd8                  // the ghost's usual colour (robot3d's: the start pose / a rehearsal)
const HOME_EYE = new THREE.Vector3(2.3, -1.9, 1.75), HOME_AT = new THREE.Vector3(0.45, 0, 0.95)  // m, base_link

function geomMesh(g: Geom, mat: THREE.Material): THREE.Object3D {
  const s = g.size
  let geo: THREE.BufferGeometry
  if (g.type === 'box') geo = new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2])
  else if (g.type === 'sphere') geo = new THREE.SphereGeometry(s[0], 20, 14)
  else if (g.type === 'capsule') { geo = new THREE.CapsuleGeometry(s[0], 2 * s[1], 6, 16); geo.rotateX(Math.PI / 2) }
  else { geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 24); geo.rotateX(Math.PI / 2) }  // MuJoCo's cylinder is along z
  const m = new THREE.Mesh(geo, mat)
  m.position.fromArray(g.pos); m.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0])
  m.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo, 30), new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.25 })))
  return m
}

const setPose = (o: THREE.Object3D, p: number[]) => { o.position.set(p[0], p[1], p[2]); o.quaternion.set(p[4], p[5], p[6], p[3]) }

export class BenchView {
  readonly group = new THREE.Group()
  private sceneG = new THREE.Group()
  private boxG = new THREE.Group()
  private movable: THREE.Object3D[] = []
  private boxes: Record<string, THREE.Mesh> = {}
  names: string[] = []
  private host: HTMLElement | null = null
  private drag: { name: string; plane: THREE.Plane; off: THREE.Vector3 } | null = null
  /** Called while a box is dragged (done: the button came up), with its new centre (floor frame, m). */
  onDrag: ((name: string, x: number, y: number, done: boolean) => void) | null = null
  /** Called when a box is pressed in the view (it becomes the picked one). */
  onPick: ((name: string) => void) | null = null

  constructor() { this.group.add(this.sceneG, this.boxG) }

  /** Take the view: solo, the bench's layer in it, dark like the world. */
  open(host: HTMLElement) {
    this.host = host
    robotView.mount(host); robotView.theme(true); robotView.addLayer(LAYER, this.group); robotView.solo([LAYER])
    host.addEventListener('pointerdown', this.down, true)
    addEventListener('pointermove', this.move); addEventListener('pointerup', this.up)
  }
  /** Give it back: the live joints, every page's layers as they were. */
  close() {
    this.host?.removeEventListener('pointerdown', this.down, true)
    removeEventListener('pointermove', this.move); removeEventListener('pointerup', this.up)
    this.live(false)
    robotView.solo(null); robotView.addLayer(LAYER, null); robotView.mount(null); this.host = null
    this.group.clear(); this.sceneG = new THREE.Group(); this.boxG = new THREE.Group(); this.group.add(this.sceneG, this.boxG)
    this.boxes = {}; this.movable = []
  }

  /** The run's scene (null: none yet), the bodies named in `hot` drawn red. */
  setScene(sc: SceneMsg | null, hot: string[] = []) {
    this.sceneG.clear(); this.movable = []
    if (!sc) { robotView.markDirty(); return }
    this.names = sc.names
    this.group.position.set(-sc.base[0], -sc.base[1], -sc.base[2])
    for (const b of sc.bodies) {
      const o = this.body(b, hot.includes(b.name))
      this.sceneG.add(o)
      if (b.movable) this.movable.push(o)
    }
    this.poseRow(sc.q0, null)
  }
  private body(b: Body, hot: boolean): THREE.Object3D {
    const o = new THREE.Group(); o.name = b.name
    setPose(o, [...b.pos, ...b.quat])
    for (const g of b.geoms) {
      const c = hot ? new THREE.Color(HOT) : new THREE.Color(g.rgba[0], g.rgba[1], g.rgba[2])
      const see = !b.movable && !hot
      o.add(geomMesh(g, new THREE.MeshStandardMaterial({ color: c, roughness: 0.65, transparent: see, opacity: see ? STATIC_OPACITY : 1, depthWrite: !see })))
    }
    return o
  }

  /** The person's boxes (`hot`: named by the outcome; `picked`: the one whose fields are shown). */
  setBoxes(obs: Obstacle[], hot: string[] = [], picked: string | null = null) {
    this.boxG.clear(); this.boxes = {}
    for (const o of obs) {
      const h = hot.includes(o.name), geo = new THREE.BoxGeometry(o.size[0], o.size[1], o.size[2])
      const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: h ? HOT : BOX, transparent: true, opacity: h ? 0.55 : BOX_OPACITY, depthWrite: false }))
      m.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: o.name === picked ? PICKED : h ? HOT : BOX })))
      m.position.set(o.x, o.y, o.z); m.name = o.name; m.renderOrder = 2
      this.boxG.add(m); this.boxes[o.name] = m
    }
    robotView.markDirty()
  }

  /** The robot at frame time t of a run (between two frames: in between), the items where the twin had them. */
  poseAt(f: Pick<Frames, 'time' | 'q' | 'b'>, t: number) {
    if (!f.time.length) return
    const [k, u] = frameAt(f, t), k1 = Math.min(k + 1, f.time.length - 1)
    this.poseRow(u > 0 ? lerpRow(f.q[k], f.q[k1], u) : f.q[k], f.b[k] || null)
  }
  private poseRow(q: number[], bodies: number[][] | null) {
    robotView.setStill(Object.fromEntries(this.names.map((n, i) => [n, q[i]])))
    if (bodies) bodies.forEach((p, i) => { if (this.movable[i]) setPose(this.movable[i], p) })
    robotView.markDirty()
  }

  /** While a gesture plays on the robot: the robot from the live joint feed (on) and the twin's plan as the ghost
   *  (`ghost`: its joints at the plan's time, null: none); off: back to posing the robot from a run's frames. */
  private ghosted = false
  live(on: boolean, ghost: Record<string, number> | null = null) {
    if (on !== robotView.soloLive) robotView.solo([LAYER], on)
    if (on && ghost) { robotView.setGhostColor(GHOST, GHOST_OPACITY); robotView.setGhostPose(ghost); robotView.setGhost(true); this.ghosted = true }
    else if (this.ghosted) { robotView.setGhost(false); robotView.setGhostPose(null); robotView.setGhostColor(GHOST_BACK); this.ghosted = false }
  }
  /** The run's frame at time t as joints by name (the ghost's pose). */
  jointsAt(f: Pick<Frames, 'time' | 'q' | 'b'>, t: number): Record<string, number> | null {
    if (!f.time.length || !this.names.length) return null
    const [k, u] = frameAt(f, t), k1 = Math.min(k + 1, f.time.length - 1)
    const q = u > 0 ? lerpRow(f.q[k], f.q[k1], u) : f.q[k]
    return Object.fromEntries(this.names.map((n, i) => [n, q[i]]))
  }

  /** The bench's view: in front of the robot and to its right, as a person watching it sees a gesture, the table
   *  and the hands in the frame (base_link; a double click comes back here). */
  home() {
    robotView.base.updateMatrixWorld(true)
    robotView.cam.position.copy(HOME_EYE).applyMatrix4(robotView.base.matrixWorld)
    robotView.controls.target.copy(HOME_AT).applyMatrix4(robotView.base.matrixWorld)
    robotView.controls.update(); robotView.markDirty()
  }
  /** Where a box's centre is on the page (client px), or null: for a script that drags it (scripts/console_bench_shots.py). */
  boxOnPage(name: string): [number, number] | null {
    const m = this.boxes[name], el = robotView.renderer.domElement, r = el.getBoundingClientRect()
    if (!m || !r.width) return null
    const v = new THREE.Vector3(); m.getWorldPosition(v); v.project(robotView.cam)
    return [r.left + (v.x + 1) / 2 * r.width, r.top + (1 - v.y) / 2 * r.height]
  }
  boxAt(name: string): [number, number] | null { const m = this.boxes[name]; return m ? [m.position.x, m.position.y] : null }

  /* ---- dragging a box on the floor plane (the orbit is off while a box is held) ---------------------------- */
  private ray(e: PointerEvent): THREE.Raycaster | null {
    const el = robotView.renderer.domElement, r = el.getBoundingClientRect()
    if (!r.width) return null
    const rc = new THREE.Raycaster(); rc.params.Line = { threshold: PICK_TOLERANCE_PX / 1000 }
    rc.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), robotView.cam)
    return rc
  }
  private down = (e: PointerEvent) => {
    if (e.button !== 0 || !this.onDrag) return
    const rc = this.ray(e)
    const hit = rc?.intersectObjects(Object.values(this.boxes), false)[0]
    if (!rc || !hit) return
    const m = hit.object as THREE.Mesh, world = new THREE.Vector3()
    m.getWorldPosition(world)
    const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -world.z), at = new THREE.Vector3()
    rc.ray.intersectPlane(plane, at)
    this.drag = { name: m.name, plane, off: world.sub(at) }
    this.onPick?.(m.name)
    robotView.controls.enabled = false
    e.stopPropagation(); e.preventDefault()
  }
  private move = (e: PointerEvent) => { if (this.drag) this.dragTo(e, false) }
  private up = (e: PointerEvent) => {
    if (!this.drag) return
    this.dragTo(e, true); this.drag = null; robotView.controls.enabled = true
  }
  private dragTo(e: PointerEvent, done: boolean) {
    const d = this.drag!, rc = this.ray(e), at = new THREE.Vector3()
    if (!rc || !rc.ray.intersectPlane(d.plane, at)) return
    at.add(d.off)
    const m = this.boxes[d.name], local = m.parent!.worldToLocal(at.clone())
    m.position.x = local.x; m.position.y = local.y; robotView.markDirty()
    this.onDrag?.(d.name, local.x, local.y, done)
  }
}

export const bench3 = new BenchView()
// for checks from a script: where the person's boxes are (read-only)
;(window as unknown as { __bench: unknown }).__bench = { boxOnPage: (n: string) => bench3.boxOnPage(n), boxAt: (n: string) => bench3.boxAt(n) }

/** Playback of a run's frames on the view, in real time (judge a motion there): play / pause, scrub; tells the page the
 *  time a few times a second. `live`: more frames are coming (a twin run still running): playing on to the end waits
 *  for them instead of stopping. */
export class Player {
  frames: Pick<Frames, 'time' | 'q' | 'b'> | null = null
  t = 0
  playing = false
  live = false
  private waiting = false
  private raf = 0
  private last = 0
  private told = 0
  onTime: ((t: number, playing: boolean) => void) | null = null
  static readonly TELL_MS = 100

  get end() { const f = this.frames; return f && f.time.length ? f.time[f.time.length - 1] : 0 }
  /** New frames. `retimed`: the same motion on another clock (the preview at another speed): it carries on from the
   *  same moment of the motion (the same share of it), not the same second. */
  load(f: Pick<Frames, 'time' | 'q' | 'b'> | null, live = false, retimed = false) {
    const share = retimed && this.end > 0 ? this.t / this.end : null
    this.frames = f; this.live = live
    if (share != null) { this.seek(share * this.end); return }
    if (this.waiting && f && this.end > this.t) { this.waiting = false; this.play(false) } else this.seek(Math.min(this.t, this.end))
  }
  seek(t: number) { this.t = Math.max(0, Math.min(t, this.end)); if (this.frames) bench3.poseAt(this.frames, this.t); this.tell(true) }
  play(fromStartAtEnd = true) {
    if (!this.frames?.time.length) { this.waiting = this.live; return }  // (a run with no frames yet: play when they come)
    if (fromStartAtEnd && this.t >= this.end && !this.live) this.t = 0
    this.playing = true; this.last = performance.now(); cancelAnimationFrame(this.raf); this.raf = requestAnimationFrame(this.tick); this.tell(true)
  }
  pause() { this.playing = false; this.waiting = false; cancelAnimationFrame(this.raf); this.tell(true) }
  stop() { this.pause(); this.frames = null; this.t = 0; this.live = false }
  private tick = (now: number) => {
    if (!this.playing || !this.frames) return
    this.t += (now - this.last) / 1000; this.last = now
    if (this.t >= this.end) { this.t = this.end; this.playing = false; this.waiting = this.live }
    bench3.poseAt(this.frames, this.t)
    this.tell(!this.playing)
    if (this.playing) this.raf = requestAnimationFrame(this.tick)
  }
  private tell(now: boolean) {
    const n = performance.now()
    if (now || n - this.told > Player.TELL_MS) { this.told = n; this.onTime?.(this.t, this.playing) }
  }
}
