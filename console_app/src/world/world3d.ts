/* The live 3D world of console v3: robotView (the G2 model on live joints, robot3d.ts) plus layers drawn here from
   the robot's raw data -- the head camera's cone and live image, the live depth and the look's depth as GPU points
   (cloud.ts), coloured by height, colour or item, the eyes' fitted shapes and how sure they are, the twin the
   rehearsal ran in, the rehearsal ghost with its flange path and the tracking tube as a band, the grip candidates,
   the LiDARs. Every layer is a toggle; a picked pipeline stage turns on what shows that stage and moves the camera. */
import * as THREE from 'three'
import { feed } from '../lib/feed'
import { robotView, type RunScene } from '../lib/robot3d'
import { NAV } from '../lib/nav'
import { useStore } from '../lib/store'
import { jointsAt, span, type Traj } from '../lib/planview'
import { DepthCloud, labelTexture, paletteTexture, type ColourMode } from './cloud'
import { colMajor, correction, depthPose, fromColMajor, mountMat, strideK, type M4 } from './geom'
import { CAM, LIVE } from './livestate'
import { odomRaw, stationsInBase } from './places'
import { get3, use3, type LayerId } from './store3'
import { gripMarks } from './grips'
import { itemCentre, sceneDiff } from './items'
import { colourOf, itemColours, paletteRGBA } from './palette'
import type { StageId } from './pipeline'
import type { Scene } from './types'

const F = 0.040822  // the scene / look floor frame is base_link moved down by this (robot3d's FLOOR_TO_BASE_LINK)
const toThree = (m: M4) => new THREE.Matrix4().fromArray(colMajor(m))
const floorToBase = new THREE.Matrix4().makeTranslation(0, 0, -F)

/** What each stage shows: layers turned on while it is picked, and how the points are coloured. */
export const STAGE_VIEW: Record<StageId, { on: LayerId[]; colour?: ColourMode; off?: LayerId[] }> = {
  capture: { on: ['frustum', 'lookpts'], colour: 'rgb', off: ['robot', 'ghost', 'path', 'grips', 'depth'] },
  segment: { on: ['lookpts'], colour: 'items', off: ['ghost', 'path', 'grips', 'depth', 'robot'] },  // (the robot would stand between the view and the table)
  '3d': { on: ['lookpts'], colour: 'height', off: ['ghost', 'path', 'grips', 'fitted', 'robot'] },
  fit: { on: ['lookpts', 'fitted', 'std'], colour: 'items', off: ['ghost', 'path', 'grips', 'depth'] },
  twin: { on: ['twin', 'fitted', 'obst'], off: ['depth', 'lookpts', 'ghost', 'path'] },
  rehearse: { on: ['twin', 'ghost', 'path', 'grips'], off: ['depth', 'lookpts'] },
  replay: { on: ['robot', 'ghost', 'path', 'depth'], off: ['lookpts'] },
}

class World3 {
  started = false
  private live = new DepthCloud(2.2)
  private look = new DepthCloud(1.8)
  private frustum = new THREE.Group()
  private camImg: THREE.Mesh | null = null
  private headTex: THREE.Texture | null = null
  private lookTex: THREE.Texture | null = null
  private labelTex: THREE.DataTexture | null = null
  private palTex: THREE.DataTexture | null = null
  private fitted = new THREE.Group()
  private std = new THREE.Group()
  private grips = new THREE.Group()
  private band = new THREE.Group()
  private lidar = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ size: 2, sizeAttenuation: false, vertexColors: true }))
  private lidarAt = 0
  private hulls = new THREE.Group()   // the look's items projected into the live camera, drawn on its image plane
  private hullVer = -1
  private places = new THREE.Group()  // stations and the odometry trail (navigation as a world layer)
  private placesKey = ''
  private trail: [number, number][] = []
  private liveKey = ''
  private m = new THREE.Matrix4()
  private headPose = new THREE.Matrix4()
  private lookColorPose: THREE.Matrix4 | null = null
  private ghostT = 0
  private ghostTr: Traj | null = null
  private ghostItem: string | null = null
  private fly: { t: number; from: [THREE.Vector3, THREE.Vector3]; to: [THREE.Vector3, THREE.Vector3] } | null = null
  private sceneKey = ''
  private trajKey = ''
  private eff: Record<LayerId, boolean> = {} as Record<LayerId, boolean>
  private colour: ColourMode = 'items'

  start() {
    if (this.started) return
    this.started = true
    robotView.theme(true)
    robotView.addLayer('v3_live', this.live.points)
    robotView.addLayer('v3_look', this.look.points)
    robotView.addLayer('v3_frustum', this.frustum)
    this.fitted.position.z = -F; robotView.addLayer('v3_fitted', this.fitted)
    this.std.position.z = -F; robotView.addLayer('v3_std', this.std)
    this.grips.position.z = -F; robotView.addLayer('v3_grips', this.grips)
    robotView.addLayer('v3_band', this.band)
    this.lidar.frustumCulled = false; robotView.addLayer('v3_lidar', this.lidar)
    this.frustum.add(this.hulls)
    robotView.addLayer('v3_places', this.places)
    robotView.onFrame = dt => this.frame(dt)
    feed.subFrame(cam => { if (cam === 'depth') this.onDepth(); else if (cam === 'head') this.onHead() })
    use3.subscribe((s, p) => {
      if (s.lookData !== p.lookData || s.look !== p.look) this.onLook()
      if (s.world?.pick !== p.world?.pick || s.look !== p.look) this.onPick()
      if (s.traj !== p.traj) this.onTraj()
      if (s.layers !== p.layers || s.stage !== p.stage || s.colour !== p.colour || s.focusItem !== p.focusItem) this.apply()
      if (s.stage !== p.stage && s.stage) this.focusStage(s.stage)
    })
    this.onLook(); this.onPick(); this.onTraj(); this.apply()
  }

  /* ---- what's on: the user's layers, then the picked stage's */
  private apply() {
    const s = get3(), view = s.stage ? STAGE_VIEW[s.stage] : null
    const eff = { ...s.layers }
    if (view) { for (const l of view.on) eff[l] = true; for (const l of view.off || []) eff[l] = false }
    this.eff = eff
    this.colour = (view && 'colour' in view ? (view as { colour?: ColourMode }).colour : undefined) || s.colour
    robotView.setRobotVisible(eff.robot)
    robotView.showLayer('v3_live', eff.depth); robotView.showLayer('v3_look', eff.lookpts)
    robotView.showLayer('v3_frustum', eff.frustum); robotView.showLayer('v3_fitted', eff.fitted || s.stage === 'twin')
    robotView.showLayer('v3_std', eff.std); robotView.showLayer('v3_grips', eff.grips); robotView.showLayer('v3_band', eff.path)
    robotView.showLayer('v3_lidar', eff.lidar); robotView.showLayer('v3_places', eff.places)
    robotView.showLayer('v3_path', eff.path); robotView.showLayer('v3_real', eff.path && (!s.stage || s.stage === 'replay'))
    robotView.showGate({ obstacles: eff.obst, unseen: false })
    for (const c of [this.live, this.look]) c.setMode(this.colour)
    const focus = s.focusItem || (s.stage === 'fit' ? s.look?.chosen || null : null)
    const lab = focus ? s.look?.legend.find(e => e.oid === focus)?.i || 0 : 0
    this.look.setFocus(lab); this.live.setFocus(lab)
    this.live.setDim(eff.lookpts ? 0.7 : 1)
    this.drawTwin(); this.drawFitted()
    if (!eff.ghost) { robotView.setGhost(false) }
    robotView.markDirty()
  }

  /* ---- the live head depth and colour (from /feed) */
  private onDepth() {
    const rig = get3().rig, d = feed.cams.depth.depth
    if (!rig || !d) return
    const H = rig.cams.head, s = Math.round(H.size[0] / d.w) || 1
    this.live.setGrid(d.w, d.h, strideK(H.intrinsics, s), H.lens)
    this.live.setDepth(d.data, rig.cams.depth.scale_m)
    this.labelsOnLive()
    robotView.markDirty()
  }
  private onHead() {
    const bmp = feed.cams.head.bmp
    if (!bmp) return
    if (!this.headTex) { this.headTex = new THREE.Texture(); this.headTex.flipY = false; this.headTex.colorSpace = THREE.NoColorSpace; this.live.setColor(this.headTex) }
    this.headTex.image = bmp; this.headTex.needsUpdate = true
    if (this.camImg) (this.camImg.material as THREE.MeshBasicMaterial).map = this.headTex
    robotView.markDirty()
  }
  /** The live points coloured by the look's masks: each point projected into the look's camera. */
  private labelsOnLive() {
    const s = get3(), v = s.look?.view, L = s.lookData?.labels
    if (!v || !L || !this.labelTex || !this.lookColorPose) { this.live.setLabels(null, null); return }
    this.live.setLabels(this.labelTex, this.palTex, { pose: this.lookColorPose, K: v.intrinsics, lens: v.lens, size: [L.w, L.h] })
  }

  /* ---- the look: its depth as points (same grid as its labels and colour), the fitted shapes, the uncertainty */
  private onLook() {
    const s = get3(), meta = s.look, ld = s.lookData
    this.labelTex?.dispose(); this.palTex?.dispose(); this.lookTex?.dispose()
    this.labelTex = this.palTex = null; this.lookTex = null; this.lookColorPose = null
    if (meta?.view) {
      const T = meta.view.T as M4, rd = meta.view.reading || {}
      this.lookColorPose = floorToBase.clone().multiply(toThree(T))
      const Td = floorToBase.clone().multiply(toThree(depthPose(T, { t_mm: rd.color_t_mm, r_deg: rd.color_r_deg }, { t_mm: rd.depth_t_mm, r_deg: rd.depth_r_deg })))
      this.look.setPose(Td)
      if (ld?.labels) { this.labelTex = labelTexture(ld.labels.data, ld.labels.w, ld.labels.h); this.palTex = paletteTexture(paletteRGBA(meta.legend, meta.chosen)) }
      if (ld?.depth) {
        const s2 = Math.round(meta.view.size[0] / ld.depth.w) || 1
        this.look.setGrid(ld.depth.w, ld.depth.h, strideK(meta.view.intrinsics, s2), meta.view.lens)
        this.look.setDepth(ld.depth.data, 0.001 * (rd.depth_scale || 1))
      }
      if (ld?.color) { this.lookTex = new THREE.Texture(ld.color); this.lookTex.flipY = false; this.lookTex.colorSpace = THREE.NoColorSpace; this.lookTex.needsUpdate = true }
      this.look.setColor(this.lookTex); this.look.setLabels(this.labelTex, this.palTex, null)
    }
    this.labelsOnLive()
    this.drawFitted(); this.drawStd()
    robotView.markDirty()
  }

  private fittedKey = ''
  private drawFitted() {
    const s = get3(), sc = s.look?.scene, cols = itemColours(s.look?.legend || [], s.look?.chosen)
    const twin = s.stage === 'twin' ? s.world?.pick?.scene || null : null
    const key = JSON.stringify([s.look?.stamp, s.look?.mtime, !!twin, s.focusItem, this.liveKey])
    if (key === this.fittedKey) return
    this.fittedKey = key
    clear(this.fitted)
    if (!sc?.items) return
    const diff = twin ? new Map(sceneDiff(sc, twin).map(d => [d.name, d])) : null
    sc.items.forEach((it, k) => {
      const col = new THREE.Color(colourOf(cols, it.name, k)), [x, y, z] = itemCentre(it, sc)
      const geo = shapeGeo(it.shape, it.dims)
      const d = diff?.get(it.name), changed = d && d.change !== 'same'
      // remembered from the look: dashed. The live depth's check colours it: still there (its colour), moved? (red),
      // covered (slate), not in the live view (dim)
      const st = LIVE.look === s.look?.stamp ? LIVE.items.find(x => x.name === it.name)?.check.status : undefined
      const lc = twin ? (changed ? 0xfbbf24 : 0x94a3b8) : st === 'moved?' ? 0xef4444 : st === 'blocked' ? 0x64748b : col
      const e = new THREE.LineSegments(new THREE.EdgesGeometry(geo, 20), twin ? new THREE.LineBasicMaterial({ color: lc, transparent: true, opacity: 0.9, depthTest: true })
        : new THREE.LineDashedMaterial({ color: lc, dashSize: 0.012, gapSize: 0.007, transparent: true, opacity: st === 'out of view' || st === 'no depth' ? 0.55 : 1, depthTest: false }))
      if (!twin) e.computeLineDistances()
      e.position.set(x, y, z); e.rotation.z = it.yaw || 0; this.fitted.add(e)
      if (!twin && (s.focusItem === it.name)) { const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.18, depthWrite: false })); m.position.copy(e.position); m.rotation.copy(e.rotation); this.fitted.add(m) }
      if (twin && d && d.change !== 'same' && d.change !== 'removed') {  // the eyes' item -> the twin's: a line between the two centres
        const ti = twin.items!.find(i => i.name === it.name)!, c2 = itemCentre(ti, twin)
        const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(x, y, z), new THREE.Vector3(...c2)])
        this.fitted.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0xfbbf24 })))
      }
    })
    if (sc.bin) {
      const b = sc.bin, g = new THREE.BoxGeometry(b.size[0], b.size[1], b.size[2])
      const e = new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({ color: 0x64748b }))
      e.position.set(b.x, b.y, (b.z ?? sc.table?.height ?? 0) + b.size[2] / 2); e.rotation.z = b.yaw || 0; this.fitted.add(e)
    }
    if (sc.table) {
      const T = sc.table, g = new THREE.PlaneGeometry(T.depth, T.length)
      const e = new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({ color: 0x475569 }))
      e.position.set(T.near_x + T.depth / 2, T.y, T.height); this.fitted.add(e)
    }
    robotView.markDirty()
  }

  /** pose_std [position m, yaw rad] as a flat 2σ disc under each item and a ±2σ yaw wedge. */
  private drawStd() {
    clear(this.std)
    const s = get3(), sc = s.look?.scene, cols = itemColours(s.look?.legend || [], s.look?.chosen)
    for (const [k, it] of (sc?.items || []).entries()) {
      const sd = it.pose_std
      if (!sd || !(sd[0] > 0)) continue
      const col = new THREE.Color(colourOf(cols, it.name, k)), [x, y] = itemCentre(it, sc ?? null), z = (sc?.table?.height ?? 0) + 0.002
      const r = 2 * sd[0], disc = new THREE.Mesh(new THREE.CircleGeometry(r, 40), new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.22, depthWrite: false }))
      disc.position.set(x, y, z); this.std.add(disc)
      const ring = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 48 }, (_, i) => new THREE.Vector3(r * Math.cos(i / 48 * 2 * Math.PI), r * Math.sin(i / 48 * 2 * Math.PI), 0))), new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.7 }))
      ring.position.copy(disc.position); this.std.add(ring)
      if (sd[1] > 0) {
        const R = Math.max(...it.dims.slice(0, 2)) * 0.75 + 0.03, a = 2 * sd[1], yaw = it.yaw || 0
        const w = new THREE.Mesh(new THREE.RingGeometry(R, R + 0.012, 24, 1, yaw - a, 2 * a), new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false }))
        w.position.set(x, y, z + 0.001); this.std.add(w)
      }
    }
    robotView.markDirty()
  }

  /* ---- the pick record: the twin scene, its obstacles, the grips */
  private onPick() {
    this.drawTwin()
    clear(this.grips)
    const s = get3(), pick = s.world?.pick || null
    for (const g of gripMarks(pick, pick?.scene ?? null)) {
      const dropped = g.status === 'dropped', L = dropped ? 0.08 : 0.14, r = g.status === 'chosen' ? 0.005 : dropped ? 0.0018 : 0.0035
      const col = g.status === 'chosen' ? 0x22c55e : g.status === 'tried' ? 0xf97316 : 0x94a3b8
      // a solid arrow (a shaft and a head) drawn over the scene: it comes in along the approach, its tip at the grasp
      const mat = new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: dropped ? 0.5 : 0.95, depthTest: false })
      const arrow = new THREE.Group(), head = Math.min(0.03, L * 0.3)
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(r, r, L - head, 10), mat); shaft.position.y = (L - head) / 2
      const cone = new THREE.Mesh(new THREE.ConeGeometry(r * 2.6, head, 14), mat); cone.position.y = L - head / 2
      arrow.add(shaft, cone)
      const dir = new THREE.Vector3(...g.a).normalize()
      arrow.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir)
      arrow.position.copy(new THREE.Vector3(...g.at).addScaledVector(dir, -L))
      arrow.renderOrder = dropped ? 6 : 8; shaft.renderOrder = cone.renderOrder = arrow.renderOrder
      arrow.name = g.name; this.grips.add(arrow)
    }
    robotView.markDirty()
  }
  private drawTwin() {
    const s = get3(), pick = s.world?.pick || null, on = this.eff.twin
    const sc: Scene | null = on ? pick?.scene || null : null
    const key = JSON.stringify([on, pick?.name, pick?.mtime])
    if (key === this.sceneKey) return
    this.sceneKey = key
    robotView.setScene(sc as RunScene | null, { chosen: pick?.item || null, labels: true })
    robotView.setGate(sc?.obstacles?.length ? { obstacles: sc.obstacles, keepout: null } : null)
    robotView.showGate({ obstacles: this.eff.obst, unseen: false })
  }

  /* ---- the rehearsal: the ghost, the flange path and the tube band */
  private onTraj() {
    const tr = get3().traj?.rehearsal || null
    this.ghostTr = tr; this.ghostT = tr ? span(tr)[0] : 0; this.ghostItem = tr?.item?.name || null
    this.trajKey = ''
    if (!tr) { robotView.setGhost(false); robotView.setPath('v3_path', null); robotView.setPath('v3_real', null); clear(this.band) }
  }
  private buildBand() {
    const s = get3(), tr = this.ghostTr
    const key = JSON.stringify([s.trajName, !!robotView.model, useStore.getState().arm?.tracking?.tube_rad ?? null])
    if (!tr || !robotView.model || key === this.trajKey) return
    this.trajKey = key
    const flange = tr.names.some(n => n.includes('arm_l_')) ? 'arm_l_end_link' : 'arm_r_end_link'
    const [t0, t1] = span(tr), n = Math.min(160, Math.max(20, Math.round((t1 - t0) / 0.25)))
    const samples: Record<string, number>[] = []
    for (let i = 0; i <= n; i++) samples.push(jointsAt(tr, t0 + (t1 - t0) * i / n))
    const path = robotView.linkPath(samples, flange)
    robotView.setPath('v3_path', path, 0x60a5fa)
    // the tube's reach: each arm joint moved by the tube radius, the flange's moves added up (root sum square)
    const tube = useStore.getState().arm?.tracking?.tube_rad ?? 0.1
    const arm = tr.names.filter(x => /arm_[lr]_joint/.test(x)), bumped: Record<string, number>[] = []
    for (const q of samples) for (const j of arm) bumped.push({ ...q, [j]: (q[j] ?? 0) + tube })
    const pb = robotView.linkPath(bumped, flange)
    const radii = path.map((p, i) => Math.sqrt(arm.reduce((a, _, k) => { const b = pb[i * arm.length + k]; return a + (b[0] - p[0]) ** 2 + (b[1] - p[1]) ** 2 + (b[2] - p[2]) ** 2 }, 0)))
    clear(this.band)
    this.band.add(bandMesh(path, radii))
    const real = s.traj?.real
    if (real) {
      const [r0, r1] = span(real), rs: Record<string, number>[] = []
      for (let x = r0; x <= r1; x += 0.25) rs.push(jointsAt(real, x))
      robotView.setPath('v3_real', robotView.linkPath(rs, flange), 0xf87171)
    }
    robotView.showLayer('v3_path', this.eff.path); robotView.showLayer('v3_real', this.eff.path && (!s.stage || s.stage === 'replay'))
    robotView.markDirty()
  }

  /* ---- the camera: fly to what a stage is about */
  focusStage(st: StageId) {
    const s = get3(), sc = s.look?.scene, chosen = sc?.items?.find(i => i.name === (s.focusItem || s.look?.chosen))
    if ((st === 'capture') && this.headPose) {
      const p = new THREE.Vector3().setFromMatrixPosition(this.headPose), fwd = new THREE.Vector3(0, 0, 1).transformDirection(this.headPose)
      this.flyTo(p.clone().addScaledVector(fwd, -0.35).add(new THREE.Vector3(0, 0, 0.12)), p.clone().addScaledVector(fwd, 1.0))
    } else if ((st === 'segment' || st === '3d') && sc?.table) {  // the whole table from above the robot's shoulder
      const T = sc.table, at = new THREE.Vector3(T.near_x + T.depth / 2, T.y, T.height - F)
      this.flyTo(at.clone().add(new THREE.Vector3(-0.85, -0.75, 1.0)), at)
    } else if ((st === 'segment' || st === '3d' || st === 'fit') && chosen && sc) {
      const [x, y, z] = itemCentre(chosen, sc), at = new THREE.Vector3(x, y, z - F)
      this.flyTo(at.clone().add(new THREE.Vector3(-0.45, -0.35, 0.4)), at)
    } else {
      const at = chosen && sc ? new THREE.Vector3(itemCentre(chosen, sc)[0], itemCentre(chosen, sc)[1], 0.75) : new THREE.Vector3(0.6, 0, 0.75)
      this.flyTo(new THREE.Vector3(at.x + 0.55, -1.75, 1.85), at)
    }
  }
  /** Draw the scene layers again from the store (another view drew its own scene in the shared 3D view). */
  refresh() { if (!this.started) return; this.sceneKey = ''; this.fittedKey = ''; this.apply() }
  /** The default view: the table from the robot's front right, the robot and its reach in view. */
  home() { this.flyTo(new THREE.Vector3(1.55, -2.1, 2.05), new THREE.Vector3(0.55, 0.05, 0.75)) }
  /** eye and target in base_link. */
  flyTo(eye: THREE.Vector3, at: THREE.Vector3) {
    robotView.base.updateMatrixWorld(true)
    const M = robotView.base.matrixWorld
    this.fly = { t: 0, from: [robotView.cam.position.clone(), robotView.controls.target.clone()], to: [eye.clone().applyMatrix4(M), at.clone().applyMatrix4(M)] }
  }

  /* ---- every drawn frame */
  private frame(dt: number) {
    const rig = get3().rig
    if (rig && robotView.linkInBase(rig.cams.head.parent, this.m)) {  // the head camera from the live joints (FK)
      const H = rig.cams.head
      const raw = this.m.clone().multiply(toThree(mountMat(H.t, H.q)))
      const color = raw.clone().multiply(toThree(correction(H.corr)))
      if (!color.equals(this.headPose) || !CAM.color) {
        this.headPose.copy(color)
        const dp = raw.clone().multiply(toThree(correction(rig.cams.depth.corr)))
        this.live.setPose(dp)
        CAM.color = fromColMajor(color.elements); CAM.depth = fromColMajor(dp.elements)
        this.frustum.matrixAutoUpdate = false; this.frustum.matrix.copy(color); this.frustum.matrixWorldNeedsUpdate = true
        robotView.markDirty()
      }
      CAM.at = performance.now()
      if (this.frustum.children.length < 2) this.buildFrustum(H.intrinsics, H.size)
      if (LIVE.ver !== this.hullVer) { this.hullVer = LIVE.ver; this.drawHulls(H.intrinsics) }
    }
    if (this.eff.places) this.drawPlaces()
    if (this.eff.lidar && NAV.at.lidar_f !== this.lidarAt) { this.lidarAt = NAV.at.lidar_f || 0; this.drawLidar() }
    if (this.eff.path || this.eff.ghost) this.buildBand()
    const tr = this.ghostTr
    if (tr && this.eff.ghost) {  // the rehearsal ghost, looped at its own speed
      const [t0, t1] = span(tr)
      this.ghostT += dt
      if (this.ghostT > t1 + 1) this.ghostT = t0
      robotView.setGhostColor(0x60a5fa, 0.28); robotView.setGhostPose(jointsAt(tr, Math.min(this.ghostT, t1))); robotView.setGhost(true)
      if (this.ghostItem && this.eff.twin) robotView.setItemPose(this.ghostItem, null)
    }
    if (this.fly) {
      this.fly.t = Math.min(1, this.fly.t + dt / 0.6)
      const k = 1 - (1 - this.fly.t) ** 3
      robotView.cam.position.lerpVectors(this.fly.from[0], this.fly.to[0], k)
      robotView.controls.target.lerpVectors(this.fly.from[1], this.fly.to[1], k)
      robotView.controls.update(); robotView.markDirty()
      if (this.fly.t >= 1) this.fly = null
    }
  }
  /** ghost time for the overlay */
  /** What is drawn (read by window.__next for script checks). */
  counts() {
    const vis = (o: THREE.Object3D) => { for (let x: THREE.Object3D | null = o; x; x = x.parent) if (!x.visible) return false; return true }
    return { grips: this.grips.children.length, gripsShown: vis(this.grips), fitted: this.fitted.children.length, std: this.std.children.length,
      band: this.band.children.length, frustum: this.frustum.children.length, lidar: this.lidar.geometry.getAttribute('position')?.count ?? 0 }
  }
  ghostClock(): { t: number; t0: number; t1: number } | null { const tr = this.ghostTr; if (!tr) return null; const [t0, t1] = span(tr); return { t: Math.min(this.ghostT, t1), t0, t1 } }

  /** The look's items as the live camera would see them now: their outlines on the live image plane (status colours). */
  private drawHulls(K: number[]) {
    clear(this.hulls)
    const s = get3(), d = 0.1395, [fx, fy, cx, cy] = K, cols = itemColours(s.look?.legend || [], s.look?.chosen)
    const key = LIVE.look === s.look?.stamp ? LIVE.items.map(x => x.name + ':' + x.check.status).join(',') : ''
    if (key !== this.liveKey) { this.liveKey = key; this.fittedKey = ''; this.drawFitted() }
    if (LIVE.look !== s.look?.stamp) return
    for (const it of LIVE.items) {
      if (!it.colour.hull.length) continue
      const st = it.check.status, col = st === 'moved?' ? 0xef4444 : st === 'blocked' ? 0x94a3b8 : new THREE.Color(cols[it.name] || '#e2e8f0').getHex()
      const pts = it.colour.hull.map(([u, v]) => new THREE.Vector3((u - cx) / fx * d, (v - cy) / fy * d, d))
      const ln = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color: col, dashSize: 0.002, gapSize: 0.0012, depthTest: false, transparent: true }))
      ln.computeLineDistances(); ln.renderOrder = 9; this.hulls.add(ln)
    }
    robotView.markDirty()
  }

  /** Navigation as a layer: the saved stations (pins, heading) and the base's odometry trail, in base_link. */
  private drawPlaces() {
    const o = odomRaw(), st = (useStore.getState().setup.stations || {}) as Record<string, { x: number; y: number; yaw: number; boot?: string }>
    if (o) { const l = this.trail[this.trail.length - 1]; if (!l || Math.hypot(l[0] - o.x, l[1] - o.y) > 0.02) { this.trail.push([o.x, o.y]); if (this.trail.length > 2000) this.trail.shift() } }
    const key = JSON.stringify([o && [o.x.toFixed(3), o.y.toFixed(3), o.yaw.toFixed(3)], st, this.trail.length])
    if (key === this.placesKey) return
    this.placesKey = key
    clear(this.places)
    if (!o) return
    for (const p of stationsInBase(st, o, useStore.getState().setup.boot as string | undefined)) {
      const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.01, 24), new THREE.MeshBasicMaterial({ color: p.stale ? 0x64748b : 0xa78bfa, transparent: true, opacity: 0.7 }))
      pin.rotation.x = Math.PI / 2; pin.position.set(p.x, p.y, -F + 0.005); this.places.add(pin)
      const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(p.x, p.y, -F + 0.01), new THREE.Vector3(p.x + 0.18 * Math.cos(p.yaw), p.y + 0.18 * Math.sin(p.yaw), -F + 0.01)])
      this.places.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0xa78bfa })))
      const lab = textSprite(p.name, p.stale ? '#94a3b8' : '#c4b5fd'); lab.position.set(p.x, p.y, -F + 0.25); this.places.add(lab)
    }
    const tr = stationsInBase(Object.fromEntries(this.trail.map((q, i) => ['t' + i, { x: q[0], y: q[1], yaw: 0 }])), o)
    if (tr.length > 1) this.places.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(tr.map(p => new THREE.Vector3(p.x, p.y, -F + 0.004))), new THREE.LineBasicMaterial({ color: 0x64748b })))
    robotView.markDirty()
  }

  private buildFrustum(K: number[], size: [number, number]) {
    const [w, h] = size, d = 0.14, [fx, fy, cx, cy] = K
    const c = (u: number, v: number) => new THREE.Vector3((u - cx) / fx * d, (v - cy) / fy * d, d)
    const tl = c(0, 0), tr = c(w, 0), br = c(w, h), bl = c(0, h), o = new THREE.Vector3()
    const lines = new THREE.BufferGeometry().setFromPoints([o, tl, o, tr, o, br, o, bl, tl, tr, tr, br, br, bl, bl, tl])
    this.frustum.add(new THREE.LineSegments(lines, new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.8 })))
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute([tl, tr, br, bl].flatMap(v => [v.x, v.y, v.z]), 3))
    g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2))
    g.setIndex([0, 2, 1, 0, 3, 2])
    this.camImg = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ map: this.headTex, side: THREE.DoubleSide, transparent: true, opacity: 0.92 }))
    this.frustum.add(this.camImg)
  }
  private drawLidar() {
    const parts = Object.values(NAV.pts)
    const n = parts.reduce((a, p) => a + p.length / 3, 0), pos = new Float32Array(n * 3), col = new Float32Array(n * 3), c = new THREE.Color()
    let k = 0
    for (const p of parts) for (let i = 0; i < p.length; i += 3) {
      pos.set([p[i], p[i + 1], p[i + 2]], k * 3)
      c.setHSL(0.6 - 0.6 * Math.min(1, Math.max(0, (p[i + 2] + F) / 1.8)), 0.8, 0.55); col.set([c.r, c.g, c.b], k * 3); k++
    }
    const g = this.lidar.geometry
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3))
    robotView.markDirty()
  }
}

function textSprite(text: string, colour: string): THREE.Sprite {
  const c = document.createElement('canvas'), g = c.getContext('2d')!
  c.width = 256; c.height = 64; g.font = '600 30px JetBrains Mono, monospace'; g.fillStyle = colour; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, 128, 32)
  const t = new THREE.CanvasTexture(c), sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, transparent: true }))
  sp.scale.set(0.4, 0.1, 1); return sp
}
function shapeGeo(shape: string | undefined, d: number[]): THREE.BufferGeometry {
  if (shape === 'cylinder') { const g = new THREE.CylinderGeometry(d[0], d[0], d[1], 24); g.rotateX(Math.PI / 2); return g }
  if (shape === 'sphere') return new THREE.SphereGeometry(d[0], 16, 12)
  return new THREE.BoxGeometry(d[0], d[1] ?? d[0], d[2] ?? d[0])
}
function clear(g: THREE.Group) {
  for (const o of [...g.children]) { g.remove(o); o.traverse(x => { (x as THREE.Mesh).geometry?.dispose?.(); const m = (x as THREE.Mesh).material as THREE.Material | undefined; m?.dispose?.() }) }
}
/** A band of varying radius around a path (rings carried along it, parallel transport): the tracking tube's reach. */
function bandMesh(path: number[][], radii: number[], seg = 14): THREE.Mesh {
  const P = path.map(p => new THREE.Vector3(p[0], p[1], p[2])), n = P.length, pos: number[] = [], idx: number[] = []
  let N = new THREE.Vector3(0, 0, 1)
  for (let i = 0; i < n; i++) {
    const T = P[Math.min(n - 1, i + 1)].clone().sub(P[Math.max(0, i - 1)])
    if (T.lengthSq() < 1e-12) T.set(1, 0, 0)
    T.normalize()
    N.sub(T.clone().multiplyScalar(N.dot(T)))
    if (N.lengthSq() < 1e-8) N = new THREE.Vector3(0, 1, 0).sub(T.clone().multiplyScalar(T.y))
    N.normalize()
    const B = new THREE.Vector3().crossVectors(T, N), r = Math.max(0.002, radii[i] || 0)
    for (let k = 0; k < seg; k++) { const a = k / seg * 2 * Math.PI, v = P[i].clone().addScaledVector(N, r * Math.cos(a)).addScaledVector(B, r * Math.sin(a)); pos.push(v.x, v.y, v.z) }
    if (i) for (let k = 0; k < seg; k++) { const a = (i - 1) * seg + k, b = (i - 1) * seg + (k + 1) % seg, c = i * seg + k, d = i * seg + (k + 1) % seg; idx.push(a, c, b, b, c, d) }
  }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(idx)
  const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0x2dd4bf, transparent: true, opacity: 0.1, side: THREE.DoubleSide, depthWrite: false }))
  m.renderOrder = 2
  return m
}

export const world3 = new World3()

// for checks from a script: what the page has decoded and drawn (read-only). Set when the 3-D world loads (it was in
// main.tsx; r3 speed: three.js is no longer in the first load).
;(window as unknown as { __next: unknown }).__next = () => {
  const s = get3(), d = feed.cams.depth.depth
  return { screen: s.screen, worldUp: s.worldUp, look: s.look?.stamp ?? null, lookLabels: s.lookData?.labels ? [s.lookData.labels.w, s.lookData.labels.h] : null,
    liveDepth: d ? [d.w, d.h] : null, model: !!robotView.model, traj: !!s.traj, pick: s.world?.pick?.name ?? null, rig: !!s.rig, drawn: world3.counts(),
    live: { look: LIVE.look, items: LIVE.items.map(x => [x.name, x.check.status, x.colour.hull.length]), headMoved: LIVE.headMoved },
    want: (feed as unknown as { sent: string }).sent, lidarAgeMs: Object.fromEntries(Object.entries(NAV.at).map(([k, t]) => [k, Math.round(performance.now() - t)])), lidarPts: Object.values(NAV.pts).reduce((n, a) => n + a.length / 3, 0) }
}
