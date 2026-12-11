/* One object at its real size in the console's one 3-D view (lib/robot3d.ts robotView), the robot hidden: its mesh
   parts (configs/items/<item>/parts/*.obj, served by /library/mesh, in the item's frame: origin at the bounding box
   centre, z up, metres) or its stand-in shape (box, cylinder or sphere of its size), on a ground grid of 1 cm (10 cm
   for a large item). An item with no size known is a dashed box. */
import * as THREE from 'three'
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js'
import { robotView } from '../../../lib/robot3d'
import { OBJECTS, type Obj } from './api'
import { DEFAULT_SIZE_M, gridCell, viewDistance } from './logic'

export const LAYER = 'object'
const ITEM = 0x94a3b8           // a stand-in shape or a mesh
const UNKNOWN = 0x64748b        // no size known: a dashed box
const GRID = 0x334155
const GRID_CELLS = 30           // the ground grid is this many cells across
const VIEW_DIR = new THREE.Vector3(1.0, -0.8, 0.65).normalize()  // from the item to the camera (base_link)
const EDGE_ANGLE_DEG = 30

function primitive(o: Obj): THREE.BufferGeometry | null {
  const sh = o.shape, d = sh?.dims || []
  if (!sh || !d.length) return null
  if (sh.primitive === 'cylinder' && d.length >= 2) { const g = new THREE.CylinderGeometry(d[0], d[0], d[1], 40); g.rotateX(Math.PI / 2); return g }
  if (sh.primitive === 'sphere') return new THREE.SphereGeometry(d[0], 32, 20)
  if (d.length >= 3) return new THREE.BoxGeometry(d[0], d[1], d[2])
  return null
}
const solid = (color: number) => new THREE.MeshStandardMaterial({ color, roughness: 0.6, metalness: 0.05 })
const edges = (g: THREE.BufferGeometry) => new THREE.LineSegments(new THREE.EdgesGeometry(g, EDGE_ANGLE_DEG),
  new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.35 }))

export class ObjectView {
  private group = new THREE.Group()
  private seq = 0
  /** Called when a mesh could not be loaded (the stand-in is drawn instead). */
  onError: ((why: string) => void) | null = null

  open(host: HTMLElement) {
    robotView.mount(host); robotView.theme(true); robotView.setRobotVisible(false)
    robotView.addLayer(LAYER, this.group); robotView.solo([LAYER])
  }
  close() {
    robotView.solo(null); robotView.addLayer(LAYER, null); robotView.setRobotVisible(true); robotView.mount(null)
    this.group = new THREE.Group()
  }

  /** Draw `o` (null: nothing), resting on the grid, and look at it. */
  async show(o: Obj | null) {
    const mine = ++this.seq
    const g = new THREE.Group()
    const size = o?.size_m?.length ? o.size_m : null
    const h = size ? size[2] : DEFAULT_SIZE_M
    if (o) {
      let item: THREE.Object3D | null = null
      if (o.mesh) item = await this.mesh(o).catch(e => { this.onError?.(String(e)); return null })
      if (mine !== this.seq) return
      if (!item) {
        const geo = primitive(o)
        if (geo) { item = new THREE.Mesh(geo, solid(ITEM)); item.add(edges(geo)) }
      }
      if (!item) {  // no size known: a dashed outline of a nominal box
        const geo = new THREE.BoxGeometry(DEFAULT_SIZE_M, DEFAULT_SIZE_M, DEFAULT_SIZE_M)
        const l = new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineDashedMaterial({ color: UNKNOWN, dashSize: 0.006, gapSize: 0.004 }))
        l.computeLineDistances(); item = l
      }
      item.position.z = h / 2
      g.add(item)
    }
    const cell = gridCell(size), grid = new THREE.GridHelper(cell * GRID_CELLS, GRID_CELLS, GRID, GRID)
    grid.rotation.x = Math.PI / 2; g.add(grid)
    if (mine !== this.seq) return
    this.group.clear(); this.group.add(g)
    this.look(size, h)
  }

  private async mesh(o: Obj): Promise<THREE.Object3D> {
    const loader = new OBJLoader(), out = new THREE.Group(), mat = solid(ITEM)
    for (const part of o.mesh!.parts) {
      const obj = await loader.loadAsync(OBJECTS.mesh(o.mesh!.item, part))
      obj.traverse(x => { const m = x as THREE.Mesh; if (m.isMesh) { m.geometry.computeVertexNormals(); m.material = mat; m.add(edges(m.geometry)) } })
      out.add(obj)
    }
    return out
  }

  private look(size: number[] | null, h: number) {
    const at = new THREE.Vector3(0, 0, h / 2)
    robotView.base.updateMatrixWorld(true)
    robotView.controls.target.copy(at).applyMatrix4(robotView.base.matrixWorld)
    robotView.cam.position.copy(at.clone().addScaledVector(VIEW_DIR, viewDistance(size))).applyMatrix4(robotView.base.matrixWorld)
    robotView.controls.update(); robotView.markDirty()
  }
}

export const object3 = new ObjectView()
