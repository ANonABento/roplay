/* The Objects page's arithmetic, no DOM: the list's filters, a size in words, where the camera stands for an item of
   a given size. Tested in objects.test.ts. */
import type { Obj, ObjChip } from './api'

export type ObjFilter = 'all' | ObjChip
export const OBJ_CHIPS: [ObjFilter, string][] = [['all', 'All'], ['mesh', 'Mesh'], ['stand-in', 'Stand-in'], ['remembered', 'Remembered']]

/** The objects a chip and a typed filter keep (every word, anywhere in the name, its other names or its sources). */
export function filterObjects(os: Obj[], chip: ObjFilter, query: string): Obj[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  return os.filter(o => (chip === 'all' || o.chips.includes(chip))
    && words.every(w => [o.name, ...o.names, ...o.sources.map(s => s.id)].join(' ').toLowerCase().includes(w)))
}
export const objChipCount = (os: Obj[], chip: ObjFilter) => chip === 'all' ? os.length : os.filter(o => o.chips.includes(chip)).length

const MM_PER_M = 1000
/** "66 × 66 × 122 mm" (full x, y, z), or '' when no size is known. */
export const sizeWords = (s: number[] | null | undefined) => s?.length ? s.map(v => Math.round(v * MM_PER_M)).join(' × ') + ' mm' : ''

/** How far from an item the camera stands to see all of it: the bounding sphere's radius, times this. */
export const VIEW_DISTANCE_PER_RADIUS = 3.2
export const DEFAULT_SIZE_M = 0.1  // an item with no size known is drawn as this dashed box
export function viewDistance(size: number[] | null | undefined): number {
  const s = size?.length ? size : [DEFAULT_SIZE_M, DEFAULT_SIZE_M, DEFAULT_SIZE_M]
  return VIEW_DISTANCE_PER_RADIUS * Math.hypot(...s) / 2
}
/** The ground grid's cell (m) for an item of this size: 1 cm up to 30 cm, then 10 cm. */
export const GRID_FINE_M = 0.01, GRID_COARSE_M = 0.1, GRID_SWITCH_M = 0.3
export const gridCell = (size: number[] | null | undefined) => Math.max(...(size?.length ? size : [DEFAULT_SIZE_M])) > GRID_SWITCH_M ? GRID_COARSE_M : GRID_FINE_M
