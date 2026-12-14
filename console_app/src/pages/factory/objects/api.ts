/* The Objects page's data (roplay/library/objects.py through roplay/runtime/g2/console/browse.py): every object once,
   and a mesh item's part files for the 3-D view. GET only. */
import type { ItemMemory } from '../../../world/types'

export const OBJECTS = {
  list: '/library/objects',
  mesh: (item: string, path: string) => `/library/mesh/${encodeURIComponent(item)}/${path.split('/').map(encodeURIComponent).join('/')}`,
}

export type ObjChip = 'mesh' | 'stand-in' | 'remembered'
export interface Source { kind: string; id: string; file: string }
export interface Obj {
  id: string; name: string; names: string[]; sources: Source[]
  mesh: { item: string; parts: string[]; frame: string } | null; built: string | null
  shape: { primitive: string; dims: number[] } | null; size_m: number[] | null
  mass: string; friction: string; material: { name: string; friction: string; density: string } | null
  facts: [string, string][]; grip: string[]; memory: ItemMemory | null; chips: ObjChip[]
}
export interface Objects { objects: Obj[]; chips: Record<ObjChip, string> }
