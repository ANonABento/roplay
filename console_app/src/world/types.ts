/* What console v3 gets from the console (roplay/runtime/g2/console/v3.py): the rig once, the world pushed on
   /v3/ws when its files change, a look's data on demand. */
import type { Times } from '../lib/timing'

export interface CamRig { size: [number, number]; intrinsics: number[]; lens: number[] | null; parent: string; t: number[]; q: number[]; corr?: Corr }
export interface Corr { t_mm?: number[] | null; r_deg?: number[] | null }
export interface Rig {
  floor_to_base_link: number
  cams: { head: CamRig; depth: { registered: boolean; reads_as: string; scale_m: number; corr: Corr; live_stride: number }; left: CamRig | null; right: CamRig | null }
  rates: { q_hz: number; depth_hz: number; head_hz: number; wrist_hz: number; lidar_hz: number; lidar_stride: number; world_s: number }
}

/** A scene as the eyes / the twin write it (scene.yaml; sim/tabletop.py): floor frame, metres. */
export interface SceneItem { name: string; kind?: string; shape?: string; dims: number[]; x: number; y: number; yaw?: number; rgba?: number[]; pose_std?: number[]; mass?: number; physics_source?: string
  mass_std?: number; physics_note?: string; memory_id?: string | null; aka?: string[] | null }
/** The item memory's summary for one item (roplay/storage/item_memory.py ItemRecord.summary): what the robot measured. */
export interface ItemMemory { id: string; name: string; mass_kg: number | null; mass_std_kg: number | null; weighed_n: number; consistent: boolean | null
  grasps: number; held: number; slipped: number; missed: number; success_rate: number | null; width_m: number | null }
export interface Scene { table?: { near_x: number; height: number; depth: number; length: number; y: number }; bin?: { x: number; y: number; z?: number; size: number[]; yaw?: number }; items?: SceneItem[]; obstacles?: { name: string; x: number; y: number; z: number; size: number[] }[] }

export interface LookObject { oid: string; label?: string | null; shape?: string; pose?: number[]; extents?: number[]; box2d?: number[]; colour?: number[]; flat?: boolean; held?: boolean; score?: number }
export interface LookMeta {
  stamp: string; phrase?: string | null; chosen?: string | null; files: Record<string, boolean>
  scene: Scene | null; view: { T: number[][]; intrinsics: number[]; size: [number, number]; lens: number[] | null; reading: { depth_t_mm?: number[]; depth_r_deg?: number[]; color_t_mm?: number[]; color_r_deg?: number[]; depth_scale?: number } } | null
  objects: LookObject[]; bin?: string | null; hits?: { oid?: string; score?: number; why?: string }[]
  legend: { i: number; oid: string; px: number }[]; times?: Times | null; joints?: Record<string, number> | null; mtime: number; error?: string
  memory?: Record<string, ItemMemory> | null  // by memory id, for the items the eyes matched to one
}

export interface PickTry { grip: string | null; ok: boolean | null; why?: string }
export interface Pick {
  name: string; mtime: number; t?: string; item?: string; label?: string; look?: string | null; scene: Scene | null; traj?: string | null; gate?: string | null
  rehearsal: {
    ok?: boolean | null; why?: string; summary?: string; grip?: string | null; tried?: number | null; notes: string[]; tries: PickTry[]
    held?: { grip?: string; arm?: string; result?: string; gap_m?: number; item_width_m?: number; grasp_tcp_base?: number[]; approach_base?: number[] } | null
    timing?: { plan_s?: number | null; rehearse_s?: number | null; total_s?: number | null; wall_s?: number | null } | null; t_sim_s?: number | null; hits?: unknown[]; violations?: unknown[]
  }
  real: { ok?: boolean | null; verdict?: string | null; why?: string | null; stage?: string | null; drop?: { ok?: boolean | null; verdict?: string | null; why?: string | null } | null; safety?: Record<string, number | boolean | null> | null } | null
}
export interface World {
  at: number
  look: { stamp: string; mtime: number; phrase?: string | null; chosen?: string | null; times?: Times | null } | null
  looking: { phrase?: string; since?: number } | null
  pick: Pick | null
  session: { name: string; mtime: number; live: boolean; real: boolean; closed?: boolean | null; rehearsals: { item: string; ok: boolean }[]; safety: Record<string, number | null> | null; violations: number } | null
}
