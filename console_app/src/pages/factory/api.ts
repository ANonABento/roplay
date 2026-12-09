/* The browse pages' data: the factory's jobs and the library, as the server's read models give them
   (roplay/factory/view.py, roplay/library/view.py through roplay/runtime/g2/console/browse.py). GET only: these pages
   never send a command, on the safety socket or anywhere else. */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { ItemMemory } from '../../world/types'

export const ROUTES = {
  jobs: '/factory/jobs',
  job: (id: string) => `/factory/job/${encodeURIComponent(id)}`,
  library: '/library',
}
export const JOBS_POLL_MS = 5000     // the job list is read again this often while the page is open
export const RUNNING_POLL_MS = 3000  // an open job is read again this often while a run holds its lock

/** A file or a built preview the server hands out: `links[type]` + `path` is its URL. */
export interface Ref { type: string; path: string }
export type Links = Record<string, string>
export const refUrl = (links: Links | undefined, ref: Ref | undefined): string | null =>
  links && ref && links[ref.type] ? links[ref.type] + ref.path.split('/').map(encodeURIComponent).join('/') : null

export type Cell = string | number | boolean | null
/** A display block (roplay/viz/blocks.py): the page has one renderer per `kind` and shows an unknown kind as JSON. */
export interface Block {
  kind: string; title?: string; source?: string; note?: string
  rows?: Cell[][]; columns?: string[]; total?: number
  text?: string; data?: unknown; ref?: Ref
  primitive?: string; dims?: number[]; rgb?: number[] | null
  plans?: Plan[]; frame?: string
  episodes?: Episode[]
}
export interface Footprint { x: number; y: number; size: [number, number]; yaw?: number }
export interface PlanItem { name: string; kind: string; shape: string; dims: number[]; x: number; y: number; yaw: number; rgb: number[]; task: boolean }
export interface Plan {
  title: string; ok: boolean | null; problems: string[]
  table: Footprint & { height: number }; bin: Footprint & { on_table: boolean }; items: PlanItem[]; obstacles: (Footprint & { name: string })[]
}
export interface Phase { name: string; key: string; t0: number; t1: number }
export interface Episode { title: string; ok: boolean | null; label: string; task: string; duration_s: number; phases: Phase[]; series: { name: string; points: [number, number][] }[] }

export interface StageRow {
  stage: string; index?: number; state: string; reason: string; stub: boolean; impl: string
  finished_at: string; started_at?: string; duration_s: number | null
  dir?: string; verdict?: string | null; inputs_hash?: string; outputs_hash?: string; options?: Record<string, unknown>
  files?: { path: string; ref: string; bytes: number }[]; files_total?: number; blocks?: Block[]; has_visuals?: boolean
}
export interface JobSummary {
  job_id: string; dir: string; task_id?: string; request?: string; route?: string; route_reason?: string
  state: string; stopped_at?: string | null; reason: string; needs?: unknown; stubs: string[]; stages: StageRow[]
  status_source?: string; created_at: string; updated_at: string; running?: boolean; items?: string[]; duration_s?: number; error?: boolean
}
export interface JobList { root: string; exists: boolean; jobs: JobSummary[]; stage_order: string[] }
export interface LogEvent { t?: string; event?: string; stage?: string; [k: string]: unknown }
export interface JobDetail extends JobSummary { spec: Record<string, unknown>; log: LogEvent[]; log_total: number; log_file: string; links: Links }

export interface CardRef { collection: string; id: string }
/** mem: the item memory's summary (the same record the plan pane's item card reads), for a remembered item. */
export interface Card { id: string; title: string; subtitle: string; tags: string[]; shape: Block | null; mem: ItemMemory | null; blocks: Block[]; refs: CardRef[] }
export interface Collection { id: string; title: string; source: string; note: string; cards: Card[]; error: string | null }
export interface Section { id: string; title: string; collections: Collection[] }
export interface Library { sections: Section[] }

export async function getJson<T>(url: string): Promise<T> {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url}: ${r.status} ${(await r.text().catch(() => '')).slice(0, 200) || r.statusText}`)
  return r.json() as Promise<T>
}

export interface Loaded<T> { data: T | null; err: string | null; loading: boolean; reload: () => void }
/** GET `url` as JSON; again every `pollMs` (0 / none: once), and on reload(). A null url loads nothing. The last good
 *  answer stays on screen while the next one loads or fails (the error is shown beside it). */
export function useJson<T>(url: string | null, pollMs = 0): Loaded<T> {
  const [st, setSt] = useState<{ url: string | null; data: T | null; err: string | null; loading: boolean }>({ url, data: null, err: null, loading: !!url })
  const seq = useRef(0)
  const load = useCallback(() => {
    if (!url) { setSt({ url, data: null, err: null, loading: false }); return }
    const mine = ++seq.current
    setSt(s => ({ url, data: s.url === url ? s.data : null, err: null, loading: true }))
    getJson<T>(url).then(
      data => { if (mine === seq.current) setSt({ url, data, err: null, loading: false }) },
      e => { if (mine === seq.current) setSt(s => ({ ...s, err: String(e.message || e), loading: false })) })
  }, [url])
  useEffect(() => {
    load()
    if (!url || !pollMs) return
    const t = setInterval(load, pollMs)
    return () => clearInterval(t)
  }, [load, url, pollMs])
  return { data: st.url === url ? st.data : null, err: st.err, loading: st.loading, reload: load }
}
