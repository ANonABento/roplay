/* The robot's faults on the page (plan console_redesign_1213 M3; lib/faults.ts holds the logic, the server the states):
   the faults chip in the chrome (with the chime), the fault drawer it opens (also the Clear fault primary's target), and
   the list itself, shown in the drawer and on Robot -> Health. Acknowledge and shelve go to the server from any page;
   every page follows its answer. Text redraws once a second at most (the ages). */
import { useEffect, useRef, useState } from 'react'
import { send } from '../lib/link'
import { now, useStore } from '../lib/store'
import { toggleFaults } from '../lib/chrome'
import { alarming, alarmIds, chimeDue, codeText, faultChip, rowWhen, shelved, STATE_WORD, type FaultRec, type FaultsMsg } from '../lib/faults'
import { chime } from './chime'
import { useTick } from './util'

const CHIP_TICK_MS = 1000

/** The faults chip: count and worst state; flashes while a fault is new; chimes (chime.ts) while unacknowledged. */
export function FaultsChip() {
  useTick(CHIP_TICK_MS)  // the ages and the escalation; a new fault list redraws at once (it comes only on a change)
  const m = useStore(s => s.faults), t = now(), c = faultChip(m, t)
  const last = useRef<{ at: number | null; ids: Set<string> }>({ at: null, ids: new Set() })
  useEffect(() => {
    if (chimeDue(m, t, last.current.at, last.current.ids)) { chime(c.level === 'loud'); last.current = { at: t, ids: alarmIds(m, t) } }
    else if (!m || !alarmIds(m, t).size) last.current = { at: null, ids: new Set() }
  })
  return <button className={'cx-chip cx-faults hit f-' + c.level} data-chip="faults" data-level={c.level} title={c.title + '\n(click: the fault list)'}
    onClick={() => toggleFaults()}><span className="cx-fi">{c.level === 'none' ? '✓' : c.level === 'nodata' ? '?' : '▲'}</span>{c.text}</button>
}

/** The drawer: every fault, acknowledge / shelve, what the vendor's log showed, and (M4) the guided clear. */
export function FaultDrawer() {
  const open = useStore(s => s.faultsOpen)
  if (!open) return null
  return <aside className="cx-drawer cx-fdrawer" aria-label="Robot faults">
    <div className="cx-dh"><b>Robot faults</b><span className="cx-note">the robot's own report; acknowledged, shelved and cleared from any page, logged</span>
      <button className="cx-x" aria-label="Close the fault list" onClick={() => toggleFaults(false)}>×</button></div>
    <div className="cx-dl"><FaultList /></div>
  </aside>
}

export function FaultList() {
  useTick(CHIP_TICK_MS)  // the ages; a changed list redraws at once
  const m = useStore(s => s.faults), t = now()
  if (!m) return <div className="cx-note cx-fl-pad">No fault list from the robot yet.</div>
  const unack = m.list.filter(r => r.state === 'unack' || r.state === 'rtn_unack')
  return <div className="cx-fl">
    <div className="cx-fl-top">
      <DataLine m={m} t={t} />
      {unack.length > 1 && <button className="cx-fix" onClick={() => send({ cmd: 'fault_ack' })}>Acknowledge all ({unack.length})</button>}
    </div>
    {m.list.length ? m.list.map(r => <FaultRow key={r.id} r={r} t={t} shelveMin={m.shelve_min} />)
      : <div className="cx-note cx-fl-pad">{m.nodata ? 'No data: the list cannot say "no faults" until the robot reports.' : 'The robot reports no fault.'}</div>}
    {m.log_scan && <ScanLine s={m.log_scan} />}
    {m.history.length > 0 && <details className="cx-fl-hist"><summary>Back to normal ({m.history.length})</summary>
      {m.history.map((r, i) => <div key={r.id + i} className="cx-fl-h"><span className="cx-tm">{new Date((r.cleared_at || r.acked_at || r.raised_at) * 1000).toTimeString().slice(0, 8)}</span>
        {r.text}{r.code ? ` (${codeText(r.code)})` : ''}{r.acked_by ? ` · acked by ${r.acked_by}` : ''}</div>)}
    </details>}
  </div>
}

function DataLine({ m, t }: { m: FaultsMsg; t: number }) {
  return <span className={'cx-fl-data' + (m.nodata ? ' nodata' : '')}>{m.nodata
    ? `NO DATA${m.data_at ? ` since ${new Date(m.data_at * 1000).toTimeString().slice(0, 8)}` : ''}: robot data is off or stale (no data is not "no faults")`
    : `live · robot report ${Math.max(0, t - (m.data_at || t)).toFixed(1)} s old`}</span>
}

function ScanLine({ s }: { s: NonNullable<FaultsMsg['log_scan']> }) {
  const since = new Date(s.since * 1000).toTimeString().slice(0, 5)
  return <div className="cx-note cx-fl-pad" title={s.dir}>Vendor log read when this page opened (no page had watched since {since}):{' '}
    {s.err ? `not read: ${s.err}` : !s.read.length ? `no vendor logs in ${s.dir}` : `${s.read.join(', ')} · ${s.found} fault line(s)`}
    {s.partial && ' · only the end of a big log was read: older lines not checked'}</div>
}

function FaultRow({ r, t, shelveMin }: { r: FaultRec; t: number; shelveMin: number[] }) {
  const [pick, setPick] = useState(false)
  const sh = shelved(r, t)
  return <div className={'cx-fl-row s-' + r.state + (alarming(r, t) ? ' alarm' : '') + (sh ? ' shelved' : '')} data-fault={r.id}>
    <div className="cx-fl-l1"><span className="cx-fl-st">{sh ? 'SHELVED' : STATE_WORD[r.state]}</span><b>{r.text}</b>{r.code ? <code>{codeText(r.code)}</code> : null}</div>
    <div className="cx-fl-l2"><span className="cx-tm">{r.source === 'robot' ? r.kind : r.source}{r.prio === 'high' ? ' · high' : ''}</span>{rowWhen(r, t)}</div>
    <div className="cx-fl-act">
      {(r.state === 'unack' || r.state === 'rtn_unack') && <button className="cx-fix" onClick={() => send({ cmd: 'fault_ack', id: r.id })}>Acknowledge</button>}
      {sh ? <button className="cx-fix still" onClick={() => send({ cmd: 'fault_unshelve', id: r.id })}>Unshelve</button>
        : pick ? <>{shelveMin.map(n => <button key={n} className="cx-fix still" onClick={() => { send({ cmd: 'fault_shelve', id: r.id, minutes: n }); setPick(false) }}>{n} min</button>)}
          <button className="cx-link" onClick={() => setPick(false)}>cancel</button></>
          : <button className="cx-link" title="Silence it for a while (logged): no chime, no flash; it still blocks until cleared" onClick={() => setPick(true)}>Shelve…</button>}
      {r.kind === 'estop' && r.present && <span className="cx-note">Release the e-stop: software cannot clear it</span>}
    </div>
  </div>
}
