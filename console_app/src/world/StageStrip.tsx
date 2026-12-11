/* The pipeline strip: capture -> segment -> 3D -> fit -> twin -> rehearse -> replay, a coloured dot and a time each.
   A click picks the stage: the 3D world shows what it made (world3d.STAGE_VIEW) and flies there, and the stage's
   own picture opens over the world (StageCard). Words only on hover. */
import { useEffect, useState } from 'react'
import { useStore } from '../lib/store'
import { onKey } from '../lib/safety'
import { send } from '../lib/link'
import { current, fmtSecs, pipeline, STAGES, type StageId, type StageRow } from './pipeline'
import { get3, set3, use3 } from './store3'
import { Dot, Gauge, ItemIcon } from './viz'
import { LookPicture } from './Pictures'
import { sceneDiff } from './items'
import { gripMarks } from './grips'
import { itemColours } from './palette'
import { Badge, useLookLabel, useRehearsalLabel } from './Source'

export function useStages(): StageRow[] {
  const world = use3(s => s.world), arm = useStore(s => s.arm)
  return pipeline(world, arm)
}

export function PipelineStrip() {
  const rows = useStages(), sel = use3(s => s.stage), cur = current(rows), looking = use3(s => s.world?.looking)
  useEffect(() => onKey(k => {  // 1-7 pick a stage, Esc lets go
    if (/^[1-7]$/.test(k)) { const id = STAGES[+k - 1]; set3({ stage: get3().stage === id ? null : id }); return true }
    if (k === 'escape') { set3({ stage: null, focusItem: null }); return true }
    return false
  }), [])
  return <div className="pipe3" role="toolbar" aria-label="Pipeline">
    {rows.map((r, i) => <div key={r.id} className="pstep">
      {i > 0 && <span className={'pline ' + (rows[i - 1].state === 'ok' ? 'ok' : '')} />}
      <button className={'pst ' + r.state + (sel === r.id ? ' sel' : '') + (cur === r.id ? ' cur' : '')} onClick={() => set3({ stage: sel === r.id ? null : r.id })}
        title={`${r.label}: ${r.state}${r.secs != null ? ' · ' + fmtSecs(r.secs) : ''}\n${r.detail}\n(key ${i + 1}: show it in the world)`}>
        <Dot state={r.state} /><span className="pn">{r.label}</span>{r.secs != null && <span className="pt num">{fmtSecs(r.secs)}</span>}
      </button>
    </div>)}
    <span className="pspacer" />
    {looking?.phrase && <span className="plook" title="The eyes are looking now">“{looking.phrase}”</span>}
    <LookNow busy={!!looking?.phrase} />
  </div>
}

/** LOOK NOW: a fresh eyes look on demand (the server's look_now: the look a session takes, no session needed, nothing
    moves). Its stages, picture and checks then fill the strip like any look's. Off while a session is live (its own
    looks show) or a look is running. */
function LookNow({ busy }: { busy: boolean }) {
  const live = useStore(s => s.session.live), running = useStore(s => s.session.looking_now as string | null | undefined)
  const [phrase, setPhrase] = useState('')
  const off = live || busy || !!running
  const go = () => { if (!off) send({ cmd: 'look_now', phrase: phrase.trim() }) }
  return <span className="plooknow">
    <input value={phrase} onChange={e => setPhrase(e.target.value)} placeholder="the items" maxLength={80} disabled={off}
      onKeyDown={e => { e.stopPropagation(); if (e.key === 'Enter') go() }} aria-label="What to look for" />
    <button onClick={go} disabled={off}
      title={live ? 'A session is live: its own looks show here' : running ? `Looking for “${running}”…` :
        'Take a fresh look now: capture, segment, 3D, fit (~20-30 s). Nothing moves.'}>
      {running ? 'Looking…' : 'Look now'}</button>
  </span>
}

/** The picked stage's own picture, over the world's corner. */
export function StageCard() {
  const sel = use3(s => s.stage), rows = useStages(), LL = useLookLabel(), RL = useRehearsalLabel()
  if (!sel) return null
  const r = rows.find(x => x.id === sel)!
  const src = ['capture', 'segment', '3d', 'fit'].includes(sel) ? LL : sel === 'replay' ? null : RL
  return <div className="scard3" onPointerDown={e => e.stopPropagation()}>
    <div className="sch"><Dot state={r.state} /><b>{r.label}</b>{r.secs != null && <span className="num">{fmtSecs(r.secs)}</span>}<Badge L={src} short />
      <span className="sp" /><button className="x" onClick={() => set3({ stage: null, focusItem: null })} title="Close (Esc)">×</button></div>
    <div className="scb" title={r.detail}><StageBody id={sel} /></div>
  </div>
}

function StageBody({ id }: { id: StageId }) {
  const look = use3(s => s.look), focus = use3(s => s.focusItem), pick = use3(s => s.world?.pick), arm = useStore(s => s.arm)
  const chosen = focus || look?.chosen || null
  if (id === 'capture') return <div className="two"><LookPicture mode="color" /><LookPicture mode="depth" /></div>
  if (id === 'segment') return <LookPicture mode="masks" />
  if (id === '3d') return <LookPicture mode="depth" />
  if (id === 'fit') return <div className="two"><LookPicture mode="masks" focus={chosen} crop /><FitChips name={chosen} /></div>
  if (id === 'twin') return <TwinDiff />
  if (id === 'rehearse') return <Grips />
  const T = arm?.tracking
  return <div className="replay3">
    <Gauge v={T?.tube_now_mrad} max={T?.tube_rad != null ? T.tube_rad * 1000 : null} worst={T?.tube_max_mrad} label="tube" unit="mrad" title="How far the arm is from the rehearsed path (worst joint) against the tube" />
    <Gauge v={T?.moving ? T.speed_now_rad_s : 0} max={arm?.speed?.cap_rad_s} worst={T?.top_speed_rad_s} warn={0.9} bad={1.01} label="speed" unit="rad/s" title="Fastest joint against the cap in force" />
    <div className="rv">{pick?.real ? <><ItemIcon s={pick.real.ok ? (pick.real.drop?.ok ? 'binned' : 'held') : 'failed'} /><span title={pick.real.why || ''}>{pick.real.verdict || (pick.real.ok ? 'done' : 'failed')}</span></> : <span className="hint">arm (solid) vs rehearsal ghost (blue)</span>}</div>
  </div>
}

function FitChips({ name }: { name: string | null }) {
  const look = use3(s => s.look)
  const it = look?.scene?.items?.find(i => i.name === name), o = look?.objects.find(x => x.oid === name)
  if (!it) return <div className="hint">no fitted item</div>
  const cm = (v: number) => (v * 100).toFixed(1)
  return <div className="fit3">
    <div className="fname">{it.name}<small>{it.kind || o?.label || ''}</small></div>
    <div className="fdim num" title="The fitted shape's size (cm)">{it.shape === 'cylinder' ? `⌀${cm(2 * it.dims[0])} × ${cm(it.dims[1])}` : it.dims.map(cm).join(' × ')}</div>
    {it.pose_std && <div className="fstd num" title="2σ of where the eyes put it (position) and its turn (yaw)">±{(2 * it.pose_std[0] * 1000).toFixed(0)} mm · ±{(2 * (it.pose_std[1] || 0) * 180 / Math.PI).toFixed(0)}°</div>}
    {o?.score != null && <div className="fstd num" title="The segmenter's score">score {o.score.toFixed(2)}</div>}
  </div>
}

function TwinDiff() {
  const look = use3(s => s.look), pick = use3(s => s.world?.pick)
  if (!pick?.scene) return <div className="hint">no twin from this look yet</div>
  const d = sceneDiff(look?.scene || null, pick.scene), cols = itemColours(look?.legend || [], look?.chosen), sc = pick.scene
  const it = sc.items?.find(i => i.name === pick.item)
  return <div className="diff3">
    <div className="dsum" title="What the twin holds: the table, the bin, the items, the obstacles from depth; the picked item's mass and friction (fail-safe in the rehearsal)">
      <span className={'chip3 ' + (sc.table ? 'ok' : '')}><b>{sc.table ? '✓' : '—'}</b>table</span>
      <span className={'chip3 ' + (sc.bin ? 'ok' : '')}><b>{sc.bin ? '✓' : '—'}</b>bin</span>
      <span className="chip3"><b className="num">{sc.items?.length ?? 0}</b>items</span>
      <span className="chip3"><b className="num">{sc.obstacles?.length ?? 0}</b>obstacles</span>
      {it?.mass != null && <span className="chip3"><b className="num">{(it.mass * 1000).toFixed(0)}</b>g</span>}
    </div>
    {d.map(x => <div key={x.name} className={'dr ' + x.change} title={`${x.name}: ${x.change}${x.change === 'moved' ? ` ${(x.moved_m * 1000).toFixed(0)} mm, ${x.yaw_deg.toFixed(0)}°` : x.change === 'resized' ? ` ${x.size_pct.toFixed(0)} %` : ''}`}>
    <i style={{ background: cols[x.name] || '#64748b' }} /><span>{x.name}</span>
    <b>{x.change === 'same' ? '=' : x.change === 'moved' ? `↦ ${(x.moved_m * 1000).toFixed(0)} mm` : x.change === 'resized' ? `⤢ ${x.size_pct.toFixed(0)}%` : x.change === 'added' ? '+' : '−'}</b>
  </div>)}</div>
}

function Grips() {
  const pick = use3(s => s.world?.pick)
  const marks = gripMarks(pick || null, pick?.scene || null)
  if (!pick) return <div className="hint">no rehearsal yet</div>
  const n = (s: string) => marks.filter(m => m.status === s).length
  return <div className="grips3">
    <div className="gsum"><span className="g ok" title="held">{n('chosen')}</span><span className="g tried" title="tried in the rehearsal, failed">{n('tried')}</span><span className="g dropped" title="dropped by the planner">{n('dropped')}</span>
      <ItemIcon s={pick.rehearsal.ok ? 'rehearsed' : 'failed'} /><b className="mono">{pick.rehearsal.grip || '—'}</b></div>
    <div className="glist">{marks.map(m => <span key={m.name} className={'gm ' + m.status} title={`${m.name}: ${m.why}`}>{m.name.replace(/^[lr]:/, '')}</span>)}</div>
  </div>
}
