/* The world's read-outs, drawn inside the 3D view (top right). One line: each item of the look as a chip (its colour,
   name, state), the arm's speed against its cap, the tube, commands refused. A click (or I) opens the rest under it:
   item cards (a crop from the look with its mask), the arm's gauges (tube, speed, the lookahead lead, the speed
   class), the hand (holding / empty, the contact watch) and safety so far as sparklines. Words are on hover. */
import { useEffect, useState } from 'react'
import { onKey } from '../lib/safety'
import { prefs } from '../lib/store'
import { useStore } from '../lib/store'
import { armState } from '../lib/arm'
import { itemCards, memLine, type ItemMem, type ItemState } from './items'
import { armLine } from './armline'
import { set3, use3 } from './store3'
import { Gauge, ItemIcon, Spark } from './viz'
import { LookPicture } from './Pictures'
import { itemColours } from './palette'
import { Badge, STATUS_TIP, STATUS_WORD, useLiveVer, useLookLabel } from './Source'
import { LIVE } from './livestate'

const STATE_WORD: Record<ItemState, string> = { seen: 'seen', chosen: 'chosen', rehearsed: 'rehearsed', picking: 'picking', held: 'held', binned: 'in bin', failed: 'failed' }

export function WorldHud() {
  const [open, setOpen] = useState(() => prefs.get('hud', false))
  const flip = () => setOpen(o => { prefs.set('hud', !o); return !o })
  useEffect(() => onKey(k => { if (k === 'i') { flip(); return true } return false }), [])
  return <aside className={'hud3' + (open ? ' open' : '')} onPointerDown={e => e.stopPropagation()} onWheel={e => e.stopPropagation()} onDoubleClick={e => e.stopPropagation()}>
    <Line open={open} flip={flip} />
    {open && <div className="hudmore"><Items /><ArmGauges /><Hand /><SafetySoFar /></div>}
  </aside>
}

/** The one line: items, speed, tube, refused. */
function Line({ open, flip }: { open: boolean; flip: () => void }) {
  const look = use3(s => s.look), pick = use3(s => s.world?.pick || null), sess = use3(s => s.world?.session), arm = useStore(s => s.arm), focus = use3(s => s.focusItem)
  const cards = itemCards(look, pick, arm), cols = itemColours(look?.legend || [], look?.chosen), A = armLine(arm, sess)
  return <div className="hudline">
    {cards.map(c => <button key={c.name} className={'hchip ' + c.state + (focus === c.name ? ' foc' : '')} title={`${c.name} (${c.kind}): ${c.why}. Click: show it alone`}
      onClick={() => set3({ focusItem: focus === c.name ? null : c.name, stage: focus === c.name ? null : 'fit' })}>
      <i style={{ background: cols[c.name] || '#64748b' }} />{c.name}<small>{STATE_WORD[c.state]}</small></button>)}
    {!cards.length && <span className="hnone">no items seen</span>}
    <span className="hsp" />
    <button className="hnums" onClick={flip} aria-expanded={open} title={A.title + '\nClick or I: ' + (open ? 'hide' : 'show') + ' the gauges, the hand and the safety history'}>
      <span className={'hn ' + A.speedLevel}><b className="num">{A.speed}</b><small>/{A.cap} rad/s</small></span>
      <span className={'hn ' + A.tubeLevel}><b className="num">{A.tube}</b><small>/{A.tubeR} mrad</small></span>
      <span className={'hn ' + (A.refused ? 'bad' : '')}><b className="num">{A.refused}</b><small>refused</small></span>
      <span className="hcar">{open ? '▴' : '▾'}</span>
    </button>
  </div>
}

function Items() {
  const look = use3(s => s.look), pick = use3(s => s.world?.pick || null), arm = useStore(s => s.arm), focus = use3(s => s.focusItem)
  const cards = itemCards(look, pick, arm), cols = itemColours(look?.legend || [], look?.chosen)
  const L = useLookLabel(); useLiveVer()
  const live = (n: string) => LIVE.look === look?.stamp ? LIVE.items.find(x => x.name === n)?.check.status : undefined
  return <section className="sec3">
    <h3>Items<small>{look ? <>{cards.length} · <Badge L={L} /></> : 'no look'}</small></h3>
    <div className="cards3">
      {cards.map(c => { const st = live(c.name); return <button key={c.name} className={'card3 look ' + c.state + (focus === c.name ? ' foc' : '')} style={{ ['--ic' as string]: cols[c.name] || '#64748b' }}
        title={`${c.name} (${c.kind}): ${c.why}${c.std ? ` · ±${(2 * c.std[0] * 1000).toFixed(0)} mm` : ''}${memTip(c.mem)}\nThe picture is the look's own frame (${L?.text || ''}), not live.${st ? '\nLive check: ' + STATUS_TIP[st] : ''}`}
        onClick={() => set3({ focusItem: focus === c.name ? null : c.name, stage: focus === c.name ? null : 'fit' })}>
        <LookPicture mode="masks" focus={c.name} crop names={false} className="thumb3" />
        <span className="cst"><ItemIcon s={c.state} /></span>
        <span className="cn">{c.name}</span>
        <span className="cw">{STATE_WORD[c.state]}</span>
        {c.mem && <span className={'cmem ' + c.mem.source}>{memLine(c.mem)}</span>}
        {st && <span className={'clive ' + st.replace(/[^a-z]/g, '')}>{STATUS_WORD[st]}</span>}
      </button> })}
      {!cards.length && <div className="hint">The eyes' newest look lists its items here.</div>}
    </div>
  </section>
}

const SOURCE_TIP: Record<string, string> = {
  measured: 'weighed by the arm on earlier picks of this item (item memory)', typical: 'a standard form with a cited number (typical.yaml)',
  catalogue: "the object library's band for its kind", vlm: "the VLM's guess", default: 'density x the fitted size (nothing better known)' }

function memTip(m: ItemMem | null): string {
  if (!m) return ''
  const rate = m.rate == null ? '' : ` (${Math.round(m.rate * 100)} %)`
  return `\nMass ${m.mass_g ?? '?'}${m.std_g ? ' ± ' + m.std_g : ''} g: ${SOURCE_TIP[m.source] || m.source}${m.weighed ? `, weighed ${m.weighed}x` : ''}` +
    (m.grasps ? `\nGrasps remembered: ${m.held} of ${m.grasps} held${rate}` : '') + (m.note ? `\n${m.note}` : '')
}

function ArmGauges() {
  const a = useStore(s => s.arm)
  const st = armState(a), T = a?.tracking, L = a?.lookahead
  const cls = T?.class, clsV = cls ? a?.speed?.classes?.[cls]?.vel_rad_s : null
  return <section className="sec3">
    <h3>Arm<small className={'aw ' + st.level} title={st.title}>{st.word}</small></h3>
    <div className="gauges3">
      <Gauge v={T?.tube_now_mrad} max={T?.tube_rad != null ? T.tube_rad * 1000 : null} worst={T?.tube_max_mrad} label="tube" unit="mrad"
        title={T?.tube_rad != null ? `${(T.tube_now_mrad ?? 0).toFixed(1)} of ${(T.tube_rad * 1000).toFixed(0)} mrad (worst ${(T.tube_max_mrad ?? 0).toFixed(1)}): how far the command is from the rehearsed path; at the radius the arm stops` : 'No tube: not on a rehearsed path'} />
      <Gauge v={T?.moving ? T.speed_now_rad_s ?? 0 : 0} max={a?.speed?.cap_rad_s} worst={T?.top_speed_rad_s} warn={0.9} bad={1.01} label="speed" unit="rad/s"
        title={`Fastest joint now against the cap in force (${a?.speed?.cap_rad_s?.toFixed(2) ?? '—'} rad/s, ${a?.speed?.mode || '—'}); the tick shows the run's top`} />
      <Gauge v={L?.on ? L.lead_now_mrad ?? 0 : null} max={L?.on ? Math.max(20, (L.lead_max_mrad ?? 0) * 1.25) : null} worst={L?.lead_max_mrad} warn={2} bad={3} label="lead" unit="mrad"
        title={L?.on ? `Lookahead: commands sent ahead of the plan by the arm's lag (${L.mode}, ${L.source || ''})` : 'Lookahead off'} />
      <div className={'cls3 ' + (cls || 'none')} title={cls ? `Speed class ${cls}${clsV != null ? ` (≤ ${clsV.toFixed(2)} rad/s)` : ''}` : 'No class: idle, or a replay / line not class-timed'}>
        <span>{cls || '—'}</span>{clsV != null && <small className="num">{clsV.toFixed(2)}</small>}
      </div>
    </div>
  </section>
}

function Hand() {
  const a = useStore(s => s.arm), H = a?.hand, c = H?.contact
  const alarm = (c?.now_would_stop_ticks ?? 0) > 0
  const g = H?.last_grip
  return <section className="sec3 hand3">
    <div className={'hic ' + (H?.holding ? 'full' : 'empty')} title={H?.holding ? `Holding ${H.holding}${H.holding_arm ? ' (' + H.holding_arm + ')' : ''}` : H ? 'Hand empty' : 'No arm process'}>
      <svg viewBox="0 0 32 32" width="30" height="30"><path d="M8 18c0-2 1.6-3.5 3.5-3.5h9c1.9 0 3.5 1.5 3.5 3.5v5a3 3 0 01-3 3H11a3 3 0 01-3-3z" /><path d="M12 14.5V8M20 14.5V8" />{H?.holding && <rect x="12.5" y="17" width="7" height="6" rx="1.5" className="obj" />}</svg>
      <span>{H?.holding || (H ? 'empty' : '—')}</span>
    </div>
    {g && <div className={'grip3 ' + (g.result === 'held' ? (g.stall_warning ? 'warn' : 'ok') : 'bad')} title={`Last grip ${g.item} · ${g.grip} · ${g.result}${g.stall_warning ? ' · ' + g.stall_warning : ''}`}>
      <span className="mono">{g.grip?.replace(/^[lr]:/, '')}</span>{g.gap_m != null && <span className="num">{(g.gap_m * 1000).toFixed(0)}{g.item_width_m != null ? `/${(g.item_width_m * 1000).toFixed(0)}` : ''} mm</span>}
    </div>}
    <div className={'cw3 ' + (alarm ? 'alarm' : c?.moves_would_stop ? 'warn' : c?.on ? 'ok' : 'off')}
      title={alarm ? `Contact watch: WOULD HAVE STOPPED (${c?.now_would_stop_ticks} ticks)${c?.now_first?.why ? ': ' + c.now_first.why : ''}. Logging only.` : c?.on ? `Contact watch quiet · ${c.moves_would_stop ?? 0} of ${c.moves ?? 0} moves would have stopped` : 'Contact watch off'}>
      <svg viewBox="0 0 16 16" width="16" height="16"><path d="M8 1.8l6.5 11.5h-13z" /><path d="M8 6v3.6M8 11.4v.4" /></svg>
      <span className="num">{alarm ? c?.now_would_stop_ticks : c?.moves_would_stop ?? 0}</span>
    </div>
  </section>
}

function SafetySoFar() {
  const h = use3(s => s.hist), sess = use3(s => s.world?.session), arm = useStore(s => s.arm)
  const S = sess?.safety, last = h.slice(-240)
  const refused = (arm?.tracking?.refused ?? 0) + (sess?.violations ?? 0)
  return <section className="sec3">
    <h3>Safety so far<small>{sess?.live ? 'live session' : sess ? 'last session' : '—'}</small></h3>
    <Spark label="tube" data={last.map(x => x.tube)} limit={last.length ? last[last.length - 1].tubeR : null} fmt={v => v.toFixed(0)} title="The tube (mrad) over the last minute; the dashed line is its radius" />
    <Spark label="speed" data={last.map(x => x.speed)} limit={last.length ? last[last.length - 1].cap : null} title="Fastest joint (rad/s) over the last minute; dashed: the cap" />
    <Spark label="lead" data={last.map(x => x.lead)} fmt={v => v.toFixed(0)} title="Lookahead lead (mrad)" />
    <div className="chips3">
      <span className={'chip3 ' + (refused ? 'bad' : 'ok')} title="Commands the arm's checks refused (this session)"><b className="num">{refused}</b> refused</span>
      <span className="chip3" title="Commands checked so far (session)"><b className="num">{S?.commands_checked ?? arm?.tracking?.checked ?? '—'}</b> checked</span>
      <span className={'chip3 ' + ((S?.clipped_ticks ?? arm?.tracking?.clipped_ticks ?? 0) ? 'warn' : '')} title="Ticks the Servo shortened"><b className="num">{S?.clipped_ticks ?? arm?.tracking?.clipped_ticks ?? 0}</b> clipped</span>
      <span className={'chip3 ' + ((S?.ticks_near_watchdog ?? 0) ? 'warn' : '')} title="Ticks near the watchdog"><b className="num">{S?.ticks_near_watchdog ?? 0}</b> late</span>
      {S?.top_speed_rad_s != null && <span className="chip3" title="Top speed sent / cap (rad/s)"><b className="num">{Number(S.top_speed_rad_s).toFixed(2)}</b>/{Number(S.speed_cap_rad_s ?? 0).toFixed(2)}</span>}
    </div>
  </section>
}
