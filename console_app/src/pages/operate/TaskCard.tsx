/* The task card, at the top of Live's side column (plan console_redesign_1213 f1, M8): what the robot is doing now and
   why it said no.
   - The sticky refusal (user Q9): the newest refusal, any source (the console, the bench, the brain, a voice tool, the
     player), amber, with its fix, until this page's next action or Dismiss (task.ts stickyRefusal). While this card is
     on screen, the refusal it shows is not also a toast (polish 12-14 #4); it is in Activity as always.
   - Then the task's own card: talk (phase, the last turn's latency, the gestures the brain was offered), pick (the item,
     the arm's step, the rehearsal's verdict, the last failure in the tool's own words, commands the arm refused),
     gesture (the play's progress), nav (the base's job, how far, Stop base; M10), rally (the stage, the person watch,
     the paddle's clearances, the pass lines live, then the newest runs' verdicts; M11), or idle (what to do next).
   Redrawn at most TASK_HZ (the conversation model is read, not subscribed); reads only what the page already has. */
import { useLayoutEffect, useState } from 'react'
import { describe } from '../../lib/events'
import { model, type Item } from '../../lib/conv'
import { stickyHost, stickyRefusal, turnTimes, type Task } from '../../lib/task'
import { armState } from '../../lib/arm'
import { get, goTo, set, useStore } from '../../lib/store'
import { send } from '../../lib/link'
import { jobLabel, laneState, progress } from '../../lib/navmap'
import { lineRows, personView, rallyState, stageTitle, PERSON_STOP_M, type Line as RLine } from '../../lib/rally'
import { useJson } from '../../lib/http'
import { LAYOUTS, type LayoutId } from '../../lib/layouts'
import { FixButton } from '../../ui/Chrome'
import { toggleDrawer } from '../../lib/chrome'
import { paletteLabel } from '../../lib/keymap'

const PHASE: Record<string, string> = { customer: 'the customer is speaking', thinking: 'thinking', speaking: 'speaking', idle: 'listening' }
const PALETTE = paletteLabel(/Mac|iPhone|iPad/.test(navigator.platform))
const f1 = (x: number | null | undefined) => x == null ? '—' : x.toFixed(1)
const msText = (x: number | null) => x == null ? '—' : `${x} ms`

export function TaskCard({ task, layout }: { task: Task; layout: LayoutId }) {
  return <section className="lv-card" aria-label="The task" data-task={task.kind} data-layout={layout}>
    <Refusal />
    {task.kind === 'talk' ? <Talk /> : task.kind === 'pick' ? <Pick task={task} /> : task.kind === 'gesture' ? <Gesture task={task} /> : task.kind === 'nav' ? <Nav /> : task.kind === 'rally' || layout === 'rally' ? <Rally /> : <Idle layout={layout} />}
  </section>
}

function Refusal() {
  useLayoutEffect(() => { stickyHost.n++; return () => { stickyHost.n-- } }, [])
  const events = useStore(s => s.events), me = useStore(s => s.page)
  const [dismissed, setDismissed] = useState<Set<string>>(() => new Set())
  const ev = stickyRefusal(events, me, dismissed)
  if (!ev) return null
  const id = ev.boot + ':' + ev.seq
  return <div className="lv-ref" role="alert" data-refusal={ev.source || 'console'}>
    <div className="lv-refh"><b>{describe(ev, me)}</b>
      <button className="lv-x" aria-label="Dismiss" title="Dismiss (it stays in Activity)" onClick={() => setDismissed(d => new Set(d).add(id))}>×</button></div>
    <div className="lv-refm">{ev.source || 'console'} · {new Date(ev.at * 1000).toTimeString().slice(0, 8)} · stays until your next action</div>
    <div className="lv-refa"><FixButton fix={ev.fix} /><button className="lv-link" onClick={() => toggleDrawer(true)}>Just before (Activity)</button></div>
  </div>
}

function Row({ k, children, title }: { k: string; children: React.ReactNode; title?: string }) {
  return <div className="lv-row" title={title}><span className="lv-k">{k}</span><span className="lv-v">{children}</span></div>
}

/** The newest customer turn and the reply after it (the conversation model). */
function lastTurn(): { cust: Item | null; bot: Item | null } {
  let bot: Item | null = null
  for (let i = model.items.length - 1; i >= 0; i--) {
    const it = model.items[i]
    if (it.kind === 'bot' && !bot) bot = it
    if (it.kind === 'cust') return { cust: it, bot }
  }
  return { cust: null, bot }
}

function Talk() {
  const offered = useStore(s => s.session.skills_offered) as { gestures?: string[]; tools?: string[] } | undefined
  const { cust, bot } = lastTurn(), t = turnTimes((cust?.chips || []).map(c => c.t), (bot?.chips || []).map(c => c.t))
  return <>
    <h3 className="lv-h">Talk<small>{PHASE[model.phase] || model.phase}</small></h3>
    <Row k="last turn" title="The newest turn: speech to text, the brain's first token and whole reply, the voice's first audio">
      {cust ? <>stt {msText(t.stt)} · llm 1st {msText(t.llm1st)} · reply {msText(t.llm)} · first audio {msText(t.firstAudio)}</> : 'no turn yet'}</Row>
    <Row k="gestures" title="What the brain was offered (the persona × scenario skill set, Session → Skills)">
      {offered ? (offered.gestures || []).length ? (offered.gestures || []).join(' · ') : 'none offered' : 'the session has not said yet'}</Row>
    {offered?.tools && <Row k="tools">{offered.tools.join(' · ') || 'none'}</Row>}
  </>
}

function Pick({ task }: { task: Task }) {
  const arm = useStore(s => s.arm)
  const A = armState(arm), T = arm?.tracking || {}, H = arm?.hand || {}
  const reh = [...model.timings].reverse().find(x => x.reh)?.reh
  const fail = [...model.items].reverse().find(x => x.kind === 'arm' && (x.status === 'bad' || x.status === 'stop'))
  const item = task.detail || H.last_grip?.item || H.holding || null
  return <>
    <h3 className="lv-h">Pick<small>{task.pushed ? task.label : 'no pick running'}</small></h3>
    <Row k="item">{item || '—'}{H.holding ? <> · holding {H.holding}</> : null}</Row>
    <Row k="arm" title={A.title}>{A.word}{T.class ? ` · ${T.class}` : ''}{H.activity ? ` · ${H.activity}` : ''}</Row>
    <Row k="rehearsal" title="The newest look's twin rehearsal (the pick's own gate)">
      {reh ? <span className={reh.ok ? '' : 'lv-tbad'}>{reh.item || 'item'} {reh.ok ? 'PASS' : 'FAIL'} · plan {f1(reh.plan_s)} s · rehearse {f1(reh.rehearse_s)} s{(reh.tries ?? 1) > 1 ? ` · ${reh.tries} tries` : ''}</span> : 'none yet'}</Row>
    {fail && <Row k="last stop" title="The newest pick that stopped or failed, in the tool's own words (the rehearsal's explain text)">
      <span className={fail.status === 'bad' ? 'lv-tbad' : 'lv-twarn'}>{fail.text}{fail.say ? ` — ${fail.say}` : ''}</span></Row>}
    {(T.refused || 0) > 0 && <Row k="arm refused" title="Commands the arm's own checks refused this session">{T.refused}{T.last_refused ? ` · last: ${T.last_refused}` : ''}</Row>}
  </>
}

function Gesture({ task }: { task: Task }) {
  const p = useStore(s => s.skillProgress)
  const frac = p && p.duration_s > 0 ? Math.max(0, Math.min(1, p.t_plan / p.duration_s)) : null
  return <>
    <h3 className="lv-h">Gesture<small>{task.label}</small></h3>
    {p ? <>
      <div className="lv-prog" title="The plan's time played so far"><i style={{ width: `${(frac ?? 0) * 100}%` }} /></div>
      <Row k="progress">{p.state} · {f1(p.t_plan)} of {f1(p.duration_s)} s planned{p.n ? ` · tick ${p.k}/${p.n}` : ''}</Row>
    </> : <Row k="running">{task.detail || 'the voice\'s gesture'} (the voice session plays it; no tick progress is sent for it)</Row>}
  </>
}

function Nav() {
  const nav = useStore(s => s.nav)
  const p = progress(nav, Date.now() / 1000)
  return <>
    <h3 className="lv-h">Nav<small>{nav?.live ? jobLabel(nav.job) : laneState(nav).why}</small></h3>
    {p?.frac != null && <div className="lv-prog" title="Share of the way done, from where it began"><i style={{ width: `${p.frac * 100}%` }} /></div>}
    {p && <Row k="progress">{p.dist != null ? `${p.dist.toFixed(2)} m to go` : 'no target'}{p.speed != null ? ` · ${p.speed.toFixed(2)} m/s` : ''}{p.secs != null ? ` · ${p.secs.toFixed(0)} s` : ''}</Row>}
    {nav?.target && <Row k="to">{nav.target.name}</Row>}
    {nav?.last && <Row k="last"><span className={nav.last.status === 'done' ? '' : nav.last.status === 'stopped' ? 'lv-twarn' : 'lv-tbad'}>{jobLabel(nav.last.job)} · {nav.last.status}{nav.last.why ? `: ${nav.last.why}` : ''}</span></Row>}
    <div className="lv-refa">
      <button className="lv-btn" data-act="nav-stop" disabled={!nav?.live || !nav.job} title="Stop the base now (any page). PAUSE stops it too" onClick={() => send({ cmd: 'nav_stop' })}>■ Stop base</button>
      <button className="lv-btn" onClick={() => goTo('places')}><kbd>P</kbd> Places</button>
    </div>
  </>
}

function Rally() {
  const r = useStore(s => s.rally)
  const st = rallyState(r), pv = personView(r?.person), pad = r?.paddle
  const newest = r?.runs?.[0]?.name
  const done = useJson<{ lines: Record<string, RLine> }>(!r?.live && newest ? `/rally/run/${encodeURIComponent(newest)}` : null)
  const rows = lineRows(r?.live ? r.lines : done.data?.lines)
  const m = (v: number | null | undefined) => v == null ? 'never over the table' : `${v.toFixed(2)} m`
  return <>
    <h3 className="lv-h">Rally<small>{r?.stage ? `${stageTitle(r).title} · ${st.word}` : st.why}</small></h3>
    {r?.live && <>
      <Row k="step"><span className={st.level === 'warn' ? 'lv-twarn' : st.level === 'bad' ? 'lv-tbad' : ''}>{r.step || '—'}</span></Row>
      <Row k="person" title={`The person stop: a point within ${PERSON_STOP_M} m of the shoulder; a source silent ${r.person?.silent_s ?? 0.5} s stops the arm too`}>
        <span className={pv.level === 'bad' ? 'lv-tbad' : pv.level === 'warn' ? 'lv-twarn' : ''}>{pv.text}</span>
        {r.person?.sources && <> · {Object.entries(r.person.sources).map(([k, a]) => `${k} ${a == null ? '—' : (a * 1000).toFixed(0) + ' ms'}`).join(' · ')}</>}</Row>
      <Row k="paddle" title="The paddle's clearances now (the rally's gate: >= 12 cm over the table, >= 15 cm from the net)">
        over the table {m(pad?.table_clear_m)} · to the table {pad?.table_dist_m != null ? `${pad.table_dist_m.toFixed(2)} m` : '—'} · net {pad?.net_clear_m != null ? `${pad.net_clear_m.toFixed(2)} m` : '—'}</Row>
      <Row k="stroke">{r.stroke?.zone ? `${r.stroke.kind || 'hold'} at ${r.stroke.zone}` : '—'}{r.ball?.seen_age_s != null ? ` · ball seen ${(r.ball.seen_age_s * 1000).toFixed(0)} ms ago` : ''}</Row>
    </>}
    <div className="lv-lines" aria-label="Pass lines">
      <span className="lv-k">{r?.live ? 'pass lines so far' : newest ? `pass lines · ${newest}` : 'pass lines'}</span>
      {rows.length ? rows.map(l => <div key={l.k} className={'lv-line' + (l.ok ? '' : ' bad')} data-line={l.k} title={'needs ' + l.need}>
        <b>{l.ok ? 'PASS' : 'FAIL'}</b><span>{l.k}</span><span className="lv-lv">{l.v}</span></div>) : <span className="lv-p">none yet</span>}
    </div>
    {!!r?.runs?.length && <div className="lv-lines" aria-label="Runs">
      <span className="lv-k">newest runs</span>
      {r.runs.slice(0, 5).map(x => <div key={x.name} className={'lv-line' + (x.pass ? '' : ' bad')} data-run={x.name} title={x.failed.length ? 'failed: ' + x.failed.join(', ') : 'every line passed'}>
        <b>{x.pass ? 'PASS' : 'FAIL'}</b><span>{x.stage}</span><span className="lv-lv">{x.name.slice(0, 15)}{x.failed.length ? ` · ${x.failed.length} failed` : ''}</span></div>)}
    </div>}
  </>
}

function Idle({ layout }: { layout: LayoutId }) {
  const live = useStore(s => s.session.live)
  return <>
    <h3 className="lv-h">No task<small>nothing running · the {LAYOUTS[layout].label} layout</small></h3>
    <p className="lv-p">{live ? 'The session is waiting for the customer.' : 'Nothing runs. Start a session (G), or open the palette for any action: LOOK NOW, play a rehearsed skill, a page or a setting.'}</p>
    <div className="lv-refa"><button className="lv-btn" onClick={() => set({ palette: !get().palette })}><kbd>{PALETTE}</kbd> palette</button></div>
  </>
}
