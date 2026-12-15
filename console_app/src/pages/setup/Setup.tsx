/* Session (was Setup; plan console_redesign_1213 f2, M5; user 12-13 Q13): one path from nothing to Ready, as four steps
   -- ① Robot ready, ② What & who, ③ Runs with, ④ Start -- each row with what is wrong and its fix as a button (Q15:
   "Fix all safe items" runs the fixes that move nothing). The scenario and the persona open as side sheets beside the
   steps, so changing them never leaves the path. Start itself is step ④'s button here (Start session, G; after a failed
   start: Retry from the failed step); since 12-15 the chrome has only the old safety buttons and STOP. The
   rows and fixes are pure (lib/session.ts, tested); the robot decides every command. */
import { useEffect, useState } from 'react'
import { send } from '../../lib/link'
import { cancelHold, press } from '../../lib/safety'
import { primaryNow, retrySession, startCmd, startSession, toggleFaults } from '../../lib/chrome'
import { get, goTo, robotToLocal, set, useStore } from '../../lib/store'
import { goMode, goScenario, hasArm, pickedPersona, picks, short, usePicks, type Tab } from '../../lib/picks'
import { onKey } from '../../lib/safety'
import { FIX, preflight } from '../../lib/status'
import { runningWith } from '../../lib/settings'
import { blockers, robotStep, runsStep, safeFixes, startStep, whoStep, type Fix, type Row, type Step } from '../../lib/session'
import { useTick, useWant } from '../../ui/util'
import { Scenarios } from './Scenarios'
import { Personas } from './Personas'
import { SkillSets } from './SkillSets'
import { useJson } from '../../lib/http'
import { skillsLine, type SkillView } from '../../lib/skills'
import './session.css'


const SHEETS: Partial<Record<Tab, string>> = { sc: 'Scenario', per: 'Persona', skills: 'Skills' }

/** One fix button. A hold (RESET) goes through its safety key's slot, exactly as the key does (safety.ts makeHolds). */
function FixButton({ f }: { f: Fix }) {
  const [holding, setHolding] = useState(false)
  if (f.kind === 'hold') {
    const up = () => { setHolding(false); cancelHold(f.slot || 'B') }
    return <button className={'btn ss-fix pri hit' + (holding ? ' holding' : '')} onPointerUp={up} onPointerCancel={up} onPointerLeave={up}
      title="Hold 1 s: it drives the arms (the same as holding the key)"
      onPointerDown={e => { if (e.button) return; e.currentTarget.setPointerCapture?.(e.pointerId); setHolding(true); press(f.slot || 'B') }}>{f.label}</button>
  }
  const act = () => {
    if (f.kind === 'cmd' && f.cmd) send(f.cmd as any)
    else if (f.kind === 'page' && f.to) goTo(f.to)
    else if (f.kind === 'faults') toggleFaults(true)
    else if (f.kind === 'sheet' && f.sheet) picks.tab(f.sheet as Tab)
  }
  return <button className="btn ss-fix hit" disabled={f.off} onClick={act} data-fix={f.kind}>{f.label}</button>
}

function ArmSeg({ locked }: { locked: boolean }) {
  const arm = usePicks(p => p.arm)
  return <span className="seg" role="radiogroup" aria-label="Arm">{(['twin', 'real'] as const).map(a =>
    <button key={a} role="radio" aria-checked={arm === a} className={'hit' + (arm === a ? ' on' : '')} disabled={locked} onClick={() => picks.arm(a)}
      style={a === 'real' && arm === 'real' ? { color: 'var(--real)', fontWeight: 600 } : undefined}>{a === 'twin' ? 'Twin' : 'REAL'}</button>)}</span>
}

function RowLine({ r, locked, seg }: { r: Row; locked: boolean; seg?: boolean }) {
  return <div className={'ss-row l-' + r.level} data-row={r.id}>
    <i className={'dot ' + r.level} /><b>{r.label}</b>
    <span className="ss-val">{seg ? <ArmSeg locked={locked} /> : r.text}</span>
    {r.fix && !(locked && r.fix.kind === 'sheet') && <FixButton f={r.fix} />}
    {r.level !== 'ok' && r.help && <em>{r.help}</em>}
  </div>
}

/** Rows that are fine fold into one line once there are more than FOLD_OK of them: what needs the operator stays on top. */
const FOLD_OK = 3
function StepCard({ st, locked, extra, children, fold }: { st: Step; locked: boolean; extra?: React.ReactNode; children?: React.ReactNode; fold?: boolean }) {
  const ok = st.rows.filter(r => r.level === 'ok'), folded = fold && ok.length > FOLD_OK
  const line = (r: Row) => <RowLine key={r.id} r={r} locked={locked} seg={st.id === 'who' && r.id === 'arm'} />
  return <section className={'ss-step l-' + st.level} data-step={st.id}>
    <header><span className="ss-n">{st.n}</span><h3>{st.title}</h3><span className="ss-sum">{st.summary}</span>{extra}</header>
    <div className="ss-rows">{(folded ? st.rows.filter(r => r.level !== 'ok') : st.rows).map(line)}
      {folded && <details className="ss-ok"><summary><i className="dot ok" /> {ok.length} fine: {ok.map(r => r.label).join(', ')}</summary>{ok.map(line)}</details>}</div>
    {children}
  </section>
}

/** The Session page's one action, in its title line (sticky: on screen at 1280x720 whatever the page's scroll; r3
 *  dogfood: step ④'s button was below the fold, and the chrome's START is the gate's, not a session's). */
function StartButton({ s }: { s: ReturnType<typeof useStore.getState> }) {
  const p = primaryNow(s)
  if (p.id === 'retry') return <button className="btn ss-go hit" data-act="retry" onClick={() => retrySession()} title={p.hint}>{p.label} <kbd>G</kbd></button>
  if (p.id !== 'start_session') return null
  const c = startCmd(s)
  return <button className="btn ss-go hit" data-act="start-session" onClick={() => startSession()}
    title={'why' in c ? (c as { why: string }).why : p.hint}>Start session <kbd>G</kbd></button>
}

/** Step ④'s foot: what to press, the failed attempts kept beside a retry, and starting over with new picks. */
function StartFoot({ s }: { s: ReturnType<typeof useStore.getState> }) {
  const m = s.session, st = m.state || (m.live ? 'live' : 'off'), p = primaryNow(s)
  const attempts = (m.attempts as any[] | undefined) || []
  return <div className="ss-foot">
    {st === 'error' && <div className="ss-say bad">
      <b>{m.error?.label}</b>: {m.error?.why}. Fix that, then <b>{p.label}</b>{p.key ? ` (${p.key})` : ''}: the steps that still hold are kept.
      {p.id === 'retry' && <> {p.label}: the button at the top (or G).</>}
      <button className="btn ss-fix hit" onClick={() => startSession()} title="Start again from the first step with the picks above (not a retry)">Start over</button></div>}
    {(st === 'off' || st === 'ended') && <div className="ss-say">
      {p.id === 'start_session' && <>Start session: the button at the top (or G). </>}
      It resets the arms to the start pose, then starts the voice muted; GO (hold Space) when Ready.</div>}
    {st === 'live' && <div className="ss-say">Live: {m.persona} · {m.scenario_name || m.scenario}{m.arm ? ' · arm ' + m.arm : ''} since {new Date(robotToLocal(m.since || 0)).toTimeString().slice(0, 5)}. END SESSION (hold E) to change it.</div>}
    {attempts.length > 0 && <details className="ss-att"><summary>{attempts.length} earlier attempt{attempts.length > 1 ? 's' : ''}</summary>
      {attempts.map(a => <div key={a.attempt}>attempt {a.attempt}: failed at <b>{a.error?.label}</b>: {a.error?.why}</div>)}</details>}
  </div>
}

const liveSession = (s: ReturnType<typeof useStore.getState>) => !!(s.session.live || s.session.busy) && !!s.session.persona && !!s.session.scenario

export function Setup() {
  const s = useStore(), pk = usePicks(), tab = pk.tab
  useTick(1000)
  useWant(() => ({ hz: 2 }), [])  // the arms vs the start pose (step ①)
  useEffect(() => onKey((k, e) => {
    if (usePicks.getState().tab !== 'per' || !['arrowdown', 'arrowup', 'arrowleft', 'arrowright'].includes(k)) return false
    e.preventDefault()
    const P = get().personas, i = P.findIndex(p => p.id === usePicks.getState().persona), n = P.length
    if (n) picks.persona(P[((i < 0 ? 0 : i + (k === 'arrowdown' || k === 'arrowright' ? 1 : -1)) + n) % n].id)
    return true
  }), [])
  useEffect(() => { if (s.sheetFocus) { picks.tab(s.sheetFocus as Tab); set({ sheetFocus: null }) } }, [s.sheetFocus])
  const sc = goScenario(s, pk.go), persona = pickedPersona(s, pk), mode = goMode(sc)
  // the skill set: the live session's own (what it was offered: set at its start), else the next one's
  const live = liveSession(s), sp = live ? s.session.persona as string : persona?.id, ssc = live ? s.session.scenario as string : sc?.id
  const sv = useJson<SkillView>(sp && ssc ? `/skillsets?persona=${encodeURIComponent(sp)}&scenario=${encodeURIComponent(ssc)}` : null)
  useEffect(() => { if (s.skillsetsN) sv.reload() }, [s.skillsetsN])  // eslint-disable-line react-hooks/exhaustive-deps -- (read again, the old answer stays on screen)
  const pname = short((s.personas.find(p => p.id === sp) || persona)?.name || sp || '')
  const sk = skillsLine(sv.data, pname)
  const S = s.setup.settings || {}, m = s.session, locked = m.live || !!m.busy
  const brain = mode === 'tools' ? 'edge' : mode === 'echo' ? 'echo' : S.brain
  const robot = robotStep(preflight(s, mode), { gate: s.gate, startPoseSaved: !!(s.setup.poses || {})[S.start_pose], brain, llmJob: s.setup.llm_job || null, fix: FIX })
  const who = whoStep({ scenario: sc ? { id: sc.id, name: sc.name } : null, persona: persona ? { id: persona.id, name: short(persona.name) } : null,
    arm: hasArm(sc) ? pk.arm : null,
    skills: sp && ssc ? { id: 'skills', label: 'Skills', level: sk.level, text: sk.text, help: sk.help, fix: { label: live ? 'See' : 'Change', kind: 'sheet', sheet: 'skills', safe: false } } : null })
  const runs = runsStep(runningWith({ settings: S, info: s.setup.info as any, speedText: (s.health.speed as any)?.cap_rad_s?.toFixed?.(2) ?? null,
    contact: ((s.health.robot || {}) as any).power?.contact, contactInfo: s.setup.contact as any, who: null }))
  const start = startStep(m as any)
  const steps = [robot, who, runs, start], safe = safeFixes(steps), block = blockers(steps)
  const sheet = SHEETS[tab]
  return (
    <div className="screen setscreen">
      <div className="setrow">
        <div className={'ss-col' + (sheet ? ' with-sheet' : '')}>
          <div className="ss-top"><h2>Session</h2><span className={'hint' + (m.state === 'error' ? ' bad' : '')}>{m.state === 'error' ? start.summary : locked ? 'a session runs: what it started with is below; END SESSION (hold E) to change it' : block || 'one path: each step, then Start session (here, or G)'}</span><StartButton s={s} /></div>
          <StepCard st={robot} locked={locked} fold extra={safe.length > 0 && <button className="btn ss-all hit" data-fix="all"
            title={'Runs every fix that moves nothing: ' + safe.map(f => f.label).join(', ') + '. RESET and what a person must do stay separate.'}
            onClick={() => safe.forEach(f => send(f.cmd as any))}>Fix all safe items ({safe.length})</button>} />
          <StepCard st={who} locked={locked} />
          <StepCard st={runs} locked={locked} />
          <StepCard st={start} locked={locked}><StartFoot s={s} /></StepCard>
        </div>
        {sheet && <div className="ss-sheet" role="dialog" aria-label={sheet}>
          <div className="ss-sheethead"><b>{sheet}</b><span className="hint">{locked ? 'a session runs: read only until END SESSION' : 'the pick applies to the next Start session'}</span>
            <button className="btn hit" onClick={() => picks.tab('pre')} aria-label="Close">Close ✕</button></div>
          <div className="stage">{tab === 'sc' ? <Scenarios /> : tab === 'per' ? <Personas /> : sp && ssc ? <SkillSets persona={sp} scenario={ssc} personaName={pname} /> : null}</div>
        </div>}
      </div>
    </div>
  )
}
