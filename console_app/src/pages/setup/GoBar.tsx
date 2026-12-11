/* The session bar under every Setup tab: the persona (who), the scenario (what), the arm (twin / real,
   for a scenario that moves one), which brain and voice, and Go live. Each chip opens the tab that
   changes it; the arm switches here. */
import { useEffect } from 'react'
import { send } from '../../lib/link'
import { cancelHold, onKey, press, setNavAfter } from '../../lib/safety'
import { robotToLocal, useStore } from '../../lib/store'
import { accent, BRAIN_WORD, goMode, goScenario, hasArm, pickedPersona, picks, short, usePicks } from '../../lib/picks'
import { preflight } from '../../lib/status'

/** Start session's steps, each ticked as it is done; a failed one shows its error. */
function StartSteps({ steps }: { steps: { id: string; label: string; state: string; detail: string }[] }) {
  const mark = (x: string) => x === 'ok' ? '✓' : x === 'fail' ? '✗' : x === 'running' ? '…' : '·'
  return <span className="gb-hint gb-steps">{steps.map(x =>
    <span key={x.id} className={'gb-step ' + x.state} title={x.detail || x.label}>
      <b>{mark(x.state)}</b> {x.label}{x.state === 'fail' && x.detail ? ': ' + x.detail : ''}</span>)}</span>
}

export function GoBar() {
  const s = useStore(), p = usePicks()
  useEffect(() => { if (s.session.tts) picks.tts(s.session.tts); else if (s.ttsSize) picks.tts(s.ttsSize) }, [s.session.tts, s.ttsSize])
  const sc = goScenario(s, p.go), persona = pickedPersona(s, p), mode = goMode(sc)
  const S = s.setup.settings || {}, bid = mode === 'tools' ? 'edge' : mode === 'echo' ? 'echo' : S.brain
  const b = (s.setup.brains || []).find((x: any) => x.id === bid), bl = (s.health.llms || {})[bid]
  const bok = !b || b.id === 'echo' || (bl && bl.ok)
  const btxt = b ? (mode === 'tools' ? 'Tool brain · ' + (bl && bl.ok ? bl.ms + ' ms' : 'Edge-LLM down') : b.id === 'echo' ? 'Echo (no LLM)'
    : ((s.health.running || {})[b.id] || b.name) + ' · ' + (bl && bl.ok ? bl.ms + ' ms' : b.id === 'local' ? 'starts at Go live' : 'down')) : '–'
  const it = preflight(s, mode), nb = it.filter(x => x[1] === 'bad').length, nw = it.filter(x => x[1] === 'warn').length
  const firstBad = it.find(x => x[1] === (nb ? 'bad' : 'warn'))

  const m = s.session, st = m.state || (m.live ? 'live' : 'off'), warming = st === 'starting', locked = m.live || !!m.busy
  const pname = short(persona?.name)
  const hint = warming ? '' : st === 'ready' ? `Ready: ${pname} loaded, voice muted, arms at the start pose. Hold GO (Space) to open the gate: it greets and listens.`
    : m.busy ? `Session ${m.busy}…` : st === 'error' && m.error ? `Error at ${m.error.label}: ${m.error.why}. Fix it, then Start session again.`
    : m.live ? `Live: ${m.persona} · ${m.scenario_name || m.scenario || ''}${m.arm ? ' · arm ' + m.arm : ''}${m.mode === 'tools' ? ' · tool brain' : ''}${m.tts ? ' · voice ' + m.tts.toUpperCase() : ''} since ${new Date(robotToLocal(m.since || 0)).toTimeString().slice(0, 5)}. END SESSION (hold E) to change it.`
      : ''
  const canGo = !locked && !!persona && !!sc
  const arm = hasArm(sc), real = arm && p.arm === 'real'
  const goLive = () => {
    if (!canGo) return
    setNavAfter('Operate')
    send({ cmd: 'golive', persona: persona!.id, scenario: sc!.id, ...(arm ? { arm: p.arm } : {}), tts: p.tts })
  }
  const steps = (st === 'starting' || st === 'error') && m.steps && m.steps.length ? <StartSteps steps={m.steps} /> : null
  useEffect(() => onKey(k => { if (k === 'g') { goLive(); return true } return false }))
  // a chip's text may be cut short on a narrow screen: its tooltip has it all
  const Chip = ({ tab, label, cls, children, title }: { tab: Parameters<typeof picks.tab>[0]; label: string; cls?: string; children: React.ReactNode; title: string }) =>
    <button className={'gb-chip go hit ' + (cls || '')} onClick={() => picks.tab(tab)} title={title}><span className="lbl">{label}</span><b>{children}</b></button>
  const vtxt = `${p.tts.toUpperCase()} · vol ${S.volume ?? 50}% · ${S.endpoint === 'silence' ? 'silence' : 'Smart Turn'}`
  const ptxt = (nb ? nb + ' to fix' : nw ? nw + ' to check' : 'all clear') + (firstBad ? ' · ' + firstBad[0] : '')
  return (
    <div className="gobar">
      <button className="gb-who" onClick={() => picks.tab('per')} title={persona ? `Persona: ${persona.name}. Persona tab` : 'Persona tab'}>
        <div className="av" style={{ background: persona ? accent(persona.id, s.personas) : 'var(--faint)' }}>{pname[0] || '?'}</div>
        <div style={{ minWidth: 0, textAlign: 'left' }}><b style={{ display: 'block', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>{persona ? persona.name : 'pick a persona'}</b>
          <span className="hint mono">{persona ? (persona.base ? 'copy · ' : '') + (persona.mood || 'persona') : 'Personas tab'}</span></div>
      </button>
      <Chip tab="sc" label="Scenario" cls={sc ? '' : 'warn'} title={sc ? `Scenario: ${sc.name} (${BRAIN_WORD[mode] || mode}). Scenario tab` : 'Pick a scenario (Scenario tab)'}>
        {sc ? sc.name : 'pick one'}</Chip>
      {arm && <div className={'gb-chip ' + (real ? 'bad' : '')} title="Which arm this scenario drives. Twin: a simulated robot, nothing moves. Real: the G2's arm (motion gate open, START; each pick rehearsed in the twin first)">
        <span className="lbl">Arm</span>
        <span className="seg" role="radiogroup" aria-label="Arm">{(['twin', 'real'] as const).map(a =>
          <button key={a} role="radio" aria-checked={p.arm === a} className={'hit' + (p.arm === a ? ' on' : '')} disabled={locked} onClick={() => picks.arm(a)}
            style={a === 'real' && p.arm === 'real' ? { color: 'var(--redInk)', fontWeight: 600 } : undefined}>{a === 'twin' ? 'Twin' : 'REAL'}</button>)}</span></div>}
      <Chip tab="llm" label="Brain" cls={bok ? '' : b && b.id === 'local' ? 'warn' : 'bad'} title={`Brain: ${btxt}. LLM tab`}>
        {b && <i className={'dot ' + (bok ? 'ok' : b.id === 'local' ? 'warn' : 'bad')} style={{ marginRight: 6 }} />}{btxt}</Chip>
      <Chip tab="audio" label="Voice" title={`Voice: ${vtxt}. Voice & audio tab`}>{vtxt}</Chip>
      <Chip tab="pre" label="Preflight" cls={nb ? 'bad' : nw ? 'warn' : ''} title={'Preflight: ' + ptxt + (firstBad && firstBad[2] ? ` (${firstBad[2]})` : '') + '. Preflight tab'}>
        <i className={'dot ' + (nb ? 'bad' : nw ? 'warn' : 'ok')} style={{ marginRight: 6 }} />{ptxt}</Chip>
      {steps || (hint ? <span className={'hint gb-hint' + (st === 'error' ? ' bad' : '')}>{hint}</span> : <span style={{ flex: 1 }} />)}
      {st === 'ready'
        ? <button className="btn pri hit golive hold" title="Hold 1 s (or hold Space): open the gate and unmute the voice"
          onPointerDown={e => { if (e.button) return; e.currentTarget.setPointerCapture?.(e.pointerId); press('A') }}
          onPointerUp={() => cancelHold('A')} onPointerCancel={() => cancelHold('A')}>GO <kbd>Space</kbd></button>
        : <button className="btn pri hit golive" disabled={!canGo} onClick={goLive} title="Start session: RESET the arms, start the voice muted; GO when Ready (G)">
          {st === 'live' || m.live ? <>Live <kbd>●</kbd></> : warming ? 'Starting…' : <>Start session <kbd>G</kbd></>}</button>}
    </div>
  )
}
