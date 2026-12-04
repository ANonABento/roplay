/* The session bar under every Setup tab: the persona (who), the scenario (what), the arm (twin / real,
   for a scenario that moves one), which brain and voice, and Go live. Each chip opens the tab that
   changes it; the arm switches here. */
import { useEffect } from 'react'
import { send } from '../../link'
import { onKey, setNavAfter } from '../../safety'
import { robotToLocal, useStore } from '../../store'
import { accent, BRAIN_WORD, goMode, goScenario, hasArm, pickedPersona, picks, short, usePicks } from '../../picks'
import { preflight } from '../../status'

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

  const m = s.session, warming = m.live && m.ready === false, locked = m.live || !!m.busy
  const pname = short(persona?.name)
  const hint = m.busy ? `Session ${m.busy}…` : warming ? `Starting ${pname}: loading speech models (about 30 s). The robot says "Voice loop ready." when it is listening.`
    : m.live ? `Live: ${m.persona} · ${m.scenario_name || m.scenario || ''}${m.arm ? ' · arm ' + m.arm : ''}${m.mode === 'tools' ? ' · tool brain' : ''}${m.tts ? ' · voice ' + m.tts.toUpperCase() : ''} since ${new Date(robotToLocal(m.since || 0)).toTimeString().slice(0, 5)}. END SESSION (hold E) to change it.`
      : ''
  const canGo = !locked && !!persona && !!sc
  const arm = hasArm(sc), real = arm && p.arm === 'real'
  const goLive = () => {
    if (!canGo) return
    setNavAfter('Operate')
    send({ cmd: 'golive', persona: persona!.id, scenario: sc!.id, ...(arm ? { arm: p.arm } : {}), tts: p.tts })
  }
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
      {hint ? <span className="hint gb-hint">{hint}</span> : <span style={{ flex: 1 }} />}
      <button className="btn pri hit golive" disabled={!canGo} onClick={goLive} title="Start the voice loop with this persona and scenario (G)">
        {m.live ? <>Live <kbd>●</kbd></> : m.busy === 'starting' ? 'Starting…' : <>Go live <kbd>G</kbd></>}</button>
    </div>
  )
}
