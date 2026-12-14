/* The Session page's Skills drawer (plan console_redesign_1213 f8, M6b; user 12-13 Q48): the persona x scenario skill
   set as cards -- in, removed by the persona, not in the scenario, unavailable now (with why) -- a kind filter and a
   search; picking a card plays its preview inline (a gesture's saved tape in the 3-D view), and Add / Remove sit under
   it for the persona (style) and the scenario (capability). Watching first is optional (Q50): a skill added before its
   preview played to the end is marked "not watched" -- not a safety gate, every play is still rehearsed and checked.
   Every number and state comes from the server (GET /skillsets); an edit is the skillset_edit command and applies at
   the next Start session. */
import { useEffect, useMemo, useRef, useState } from 'react'
import { send } from '../../lib/link'
import { useJson } from '../../lib/http'
import { useStore } from '../../lib/store'
import { robotView } from '../../lib/robot3d'
import { cards, KIND_WORDS, sideAction, STATE_WORDS, unwatchedIds, type SkillKind, type SkillRow, type SkillView } from '../../lib/skills'
import { BENCH, type Catalog, type SceneMsg, type Tape } from '../factory/bench/api'
import { bench3, Player } from '../factory/bench/benchview'

const TAPE_BASE = [0, 0, 0, 1, 0, 0, 0]  // a saved tape has no twin: no scene bodies to place (as the Skills page)
const tapeScene = (t: Tape): SceneMsg => ({ bodies: [], names: t.names, q0: t.q0, base: TAPE_BASE, items: [], start: { pose: 'tape' } })
const END_TOL_S = 0.05  // "played to the end": within this of the tape's last frame

/** The inline preview: the gesture's saved tape in the console's 3-D view; tells when it has played to the end. */
function Preview({ skill, onWatched, why }: { skill: string | null; onWatched: () => void; why: string }) {
  const host = useRef<HTMLDivElement>(null)
  const player = useMemo(() => new Player(), [])
  const model = useStore(x => x.model)
  const tape = useJson<Tape>(skill ? BENCH.tape(skill) : null)
  const [t, setT] = useState(0)
  useEffect(() => {
    if (!host.current) return
    bench3.open(host.current)
    return () => { player.stop(); bench3.close() }
  }, [player])
  useEffect(() => { if (model) robotView.load(model).then(() => { bench3.home(); robotView.markDirty() }) }, [model])
  useEffect(() => {
    player.onTime = (tt, playing) => { setT(tt); if (!playing && player.end > 0 && tt >= player.end - END_TOL_S) onWatched() }
  }, [player, onWatched])
  useEffect(() => {
    if (!tape.data) { player.stop(); bench3.setScene(null); return }
    bench3.setScene(tapeScene(tape.data)); player.load(tape.data.frames); player.seek(0); player.play()
  }, [tape.data, player])
  return <div className="ss-prev">
    <div className="ss-prev-view" ref={host} onDoubleClick={() => bench3.home()}>
      {!skill && <div className="wmsg">{why}</div>}
      {skill && tape.err && <div className="wmsg">{tape.err}</div>}
    </div>
    <div className="ss-prev-bar"><button className="btn hit" disabled={!tape.data} onClick={() => { player.seek(0); player.play() }}>Play again</button>
      <span className="hint">{tape.data ? `${t.toFixed(1)} / ${player.end.toFixed(1)} s · the saved tape (the robot rehearses it at its own speed before it plays)` : skill ? 'loading the tape…' : ''}</span></div>
  </div>
}

export function SkillSets({ persona, scenario, personaName }: { persona: string; scenario: string; personaName: string }) {
  const n = useStore(x => x.skillsetsN), locked = useStore(x => x.session.live || !!x.session.busy)
  const v = useJson<SkillView>(`/skillsets?persona=${encodeURIComponent(persona)}&scenario=${encodeURIComponent(scenario)}`)
  useEffect(() => { if (n) v.reload() }, [n])  // eslint-disable-line react-hooks/exhaustive-deps -- (the old answer stays on screen)
  const cat = useJson<Catalog>(BENCH.skills)  // the gestures' tapes for the preview (the bench's catalog)
  const [kind, setKind] = useState<SkillKind | 'all'>('all'), [q, setQ] = useState('')
  const [pickId, setPick] = useState<string | null>(null)
  const [watched, setWatched] = useState<Set<string>>(new Set())
  const view = v.data
  const list = view ? cards(view, kind, q) : []
  const pick = view?.effective.rows.find(r => r.id === pickId) || null  // (as the server says now: after an Add too)
  const tapeOf = (r: SkillRow | null) => r && r.kind === 'gesture' ? (cat.data?.entries || []).find(e => e.kind === 'gesture' && e.name === r.name && e.twin === 'tape')?.skill || null : null
  const markWatched = useMemo(() => () => pickId && setWatched(w => w.has(pickId) ? w : new Set(w).add(pickId)), [pickId])
  if (!view) return <section className="pane"><div className="ph"><h2>Skills</h2></div><p className="hint ss-pad">{v.err || 'Reading the skill sets…'}</p></section>
  const unw = new Set(unwatchedIds(view))
  const act = (cmd: Record<string, unknown> | null) => { if (cmd) send(cmd as any) }
  return <section className="pane ss-skills" aria-label="Skills">
    <div className="ss-sk-head">
      <span className="hint">{personaName} ({view.persona.source}) ∩ {scenario} ({view.scenario.source}): the brain is offered exactly the cards marked in.</span>
      {view.persona.source === 'edited' && <button className="btn ss-fix hit" disabled={locked} onClick={() => act({ cmd: 'skillset_edit', side: 'persona', id: persona, reset: true })}
        title={`${personaName}'s set back to its config (with none: the safe default ${view.safe_default.join(', ')})`}>{personaName}: back to the config</button>}
    </div>
    <div className="ss-sk-tools">
      <span className="seg">{(['all', 'gesture', 'tool', 'place'] as const).map(k => <button key={k} className={'hit' + (kind === k ? ' on' : '')} onClick={() => setKind(k)}>
        {k === 'all' ? 'All' : KIND_WORDS[k]}</button>)}</span>
      <input className="ss-search" type="search" placeholder="Filter" value={q} onChange={e => setQ(e.target.value)} onKeyDown={e => e.stopPropagation()} aria-label="Filter the skills" />
    </div>
    <div className="ss-sk-body">
      <div className="ss-cards">{list.map(r => <button key={r.id} className={'ss-card s-' + r.state + (pick?.id === r.id ? ' on' : '')} data-skill={r.id} onClick={() => setPick(r.id)} title={r.why || STATE_WORDS[r.state]}>
        <b>{r.name}</b><small>{r.kind}</small><span className="ss-state">{STATE_WORDS[r.state]}</span>{r.state === 'unavailable' && r.why && <span className="ss-why">{r.why}</span>}
        {unw.has(r.id) && <span className="ss-unw" title="Added before its preview was watched (optional: every play is still rehearsed and checked)">not watched</span>}
      </button>)}{!list.length && <p className="hint">No skill matches.</p>}</div>
      {pick && <div className="ss-pick" data-picked={pick.id}>
        <Preview skill={tapeOf(pick)} onWatched={markWatched} why={pick.kind !== 'gesture' ? `a ${pick.kind}: nothing to preview (the brain calls it)`
          : cat.data ? 'no saved tape for this gesture (its twin run is on the Skills page)' : cat.err || 'loading the catalog…'} />
        <div className="ss-pick-acts"><b>{pick.name}</b> <span className="hint">{STATE_WORDS[pick.state]}{pick.why ? ': ' + pick.why : ''}</span>
          {(['persona', 'scenario'] as const).map(k => { const a = sideAction(k === 'persona' ? view.persona : view.scenario, k, pick.id, watched.has(pick.id))
            return <button key={k} className={'btn ss-fix hit' + (a.cmd && 'add' in a.cmd ? ' pri' : '')} data-side={k} disabled={!a.cmd || locked} title={a.why || (locked ? 'a session runs: edit after END SESSION' : 'applies at the next Start session')}
              onClick={() => act(a.cmd)}>{a.label}</button> })}
          {!watched.has(pick.id) && tapeOf(pick) && <span className="hint">watching it first is optional; added before it plays to the end, it is marked "not watched"</span>}
        </div>
      </div>}
    </div>
  </section>
}
