/* LLM: the chat brain for the next Go live (a scenario with the tool brain uses Edge-LLM whatever is
   picked here). Servers run on the robot's GPU; start / stop them here; ask one a test question. */
import { useEffect, useState } from 'react'
import { send } from '../../lib/link'
import { useStore } from '../../lib/store'
import { goScenario, pickedPersona, usePicks } from '../../lib/picks'

export function Llm() {
  const s = useStore(), pk = usePicks()
  const S = s.setup.settings || {}, L = s.health.llms || {}, M = (s.setup.models || {}) as Record<string, { id: string; draft?: boolean }[]>
  const run = s.health.running || {}, job = s.setup.llm_job
  const [q, setQ] = useState(''), [asking, setAsking] = useState(false)
  useEffect(() => { setAsking(false) }, [s.llmTest])
  const ask = () => {
    const t = q.trim() || 'Hi! What do you have today?'
    setAsking(true)
    send({ cmd: 'llm_test', text: t, persona: pickedPersona(s, pk)?.id, scenario: goScenario(s, pk.go)?.id || 'fast_food' })
  }
  const r = s.llmTest
  return (
    <section className="pane" id="set-brain">
      <div className="ph"><h2>LLM</h2><div className="tools"><span className="hint">The brain for the next session · servers run on the robot's GPU</span></div></div>
      <div className="stbody" role="radiogroup" aria-label="Brain">{(s.setup.brains || []).map((b: any) => {
        const l = L[b.id], on = b.id === S.brain, ms = M[b.id] || [], cur = S[b.id + '_model']
        const st = b.id === 'echo' ? 'no LLM' : job && job.brain === b.id ? `${job.action}ing ${job.model || ''}…` : l ? (l.ok ? `up · ${run[b.id] || l.model || '?'} · ${l.ms} ms` : 'not running') : '…'
        const how = ({
          local: 'llama.cpp on ' + (b.url || '').replace(/^https?:\/\//, '') + '. Start session starts it if it is down.',
          edge: 'TensorRT Edge-LLM on ' + (b.url || '').replace(/^https?:\/\//, '') + '. A model the robot has not built yet builds its engines first (can take long; ~60 GB GPU memory for a 27B).',
          echo: 'Repeats what it heard: tests the voice path without an LLM.',
        } as Record<string, string>)[b.id] || ''
        const lvl = b.id === 'echo' ? 'ok' : job && job.brain === b.id ? 'warn' : l && l.ok ? 'ok' : 'bad'
        return <label key={b.id} className={'opt' + (on ? ' on' : '')}>
          <input type="radio" name="brain" checked={on} onChange={() => send({ cmd: 'set', key: 'brain', value: b.id })} />
          <b>{b.name}</b><span className="r"><i className={'dot ' + lvl} /> {st}</span><em>{how}</em>
          {b.id !== 'echo' && <span className="acts">
            {ms.length > 0 && <select value={cur || run[b.id] || ''} onChange={e => send({ cmd: 'set', key: b.id + '_model', value: e.target.value })} aria-label={b.name + ' model'}>
              {ms.map(m => <option key={m.id} value={m.id}>{m.id}{m.draft ? ' + EAGLE' : ''}</option>)}</select>}
            <button className="btn hit" disabled={!!job} onClick={e => { e.preventDefault(); send({ cmd: 'llm', brain: b.id, action: 'start' }) }}>{l && l.ok ? 'Restart' : 'Start'}</button>
            <button className="btn hit" disabled={!!job || !(l && l.ok)} onClick={e => { e.preventDefault(); send({ cmd: 'llm', brain: b.id, action: 'stop' }) }}>Stop</button>
          </span>}
        </label>
      })}</div>
      <div className="ltest">
        <span className="lbl">Test prompt · the selected brain, as the picked persona and scenario would get it</span>
        <div className="row2"><input value={q} onChange={e => setQ(e.target.value)} placeholder="Hi! What do you have today?" maxLength={500} spellCheck={false} aria-label="Test prompt"
          onKeyDown={e => { e.stopPropagation(); if (e.key === 'Enter' && !asking && S.brain !== 'echo') ask() }} />
          <button className="btn pri hit" disabled={asking || S.brain === 'echo'} onClick={ask}>{asking ? 'Asking…' : 'Ask'}</button></div>
        <div className="out">{asking ? <span className="hint">waiting for the LLM…</span> : !r ? <span className="hint">The reply shows here, with how long it took.</span>
          : r.ok ? <>{r.reply}<small>{r.brain} · {r.ms} ms{r.tokens ? ` · ${r.tokens} tokens` : ''}</small></>
            : <><span style={{ color: 'var(--redInk)' }}>{r.err}</span><small>{r.brain} · {r.ms} ms</small></>}</div>
      </div>
    </section>
  )
}
