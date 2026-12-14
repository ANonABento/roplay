/* Scenarios: what the robot does (configs/scenarios). One of the two choices a session is; the persona
   (who it is) is the other, and any persona goes with any scenario. Read-only except the boost words,
   which apply to the scenario for every persona. Its scripted tests run in the sim, not live. */
import { Fragment, useState } from 'react'
import { send } from '../../lib/link'
import { useStore, type Scenario } from '../../lib/store'
import { BRAIN_WORD, goScenario, hasArm, pickedPersona, picks, short, usePicks } from '../../lib/picks'
import { wordsFor } from '../../lib/conv'
import { Prose } from '../../ui/util'

const sceneText = (scene: Record<string, any> | undefined) => Object.entries(scene || {}).filter(([k]) => k !== 'seed')
  .map(([st, it]) => `${st}: ` + Object.entries(it as Record<string, number>).map(([k, n]) => `${n} × ${k.replace(/_/g, ' ')}`).join(', ')).join(' · ')

function Detail({ sc }: { sc: Scenario }) {
  const s = useStore(), pk = usePicks()
  const cur = goScenario(s, pk.go), picked = cur?.id === sc.id, o = sc.options || {}, busy = !!s.session.busy || s.session.live
  const j = sc.job || {}, w = j.words || {}, menu = Object.entries(j.menu || {})
  const scene = Object.entries(sc.scene || {}).filter(([k]) => k !== 'seed')
  const p = pickedPersona(s, pk), pw = wordsFor(p, sc.id), ed = ((s.setup.words || {}) as any)[sc.id] || { add: [], remove: [] }
  const added = new Set<string>(ed.add.map((x: string) => x.toLowerCase()))
  const arm = hasArm(sc)
  return (
    <aside className="hero" style={{ ['--a' as any]: 'var(--ink)' }}>
      <div className="hhead"><div className="av sq">{(sc.name || '?')[0]}</div>
        <div style={{ minWidth: 0 }}><h3>{sc.name}</h3><div className="tags"><span className="tagp">{sc.id}</span>{picked && <span className="tagp live">picked for the next session</span>}</div></div></div>
      <div className="hbody">
        {sc.error && <div className="note warn">{sc.error}</div>}
        {!!sc.summary && <div>{String(sc.summary)}</div>}
        <div className="hacts"><button className="btn pri hit" disabled={picked || busy || !!sc.error} onClick={() => picks.use(sc.id)}>{picked ? 'Picked' : 'Use for the next session'}</button>
          <span className="hint">with {p ? short(p.name) : 'the picked persona'} (Persona tab){arm ? ', the arm picked on the bar below' : ''}</span></div>
        {!sc.error && <div className="hcols">
          <div className="hsec"><h4>The job<small>what the brain gets</small></h4><div className="dkv">
            <span>Prompt</span><b className="long"><Prose text={j.prompt} /></b>
            <span>Greeting</span><b>{j.greeting ? `“${j.greeting}”` : <span className="hint">—</span>} <span className="hint">(when the persona has none)</span></b>
            <span>Calls a request</span><b className="m">{w.request || 'order'}</b><span>Calls the person</span><b className="m">{w.who || 'customer'}</b>
            <span>Items go</span><b className="m">{j.deliver}{j.finish && j.finish !== 'none' ? ' → ' + j.finish : ''}</b>
            <span>Works at</span><b className="m">{j.home || ''}{j.bin_at ? ' · bin: ' + j.bin_at : ''}</b>
          </div></div>
          <div className="hsec"><h4>{(w.items || 'menu').replace(/^./, (c: string) => c.toUpperCase())}<small>{menu.length} · the order tool takes only these words</small></h4>
            {menu.length ? <table className="tbl"><tbody><tr><th>Word</th><th>What the camera calls it</th><th>Kept at</th></tr>
              {menu.map(([k, v]) => <tr key={k}><td className="m">{k}</td><td>{v}</td>
                <td className="m">{Object.entries(j.stations || {}).filter(([, l]) => l === v).map(([st]) => st).join(', ') || '—'}</td></tr>)}</tbody></table>
              : <span className="hint">{sc.id === 'cleanup' ? "What's on the table: filled from the table scene at Start session." : 'None: talk only.'}</span>}</div>
          {Object.keys(j.actions || {}).length > 0 && <div className="hsec"><h4>Its own actions</h4><div className="dkv">
            {Object.entries(j.actions || {}).map(([k, v]) => <Fragment key={k}><span className="mono">{k}</span><b>{v}</b></Fragment>)}</div></div>}
          {j.rules && <div className="hsec"><h4>Working rules<small>for the tool brain</small></h4><Prose text={j.rules} /></div>}
          <div className="hsec"><h4>Run options</h4><div className="dkv">
            <span>Brain</span><b>{BRAIN_WORD[o.brain] || o.brain}</b>
            <span>Greeting</span><b className="m">{o.greet === 'auto' ? "the persona's (greets first)" : o.greet}</b>
            <span>Fillers</span><b className="m">{o.filler_after_s ? 'after ' + o.filler_after_s + ' s' : 'off'}</b>
            <span>End of turn</span><b className="m">{o.endpoint || 'the console setting'}</b>
            {arm && <><span>Arm</span><b>picked on the Go live bar (twin by default){sc.id === 'ping_pong' ? '; the real arm is refused until robot day clears it' : ''}</b></>}
            {sc.id === 'cleanup' && <><span>Table</span><b className="m">{o.table_scene || ''}</b></>}
            <span>Venue</span><b className="m">{String(sc.venue || 'demo_booth')}</b>
          </div>
            {arm ? <div className="note">Twin: real voice, real decisions, the arm only in the simulation. Real: open the motion gate (START){sc.id === 'cleanup' ? ', re-capture the table scene first' : ''} and keep a hand on STOP. Speaking over the robot holds the arm.</div>
              : o.brain === 'tools' && <div className="note">The tool brain needs the Edge-LLM server up (LLM tab). Its tools act on a stand-in until the robot's skills are plugged in: it takes orders and talks, nothing moves.</div>}
          </div>
          {scene.length > 0 && <div className="hsec"><h4>On the tables<small>the sim's</small></h4>
            <table className="tbl"><tbody><tr><th>Station</th><th>Items</th></tr>
              {scene.map(([st, it]) => <tr key={st}><td className="m">{st}</td><td>{Object.entries(it as Record<string, number>).map(([k, n]) => `${n} × ${k.replace(/_/g, ' ')}`).join(', ')}</td></tr>)}</tbody></table></div>}
          <div className="hsec"><h4>Boost words<small>{pw.length} · {sc.name} with {p ? short(p.name) : '—'}</small></h4>
            <div className="chips">
              {pw.map(wd => <button key={wd} className={'wc x' + (added.has(wd.toLowerCase()) ? ' add' : '')} title="Click: remove" onClick={() => send({ cmd: 'words', scenario: sc.id, remove: [wd] })}>{wd}</button>)}
              {ed.remove.map((wd: string) => <button key={'-' + wd} className="wc gone x" title="Removed. Click: put it back" onClick={() => send({ cmd: 'words', scenario: sc.id, add: [wd] })}>{wd}</button>)}
              <input className="addw" placeholder="+ add a word" maxLength={40} spellCheck={false} aria-label="Add a boost word"
                onKeyDown={e => { e.stopPropagation(); const t = e.currentTarget; if (e.key === 'Enter' && t.value.trim()) { send({ cmd: 'words', scenario: sc.id, add: [t.value.trim()] }); t.value = '' } }} />
            </div>
            <span className="hint">Biases speech-to-text toward these words; they light up in chat when heard. Edits apply to this scenario, every persona. Dashed: added here. The rest is the file (configs/scenarios/{sc.id}.yaml).</span></div>
          {(sc.tests || []).length > 0 && <div className="hsec"><h4>Scripted tests<small>sim and bench only, not in a session</small></h4>
            {(sc.tests || []).map(t => <div key={t.test_id} style={{ marginBottom: 8 }}>
              <div><b className="m">{t.test_id}</b>{t.persona ? <span className="hint"> · written for {t.persona}</span> : null}{t.summary ? <span> · {t.summary}</span> : null}</div>
              {Object.keys(t.scene || {}).length > 0 && <div className="hint">{sceneText(t.scene)}</div>}
              <div className="script">{(t.customer || []).map((l, i) => <div key={i}><span>{typeof l.at === 'number' ? 't = ' + l.at + ' s' : 'at ' + l.at}</span>“{l.say}”</div>)}</div>
              {((t.checks || {}).served || []).length > 0 && <div className="hint">served: {(t.checks!.served as string[][]).map(x => x.join(' + ')).join(' · then ')}</div>}
            </div>)}</div>}
        </div>}
      </div>
    </aside>
  )
}

export function Scenarios() {
  const s = useStore(), p = usePicks()
  const cur = goScenario(s, p.go)
  const [selId, setSel] = useState<string | null>(cur?.id || null)
  const sel = s.scenarios.find(x => x.id === selId) || cur || s.scenarios[0]
  return (
    <section className="pane gacha">
      <div className="roster">{s.scenarios.map(x => {
        const mode = (x.options || {}).brain, on = cur?.id === x.id
        return <button key={x.id} className={'ccard' + (x.id === sel?.id ? ' sel' : '') + (on ? ' picked' : '')} style={{ ['--a' as any]: 'var(--ink)' }} onClick={() => setSel(x.id)}>
          <div className="av sq">{(x.name || '?')[0]}</div><b>{x.name}</b><span className="sub" title={String(x.summary || '')}>{String(x.summary || '')}</span>
          <div className="tags">{on && <span className="tagp live">picked</span>}{x.error && <span className="tagp bad">broken</span>}
            {mode && <span className="tagp">{mode === 'tools' ? 'tool brain' : mode === 'llm' ? 'chat only' : mode}</span>}{hasArm(x) && <span className="tagp">arm</span>}</div>
        </button>
      })}</div>
      {sel ? <Detail sc={sel} /> : <aside className="hero"><div className="hbody"><span className="hint">No scenarios (configs/scenarios).</span></div></aside>}
    </section>
  )
}
