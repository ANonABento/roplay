import { Fragment, useState } from 'react'
import { useStore, type Scenario } from '../../store'
import { BRAIN_WORD, goScenario, picks, roleName, usePicks } from '../../picks'

export let roleToShow: string | null = null  // "view" on a scenario's role opens the Roles tab on it

function Detail({ sc }: { sc: Scenario }) {
  const s = useStore(), p = usePicks()
  const cur = goScenario(s, p.go), picked = cur?.id === sc.id, o = sc.options || {}, busy = !!s.session.busy || s.session.live
  const scene = Object.entries((sc.scene as Record<string, any>) || {}).filter(([k]) => k !== 'seed')
  const table = sc.role === 'table_clear' && o.brain === 'tools'
  const c = (sc.checks as any) || {}, checks: [string, string][] = []
  if ((c.served || []).length) checks.push(['Served', c.served.map((x: string[]) => x.join(' + ')).join(' · then ')])
  if (c.first_words_s) checks.push(['First words within', c.first_words_s + ' s'])
  if (c.persona_way) checks.push(["The persona's way", 'the held item ends up where it puts it'])
  const tint = sc.live ? 'var(--ink)' : 'var(--faint)'
  return (
    <aside className="hero" style={{ ['--a' as any]: tint }}>
      <div className="hhead"><div className="av sq">{sc.live ? 'LIVE' : 'SIM'}</div>
        <div style={{ minWidth: 0 }}><h3>{sc.name}</h3><div className="tags"><span className="tagp">{sc.id}</span>{picked && <span className="tagp live">picked for Go live</span>}</div></div></div>
      <div className="hbody">
        {sc.error && <div className="note warn">{sc.error}</div>}
        {!!sc.summary && <div>{String(sc.summary)}</div>}
        <div className="hacts">{sc.live
          ? <button className="btn pri hit" disabled={picked || busy} onClick={() => picks.use(sc.id)}>{picked ? 'Picked' : 'Use for Go live'}</button>
          : <div className="note">Scripted customer: this one runs in the sim and the bench (scripts/grade_twin.py), not with a live session.</div>}</div>
        <div className="hsec"><h4>Setup</h4><div className="dkv">
          <span>Role</span><b>{roleName(s, sc.role)} <button className="rs hit" onClick={() => { roleToShow = sc.role || null; picks.tab('role') }}>view</button></b>
          <span>Persona</span><b>{(s.personas.find(x => x.id === sc.persona) || {}).name || sc.persona} <span className="hint">(default; pick another in Personas)</span></b>
          <span>Venue</span><b className="m">{String(sc.venue || 'demo_booth')}</b>
          {Object.keys((sc.persona_overrides as object) || {}).length > 0 && <><span>Persona tweaks</span><b className="m">{JSON.stringify(sc.persona_overrides)}</b></>}
        </div></div>
        <div className="hsec"><h4>Run options</h4><div className="dkv">
          <span>Brain</span><b>{BRAIN_WORD[o.brain] || o.brain}</b>
          <span>Greeting</span><b className="m">{o.greet === 'auto' ? "the persona's (greets first)" : o.greet}</b>
          <span>Fillers</span><b className="m">{o.filler_after_s ? 'after ' + o.filler_after_s + ' s' : 'off'}</b>
          <span>Speculative start</span><b className="m">{o.speculative_start === false ? 'off' : 'on'}</b>
          <span>End of turn</span><b className="m">{o.endpoint || 'the console setting'}</b>
          {table && <><span>Arm</span><b>{o.arm === 'real' ? <><span style={{ color: 'var(--redInk)' }}>REAL arm</span> (gate open, each pick rehearsed first)</> : 'twin (simulated, nothing moves)'}</b>
            <span>Table</span><b className="m">{o.table_scene || ''}</b></>}
        </div>
          {table ? (o.arm === 'real'
            ? <div className="note warn">The real arm moves. Open the motion gate (START), re-capture the table scene first, and keep a hand on STOP. Speaking over the robot holds the arm.</div>
            : <div className="note">The table job on a simulated robot: real voice, real decisions, the arm only in the twin. Set options.arm: real in the scenario file for the robot.</div>)
            : o.brain === 'tools' && <div className="note">The tool brain needs the Edge-LLM server up (LLM tab). Its tools act on a stand-in until the robot's skills are plugged in: it takes orders and talks, nothing moves.</div>}
        </div>
        <div className="hsec"><h4>On the tables<small>{scene.length ? ((sc.scene as any).seed != null ? 'seed ' + (sc.scene as any).seed : '') : "the venue's ranges"}</small></h4>
          {scene.length ? <table className="tbl"><tbody><tr><th>Station</th><th>Items</th></tr>
            {scene.map(([st, it]) => <tr key={st}><td className="m">{st}</td><td>{Object.entries(it as Record<string, number>).map(([k, n]) => `${n} × ${k.replace(/_/g, ' ')}`).join(', ')}</td></tr>)}</tbody></table>
            : <span className="hint">Not set: configs/venues/roles.yaml decides.</span>}</div>
        {((sc.customer as any[]) || []).length > 0 && <div className="hsec"><h4>Customer script</h4><div className="script">
          {(sc.customer as any[]).map((l, i) => <div key={i}><span>{typeof l.at === 'number' ? 't = ' + l.at + ' s' : 'at ' + l.at}</span>“{l.say}”</div>)}</div></div>}
        {checks.length > 0 && <div className="hsec"><h4>Success checks</h4><div className="dkv">{checks.map(([k, v]) => <Fragment key={k}><span>{k}</span><b>{v}</b></Fragment>)}</div></div>}
      </div>
    </aside>
  )
}

export function Scenarios() {
  const s = useStore(), p = usePicks()
  const cur = goScenario(s, p.go)
  const [selId, setSel] = useState<string | null>((cur && !cur.adhoc && cur.id) || null)
  const sel = s.scenarios.find(x => x.id === selId) || (cur && !cur.adhoc ? cur : null) || s.scenarios[0]
  return (
    <section className="pane gacha">
      <div className="roster">{s.scenarios.map(x => {
        const mode = (x.options || {}).brain, on = cur?.id === x.id
        return <button key={x.id} className={'ccard' + (x.id === sel?.id ? ' sel' : '') + (on ? ' picked' : '')} style={{ ['--a' as any]: x.live ? 'var(--ink)' : 'var(--faint)' }} onClick={() => setSel(x.id)}>
          <div className="av sq">{x.live ? 'LIVE' : 'SIM'}</div><b>{x.name}</b><span className="sub">{roleName(s, x.role)} · {x.persona || ''}</span>
          <div className="tags">{on && <span className="tagp live">picked</span>}{x.error ? <span className="tagp bad">broken</span> : <span className="tagp">{x.live ? 'live customer' : 'scripted · sim'}</span>}
            {mode && <span className="tagp">{mode === 'tools' ? 'tool brain' : mode === 'llm' ? 'chat only' : mode}</span>}</div>
        </button>
      })}</div>
      {sel ? <Detail sc={sel} /> : <aside className="hero"><div className="hbody"><span className="hint">No scenarios (configs/scenarios).</span></div></aside>}
    </section>
  )
}
