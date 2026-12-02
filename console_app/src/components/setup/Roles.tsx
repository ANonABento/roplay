/* Roles: the jobs (configs/roles). Read-only except the boost words, which apply to the role for every
   persona. A role can also be run live with no scenario. */
import { Fragment, useState } from 'react'
import { send } from '../../link'
import { useStore, type Role } from '../../store'
import { goScenario, pickedPersona, picks, short, usePicks } from '../../picks'
import { wordsFor } from '../../conv'
import { roleToShow } from './Scenarios'

function Detail({ x }: { x: Role & Record<string, any> }) {
  const s = useStore(), pk = usePicks()
  const p = pickedPersona(s, pk), cur = goScenario(s, pk.go), busy = !!s.session.busy || s.session.live
  const pw = wordsFor(p, x.id), ed = ((s.setup.words || {}) as any)[x.id] || { add: [], remove: [] }
  const added = new Set<string>(ed.add.map((w: string) => w.toLowerCase()))
  const w = x.words || {}, menu = Object.entries((x.menu || {}) as Record<string, string>)
  const picked = cur?.adhoc && cur.role === x.id
  return (
    <aside className="hero" style={{ ['--a' as any]: 'var(--tool)', flexBasis: 480 }}>
      <div className="hhead"><div className="av">{(x.name || '?')[0]}</div><div style={{ minWidth: 0 }}><h3>{x.name}</h3><div className="tags"><span className="tagp">{x.id}</span></div></div></div>
      <div className="hbody">
        {x.error && <div className="note warn">{x.error}</div>}
        <div className="hacts"><button className="btn hit" disabled={busy || picked} onClick={() => picks.use('live', x.id)} title="Go live with this role, the picked persona and no scenario">
          {picked ? 'Picked (no scenario)' : 'Go live with this role, no scenario'}</button></div>
        <div className="hsec"><h4>The job</h4><div className="dkv">
          <span>Prompt</span><b className="long">{x.prompt || ''}</b>
          <span>Greeting</span><b>{x.greeting ? `“${x.greeting}”` : <span className="hint">—</span>} <span className="hint">(when the persona has none)</span></b>
          <span>Calls a request</span><b className="m">{w.request || 'order'}</b><span>Calls the person</span><b className="m">{w.who || 'customer'}</b>
          <span>Items go</span><b className="m">{x.deliver}{x.finish && x.finish !== 'none' ? ' → ' + x.finish : ''}</b>
          <span>Works at</span><b className="m">{x.home || ''}{x.bin_at ? ' · bin: ' + x.bin_at : ''}</b>
        </div></div>
        <div className="hsec"><h4>{(w.items || 'menu').replace(/^./, (c: string) => c.toUpperCase())}<small>{menu.length} · the order tool takes only these words</small></h4>
          {menu.length ? <table className="tbl"><tbody><tr><th>Word</th><th>What the camera calls it</th><th>Kept at</th></tr>
            {menu.map(([k, v]) => <tr key={k}><td className="m">{k}</td><td>{v}</td>
              <td className="m">{Object.entries((x.stations || {}) as Record<string, string>).filter(([, l]) => l === v).map(([st]) => st).join(', ') || '—'}</td></tr>)}</tbody></table>
            : <span className="hint">None: talk only.</span>}</div>
        {Object.keys(x.actions || {}).length > 0 && <div className="hsec"><h4>Its own actions</h4><div className="dkv">
          {Object.entries(x.actions as Record<string, string>).map(([k, v]) => <Fragment key={k}><span className="mono">{k}</span><b>{v}</b></Fragment>)}</div></div>}
        {x.rules && <div className="hsec"><h4>Working rules<small>for the tool brain</small></h4><div className="dkv" style={{ gridTemplateColumns: '1fr' }}><b className="long">{x.rules}</b></div></div>}
        <div className="hsec"><h4>Boost words<small>{pw.length} · {x.name} with {p ? short(p.name) : '—'}</small></h4>
          <div className="chips">
            {pw.map(wd => <button key={wd} className={'wc x' + (added.has(wd.toLowerCase()) ? ' add' : '')} title="Click: remove" onClick={() => send({ cmd: 'words', role: x.id, remove: [wd] })}>{wd}</button>)}
            {ed.remove.map((wd: string) => <button key={'-' + wd} className="wc gone x" title="Removed. Click: put it back" onClick={() => send({ cmd: 'words', role: x.id, add: [wd] })}>{wd}</button>)}
            <input className="addw" placeholder="+ add a word" maxLength={40} spellCheck={false} aria-label="Add a boost word"
              onKeyDown={e => { e.stopPropagation(); const t = e.currentTarget; if (e.key === 'Enter' && t.value.trim()) { send({ cmd: 'words', role: x.id, add: [t.value.trim()] }); t.value = '' } }} />
          </div>
          <span className="hint">Biases speech-to-text toward these words; they light up in chat when heard. Edits apply to this role, every persona. Dashed: added here. The rest of the role is its file (configs/roles/{x.id}.yaml).</span></div>
      </div>
    </aside>
  )
}

export function Roles() {
  const s = useStore(), pk = usePicks(), cur = goScenario(s, pk.go)
  const [selId, setSel] = useState<string | null>(roleToShow || cur?.role || null)
  const sel = (s.roles.find(r => r.id === selId) || s.roles[0]) as (Role & Record<string, any>) | undefined
  return (
    <section className="pane gacha">
      <div className="roster">{s.roles.map((x: any) => {
        const n = Object.keys(x.menu || {}).length
        return <button key={x.id} className={'ccard' + (x.id === sel?.id ? ' sel' : '')} style={{ ['--a' as any]: 'var(--tool)' }} onClick={() => setSel(x.id)}>
          <div className="av">{(x.name || '?')[0]}</div><b>{x.name}</b>
          <span className="sub">{n ? n + ' ' + ((x.words || {}).items || 'items') : 'no items'} · {x.deliver || ''}</span>
          <div className="tags">{cur?.role === x.id && <span className="tagp live">in the picked scenario</span>}{x.error && <span className="tagp bad">broken</span>}</div></button>
      })}</div>
      {sel && <Detail x={sel} />}
    </section>
  )
}
