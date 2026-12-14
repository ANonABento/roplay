/* Library -> Objects: every object once (left), at its real size in the console's 3-D view (middle: its mesh, or the
   stand-in shape the twin uses), what is known about it (right): sizes, mass, friction, material, grip notes, and
   which files say so. Read-only. */
import { useEffect, useRef, useState } from 'react'
import { useJson } from '../../../lib/http'
import { robotView } from '../../../lib/robot3d'
import { useStore } from '../../../lib/store'
import { OBJECTS, type Obj, type Objects as Data } from './api'
import { OBJ_CHIPS, filterObjects, objChipCount, sizeWords, type ObjFilter } from './logic'
import { object3 } from './objectview'

const CHIP_WORDS: Record<string, string> = { mesh: 'mesh', 'stand-in': 'stand-in', remembered: 'remembered' }
const count = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`
/** What the view draws, in words: the mesh, its built shape (closed), the stand-in, or a dashed box. */
const viewWords = (o: Obj) => `${o.mesh ? 'mesh' : o.built ? 'built shape, drawn closed' : o.shape ? `stand-in ${o.shape.primitive}` : 'no size known: a dashed box'}`
  + (o.size_m ? ` · ${sizeWords(o.size_m)}` : '')

function ObjRow({ o, on, pick }: { o: Obj; on: boolean; pick: () => void }) {
  return <button className={'bz-job bz-obj' + (on ? ' on' : '')} onClick={pick} aria-pressed={on} title={o.names.join(', ')}>
    <span className="bz-job-top"><b>{o.name}</b><span className="hint num">{sizeWords(o.size_m) || 'no size'}</span></span>
    <span className="bz-bench-facts">{o.chips.map(c => <span key={c} className={'bz-k-' + c}>{CHIP_WORDS[c] || c}</span>)}
      {o.mass && <span>{o.mass.replace(/ \(.*\)$/, '')}</span>}</span>
  </button>
}

function Row({ k, children }: { k: string; children: React.ReactNode }) {
  return <div className="bz-bench-row"><span className="bz-bench-k">{k}</span><span className="bz-bench-v">{children}</span></div>
}

function Details({ o, chips }: { o: Obj; chips: Record<string, string> }) {
  return <>
    <header className="bz-bench-title"><div><small title={o.chips.map(c => `${CHIP_WORDS[c]}: ${chips[c]}`).join('\n')}>{o.chips.map(c => CHIP_WORDS[c]).join(' · ')}</small><h3>{o.name}</h3></div></header>
    {o.names.length > 0 && <p className="hint">also: {o.names.join(', ')}</p>}
    <section className="bz-block bz-bench-box">
      <h4>SIZE AND WEIGHT</h4>
      <Row k="size">{sizeWords(o.size_m) || 'not known'}{o.shape && !o.mesh && !o.built && <span className="hint">({o.shape.primitive})</span>}</Row>
      <Row k="mass">{o.mass || 'not known'}</Row>
      <Row k="friction">{o.friction || 'not known'}</Row>
      {o.material && <Row k="material">{o.material.name}{o.material.density && <span className="hint">density {o.material.density}</span>}</Row>}
    </section>
    <section className="bz-block bz-bench-box">
      <h4>IN THE TWIN</h4>
      <p className="bz-reason">{o.mesh ? `Its mesh: ${count(o.mesh.parts.length, 'convex part')} (configs/items/${o.mesh.item}).` : o.built ? `${o.built[0].toUpperCase()}${o.built.slice(1)}.`
        : o.shape ? `No mesh: a ${o.shape.primitive} of its size stands in for it.` : 'No size known: the twin has no shape for it.'}</p>
    </section>
    {o.grip.length > 0 && <section className="bz-block bz-bench-box"><h4>GRIP NOTES</h4>
      <ul className="bz-obj-notes">{o.grip.map(g => <li key={g}>{g}</li>)}</ul></section>}
    {o.facts.length > 0 && <section className="bz-block bz-bench-box"><h4>MORE</h4>{o.facts.map(([k, v]) => <Row key={k + v} k={k}>{v}</Row>)}</section>}
    <section className="bz-block bz-bench-box"><h4>FROM</h4>
      {o.sources.map(s => <Row key={s.kind + s.id} k={s.kind}><span className="mono">{s.id}</span><span className="hint mono">{s.file}</span></Row>)}</section>
  </>
}

export function Objects() {
  const { data, err } = useJson<Data>(OBJECTS.list)
  const [chip, setChip] = useState<ObjFilter>('all'), [q, setQ] = useState('')
  const [id, setId] = useState<string | null>(null)
  const [meshErr, setMeshErr] = useState<string | null>(null)
  const host = useRef<HTMLDivElement>(null)
  const model = useStore(x => x.model)
  const all = data?.objects || [], shown = filterObjects(all, chip, q)
  const o = all.find(x => x.id === id) || null
  useEffect(() => { if (!id && all.length) setId((all.find(x => x.mesh) || all[0]).id) }, [id, all])
  useEffect(() => {
    if (!host.current) return
    object3.open(host.current); object3.onError = setMeshErr
    return () => { object3.onError = null; object3.close() }
  }, [])
  useEffect(() => { if (model) robotView.load(model).then(() => robotView.setRobotVisible(false)) }, [model])
  useEffect(() => { setMeshErr(null); object3.show(o) }, [o])
  return <div className="bz-body bz-bench">
    <aside className="bz-side bz-bench-list" aria-label="Objects">
      <div className="bz-chips" role="tablist">{OBJ_CHIPS.filter(([c]) => objChipCount(all, c)).map(([c, label]) =>
        <button key={c} role="tab" aria-selected={chip === c} className={'bz-chip' + (chip === c ? ' on' : '')} title={c === 'all' ? 'Every object' : data?.chips[c]}
          onClick={() => setChip(c)}>{label}<small>{objChipCount(all, c)}</small></button>)}</div>
      <input className="bz-search" type="search" placeholder="Filter" value={q} onChange={e => setQ(e.target.value)} aria-label="Filter the objects" />
      {err && <p className="bz-reason bad">{err}</p>}
      {shown.map(x => <ObjRow key={x.id} o={x} on={x.id === id} pick={() => setId(x.id)} />)}
      {data && !shown.length && <p className="hint bz-empty">No object matches.</p>}
    </aside>
    <div className="bz-bench-mid">
      <div className="bz-bench-view" ref={host} onDoubleClick={() => object3.show(o)}>
        {o && <div className="bz-bench-state quiet">{viewWords(o)}</div>}
        {meshErr && <p className="bz-reason bad bz-obj-err">The mesh did not load ({meshErr}): its stand-in is shown.</p>}
      </div>
    </div>
    <aside className="bz-detail bz-bench-panel" aria-label="The object">
      {o && data ? <Details o={o} chips={data.chips} /> : <p className="hint">{err || 'Loading the objects…'}</p>}
    </aside>
  </div>
}
