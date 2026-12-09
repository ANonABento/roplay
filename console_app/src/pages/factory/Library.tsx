/* Library: items, skills and actions as cards, each collection from its own source (the server's read model says
   which file). A card is the plan pane's item card (the world's .card3: a picture, a name, a line under it) with the item's
   outline to scale in place of the look's crop; picking one opens what the source says about it, with links to the
   cards it names. Read-only. */
import { useMemo, useState } from 'react'
import { itemMem, memLine } from '../../world/items'
import type { SceneItem } from '../../world/types'
import { BlockList, ShapeView } from './Blocks'
import { ROUTES, useJson, type Card, type Collection, type Library as Lib, type Section } from './api'
import { collectionScale, findCard, matches } from './format'

interface Pick { collection: string; id: string }

/** The memory line the plan pane's item card shows ("370±12 g · 3/4 held · measured"), from the same helpers. */
function memText(card: Card): string {
  const m = card.mem
  if (!m) return ''
  const seen = { mass: m.mass_kg ?? undefined, mass_std: m.mass_std_kg ?? undefined, physics_source: m.weighed_n ? 'measured' : '' } as SceneItem
  return memLine(itemMem(seen, m))
}

function CardView({ card, scale, on, pick }: { card: Card; scale: number; on: boolean; pick: () => void }) {
  const mem = memText(card)
  return <button className={'card3 bz-card' + (on ? ' foc' : '')} onClick={pick} aria-pressed={on} title={card.subtitle}>
    {scale > 0 && <ShapeView block={card.shape} scale={scale} />}
    <span className="cn">{card.title}</span>
    <span className="cw">{card.subtitle || card.tags.join(' · ')}</span>
    {mem && <span className="cmem measured">{mem}</span>}
  </button>
}

function CollectionView({ c, query, picked, pick }: { c: Collection; query: string; picked: Pick | null; pick: (p: Pick) => void }) {
  const cards = c.cards.filter(x => matches(x, query)), scale = useMemo(() => collectionScale(c), [c])
  if (query && !cards.length) return null
  return <section className="bz-coll" id={'bz-coll-' + c.id}>
    <h3>{c.title}<small>{query ? `${cards.length} of ${c.cards.length}` : c.cards.length}</small></h3>
    <p className="hint">{c.note} <span className="mono">{c.source}</span></p>
    {c.error && <p className="bz-reason bad">Could not be read: {c.error}</p>}
    {!c.error && !c.cards.length && <p className="hint bz-empty">Nothing here yet.</p>}
    <div className={'cards3 bz-cards' + (scale ? ' shapes' : '')}>{cards.map(x =>
      <CardView key={x.id} card={x} scale={scale} on={picked?.collection === c.id && picked.id === x.id} pick={() => pick({ collection: c.id, id: x.id })} />)}</div>
  </section>
}

function Detail({ lib, at, go, close }: { lib: Lib; at: Pick; go: (p: Pick) => void; close: () => void }) {
  const hit = findCard(lib, at.collection, at.id)
  if (!hit) return null
  const { card, collection } = hit
  return <aside className="bz-detail" aria-label={card.title}>
    <header><div><small className="hint">{collection.title}</small><h3>{card.title}</h3></div><button className="ghost" onClick={close} title="Close (Esc)">Close</button></header>
    {card.subtitle && <p className="bz-reason">{card.subtitle}</p>}
    {card.tags.length > 0 && <p className="bz-tags">{card.tags.map(t => <span key={t}>{t}</span>)}</p>}
    {card.shape && <div className="bz-detail-shape"><ShapeView block={card.shape} />
      <span className="hint">{card.shape.primitive} · {(card.shape.dims || []).map(d => Math.round(d * 1000)).join(' × ')} mm</span></div>}
    {card.refs.length > 0 && <p className="bz-refs">{card.refs.map(r => {
      const to = findCard(lib, r.collection, r.id)
      return <button key={r.collection + r.id} className="ghost" disabled={!to} onClick={() => go(r)} title={to ? `Open in ${to.collection.title}` : 'Not in the library'}>{to?.collection.title || r.collection}: {r.id}</button>
    })}</p>}
    <BlockList blocks={card.blocks} />
  </aside>
}

const count = (s: Section) => s.collections.reduce((a, c) => a + c.cards.length, 0)

export function Library({ tabs }: { tabs?: React.ReactNode }) {
  const { data: lib, err, loading, reload } = useJson<Lib>(ROUTES.library)
  const [section, setSection] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [picked, setPicked] = useState<Pick | null>(null)
  const cur = lib?.sections.find(s => s.id === section) || lib?.sections[0]
  const go = (p: Pick) => { const hit = lib && findCard(lib, p.collection, p.id); if (hit) { setSection(hit.section); setQuery(''); setPicked(p) } }
  return <div className="v3main bz bz-lib" onKeyDown={e => { if (e.key === 'Escape') setPicked(null) }}>
    <div className="bz-libmain">
      <header className="bz-libhead">
        {tabs}
        <div className="seg" role="tablist" aria-label="Library sections">{(lib?.sections || []).map(s =>
          <button key={s.id} role="tab" aria-selected={cur?.id === s.id} className={cur?.id === s.id ? 'on' : ''} onClick={() => { setSection(s.id); setPicked(null) }}>{s.title} <small>{count(s)}</small></button>)}</div>
        <input className="bz-search" type="search" placeholder="Filter by name, word or tag" value={query} onChange={e => setQuery(e.target.value)} aria-label="Filter the cards" />
        <span className="hint">read-only</span>
        <button className="ghost" onClick={reload} title="Read the library again">{loading ? '…' : 'Refresh'}</button>
      </header>
      {err && <p className="bz-reason bad">{err}</p>}
      {!lib && !err && <div className="hint bz-empty">Loading…</div>}
      <div className="bz-colls">{cur?.collections.map(c => <CollectionView key={c.id} c={c} query={query} picked={picked} pick={setPicked} />)}</div>
    </div>
    {lib && picked && <Detail lib={lib} at={picked} go={go} close={() => setPicked(null)} />}
  </div>
}
