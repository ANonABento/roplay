/* Collections of cards, each from its own source (the server's read model says which file), and one card's detail:
   the Library's item and guard cards and the Jobs page's work in progress (drafts, packages, video verbs). A card is
   the plan pane's item card (the world's .card3: a picture, a name, a line under it) with the item's outline to scale
   in place of the look's crop; picking one opens what the source says about it, with links to the cards it names. */
import { useMemo } from 'react'
import { itemMem, memLine } from '../../world/items'
import type { SceneItem } from '../../world/types'
import { BlockList, ShapeView } from './Blocks'
import type { Card, Collection } from './api'
import { cardLine, collectionScale, matches } from './format'

export interface Pick { collection: string; id: string }

/** The memory line the plan pane's item card shows ("370±12 g · 3/4 held · measured"), from the same helpers. */
function memText(card: Card): string {
  const m = card.mem
  if (!m) return ''
  const seen = { mass: m.mass_kg ?? undefined, mass_std: m.mass_std_kg ?? undefined, physics_source: m.weighed_n ? 'measured' : '' } as SceneItem
  return memLine(itemMem(seen, m))
}

/** A card. In a collection whose items have sizes it is the plan pane's item card (outline, name, line); in one of
 *  words (guards, drafts, verbs) it is the name in full, what it is, and its first tags. */
function CardView({ card, scale, on, pick }: { card: Card; scale: number; on: boolean; pick: () => void }) {
  const mem = memText(card), line = cardLine(card)
  return <button className={'card3 bz-card' + (on ? ' foc' : '')} onClick={pick} aria-pressed={on} title={card.subtitle || card.title}>
    {scale > 0 && <ShapeView block={card.shape} scale={scale} />}
    <span className="cn">{card.title}</span>
    {line && <span className="cw">{line}</span>}
    {mem && <span className="cmem measured">{mem}</span>}
    {!scale && line !== card.tags.join(' · ') && card.tags.length > 0 && <span className="bz-tags">{card.tags.slice(0, CARD_TAGS).map(t => <span key={t}>{t}</span>)}</span>}
  </button>
}
const CARD_TAGS = 3  // tags on a words card (all of them are in its detail)

export function CollectionView({ c, query, picked, pick }: { c: Collection; query: string; picked: Pick | null; pick: (p: Pick) => void }) {
  const cards = c.cards.filter(x => matches(x, query)), scale = useMemo(() => collectionScale(c), [c])
  if (query && !cards.length) return null
  return <section className="bz-coll" id={'bz-coll-' + c.id}>
    <h3>{c.title}<small>{query ? `${cards.length} of ${c.cards.length}` : c.cards.length}</small></h3>
    <p className="hint">{c.note} <span className="mono">{c.source}</span></p>
    {c.error && <p className="bz-reason bad">Could not be read: {c.error}</p>}
    {!c.error && !c.cards.length && <p className="hint bz-empty">Nothing here yet.</p>}
    <div className={'cards3 bz-cards' + (scale ? ' shapes' : ' words')}>{cards.map(x =>
      <CardView key={x.id} card={x} scale={scale} on={picked?.collection === c.id && picked.id === x.id} pick={() => pick({ collection: c.id, id: x.id })} />)}</div>
  </section>
}

/** The card's collection and the card itself, wherever it is among `colls` (null: not there). */
export function findIn(colls: Collection[], collection: string, id: string): { collection: Collection; card: Card } | null {
  const c = colls.find(x => x.id === collection), card = c?.cards.find(x => x.id === id)
  return c && card ? { collection: c, card } : null
}

export function Detail({ colls, at, go, close }: { colls: Collection[]; at: Pick; go: (p: Pick) => void; close: () => void }) {
  const hit = findIn(colls, at.collection, at.id)
  if (!hit) return null
  const { card, collection } = hit
  // the cards this one names, under the collection each is in
  const groups: [string, (Pick & { found: boolean })[]][] = []
  for (const r of card.refs) {
    const to = findIn(colls, r.collection, r.id), title = to?.collection.title || r.collection
    let g = groups.find(x => x[0] === title)
    if (!g) groups.push(g = [title, []])
    g[1].push({ ...r, found: !!to })
  }
  return <aside className="bz-detail" aria-label={card.title}>
    <header><div><small>{collection.title}</small><h3>{card.title}</h3></div><button className="ghost" onClick={close} title="Close (Esc)">Close</button></header>
    {card.subtitle && <p className="bz-reason">{card.subtitle}</p>}
    {card.tags.length > 0 && <p className="bz-tags">{card.tags.map(t => <span key={t}>{t}</span>)}</p>}
    {card.shape && <div className="bz-detail-shape"><ShapeView block={card.shape} />
      <span className="hint">{card.shape.primitive} · {(card.shape.dims || []).map(d => Math.round(d * 1000)).join(' × ')} mm</span></div>}
    {groups.map(([title, refs]) => <p key={title} className="bz-refs"><small>{title}</small>{refs.map(r =>
      <button key={r.id} className="ghost" disabled={!r.found} onClick={() => go(r)} title={r.found ? `Open in ${title}` : 'Not here'}>{r.id}</button>)}</p>)}
    <BlockList blocks={card.blocks} />
  </aside>
}

/** Collections side by side with a filter, and the picked card's detail on the right. */
export function CardsPage({ colls, err, query, picked, pick }: { colls: Collection[] | null; err: string | null; query: string; picked: Pick | null; pick: (p: Pick | null) => void }) {
  return <div className="bz-body" onKeyDown={e => { if (e.key === 'Escape') pick(null) }}>
    <div className="bz-colls">
      {err && <p className="bz-reason bad">{err}</p>}
      {!colls && !err && <div className="wmsg">Loading…</div>}
      {colls?.map(c => <CollectionView key={c.id} c={c} query={query} picked={picked} pick={pick} />)}
    </div>
    {colls && picked && <Detail colls={colls} at={picked} go={pick} close={() => pick(null)} />}
  </div>
}
