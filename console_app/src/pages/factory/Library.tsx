/* Library: what the robot can do and what it handles, one page each, in one frame (list, 3-D view, details): Skills
   (bench/Skills.tsx: every skill once, shown in the 3-D view, run in the twin by itself), Objects (objects/: every
   object once at its real size), and the guard cards the server's read model gives (Cards.tsx). Only Skills starts
   anything: a twin run, and behind every check Play on robot. */
import { useState } from 'react'
import { useJson } from '../../lib/http'
import { CardsPage, type Pick } from './Cards'
import { FactoryBar } from './Bar'
import { ROUTES, type Library as Lib } from './api'
import { Skills } from './bench/Skills'
import { Objects } from './objects/Objects'

const SKILLS = 'skills', OBJECTS = 'objects'  // the Library's own pages, before the server's card sections
const PAGE_HASH: Record<string, string> = { '#bench': SKILLS, '#skills': SKILLS, '#objects': OBJECTS }

export function Library({ tabs }: { tabs: React.ReactNode }) {
  const { data: lib, err, loading, reload } = useJson<Lib>(ROUTES.library)
  const [page, setPage] = useState<string>(() => PAGE_HASH[location.hash] || SKILLS)
  const [query, setQuery] = useState('')
  const [picked, setPicked] = useState<Pick | null>(null)
  const onSkills = page === SKILLS, own = onSkills || page === OBJECTS
  const cur = own ? null : lib?.sections.find(s => s.id === page) || null
  const tab = (id: string, title: string, n?: number, hint?: string) =>
    <button key={id} role="tab" aria-selected={page === id} className={'pst' + (page === id ? ' sel' : '')} title={hint}
      onClick={() => { setPage(id); setPicked(null); setQuery('') }}><span className="pn">{title}</span>{n != null && <span className="pt">{n}</span>}</button>
  return <div className="v3main bz">
    <FactoryBar tabs={tabs} loading={loading} reload={reload} readOnly={!onSkills}>
      <div className="bz-sections" role="tablist" aria-label="Library pages">
        {tab(SKILLS, 'Skills', undefined, 'Every skill: watch it in 3-D, change its settings, run it in the twin')}
        {tab(OBJECTS, 'Objects', undefined, 'Every object: its shape at real size, its weight, material and grip notes')}
        {(lib?.sections || []).map(s => tab(s.id, s.title, s.collections.reduce((a, c) => a + c.cards.length, 0)))}
      </div>
      {!own && <input className="bz-search" type="search" placeholder="Filter by name, word or tag" value={query} onChange={e => setQuery(e.target.value)} aria-label="Filter the cards" />}
    </FactoryBar>
    {onSkills ? <Skills /> : page === OBJECTS ? <Objects /> : <CardsPage colls={cur?.collections || null} err={err} query={query} picked={picked} pick={setPicked} />}
  </div>
}
