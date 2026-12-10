/* Library: what the robot can do and what it handles, one page each, in one frame: Skills (bench/Skills.tsx: every
   skill once, shown in the 3-D view, run in the twin on demand), and the item and guard cards the server's read model
   gives (Cards.tsx). Only Skills starts anything: a twin run, and behind every check Play on robot. */
import { useState } from 'react'
import { useJson } from '../../lib/http'
import { CardsPage, type Pick } from './Cards'
import { FactoryBar } from './Bar'
import { ROUTES, type Library as Lib } from './api'
import { Skills } from './bench/Skills'

const SKILLS = 'skills'  // the Library's own page, before the server's sections
const PAGE_HASH: Record<string, string> = { '#bench': SKILLS, '#skills': SKILLS }

export function Library({ tabs }: { tabs: React.ReactNode }) {
  const { data: lib, err, loading, reload } = useJson<Lib>(ROUTES.library)
  const [page, setPage] = useState<string>(() => PAGE_HASH[location.hash] || SKILLS)
  const [query, setQuery] = useState('')
  const [picked, setPicked] = useState<Pick | null>(null)
  const onSkills = page === SKILLS
  const cur = onSkills ? null : lib?.sections.find(s => s.id === page) || null
  const tab = (id: string, title: string, n?: number, hint?: string) =>
    <button key={id} role="tab" aria-selected={page === id} className={'pst' + (page === id ? ' sel' : '')} title={hint}
      onClick={() => { setPage(id); setPicked(null); setQuery('') }}><span className="pn">{title}</span>{n != null && <span className="pt">{n}</span>}</button>
  return <div className="v3main bz">
    <FactoryBar tabs={tabs} loading={loading} reload={reload} readOnly={!onSkills}>
      <div className="bz-sections" role="tablist" aria-label="Library pages">
        {tab(SKILLS, 'Skills', undefined, 'Every skill: watch it in 3-D, change its settings, run it in the twin')}
        {(lib?.sections || []).map(s => tab(s.id, s.title, s.collections.reduce((a, c) => a + c.cards.length, 0)))}
      </div>
      {!onSkills && <input className="bz-search" type="search" placeholder="Filter by name, word or tag" value={query} onChange={e => setQuery(e.target.value)} aria-label="Filter the cards" />}
    </FactoryBar>
    {onSkills ? <Skills /> : <CardsPage colls={cur?.collections || null} err={err} query={query} picked={picked} pick={setPicked} />}
  </div>
}
