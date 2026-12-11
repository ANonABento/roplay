/* Library: what the robot can do, what it handles and what keeps it safe, one page each, in one frame (list, view,
   details): Skills (bench/Skills.tsx: every skill once, shown in the 3-D view, run in the twin by itself), Objects
   (objects/: every object once at its real size), Safety (safety/: the speed limits and the guards, what each applies
   to). Only Skills starts anything: a twin run, and behind every check Play on robot. */
import { useState } from 'react'
import { FactoryBar } from './Bar'
import { Skills } from './bench/Skills'
import { Objects } from './objects/Objects'
import { Safety } from './safety/Safety'

type Page = 'skills' | 'objects' | 'safety'
const PAGES: [Page, string, string][] = [
  ['skills', 'Skills', 'Every skill: watch it in 3-D, change its settings, run it in the twin'],
  ['objects', 'Objects', 'Every object: its shape at real size, its weight, material and grip notes'],
  ['safety', 'Safety', 'The speed limits and the guards, and which skills each applies to'],
]
const PAGE_HASH: Record<string, Page> = { '#bench': 'skills', '#skills': 'skills', '#objects': 'objects', '#safety': 'safety' }

export function Library({ tabs }: { tabs: React.ReactNode }) {
  const [page, setPage] = useState<Page>(() => PAGE_HASH[location.hash] || 'skills')
  const [again, setAgain] = useState(0)  // Refresh: the page is made again (it reads everything afresh)
  return <div className="v3main bz">
    <FactoryBar tabs={tabs} loading={false} reload={() => setAgain(n => n + 1)} readOnly={page !== 'skills'}>
      <div className="bz-sections" role="tablist" aria-label="Library pages">{PAGES.map(([id, title, hint]) =>
        <button key={id} role="tab" aria-selected={page === id} className={'pst' + (page === id ? ' sel' : '')} title={hint}
          onClick={() => setPage(id)}><span className="pn">{title}</span></button>)}</div>
    </FactoryBar>
    {page === 'skills' ? <Skills key={again} /> : page === 'objects' ? <Objects key={again} /> : <Safety key={again} />}
  </div>
}
