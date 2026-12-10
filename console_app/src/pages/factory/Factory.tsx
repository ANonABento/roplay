/* Factory: the skill factory's jobs (stage by stage, and the work in progress) and the library (skills, items, guards),
   one tab with a switch. Jobs and the library's cards only GET the server's read models (/factory/*, /library); the
   Skills page starts twin runs (/bench) and asks for a robot run over the safety socket, as DRIVE does. Each view draws
   its own bar (Bar.tsx): the switch first, then the view's own pages and tools. */
import { useState } from 'react'
import { Seg } from '../../ui/util'
import { Jobs } from './Jobs'
import { Library } from './Library'
import './factory.css'

type View = 'jobs' | 'library'
const VIEWS: [View, string, string][] = [['jobs', 'Jobs', 'The skill factory\'s jobs, stage by stage, and its work in progress'], ['library', 'Library', 'Skills, items and guards']]
const LIBRARY_HASHES = ['#library', '#bench', '#skills', '#objects', '#safety']

export function Factory() {
  const [view, setView] = useState<View>(() => LIBRARY_HASHES.includes(location.hash) ? 'library' : 'jobs')
  const tabs = <Seg value={view} options={VIEWS} onChange={setView} />
  return view === 'library' ? <Library tabs={tabs} /> : <Jobs tabs={tabs} />
}
