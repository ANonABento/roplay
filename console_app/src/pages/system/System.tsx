import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { model } from '../../lib/conv'
import { go, useStore } from '../../lib/store'
import { onKey } from '../../lib/safety'
import { statusItems, type Item } from '../../lib/status'
import { Seg, useTick } from '../../ui/util'
import { Ramp } from './Ramp'
import { Settings } from './Settings'
import { FaultList } from '../../ui/Faults'

const CARDS = ['Link', 'Motion gate', 'Robot data', 'Robot', 'Battery', 'Voice loop', 'LLM', 'Thor GPU', 'Thor CPU 11–13', 'Console cost']
const hist: Record<string, (number | null)[]> = {}
function spark(key: string, v: number | null | undefined): string {
  const a = (hist[key] = hist[key] || [])
  a.push(v ?? null); if (a.length > 60) a.shift()
  const mx = Math.max(1, ...a.filter((x): x is number => x != null))
  return a.map((y, i) => `${(i / 59 * 100).toFixed(1)},${(26 - (y ?? 0) / mx * 24).toFixed(1)}`).join(' ')
}

function Cards() {
  const s = useStore()
  useTick(1000)
  const [pts, setPts] = useState<Record<string, string>>({})
  const it = statusItems(s), H = s.health
  // one sample a second, whatever re-renders in between
  useEffect(() => {
    const t = setInterval(() => {
      const st = useStore.getState(), h = st.health
      const val: Record<string, number | null | undefined> = {
        'Link': st.rtt, 'LLM': h.llm && h.llm.ms, 'Thor GPU': h.gpu && h.gpu.pct, 'Thor CPU 11–13': h.cpu,
        'Console cost': h.console_cpu != null ? h.console_cpu + ((h.robot || {}).cpu || 0) : null, 'Battery': ((h.robot || {}).power || {}).soc,
      }
      setPts(Object.fromEntries(Object.entries(val).map(([k, v]) => [k, spark(k, v)])))
    }, 1000)
    return () => clearInterval(t)
  }, [])
  void H
  return <div className="hgrid">{CARDS.map(n => {
    const [, l, v] = it.find(x => x[0] === n) || ([n, 'warn', 'no data'] as Item)
    const col = l === 'ok' ? 'var(--emerald)' : l === 'warn' ? 'var(--amber)' : 'var(--red)'
    const parts = v.split(' · ')
    return <div key={n} className={'hc ' + (l === 'ok' ? '' : l)}>
      <div className="t lbl"><span className={'dot ' + l} />{n}</div>
      <div className="v">{parts[0]}</div><div className="s">{parts.slice(1).join(' · ') || ' '}</div>
      {pts[n] && <svg viewBox="0 0 100 28" preserveAspectRatio="none"><polyline fill="none" stroke={col} strokeWidth="1.5" points={pts[n]} /></svg>}
    </div>
  })}</div>
}

/** Robot: Settings (every setting the robot runs with) | Health & logs (cards, logs, the speed ramp). */
export function System() {
  const tab = useStore(s => s.robotTab)
  return <div className="screen"><div className="sysmain">
    <Seg value={tab} onChange={t => go('System', t)} title="Robot" options={[['settings', 'Settings'], ['health', 'Health & logs']]} />
    {tab === 'settings' ? <Settings /> : <HealthLogs />}
  </div></div>
}

function HealthLogs() {
  useStore(s => s.logVersion)
  const logPath = useStore(s => s.logPath)
  const [lvl, setLvl] = useState<'all' | 'warn' | 'error'>('all')
  const [follow, setFollow] = useState(true)
  const box = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => { if (follow && box.current) box.current.scrollTop = box.current.scrollHeight })
  const exportLog = () => {
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([model.log.map(l => `${l.ts} ${l.lvl} ${l.src} ${l.msg}`).join('\n')], { type: 'text/plain' }))
    a.download = 'roplay-console-' + new Date().toISOString().slice(0, 19).replace(/:/g, '') + '.log'; a.click()
  }
  useEffect(() => onKey(k => {
    if (k === 'f') { setFollow(f => !f); return true }
    if (k === 'x') { exportLog(); return true }
    if (k === 'v') { setLvl(v => v === 'all' ? 'warn' : v === 'warn' ? 'error' : 'all'); return true }
    return false
  }), [])
  const rows = model.log.filter(l => lvl === 'all' || l.lvl === 'error' || (lvl === 'warn' && l.lvl === 'warn')).slice(-1500)
  return (
    <>
      <section className="pane sysfaults" id="faults" data-content-height><div className="ph"><h2>Robot faults</h2><div className="tools"><span className="hint">ISA-18.2: new · acknowledged · gone but not seen · shelved</span></div></div>
        <div className="cx-fl-dark"><FaultList /></div></section>
      <Cards />
      <div className="sysrow">
      <section className="pane">
        <div className="ph"><h2>Logs</h2><div className="tools">
          <span className="hint mono" title={logPath}>{logPath.split('/').pop()}</span>
          <Seg value={lvl} onChange={setLvl} title="Level (V)" options={[['all', 'All'], ['warn', 'Warn+'], ['error', 'Errors']]} />
          <button className="ghost hit" onClick={exportLog}>Export<kbd>X</kbd></button>
          <button className="ghost hit" onClick={() => setFollow(!follow)}>{follow ? 'Following' : 'Paused'}<kbd>F</kbd></button>
        </div></div>
        <div className="syslog" ref={box}>{rows.map((L, i) => <div key={i}>
          <span className="tm">{L.ts}</span><span className={'lv-' + L.lvl}>{L.lvl.toUpperCase()}</span><span className="src">{L.src}</span><span className="msg">{L.msg}</span></div>)}</div>
      </section>
      <Ramp />
      </div>
    </>
  )
}
