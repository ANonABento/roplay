/** The keyboard sheet: groups of [key, what it does]. Each page lists its own keys (App.tsx PAGES). */
export type KeyGroup = [title: string, keys: [key: string, what: string][]]

export function KeySheet({ groups, onClose }: { groups: KeyGroup[]; onClose: () => void }) {
  return (
    <div className="keys" onClick={e => { if (e.target === e.currentTarget) onClose() }}>
      <div className="card" role="dialog" aria-label="Keyboard shortcuts"><h2>Keyboard shortcuts</h2><div className="kgrid">
        {groups.map(([title, keys]) => <div key={title} className="kgroup">
          <span className="sec lbl">{title}</span>
          {keys.map(([k, t]) => <div key={k} className="krow"><kbd>{k}</kbd><span>{t}</span></div>)}
        </div>)}
      </div></div>
    </div>
  )
}
