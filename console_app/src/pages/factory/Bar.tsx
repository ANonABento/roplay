/** The bar over a view: the Jobs | Library switch, the view's own controls, and (right) "read-only" + Refresh. */
export function FactoryBar({ tabs, children, loading, reload }: { tabs: React.ReactNode; children?: React.ReactNode; loading: boolean; reload: () => void }) {
  return <header className="pipe3 bz-head">
    {tabs}<i className="bz-div" />
    {children}
    <span className="pspacer" />
    <span className="hint">read-only</span>
    <button className="ghost" onClick={reload} title="Read it again">{loading ? '…' : 'Refresh'}</button>
  </header>
}
