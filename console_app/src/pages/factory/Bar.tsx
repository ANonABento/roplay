/** The bar over a view: the Jobs | Library switch, the view's own controls, and (right) "read-only" (the bench is not:
 *  it starts twin runs) + Refresh. */
export function FactoryBar({ tabs, children, loading, reload, readOnly = true, note }: { tabs: React.ReactNode; children?: React.ReactNode; loading: boolean; reload: () => void; readOnly?: boolean; note?: string }) {
  return <header className="pipe3 bz-head">
    {tabs}<i className="bz-div" />
    {children}
    <span className="pspacer" />
    <span className="hint">{note ?? (readOnly ? 'read-only' : 'twin runs by themselves · one at a time')}</span>
    <button className="ghost" onClick={reload} title="Read it again">{loading ? '…' : 'Refresh'}</button>
  </header>
}
