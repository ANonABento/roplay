import { useEffect, useReducer } from 'react'
import { feed, type Want } from '../feed'

/** Re-render every `ms` (clocks, freshness). */
export function useTick(ms: number) {
  const [, tick] = useReducer((x: number) => x + 1, 0)
  useEffect(() => { const t = setInterval(tick, ms); return () => clearInterval(t) }, [ms])
}

/** Ask the robot for data while this component is on screen. */
export function useWant(fn: () => Want, deps: unknown[]) {
  useEffect(() => feed.want(fn), deps)  // eslint-disable-line react-hooks/exhaustive-deps
}

/** A pane: title bar, tools, a body whose size comes from the layout, and at most one notice over it. */
export function Pane({ id, title, tools, children, notice, className, headClass }: {
  id: string; title: string; tools?: React.ReactNode; children: React.ReactNode; className?: string; headClass?: string
  notice?: { title: string; text?: React.ReactNode; m?: string; kind?: 'warn' | 'err'; spin?: boolean } | null
}) {
  return (
    <section className={'pane ' + (className || '')} id={id}>
      <div className={'ph ' + (headClass || '')}><h2>{title}</h2>{tools && <div className="tools">{tools}</div>}</div>
      <div className="pbody">
        {children}
        {notice && <div className={'ov ' + (notice.kind || '')} role="status">
          <b>{notice.title}</b>{notice.text && <p>{notice.text}</p>}{notice.m && <div className="m">{notice.m}</div>}
        </div>}
      </div>
    </section>
  )
}

export function Seg<T extends string>({ value, options, onChange, title }: { value: T; options: [T, string, string?][]; onChange: (v: T) => void; title?: string }) {
  return <div className="seg" title={title}>{options.map(([v, label, t]) =>
    <button key={v} className={v === value ? 'on' : ''} title={t} onClick={() => onChange(v)}>{label}</button>)}</div>
}
