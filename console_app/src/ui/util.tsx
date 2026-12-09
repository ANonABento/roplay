import { useEffect, useReducer } from 'react'
import { feed, type Want } from '../lib/feed'
import { codeParts, reflow } from '../lib/prose'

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

/** Config text (a prompt, working rules) as paragraphs and bullets, `code` as code: see prose.ts. */
export function Prose({ text, className }: { text: string | null | undefined; className?: string }) {
  const inline = (s: string) => codeParts(s).map((x, i) => i % 2 ? <code key={i}>{x}</code> : x)
  return <div className={'prose ' + (className || '')}>{reflow(text).map((b, i) => b.kind === 'p' ? <p key={i}>{inline(b.text)}</p>
    : b.kind === 'ul' ? <ul key={i}>{b.items.map((x, j) => <li key={j}>{inline(x)}</li>)}</ul>
      : <ol key={i}>{b.items.map((x, j) => <li key={j}>{inline(x)}</li>)}</ol>)}</div>
}
