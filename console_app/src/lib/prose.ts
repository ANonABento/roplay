/* Config text (YAML block scalars: a scenario's prompt and rules, a persona's long settings) as
   paragraphs and bullets. The files wrap lines at ~100 columns; those breaks are not meant, so lines
   are joined back. A line starting "- ", "* " or "1. " starts a list item; a blank line ends a paragraph. */

export type Block = { kind: 'p'; text: string } | { kind: 'ul' | 'ol'; items: string[] }

const BULLET = /^\s*[-*•]\s+/, NUMBER = /^\s*\d+[.)]\s+/

export function reflow(text: string | null | undefined): Block[] {
  const out: Block[] = []
  let cur: Block | null = null
  const add = (s: string) => {  // join a wrapped line onto the open paragraph / list item
    if (!cur) return
    if (cur.kind === 'p') cur.text = cur.text ? cur.text + ' ' + s : s
    else cur.items[cur.items.length - 1] += ' ' + s
  }
  for (const raw of String(text ?? '').replace(/\r\n?/g, '\n').split('\n')) {
    const line = raw.trim()
    if (!line) { cur = null; continue }
    const kind = BULLET.test(raw) ? 'ul' : NUMBER.test(raw) ? 'ol' : null
    if (kind) {
      const item = raw.replace(kind === 'ul' ? BULLET : NUMBER, '').trim()
      if (cur && cur.kind === kind) cur.items.push(item)
      else { cur = { kind, items: [item] }; out.push(cur) }
    } else if (cur) add(line)
    else { cur = { kind: 'p', text: line }; out.push(cur) }
  }
  return out
}

/** `code` spans: odd parts are code. */
export const codeParts = (s: string): string[] => s.split('`').length % 2 ? s.split('`') : [s]
