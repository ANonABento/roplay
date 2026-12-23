/* A tool brain's tool as the conversation shows it (roplay.voice.brain_link's log lines, voicelog.event): how its
   end reads. Pure: tested in tools.test.ts. */

export type ToolEnd = { k: 'tool'; what: string; state: 'end' | 'refused'; status?: string; s?: number; say?: string }

/** done / ok: fine; stopped / refused: held by the operator or a pause (amber); failed / error: the job's news (red). */
export function toolTone(status: string | undefined): 'ok' | 'stop' | 'bad' {
  if (!status || /^(ok|done)$/.test(status)) return 'ok'
  if (/^(stopped|refused|interrupted|held)$/.test(status)) return 'stop'
  return 'bad'
}

export const toolName = (what: string) => what.replace(/^(\w+)\((?:\w+=)?(.*)\)$/, (_, n, a) => a ? `${n} ${a}` : n)

/** The arm item's text and tone at the tool's end; `drop`: an instant tool that went fine (order, act): the tools line
 *  already has it. A failure or a stop always stays, with the tool's own words. */
export function toolEndView(e: ToolEnd): { text: string; status: string; tone: 'ok' | 'stop' | 'bad'; say: string; drop: boolean } {
  const status = e.state === 'refused' ? 'refused' : (e.status || '?')
  const tone = toolTone(status)
  const secs = e.state === 'refused' ? 'not started' : `${(e.s ?? 0).toFixed(1)} s`
  return {
    text: `${toolName(e.what)} · ${secs} · ${tone === 'ok' ? status : status.toUpperCase()}`,
    status, tone, say: e.say || '', drop: tone === 'ok' && (e.s ?? 0) < 1,
  }
}
