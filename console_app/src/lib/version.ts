/* Which console this page talks to, and whether the page is still the right one (console r3 item 4). The server's hello
   carries `server: {boot, bundle}` (server.py server_id): `boot` changes when the console restarted, `bundle` is the app
   it now serves (next.html's next-app-<hash>.js). This page's own bundle is the chunk it runs from. A page from before a
   deploy says so and reloads itself, but only when nothing moves or is held and nothing is being typed: the page's place
   (its page, tab, picks, layout) lives in the address (#hash) and the laptop's storage, so a reload keeps it. Pure
   (mayReload, bannerOf): tested in version.test.ts. */
export interface ServerId { boot: number; bundle: string | null }
export interface Bye { why: string; at: number }  // the console said it is stopping (server.py close_clients)

/** This page's app bundle ("next-app-<hash>.js"), or null in the dev server (no bundle: nothing to compare). */
export function ownBundle(url: string): string | null {
  const m = /next-app-[\w-]+\.js/.exec(url)
  return m ? m[0] : null
}
export const BUNDLE = ownBundle(import.meta.url)

export const LOST_SAY_MS = 1000  // the link lost this long: the banner says so (the LINK LOST chip says it at once)
export const RESTARTED_SAY_MS = 8000  // "the console restarted" stays this long after the page is back
export const RELOAD_IN_S = 10  // a page from before a deploy reloads itself after this many quiet seconds

export interface ReloadCtx {
  gate: [string, string] | null | undefined; lost: boolean; holding: boolean; typing: boolean; palette: boolean; homing: boolean
  tried?: boolean  // this page already reloaded itself once for this server bundle (sessionStorage): never a reload loop
}
export const TRIED_KEY = 'roplay-reloaded-for'  // sessionStorage: the server bundle this tab last reloaded itself for
/** May the page reload itself now? Never while the gate is open (something may move: a reload drops the safety link
 *  for a moment, and the dead-man would stop it), during a RESET drive, a held key, typing or the palette. */
export function mayReload(c: ReloadCtx): { ok: boolean; why: string } {
  if (c.tried) return { ok: false, why: 'reloaded once already and is still the old page: reload by hand (Ctrl/⌘-Shift-R)' }
  if (c.lost) return { ok: false, why: 'waits for the console to answer' }
  if (c.gate === null || c.gate === undefined) return { ok: false, why: 'waits: the gate is open (something may move)' }
  if (c.homing) return { ok: false, why: 'waits: RESET is driving the arms' }
  if (c.holding) return { ok: false, why: 'waits: a safety key is held' }
  if (c.typing) return { ok: false, why: 'waits: you are typing' }
  if (c.palette) return { ok: false, why: 'waits: the palette is open' }
  return { ok: true, why: '' }
}

export type Banner =
  | { kind: 'none' }
  | { kind: 'lost'; restarting: boolean; secs: number; why?: string }
  | { kind: 'restarted'; at: number }
  | { kind: 'version'; server: string; mine: string }

export interface BannerCtx {
  lost: boolean; lostFor: number  // ms the link has been lost (0: up)
  helloAt: number | null  // when this page last got a hello (Date.now()): a bye counts only if it came on that connection
  bye: Bye | null; now: number  // Date.now()
  server: ServerId | null; mine: string | null
  restartedAt: number | null  // when this page saw a new boot (Date.now()), null: never
}
/** What the link banner says, most urgent first: lost (restarting, if the console said so), then a page from before a
 *  deploy, then "restarted" for a few seconds. */
export function bannerOf(c: BannerCtx): Banner {
  if (c.lost && c.lostFor >= LOST_SAY_MS) {
    const restarting = !!c.bye && (c.helloAt == null || c.bye.at >= c.helloAt)  // (not one from before a later reconnect)
    return { kind: 'lost', restarting, secs: Math.floor(c.lostFor / 1000), why: restarting ? c.bye!.why : undefined }
  }
  if (!c.lost && c.mine && c.server?.bundle && c.server.bundle !== c.mine) return { kind: 'version', server: c.server.bundle, mine: c.mine }
  if (!c.lost && c.restartedAt != null && c.now - c.restartedAt < RESTARTED_SAY_MS) return { kind: 'restarted', at: c.restartedAt }
  return { kind: 'none' }
}
