/* The Session page's Skills drawer: the inline preview (a gesture's saved tape in the console's 3-D view), in its own
   chunk with three.js (r3 speed: the Session page's first load carries no 3-D code; SkillSets.tsx loads this when a
   card is picked). */
import { useEffect, useMemo, useRef, useState } from 'react'
import { useJson } from '../../lib/http'
import { useStore } from '../../lib/store'
import { robotView } from '../../lib/robot3d'
import { BENCH, type SceneMsg, type Tape } from '../factory/bench/api'
import { bench3, Player } from '../factory/bench/benchview'

const TAPE_BASE = [0, 0, 0, 1, 0, 0, 0]  // a saved tape has no twin: no scene bodies to place (as the Skills page)
const tapeScene = (t: Tape): SceneMsg => ({ bodies: [], names: t.names, q0: t.q0, base: TAPE_BASE, items: [], start: { pose: 'tape' } })
const END_TOL_S = 0.05  // "played to the end": within this of the tape's last frame

/** The inline preview: the gesture's saved tape in the console's 3-D view; tells when it has played to the end. */
export function Preview({ skill, onWatched, why }: { skill: string | null; onWatched: () => void; why: string }) {
  const host = useRef<HTMLDivElement>(null)
  const player = useMemo(() => new Player(), [])
  const model = useStore(x => x.model)
  const tape = useJson<Tape>(skill ? BENCH.tape(skill) : null)
  const [t, setT] = useState(0)
  useEffect(() => {
    if (!host.current) return
    bench3.open(host.current)
    return () => { player.stop(); bench3.close() }
  }, [player])
  useEffect(() => { if (model) robotView.load(model).then(() => { bench3.home(); robotView.markDirty() }) }, [model])
  useEffect(() => {
    player.onTime = (tt, playing) => { setT(tt); if (!playing && player.end > 0 && tt >= player.end - END_TOL_S) onWatched() }
  }, [player, onWatched])
  useEffect(() => {
    if (!tape.data) { player.stop(); bench3.setScene(null); return }
    bench3.setScene(tapeScene(tape.data)); player.load(tape.data.frames); player.seek(0); player.play()
  }, [tape.data, player])
  return <div className="ss-prev">
    <div className="ss-prev-view" ref={host} onDoubleClick={() => bench3.home()}>
      {!skill && <div className="wmsg">{why}</div>}
      {skill && tape.err && <div className="wmsg">{tape.err}</div>}
    </div>
    <div className="ss-prev-bar"><button className="btn hit" disabled={!tape.data} onClick={() => { player.seek(0); player.play() }}>Play again</button>
      <span className="hint">{tape.data ? `${t.toFixed(1)} / ${player.end.toFixed(1)} s · the saved tape (the robot rehearses it at its own speed before it plays)` : skill ? 'loading the tape…' : ''}</span></div>
  </div>
}

