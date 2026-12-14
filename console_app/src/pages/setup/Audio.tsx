/* Voice & audio, for the next Go live: speaker volume, the TTS model, when the robot decides the
   customer has finished. Previews play on the robot's speaker, so only while no session holds it. */
import { useEffect, useState } from 'react'
import { send } from '../../lib/link'
import { useStore } from '../../lib/store'
import { pickedPersona, picks, short, usePicks } from '../../lib/picks'
import { model } from '../../lib/conv'
import { useTick } from '../../ui/util'

export function Audio() {
  const s = useStore(), pk = usePicks()
  useTick(250)  // the mic meter
  const S = s.setup.settings || {}, busy = !!s.session.busy || s.session.live
  const [vol, setVol] = useState<number>(S.volume ?? 50)
  useEffect(() => { setVol(S.volume ?? 50) }, [S.volume])
  const [playing, setPlaying] = useState<null | 'spk' | 'tts'>(null)
  useEffect(() => { setPlaying(null) }, [s.saidN])
  const p = pickedPersona(s, pk)
  const eps = (s.setup.endpoints || { smart: 'Smart Turn', silence: '700 ms of silence' }) as Record<string, string>
  const mic = s.session.live ? model.mic : null
  return (
    <section className="pane" id="set-volume">
      <div className="ph"><h2>Voice &amp; audio</h2><div className="tools"><span className="hint">Applies: next session · previews play on the robot's speaker</span></div></div>
      <div className="form">
        <div className="f"><label className="lbl" htmlFor="vol">Speaker volume</label>
          <div className="vol"><input type="range" id="vol" min={0} max={100} step={5} value={vol} onChange={e => setVol(+e.target.value)}
            onPointerUp={() => send({ cmd: 'set', key: 'volume', value: vol })} onKeyUp={() => send({ cmd: 'set', key: 'volume', value: vol })} />
            <b className="mono" style={{ width: 44 }}>{vol}%</b>
            <button className="btn hit" style={{ width: 132 }} disabled={busy || !!playing} title={busy ? 'The voice loop has the speaker: END SESSION first' : ''}
              onClick={() => { setPlaying('spk'); send({ cmd: 'say', persona: 'default', text: 'Speaker test. One, two, three.', volume: vol, tts: pk.tts }) }}>{playing === 'spk' ? 'Speaking…' : 'Speaker test'}</button></div>
          <span className="hint">The robot's speaker (run.py --volume). 50 is the default.</span></div>
        <div className="f"><label className="lbl" htmlFor="tts">Voice model</label>
          <div className="row2"><select id="tts" value={pk.tts} disabled={busy} onChange={e => picks.tts(e.target.value)}>
            <option value="1.7b">Qwen3-TTS 1.7B (best)</option><option value="0.6b">Qwen3-TTS 0.6B (lighter)</option></select>
            <button className="btn hit" style={{ width: 220 }} disabled={busy || !!playing || !p} title={busy ? 'The voice loop has the speaker: END SESSION first' : ''}
              onClick={() => { if (!p) return; setPlaying('tts'); send({ cmd: 'say', persona: p.id, text: p.greet || 'Hi there! How can I help?', tts: pk.tts }) }}>
              {playing === 'tts' ? 'Speaking…' : `Preview ${short(p?.name) || 'the persona'}`}</button></div>
          <span className="hint">0.6B: about 1 GB less GPU, slightly less natural. Switching restarts the voice server (~15 s, then the first time per persona its phrases are rendered once).</span></div>
        <div className="f"><span className="lbl">End of turn: when the robot answers</span>
          <div role="radiogroup" aria-label="End of turn" style={{ border: '1px solid var(--line)', borderRadius: 'var(--r)' }}>{Object.entries(eps).map(([k, v]) =>
            <label key={k} className={'opt' + ((S.endpoint || 'smart') === k ? ' on' : '')} style={{ padding: '8px 12px' }}>
              <input type="radio" name="endp" checked={(S.endpoint || 'smart') === k} onChange={() => send({ cmd: 'set', key: 'endpoint', value: k })} />
              <b>{k === 'smart' ? 'Smart Turn' : 'Silence'}</b><span className="r" /><em>{v}</em></label>)}</div></div>
        <div className="f"><span className="lbl">Microphone</span>
          <div className="vol"><div className="bar meterbar"><i style={{ width: mic ? Math.max(0, Math.min(100, (mic.db + 60) / 60 * 100)) + '%' : 0 }} /></div><b className="mono">{mic ? mic.db.toFixed(0) + ' dB' : '–'}</b></div>
          <span className="hint">{s.session.live ? 'Live from the voice board.' : "The voice board's mics run with the voice loop: the level shows while a session is live."}</span></div>
      </div>
    </section>
  )
}
