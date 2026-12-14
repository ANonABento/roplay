/* The fault chime (user 12-13 Q6: a chime for unacknowledged faults only). Two short tones made by WebAudio on the laptop
   (no file, nothing from the robot). Browsers start audio only after the page was touched: the first key or click here
   unlocks it (the operator has always pressed something before a fault matters); until then the chime is silent and the
   chip still flashes. */

export const CHIME_TONES_HZ = [880, 660]  // high then low: an alarm, not a notification ding
export const CHIME_TONE_S = 0.16
export const CHIME_GAIN = 0.12, CHIME_GAIN_LOUD = 0.3  // escalated (faults.ts ESCALATE_S): louder

let ctx: AudioContext | null = null
function unlock() {
  try { ctx = ctx || new AudioContext(); if (ctx.state === 'suspended') void ctx.resume() } catch { /* no audio */ }
}
addEventListener('pointerdown', unlock, { capture: true })
addEventListener('keydown', unlock, { capture: true })

export function chime(loud = false) {
  if (!ctx || ctx.state !== 'running') return
  const t0 = ctx.currentTime, g = ctx.createGain()
  g.connect(ctx.destination)
  CHIME_TONES_HZ.forEach((hz, i) => {
    const o = ctx!.createOscillator(), t = t0 + i * CHIME_TONE_S
    o.type = 'sine'; o.frequency.value = hz; o.connect(g)
    g.gain.setValueAtTime(loud ? CHIME_GAIN_LOUD : CHIME_GAIN, t)
    g.gain.exponentialRampToValueAtTime(0.001, t + CHIME_TONE_S * 0.95)
    o.start(t); o.stop(t + CHIME_TONE_S)
  })
}
