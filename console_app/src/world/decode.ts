/* Console v3's compact data, decoded here on the laptop (the Thor only copies bytes and runs zlib; v3enc.py):
   RZ16 = a 16-bit depth image (mm), RL8 = every mask in one 8-bit label image. Both are a 16-byte header + a zlib
   stream, which the browser inflates with its own DecompressionStream (no library). Tested in decode.test.ts
   against fixtures.json, which the Python encoders wrote (tests/test_console_v3.py checks the same file). */

export interface Depth { w: number; h: number; data: Uint16Array }
export interface Labels { w: number; h: number; data: Uint8Array }

const MAGIC = { rz16: 'RZ16', rl8: 'RL8\0' }

/** zlib-wrapped deflate -> bytes, with the platform's own inflater. */
export async function inflate(z: Uint8Array): Promise<Uint8Array> {
  const ds = new DecompressionStream('deflate')
  const out = new Response(new Blob([z]).stream().pipeThrough(ds))
  return new Uint8Array(await out.arrayBuffer())
}

function header(buf: ArrayBuffer | Uint8Array, magic: string) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf)
  if (u8.length < 16) throw new Error('too short')
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength)
  const m = String.fromCharCode(u8[0], u8[1], u8[2], u8[3])
  if (m !== magic) throw new Error(`not ${magic.replace('\0', '')}: ${JSON.stringify(m)}`)
  if (u8[4] !== 1) throw new Error('unknown version ' + u8[4])
  return { filter: u8[5], w: dv.getUint16(6, true), h: dv.getUint16(8, true), n: dv.getUint32(10, true), body: u8.subarray(14) }
}

/** RZ16 -> the depth image (mm, 0 = no reading). Filter 1: the low bytes come first, then the high bytes. */
export async function decodeRZ16(buf: ArrayBuffer | Uint8Array): Promise<Depth> {
  const { filter, w, h, n, body } = header(buf, MAGIC.rz16)
  const raw = await inflate(body)
  if (raw.length !== n || n !== w * h * 2) throw new Error('RZ16: wrong size')
  const data = new Uint16Array(w * h)
  if (filter === 1) { const k = w * h; for (let i = 0; i < k; i++) data[i] = raw[i] | (raw[k + i] << 8) }
  else for (let i = 0; i < w * h; i++) data[i] = raw[2 * i] | (raw[2 * i + 1] << 8)
  return { w, h, data }
}

export async function decodeRL8(buf: ArrayBuffer | Uint8Array): Promise<Labels> {
  const { w, h, n, body } = header(buf, MAGIC.rl8)
  const data = await inflate(body)
  if (data.length !== n || n !== w * h) throw new Error('RL8: wrong size')
  return { w, h, data }
}

/** A /feed frame (feed.py: <u8 cam><u64 stamp ns><u64 read ns><u16 w><u16 h><u8 enc> + bytes) of the head depth:
 *  enc 1 raw Z16, enc 3 RZ16 (what a v3 page asks for). */
export async function feedDepth(buf: ArrayBuffer): Promise<Depth & { stamp: number }> {
  const dv = new DataView(buf), w = dv.getUint16(17, true), h = dv.getUint16(19, true), enc = dv.getUint8(21)
  const stamp = Number(dv.getBigUint64(1, true)) / 1e9
  if (enc === 1) return { w, h, data: new Uint16Array(buf.slice(22, 22 + w * h * 2)), stamp }
  if (enc === 3) return { ...(await decodeRZ16(new Uint8Array(buf, 22))), stamp }
  throw new Error('not a depth frame (enc ' + enc + ')')
}

/** Depth -> an RGBA image, Turbo from near (warm) to far (cool), no reading transparent: the camera strip's tile. */
let TURBO: Uint8ClampedArray | null = null
export function turboLUT(): Uint8ClampedArray {
  if (TURBO) return TURBO
  const L = new Uint8ClampedArray(256 * 4)
  for (let i = 0; i < 256; i++) {
    const x = 1 - i / 255  // near = warm
    const r = 34.61 + x * (1172.33 + x * (-10793.56 + x * (33300.12 + x * (-38394.49 + x * 14825.05))))
    const g = 23.31 + x * (557.33 + x * (1225.33 + x * (-3574.96 + x * (1073.77 + x * 707.56))))
    const b = 27.2 + x * (3211.1 + x * (-15327.97 + x * (27814 + x * (-22569.18 + x * 6838.66))))
    L.set([r, g, b, 255], i * 4)
  }
  return (TURBO = L)
}
export function depthRGBA(d: Depth, near = 300, far = 2500): Uint8ClampedArray {
  const o = new Uint8ClampedArray(d.w * d.h * 4), T = turboLUT(), s = 255 / (far - near)
  for (let i = 0; i < d.data.length; i++) {
    const v = d.data[i]
    if (!v) continue
    const k = Math.max(0, Math.min(255, ((v - near) * s) | 0)) * 4
    o[i * 4] = T[k]; o[i * 4 + 1] = T[k + 1]; o[i * 4 + 2] = T[k + 2]; o[i * 4 + 3] = 255
  }
  return o
}
