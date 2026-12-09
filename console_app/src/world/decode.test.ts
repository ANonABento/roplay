import { describe, expect, it } from 'vitest'
import fx from './fixtures.json'
import { decodeRL8, decodeRZ16, depthRGBA, feedDepth } from './decode'
import { apply, correction, depthPose, distort, inv, mountMat, mul, project, quatMat, rays, strideK, undistort, unproject, type M4 } from './geom'

const b64 = (s: string) => Uint8Array.from(atob(s), c => c.charCodeAt(0))

describe('v3 decoding (the Python encoders wrote fixtures.json)', () => {
  it('RZ16: byte planes and raw', async () => {
    for (const k of ['depth', 'depth_raw'] as const) {
      const d = await decodeRZ16(b64(fx[k].rz16))
      expect([d.w, d.h]).toEqual([8, 6])
      expect(Array.from(d.data)).toEqual(fx.depth.values)
    }
  })
  it('RL8 labels', async () => {
    const l = await decodeRL8(b64(fx.labels.rl8))
    expect([l.w, l.h]).toEqual([7, 5])
    expect(Array.from(l.data)).toEqual(fx.labels.values)
  })
  it('refuses what is not its container', async () => {
    await expect(decodeRZ16(b64(fx.labels.rl8))).rejects.toThrow(/not RZ16/)
    await expect(decodeRL8(new Uint8Array(4))).rejects.toThrow(/too short/)
  })
  it('a /feed depth frame, raw (v2) or RZ16 (v3)', async () => {
    const z = b64(fx.depth.rz16), hdr = new ArrayBuffer(22), dv = new DataView(hdr)
    dv.setUint8(0, 3); dv.setBigUint64(1, 1_700_000_000_500_000_000n, true); dv.setUint16(17, 8, true); dv.setUint16(19, 6, true); dv.setUint8(21, 3)
    const buf = new Uint8Array(22 + z.length); buf.set(new Uint8Array(hdr)); buf.set(z, 22)
    const d = await feedDepth(buf.buffer)
    expect(Array.from(d.data)).toEqual(fx.depth.values)
    expect(d.stamp).toBeCloseTo(1_700_000_000.5, 3)
    const raw = new Uint8Array(22 + 96); raw.set(new Uint8Array(hdr)); raw[21] = 1
    new Uint16Array(raw.buffer, 22, 48).set(fx.depth.values)
    expect(Array.from((await feedDepth(raw.buffer)).data)).toEqual(fx.depth.values)
  })
  it('colours depth near warm, holes clear', () => {
    const o = depthRGBA({ w: 3, h: 1, data: new Uint16Array([0, 300, 2060]) })
    expect(o[3]).toBe(0)
    expect(o[7]).toBe(255)
    expect(o[4]).toBeGreaterThan(o[6])   // near: red over blue
    expect(o[10]).toBeGreaterThan(o[8])  // far: blue over red
  })
})

const G = fx.geom
const close = (a: number[], b: number[], tol = 1e-6) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], -Math.log10(tol)))

describe('v3 camera maths = the eyes\' (camera.py, selfcal.py)', () => {
  it('quaternion and the depth pose with its corrections', () => {
    quatMat(G.quat).forEach((r, i) => close(r, G.R[i]))
    const Td = depthPose(G.T_color as M4, G.color_corr, G.depth_corr)
    Td.forEach((r, i) => close(r, G.T_depth[i], 1e-9))
  })
  it('unprojects pixels as DepthReading.points does', () => {
    const Td = G.T_depth as M4
    for (const p of G.points) close(unproject(p.u, p.v, p.z_mm / 1000, G.K, G.lens, Td), p.xyz, 1e-6)
    const R = rays(640, 400, G.K, G.lens), p = G.points[3]
    const i = (p.v * 640 + p.u) * 2, z = p.z_mm / 1000
    close(apply(Td, [R[i] * z, R[i + 1] * z, z]), p.xyz, 1e-5)  // the GPU's way: ray x depth, then the pose
  })
  it('projects back to the pixel, distortion and stride', () => {
    const Td = G.T_depth as M4
    for (const p of G.points) close(project(p.xyz, Td, G.K, G.lens)!, [p.u, p.v], 1e-4)
    const [x, y] = undistort(...distort(0.3, -0.2, G.lens), G.lens)
    close([x, y], [0.3, -0.2], 1e-9)
    expect(strideK([300, 300, 320, 200], 2)).toEqual([150, 150, 160, 100])
    const T = mul(mountMat([0.1, 0, 0], [0, 0, 0, 1]), correction({ t_mm: [0, 0, 10] }))
    close(apply(inv(T), [0.1, 0, 0.01]), [0, 0, 0], 1e-12)
  })
})
