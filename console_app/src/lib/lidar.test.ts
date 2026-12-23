import { describe, expect, it } from 'vitest'
import { isLidar, LIDAR_F32, LIDAR_MM16, lidarXyz } from './lidar'

function frame(enc: number, pts: number[]): ArrayBuffer {
  const n = pts.length / 3, size = enc === LIDAR_MM16 ? 2 : 4
  const buf = new ArrayBuffer(22 + pts.length * size), dv = new DataView(buf)
  dv.setUint8(0, 6); dv.setUint16(17, n, true); dv.setUint16(19, 2, true); dv.setUint8(21, enc)
  pts.forEach((v, i) => enc === LIDAR_MM16 ? dv.setInt16(22 + i * 2, Math.round(v * 1000), true) : dv.setFloat32(22 + i * 4, v, true))
  return buf
}

describe('LiDAR frames (r3: int16 mm, half the bytes)', () => {
  it('float32 and mm16 decode to the same metres (to the mm)', () => {
    const p = [1.2345, -0.5, 0.25, 0, 0, 0, -12.001, 3.3, 1.9]
    const a = lidarXyz(frame(LIDAR_F32, p), 3), b = lidarXyz(frame(LIDAR_MM16, p), 3)
    for (let i = 0; i < p.length; i++) expect(Math.abs(a[i] - b[i])).toBeLessThanOrEqual(0.0006)
    expect([b[3], b[4], b[5]]).toEqual([0, 0, 0])  // "no point" stays no point
  })
  it('mm16 is half the bytes', () => {
    expect(frame(LIDAR_MM16, [1, 2, 3]).byteLength - 22).toBe((frame(LIDAR_F32, [1, 2, 3]).byteLength - 22) / 2)
  })
  it('encodings', () => {
    expect(isLidar(2) && isLidar(4) && !isLidar(0) && !isLidar(3)).toBe(true)  // (3 is RZ16 depth)
  })
})
