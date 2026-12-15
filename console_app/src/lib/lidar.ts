/* A LiDAR frame on /feed (feed.py's FRAME_HDR: cam u8, ts u64, sent u64, n u16, stride u16, enc u8 = 22 bytes, then the
   points in the LiDAR's own frame). Pure: tested in lidar.test.ts. */
export const FRAME_HDR_BYTES = 22
/** Byte 21: xyz as float32 metres (2), or as int16 millimetres (4: half the bytes, asked for with want lidar.mm16 since
 *  r3; feedlink.py converts on the console, the robot's feed.py is unchanged). */
export const LIDAR_F32 = 2, LIDAR_MM16 = 4
export const isLidar = (enc: number) => enc === LIDAR_F32 || enc === LIDAR_MM16

/** The frame's n points as metres (x y z ...); 0 0 0 is "no point" in both encodings. */
export function lidarXyz(buf: ArrayBuffer, n: number): Float32Array {
  if (new DataView(buf).getUint8(21) !== LIDAR_MM16) return new Float32Array(buf.slice(FRAME_HDR_BYTES, FRAME_HDR_BYTES + n * 12))
  const mm = new Int16Array(buf.slice(FRAME_HDR_BYTES, FRAME_HDR_BYTES + n * 6)), out = new Float32Array(n * 3)
  for (let i = 0; i < mm.length; i++) out[i] = mm[i] / 1000
  return out
}
