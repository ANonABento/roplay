package com.roplay.raybanrecorder

/**
 * Just enough Annex-B HEVC parsing to start a take on a keyframe and to keep the parameter sets
 * (VPS/SPS/PPS) the stream sent at its start, so a take that begins mid-stream is decodable.
 * Written from the H.265 spec (NAL header: forbidden bit, 6-bit type, ...), not from Meta's sample.
 */
object Hevc {
  const val NAL_VPS = 32
  const val NAL_SPS = 33
  const val NAL_PPS = 34

  /** Calls [f] with (start-code offset, NAL type, end offset) for each NAL unit in [b]. */
  inline fun forEachNal(b: ByteArray, f: (start: Int, type: Int, end: Int) -> Unit) {
    val starts = ArrayList<Pair<Int, Int>>() // (start-code offset, payload offset)
    var i = 0
    while (i + 3 <= b.size) {
      if (b[i].toInt() == 0 && b[i + 1].toInt() == 0) {
        if (b[i + 2].toInt() == 1) {
          starts.add(i to i + 3); i += 3; continue
        }
        if (i + 4 <= b.size && b[i + 2].toInt() == 0 && b[i + 3].toInt() == 1) {
          starts.add(i to i + 4); i += 4; continue
        }
      }
      i++
    }
    for ((k, s) in starts.withIndex()) {
      val (sc, payload) = s
      if (payload >= b.size) continue
      val type = (b[payload].toInt() shr 1) and 0x3F
      val end = if (k + 1 < starts.size) starts[k + 1].first else b.size
      f(sc, type, end)
    }
  }

  /** IRAP pictures (BLA, IDR, CRA: types 16..21) can start decoding. */
  fun isKeyFrame(b: ByteArray): Boolean {
    var key = false
    forEachNal(b) { _, t, _ -> if (t in 16..21) key = true }
    return key
  }

  /** The most recent VPS, SPS and PPS seen. */
  class ParameterSets {
    private val sets = linkedMapOf<Int, ByteArray>()

    @Synchronized
    fun offer(b: ByteArray) {
      forEachNal(b) { s, t, e -> if (t == NAL_VPS || t == NAL_SPS || t == NAL_PPS) sets[t] = b.copyOfRange(s, e) }
    }

    @Synchronized
    fun complete(): ByteArray? {
      val v = sets[NAL_VPS] ?: return null
      val s = sets[NAL_SPS] ?: return null
      val p = sets[NAL_PPS] ?: return null
      return v + s + p
    }
  }
}
