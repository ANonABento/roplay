package com.roplay.raybanrecorder

import android.os.SystemClock
import java.io.BufferedOutputStream
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.FileWriter
import org.json.JSONObject

/**
 * One take on disk, in the layout scripts/capture/rayban_to_v2s.py reads:
 *   video.hevc   the glasses' HEVC stream as received (Annex-B), parameter sets first
 *   frames.csv   frame_index, pts_us, arrival_elapsed_ns, arrival_wall_ms, width, height, keyframe, bytes
 *   events.csv   elapsed_ns, wall_ms, event, detail
 *   take.json    labels + stream settings + device; rewritten with counts on close
 * Thread-safe: frames arrive on the stream collector's thread, events from the UI.
 */
class TakeWriter(val dir: File, private val meta: JSONObject, parameterSets: ByteArray?) {
  private val video = BufferedOutputStream(FileOutputStream(File(dir, "video.hevc")), 1 shl 20)
  private val frames = BufferedWriter(FileWriter(File(dir, "frames.csv")))
  private val events = BufferedWriter(FileWriter(File(dir, "events.csv")))
  private var started = false
  private var waited = 0
  private var index = 0
  private var bytes = 0L
  private var closed = false

  init {
    dir.mkdirs()
    frames.write("frame_index,pts_us,arrival_elapsed_ns,arrival_wall_ms,width,height,keyframe,bytes\n")
    events.write("elapsed_ns,wall_ms,event,detail\n")
    parameterSets?.let { video.write(it) }
    writeMeta()
    event("take_start", meta.optString("take_id"))
  }

  val framesWritten: Int
    @Synchronized get() = index

  /** A frame from Stream.videoStream (compressVideo = true). Starts on the first keyframe. */
  @Synchronized
  fun onFrame(data: ByteArray, ptsUs: Long, width: Int, height: Int, isCodecConfig: Boolean) {
    if (closed) return
    val arrival = SystemClock.elapsedRealtimeNanos()
    if (isCodecConfig) {
      video.write(data)
      return
    }
    val key = Hevc.isKeyFrame(data)
    if (!started) {
      waited++
      if (!key && waited < MAX_WAIT_FOR_KEYFRAME) return
      started = true
      if (!key) event("start_without_keyframe", "after $waited frames")
    }
    video.write(data)
    bytes += data.size
    frames.write("$index,$ptsUs,$arrival,${System.currentTimeMillis()},$width,$height,${if (key) 1 else 0},${data.size}\n")
    index++
  }

  @Synchronized
  fun event(name: String, detail: String = "") {
    if (closed) return
    events.write("${SystemClock.elapsedRealtimeNanos()},${System.currentTimeMillis()},$name,${detail.replace(',', ';')}\n")
    events.flush()
  }

  @Synchronized
  fun close(): Int {
    if (closed) return index
    event("take_stop", "$index frames")
    closed = true
    video.close()
    frames.close()
    events.close()
    meta.put("frames", index).put("video_bytes", bytes).put("stopped_wall_ms", System.currentTimeMillis())
    writeMeta()
    return index
  }

  private fun writeMeta() {
    File(dir, "take.json").writeText(meta.toString(1))
  }

  companion object {
    // ~2 s at 30 fps: real glasses repeat parameter sets with each keyframe (Meta's sample notes)
    const val MAX_WAIT_FOR_KEYFRAME = 60
  }
}
