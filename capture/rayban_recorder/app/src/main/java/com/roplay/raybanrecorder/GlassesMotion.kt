package com.roplay.raybanrecorder

import android.util.Log
import com.meta.wearable.dat.core.session.DeviceSession
// UNVERIFIED package / type / field names: DAT 1.1 Motion is experimental and its Android API
// reference wasn't checked here; the names follow the motion skill and CHANGELOG ("mwdat-motion",
// addMotion, MotionConfiguration, MotionSamplingRate.HZ_60, MotionSample.timestampNs, Vector3,
// Quaternion). If this file doesn't compile, delete it, the mwdat-motion dependency and the two
// GlassesMotion lines in RecorderViewModel: the recorder works without it.
import com.meta.wearable.dat.motion.addMotion
import com.meta.wearable.dat.motion.types.MotionConfiguration
import com.meta.wearable.dat.motion.types.MotionSamplingRate
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

/**
 * The glasses' IMU (accelerometer, gyroscope, orientation) at 60 Hz -> motion.csv
 * (timestamp_ns, source, ax, ay, az, gx, gy, gz, qx, qy, qz, qw). timestamp_ns is the glasses'
 * monotonic clock, not the phone's. Needs Motion enabled for the app in the Wearables Developer
 * Center; development / beta only.
 */
class GlassesMotion(private val scope: CoroutineScope) {
  private var job: Job? = null
  private var out: BufferedWriter? = null
  private var attached = false

  /** Attach once per session, after DeviceSessionState.STARTED. */
  fun attach(session: DeviceSession) {
    if (attached) return
    session.addMotion(MotionConfiguration(samplingRate = MotionSamplingRate.HZ_60)).fold(
        onSuccess = { motion ->
          attached = true
          job = scope.launch(Dispatchers.IO) {
            motion.samples.collect { s ->
              val a = s.accelerometer
              val g = s.gyroscope
              val q = s.orientation
              synchronized(this@GlassesMotion) {
                out?.write(
                    "${s.timestampNs},${s.source},${a?.x ?: ""},${a?.y ?: ""},${a?.z ?: ""}," +
                        "${g?.x ?: ""},${g?.y ?: ""},${g?.z ?: ""},${q?.x ?: ""},${q?.y ?: ""},${q?.z ?: ""},${q?.w ?: ""}\n")
              }
            }
          }
          motion.start()
        },
        onFailure = { error, _ -> Log.w(RecorderApp.TAG, "glasses motion unavailable: ${error.description}") },
    )
  }

  /** Start / stop writing into a take directory (the stream itself runs for the whole session). */
  fun startTake(dir: File) = synchronized(this) {
    out?.close()
    out = BufferedWriter(FileWriter(File(dir, "motion.csv"))).also {
      it.write("timestamp_ns,source,ax,ay,az,gx,gy,gz,qx,qy,qz,qw\n")
    }
  }

  fun stopTake() = synchronized(this) {
    out?.close()
    out = null
  }

  fun detach() {
    stopTake()
    job?.cancel()
    job = null
    attached = false
  }
}
