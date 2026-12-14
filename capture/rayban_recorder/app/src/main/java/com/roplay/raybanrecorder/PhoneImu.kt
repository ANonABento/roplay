package com.roplay.raybanrecorder

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter

/**
 * The phone's own accelerometer + gyroscope -> phone_imu.csv (timestamp_ns, sensor, x, y, z).
 * SensorEvent.timestamp is on the elapsedRealtimeNanos clock on current Android phones, the same
 * clock as frames.csv's arrival_elapsed_ns. Only useful if the phone is worn (chest / head strap);
 * off by default.
 */
class PhoneImu(context: Context) : SensorEventListener {
  private val sm = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
  private var out: BufferedWriter? = null

  fun start(dir: File) {
    stop()
    out = BufferedWriter(FileWriter(File(dir, "phone_imu.csv"))).also { it.write("timestamp_ns,sensor,x,y,z\n") }
    for (type in intArrayOf(Sensor.TYPE_ACCELEROMETER, Sensor.TYPE_GYROSCOPE)) {
      sm.getDefaultSensor(type)?.let { sm.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
    }
  }

  fun stop() {
    sm.unregisterListener(this)
    synchronized(this) {
      out?.close()
      out = null
    }
  }

  override fun onSensorChanged(e: SensorEvent) {
    val name = if (e.sensor.type == Sensor.TYPE_ACCELEROMETER) "acc" else "gyro"
    synchronized(this) { out?.write("${e.timestamp},$name,${e.values[0]},${e.values[1]},${e.values[2]}\n") }
  }

  override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
