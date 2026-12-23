package com.roplay.raybanrecorder

import android.content.Context
import android.net.Uri
import android.util.Log
import com.meta.wearable.dat.mockdevice.MockDeviceKit
import com.meta.wearable.dat.mockdevice.api.GlassesModel
import com.meta.wearable.dat.mockdevice.api.MockGlasses

/**
 * Simulated Ray-Ban Meta glasses (MockDeviceKit) so the app runs end to end without hardware.
 * The feed must be HEVC (MockDeviceKit rejects H.264 on Android):
 *   ffmpeg -i in.mp4 -c:v libx265 -tag:v hvc1 -an -vf scale=720:1280 mock_feed.mp4
 *   adb push mock_feed.mp4 /sdcard/Android/data/com.roplay.raybanrecorder/files/mock_feed.mp4
 */
object MockGlassesSetup {
  /** Enable the kit and put a worn, powered-on pair of glasses on it. Returns null on failure. */
  suspend fun enable(context: Context, feed: Uri?): MockGlasses? {
    val kit = MockDeviceKit.getInstance(context)
    kit.enable() // fake registration (Registered) and connectivity; permissions granted by default
    var device: MockGlasses? = null
    kit.pairGlasses(GlassesModel.RAYBAN_META).fold(
        onSuccess = { d -> device = d },
        onFailure = { error, _ -> Log.e(RecorderApp.TAG, "mock pairGlasses failed: $error") },
    )
    val d = device ?: return null
    d.powerOn()
    d.unfold()
    d.don()
    if (feed != null) d.services.camera.setCameraFeed(feed)
    return d
  }

  fun disable(context: Context) {
    MockDeviceKit.getInstance(context).disable()
  }
}
