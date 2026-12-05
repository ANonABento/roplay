package com.roplay.raybanrecorder

import android.app.Application
import android.net.Uri
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * End to end on simulated glasses: MockDeviceKit glasses streaming a feed -> one 3 s take -> the
 * files rayban_to_v2s.py reads. Needs an HEVC feed on the device first:
 *   ffmpeg -i any.mp4 -t 10 -c:v libx265 -tag:v hvc1 -an -vf scale=720:1280 mock_feed.mp4
 *   adb push mock_feed.mp4 /sdcard/Android/data/com.roplay.raybanrecorder/files/mock_feed.mp4
 * Run: ./gradlew connectedDebugAndroidTest
 */
@RunWith(AndroidJUnit4::class)
class MockTakeTest {
  private val app = InstrumentationRegistry.getInstrumentation().targetContext.applicationContext as Application

  @After
  fun tearDown() = MockGlassesSetup.disable(app)

  @Test
  fun recordsATakeFromSimulatedGlasses() = runBlocking {
    val feed = File(app.getExternalFilesDir(null), "mock_feed.mp4")
    assumeTrue("push mock_feed.mp4 first (see the class comment)", feed.exists())
    val vm = withContext(Dispatchers.Main) { RecorderViewModel(app) }
    withContext(Dispatchers.Main) { vm.setMock(true, Uri.fromFile(feed)) }
    withTimeout(15_000) { while (!vm.ui.value.useMock) delay(100) }
    withContext(Dispatchers.Main) { vm.connect() }
    withTimeout(30_000) { while (!vm.ui.value.stream.contains("STREAMING")) delay(200) }
    withContext(Dispatchers.Main) { vm.startTake("test can", "pick and place", "ci", "") }
    delay(3_000)
    withContext(Dispatchers.Main) { vm.stopTake() }
    val dir = File(vm.takesRoot, vm.ui.value.lastTake)
    val rows = File(dir, "frames.csv").readLines().size - 1
    assertTrue("frames.csv has $rows rows", rows > 10)
    assertTrue(File(dir, "video.hevc").length() > 0)
    assertTrue(File(dir, "take.json").readText().contains("\"item\": \"test can\""))
    withContext(Dispatchers.Main) { vm.disconnect() }
  }
}
