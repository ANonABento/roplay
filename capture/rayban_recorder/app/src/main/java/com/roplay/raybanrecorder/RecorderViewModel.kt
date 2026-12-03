package com.roplay.raybanrecorder

import android.app.Application
import android.net.Uri
import android.os.Build
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.meta.wearable.dat.camera.Camera
import com.meta.wearable.dat.camera.addCamera
import com.meta.wearable.dat.camera.types.StreamConfiguration
import com.meta.wearable.dat.camera.types.StreamState
import com.meta.wearable.dat.camera.types.VideoFrame
import com.meta.wearable.dat.camera.types.VideoQuality
import com.meta.wearable.dat.core.Wearables
import com.meta.wearable.dat.core.selectors.AutoDeviceSelector
import com.meta.wearable.dat.core.session.DeviceSession
import com.meta.wearable.dat.core.session.DeviceSessionState
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import org.json.JSONObject

data class UiState(
    val registration: String = "?",
    val session: String = "none",
    val stream: String = "none",
    val frames: Int = 0,
    val recording: Boolean = false,
    val takeFrames: Int = 0,
    val takes: Int = 0,
    val lastTake: String = "",
    val error: String = "",
    val useMock: Boolean = false,
)

/**
 * Session -> camera stream (HEVC, the best the DAT stream allows: HIGH = 720x1280 at 30 fps) ->
 * takes on disk. The stream runs for the whole session; a take just writes what arrives between
 * Start and Stop, beginning on a keyframe with the parameter sets in front.
 */
class RecorderViewModel(app: Application) : AndroidViewModel(app) {
  private val _ui = MutableStateFlow(UiState())
  val ui: StateFlow<UiState> = _ui.asStateFlow()

  var quality: VideoQuality = VideoQuality.HIGH
  var fps: Int = 30 // DAT 1.1 accepts 2, 7, 15, 24, 30
  var withGlassesImu = true
  var withPhoneImu = false

  private var session: DeviceSession? = null
  private var camera: Camera? = null
  private var frameJob: Job? = null
  private val parameterSets = Hevc.ParameterSets()
  @Volatile private var take: TakeWriter? = null
  private val motion = GlassesMotion(viewModelScope)
  private val phoneImu = PhoneImu(app)
  private var frames = 0

  init {
    viewModelScope.launch {
      Wearables.registrationState.collect { st -> _ui.update { it.copy(registration = st.toString()) } }
    }
  }

  val takesRoot: File
    get() = File(getApplication<Application>().getExternalFilesDir(null), "takes").apply { mkdirs() }

  fun setMock(on: Boolean, feed: Uri?) {
    viewModelScope.launch {
      if (on) {
        val d = MockGlassesSetup.enable(getApplication(), feed)
        _ui.update { it.copy(useMock = d != null, error = if (d == null) "mock glasses failed" else "") }
      } else {
        MockGlassesSetup.disable(getApplication())
        _ui.update { it.copy(useMock = false) }
      }
    }
  }

  /** Create and start a device session; the camera is added once it reports STARTED. */
  fun connect() {
    if (session != null) return
    Wearables.createSession(AutoDeviceSelector()).fold(
        onSuccess = { s ->
          session = s
          viewModelScope.launch { s.errors.collect { e -> error("session: ${e.description}") } }
          viewModelScope.launch {
            s.state.collect { st ->
              _ui.update { it.copy(session = st.toString()) }
              when (st) {
                DeviceSessionState.STARTED -> onSessionStarted(s)
                DeviceSessionState.STOPPED -> onSessionStopped()
                else -> Unit
              }
            }
          }
          s.start() // fire-and-forget; failures come through s.errors
        },
        onFailure = { e, _ -> error("createSession: ${e.description}") },
    )
  }

  private fun onSessionStarted(s: DeviceSession) {
    if (camera != null) return // a resumed session keeps its capabilities
    s.addCamera(StreamConfiguration(videoQuality = quality, frameRate = fps, compressVideo = true)).fold(
        onSuccess = { cam ->
          camera = cam
          frameJob = viewModelScope.launch(Dispatchers.IO) { cam.stream.videoStream.collect { onFrame(it) } }
          viewModelScope.launch {
            cam.stream.state.collect { st ->
              _ui.update { it.copy(stream = st.toString()) }
              take?.event("stream_state", st.toString())
              if (st == StreamState.STOPPED || st == StreamState.CLOSED) {
                if (take != null) stopTake() // the glasses went away mid-take: close it cleanly
              }
            }
          }
          viewModelScope.launch { cam.stream.errorStream.collect { e -> error("stream: ${e.description}") } }
          cam.stream.start().onFailure { e, _ -> error("stream start: ${e.description}") }
        },
        onFailure = { e, _ -> error("addCamera: ${e.description}") },
    )
    if (withGlassesImu) {
      try {
        motion.attach(s)
      } catch (t: Throwable) {
        Log.w(RecorderApp.TAG, "glasses IMU: $t")
      }
    }
  }

  private fun onSessionStopped() {
    if (take != null) stopTake()
    frameJob?.cancel()
    motion.detach()
    camera = null
    session = null
  }

  private fun onFrame(f: VideoFrame) {
    if (!f.isCompressed) return
    val buf = f.buffer
    val data = ByteArray(buf.remaining())
    val pos = buf.position()
    buf.get(data)
    buf.position(pos)
    parameterSets.offer(data)
    frames++
    take?.onFrame(data, f.presentationTimeUs, f.width, f.height, f.isCodecConfig)
    if (frames % 15 == 0) _ui.update { it.copy(frames = frames, takeFrames = take?.framesWritten ?: 0) }
  }

  fun startTake(item: String, task: String, operator: String, notes: String) {
    if (take != null) return
    val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    val slug = item.lowercase(Locale.US).replace(Regex("[^a-z0-9]+"), "_").trim('_').ifEmpty { "item" }
    val id = "${stamp}_$slug"
    val dir = File(takesRoot, id)
    val meta = JSONObject()
        .put("format", "roplay-rayban-take/1")
        .put("take_id", id)
        .put("item", item)
        .put("task", task)
        .put("operator", operator)
        .put("notes", notes)
        .put("video_quality", quality.name)
        .put("fps", fps)
        .put("codec", "hevc")
        .put("mock", _ui.value.useMock)
        .put("started_wall_ms", System.currentTimeMillis())
        .put("device", JSONObject().put("phone", "${Build.MANUFACTURER} ${Build.MODEL}").put("android", Build.VERSION.RELEASE))
        .put("recorder", JSONObject().put("app", "com.roplay.raybanrecorder").put("version", "0.1.0").put("dat", "1.1.0"))
    val w = TakeWriter(dir, meta, parameterSets.complete())
    if (withGlassesImu) motion.startTake(dir)
    if (withPhoneImu) phoneImu.start(dir)
    take = w
    _ui.update { it.copy(recording = true, takeFrames = 0, lastTake = id) }
  }

  fun mark(label: String) {
    take?.event("mark", label)
  }

  fun stopTake() {
    val w = take ?: return
    take = null
    val n = w.close()
    motion.stopTake()
    phoneImu.stop()
    if (n == 0) error("take ${w.dir.name} has no frames (was the stream running?)")
    _ui.update { it.copy(recording = false, takeFrames = n, takes = it.takes + 1) }
  }

  fun disconnect() {
    if (take != null) stopTake()
    camera?.stop()
    session?.stop()
  }

  private fun error(msg: String) {
    Log.e(RecorderApp.TAG, msg)
    take?.event("error", msg)
    _ui.update { it.copy(error = msg) }
  }

  override fun onCleared() {
    disconnect()
    super.onCleared()
  }
}
