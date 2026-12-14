package com.roplay.raybanrecorder

import android.Manifest
import android.net.Uri
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.meta.wearable.dat.core.Wearables
import com.meta.wearable.dat.core.types.Permission
import com.meta.wearable.dat.core.types.PermissionStatus
import java.io.File

/**
 * One screen: register with Meta AI, grant the glasses camera, connect, then per take type the
 * item and task and press START / STOP. MARK drops a note in events.csv (e.g. "dropped it").
 */
class MainActivity : ComponentActivity() {
  private val vm: RecorderViewModel by viewModels()

  private val btPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) {}
  private val glassesCamera =
      registerForActivityResult(Wearables.RequestPermissionContract()) { result ->
        result.onSuccess { status -> if (status == PermissionStatus.Granted) vm.connect() }
      }

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    btPermission.launch(Manifest.permission.BLUETOOTH_CONNECT)
    setContent { MaterialTheme { Screen() } }
  }

  @Composable
  private fun Screen() {
    val ui by vm.ui.collectAsStateWithLifecycle()
    var item by remember { mutableStateOf("") }
    var task by remember { mutableStateOf("pick and place") }
    var op by remember { mutableStateOf("") }
    var notes by remember { mutableStateOf("") }
    var glassesImu by remember { mutableStateOf(vm.withGlassesImu) }
    var phoneImu by remember { mutableStateOf(vm.withPhoneImu) }
    if (ui.recording) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

    Column(
        Modifier.padding(16.dp).verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      Text("registration: ${ui.registration}   session: ${ui.session}   stream: ${ui.stream}")
      Text("frames received: ${ui.frames}   takes: ${ui.takes}   last: ${ui.lastTake}")
      if (ui.error.isNotEmpty()) Text(ui.error, color = Color.Red)
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(onClick = { Wearables.startRegistration(this@MainActivity) }) { Text("Register") }
        Button(onClick = { glassesCamera.launch(Permission.CAMERA) }) { Text("Camera + connect") }
        Button(onClick = { vm.disconnect() }) { Text("Disconnect") }
      }
      Row(verticalAlignment = Alignment.CenterVertically) {
        Checkbox(checked = ui.useMock, onCheckedChange = { on ->
          val feed = File(getExternalFilesDir(null), "mock_feed.mp4")
          vm.setMock(on, if (feed.exists()) Uri.fromFile(feed) else null)
        })
        Text("simulated glasses (MockDeviceKit)")
      }
      Row(verticalAlignment = Alignment.CenterVertically) {
        Checkbox(checked = glassesImu, onCheckedChange = { glassesImu = it; vm.withGlassesImu = it })
        Text("glasses IMU")
        Checkbox(checked = phoneImu, onCheckedChange = { phoneImu = it; vm.withPhoneImu = it })
        Text("phone IMU")
      }
      OutlinedTextField(item, { item = it }, label = { Text("item (e.g. soup can)") }, modifier = Modifier.fillMaxWidth())
      OutlinedTextField(task, { task = it }, label = { Text("task") }, modifier = Modifier.fillMaxWidth())
      OutlinedTextField(op, { op = it }, label = { Text("operator id") }, modifier = Modifier.fillMaxWidth())
      OutlinedTextField(notes, { notes = it }, label = { Text("notes") }, modifier = Modifier.fillMaxWidth())
      if (!ui.recording) {
        Button(
            onClick = { vm.startTake(item.trim(), task.trim(), op.trim(), notes.trim()) },
            enabled = item.isNotBlank() && ui.stream.contains("STREAMING"),
            modifier = Modifier.fillMaxWidth().height(96.dp),
        ) { Text("START TAKE", fontSize = 28.sp) }
      } else {
        Button(
            onClick = { vm.stopTake() },
            colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFC62828)),
            modifier = Modifier.fillMaxWidth().height(96.dp),
        ) { Text("STOP  (${ui.takeFrames} frames)", fontSize = 28.sp) }
        Button(onClick = { vm.mark("mark") }, modifier = Modifier.fillMaxWidth()) { Text("MARK") }
      }
      Text("Takes: Android/data/com.roplay.raybanrecorder/files/takes/ (adb pull, see capture/README.md)")
    }
  }
}
