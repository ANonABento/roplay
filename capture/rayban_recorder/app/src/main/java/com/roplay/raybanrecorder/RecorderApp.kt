package com.roplay.raybanrecorder

import android.app.Application
import android.util.Log
import com.meta.wearable.dat.core.Wearables

class RecorderApp : Application() {
  override fun onCreate() {
    super.onCreate()
    // DAT 1.1: initialize once per process (getting-started skill, meta-wearables-dat-android)
    Wearables.initialize(this).onFailure { error, _ ->
      Log.e(TAG, "Wearables.initialize failed: ${error.description}")
    }
  }

  companion object {
    const val TAG = "RoPlayRecorder"
  }
}
