// RoPlay addition to QuestRealityCapture (MIT).
// Rides on the upstream recording session: whenever RecordingSessionController starts a session
// (left-controller menu button or the hand menu gesture), the RoPlay loggers start in the same
// session folder; when it stops, they stop. Created at startup, so the upstream scene needs no edits.

#nullable enable

using System;
using System.IO;
using RealityLog.Recording;
using UnityEngine;

namespace RoPlay.Capture
{
    public sealed class RoPlayCaptureController : MonoBehaviour
    {
        public const string Format = "roplay-quest-session/1";
        public const string ForkOf = "t-34400/QuestRealityCapture@649c012a3d95363101aa7f9fe53d67c59cbecbec";

        private RecordingSessionController? session;
        private HandJointLogger? hands;
        private PcaVideoRecorder? video;
        private string? activeDir;
        private string? closedDir;  // closed early (app paused): don't reopen and overwrite it
        private SessionInfo? info;
        private float nextLookup;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Boot()
        {
            if (FindAnyObjectByType<RoPlayCaptureController>() != null) return;
            var go = new GameObject("RoPlayCapture");
            DontDestroyOnLoad(go);
            go.AddComponent<RoPlayCaptureController>();
        }

        private void Awake()
        {
            hands = gameObject.AddComponent<HandJointLogger>();
            video = gameObject.AddComponent<PcaVideoRecorder>();
        }

        private void Update()
        {
            if (session == null)
            {
                if (Time.realtimeSinceStartup < nextLookup) return;
                nextLookup = Time.realtimeSinceStartup + 1f;
                session = FindAnyObjectByType<RecordingSessionController>();
                if (session == null) return;
            }
            var rec = session.IsRecording && session.ActivePaths != null;
            if (rec && activeDir == null && session.ActivePaths!.RootDirectoryPath != closedDir)
            {
                Begin(session.ActivePaths!.RootDirectoryPath);
            }
            else if (!rec)
            {
                if (activeDir != null) End();
                closedDir = null;
            }
        }

        private void Begin(string dir)
        {
            activeDir = dir;
            var cfg = RoPlayCaptureConfig.Load();
            var label = TakeLabel.Load();
            var f = RoPlayHandTrackingFeature.Instance;
            info = new SessionInfo
            {
                format = Format,
                recorder = new RecorderInfo
                {
                    app = Application.identifier, version = Application.version, unity = Application.unityVersion,
                    fork_of = ForkOf
                },
                device = new DeviceInfo { model = SystemInfo.deviceModel, os = SystemInfo.operatingSystem },
                take = new TakeInfo
                {
                    item = label.item, task = label.task, operator_id = label.operator_id, notes = label.notes,
                    take_id = Path.GetFileName(dir)
                },
                openxr = new OpenXrInfo
                {
                    feature_enabled = f != null && f.enabled,
                    hand_tracking = f != null && f.HasHandTracking,
                    unextrapolated = f != null && f.HasUnextrapolated,
                    frequency_hint_high = f != null && f.FrequencyHintSet,
                    convert_timespec = f != null && f.HasConvertTimespec,
                    trackers_ready = f != null && f.Ready,
                    last_error = f?.LastError ?? "feature not loaded"
                },
                config = cfg,
                started_utc = DateTime.UtcNow.ToString("o"),
            };
            WriteInfo();
            hands!.StartLogging(dir, cfg);
            video!.StartRecording(dir, cfg);
            Debug.Log($"[RoPlay] capture started in {dir}: item '{label.item}', task '{label.task}'");
        }

        private void End()
        {
            video!.StopRecording();
            hands!.StopLogging();
            if (info != null)
            {
                info.stopped_utc = DateTime.UtcNow.ToString("o");
                info.summary = $"hand rows {hands.RowsWritten}; video {video.Summary()}";
                info.openxr.last_error = RoPlayHandTrackingFeature.Instance?.LastError ?? info.openxr.last_error;
                WriteInfo();
            }
            Debug.Log($"[RoPlay] capture stopped: {info?.summary}");
            activeDir = null;
            info = null;
        }

        private void WriteInfo()
        {
            if (activeDir == null || info == null) return;
            try
            {
                File.WriteAllText(Path.Combine(activeDir, "roplay_session.json"), JsonUtility.ToJson(info, true));
            }
            catch (Exception ex)
            {
                Debug.LogError($"[RoPlay] roplay_session.json: {ex.Message}");
            }
        }

        private void OnApplicationPause(bool paused)
        {
            // the headset taken off / app backgrounded: close the files cleanly
            if (paused && activeDir != null)
            {
                closedDir = activeDir;
                End();
            }
        }

        private void OnDestroy()
        {
            if (activeDir != null) End();
        }

        [Serializable] private sealed class RecorderInfo { public string app = "", version = "", unity = "", fork_of = ""; }
        [Serializable] private sealed class DeviceInfo { public string model = "", os = ""; }
        [Serializable] private sealed class TakeInfo { public string item = "", task = "", operator_id = "", notes = "", take_id = ""; }

        [Serializable]
        private sealed class OpenXrInfo
        {
            public bool feature_enabled, hand_tracking, unextrapolated, frequency_hint_high, convert_timespec, trackers_ready;
            public string last_error = "";
        }

        [Serializable]
        private sealed class SessionInfo
        {
            public string format = "";
            public RecorderInfo recorder = new();
            public DeviceInfo device = new();
            public TakeInfo take = new();
            public OpenXrInfo openxr = new();
            public RoPlayCaptureConfig config = new();
            public string started_utc = "", stopped_utc = "", summary = "";
        }
    }
}
