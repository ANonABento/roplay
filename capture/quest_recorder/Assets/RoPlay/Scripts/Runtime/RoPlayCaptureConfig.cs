// RoPlay addition to QuestRealityCapture (MIT).
// Settings for the RoPlay loggers. Defaults: Resources/roplay_capture.default.json; override on the
// headset with <persistentDataPath>/roplay_capture.json (adb push, see capture/README.md).

#nullable enable

using System;
using System.Globalization;
using System.IO;
using System.Collections.Concurrent;
using System.Threading.Tasks;
using UnityEngine;

namespace RoPlay.Capture
{
    [Serializable]
    public sealed class RoPlayCaptureConfig
    {
        [Serializable]
        public sealed class VideoConfig
        {
            public bool enabled = true;
            public bool left = true;
            public bool right = true;
            public int width = 1280;
            public int height = 1280;
            public int fps = 30;
            public int bitrateMbps = 20;
            public int keyframeIntervalS = 1;
            // PCA textures come bottom row first (as mq3drecon found for GetColors); flip so the
            // MP4's first row is the top of the image. Check on the first session (README).
            public bool flipVertical = true;
        }

        [Serializable]
        public sealed class HandsConfig
        {
            public bool enabled = true;
            public bool unextrapolated = true;
            public bool logHead = true;
        }

        public VideoConfig video = new();
        public HandsConfig hands = new();
        public float clockSyncPeriodS = 0.5f;

        public const string DefaultResource = "roplay_capture.default";
        public const string OverrideFileName = "roplay_capture.json";

        public static RoPlayCaptureConfig Load()
        {
            var cfg = new RoPlayCaptureConfig();
            var asset = Resources.Load<TextAsset>(DefaultResource);
            if (asset != null)
            {
                JsonUtility.FromJsonOverwrite(asset.text, cfg);
            }
            var path = Path.Combine(Application.persistentDataPath, OverrideFileName);
            if (File.Exists(path))
            {
                try
                {
                    JsonUtility.FromJsonOverwrite(File.ReadAllText(path), cfg);
                }
                catch (Exception ex)
                {
                    Debug.LogError($"[RoPlay] bad {path}: {ex.Message}");
                }
            }
            return cfg;
        }
    }

    /// <summary>Take labels, read at each session start from &lt;persistentDataPath&gt;/roplay_take.json
    /// (scripts/capture/quest_adb.sh label ITEM TASK writes it).</summary>
    [Serializable]
    public sealed class TakeLabel
    {
        public string item = "";
        public string task = "";
        public string operator_id = "";
        public string notes = "";

        public const string FileName = "roplay_take.json";

        public static TakeLabel Load()
        {
            var t = new TakeLabel();
            var path = Path.Combine(Application.persistentDataPath, FileName);
            if (File.Exists(path))
            {
                try
                {
                    JsonUtility.FromJsonOverwrite(File.ReadAllText(path), t);
                }
                catch (Exception ex)
                {
                    Debug.LogError($"[RoPlay] bad {path}: {ex.Message}");
                }
            }
            return t;
        }
    }

    /// <summary>CSV rows written on a background task; numbers always in invariant culture.</summary>
    public sealed class RowWriter : IDisposable
    {
        private readonly BlockingCollection<string> queue = new();
        private readonly Task task;
        private bool disposed;

        public RowWriter(string path, string header)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path) ?? ".");
            task = Task.Run(() =>
            {
                using var w = new StreamWriter(path, append: false);
                w.WriteLine(header);
                foreach (var line in queue.GetConsumingEnumerable())
                {
                    w.WriteLine(line);
                }
            });
        }

        public void Write(string line)
        {
            if (!disposed) queue.Add(line);
        }

        public static string F(double v) => v.ToString("R", CultureInfo.InvariantCulture);
        public static string F(float v) => v.ToString("R", CultureInfo.InvariantCulture);
        public static string I(long v) => v.ToString(CultureInfo.InvariantCulture);

        public void Dispose()
        {
            if (disposed) return;
            disposed = true;
            queue.CompleteAdding();
            task.Wait();
        }
    }
}
