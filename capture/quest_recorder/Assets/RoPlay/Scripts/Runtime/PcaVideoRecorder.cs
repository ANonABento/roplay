// RoPlay addition to QuestRealityCapture (MIT).
// Both passthrough RGB cameras (MRUK PassthroughCameraAccess) -> H.264 MP4 via the hardware
// encoder, 1280x1280 @ 30 fps by default, plus per frame the camera pose and timestamps:
//   {left,right}_camera.mp4
//   {left,right}_camera_frames.csv   frame_index (= frame in the MP4), pts_us, timestamp_us_realtime
//                                    (PassthroughCameraAccess.Timestamp, Unix us), sample_xr_time_ns
//                                    (XrTime when the app picked the frame up), pose_p*/pose_q*
//                                    (GetCameraPose(), Unity world, camera looks +z), pose_ok,
//                                    exposure_us, iso (GetFrameMetadata, Horizon OS v209+), width, height
//   {left,right}_camera_intrinsics.json  focal length / principal point / sensor and current
//                                    resolution / lens offset as reported, plus viewport_rays:
//                                    ViewportPointToRay on a 3x3 grid in the camera's own frame (the
//                                    converter fits K from them, which settles the pixel convention)
// GPU path: Blit -> RGBA RenderTexture -> compute (I420, optional vertical flip) -> AsyncGPUReadback
// -> Java MediaCodec (Assets/Plugins/Android/RoPlayH264Encoder.java).
// NOT VERIFIED ON A HEADSET (no Unity / Quest here): the API names below follow MRUK v203 /
// the PCA docs; AndroidJNI.NewDirectByteBuffer(NativeArray) needs Unity 2022.2+.

#nullable enable

using System;
using System.Globalization;
using System.IO;
using System.Text;
using Meta.XR;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Rendering;

namespace RoPlay.Capture
{
    public sealed class PcaVideoRecorder : MonoBehaviour
    {
        [SerializeField] private ComputeShader? converter = null;
        [SerializeField, Min(1)] private int maxInFlight = 3;

        private RoPlayCaptureConfig.VideoConfig cfg = new();
        private string sessionDir = "";
        private readonly CameraState[] cams =
        {
            new(PassthroughCameraAccess.CameraPositionType.Left, "left"),
            new(PassthroughCameraAccess.CameraPositionType.Right, "right"),
        };

        public bool IsRecording { get; private set; }

        public string Summary()
        {
            var sb = new StringBuilder();
            foreach (var c in cams)
            {
                if (c.Enabled) sb.Append($"{c.Name}: queued {c.Queued}, dropped {c.Dropped}; ");
            }
            return sb.ToString();
        }

        public void StartRecording(string dir, RoPlayCaptureConfig config)
        {
            StopRecording();
            cfg = config.video;
            sessionDir = dir;
            if (!cfg.enabled) return;
            converter ??= Resources.Load<ComputeShader>("RgbaToI420");
            if (converter == null)
            {
                Debug.LogError("[RoPlay] RgbaToI420 compute shader not found in Resources: no video");
                return;
            }
            cams[0].Enabled = cfg.left;
            cams[1].Enabled = cfg.right;
            foreach (var c in cams)
            {
                if (!c.Enabled) continue;
                c.Access = FindAccess(c.Position);
                if (c.Access == null)
                {
                    Debug.LogError($"[RoPlay] no PassthroughCameraAccess for the {c.Name} camera in the scene");
                    c.Enabled = false;
                    continue;
                }
                ConfigureAccess(c.Access);
                c.Reset();
            }
            IsRecording = true;
        }

        public void StopRecording()
        {
            if (!IsRecording) return;
            IsRecording = false;
            AsyncGPUReadback.WaitAllRequests();
            foreach (var c in cams)
            {
                if (c.Encoder != null)
                {
                    try
                    {
                        var stats = c.Encoder.Call<string>("stop");
                        Debug.Log($"[RoPlay] {c.Name} video: queued,written,dropped = {stats}");
                    }
                    catch (Exception ex)
                    {
                        Debug.LogError($"[RoPlay] {c.Name} encoder stop: {ex.Message}");
                    }
                    c.Encoder.Dispose();
                    c.Encoder = null;
                }
                c.Csv?.Dispose();
                c.Csv = null;
                c.Release();
            }
        }

        private static PassthroughCameraAccess? FindAccess(PassthroughCameraAccess.CameraPositionType pos)
        {
            foreach (var a in FindObjectsByType<PassthroughCameraAccess>(FindObjectsInactive.Include))
            {
                if (a != null && a.CameraPosition == pos) return a;
            }
            return null;
        }

        private void ConfigureAccess(PassthroughCameraAccess a)
        {
            // Resolution and rate are read when the component starts: set them with it disabled.
            var was = a.enabled;
            if (was) a.enabled = false;
            try
            {
                a.RequestedResolution = new Vector2Int(cfg.width, cfg.height);
                a.MaxFramerate = cfg.fps;
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[RoPlay] could not set PCA resolution / frame rate: {ex.Message}");
            }
            if (!a.gameObject.activeSelf) a.gameObject.SetActive(true);
            a.enabled = true;
        }

        private void Update()
        {
            if (!IsRecording || converter == null) return;
            foreach (var c in cams)
            {
                if (c.Enabled && c.Access != null) Sample(c);
            }
        }

        private void Sample(CameraState c)
        {
            var a = c.Access!;
            if (!a.IsPlaying) return;
            var ts = a.Timestamp;
            var tsUs = (ts.Ticks - DateTime.UnixEpoch.Ticks) / 10L;
            if (tsUs <= 0 || tsUs == c.LastTsUs) return;
            // the camera may run faster than we encode: keep frames >= 0.9 / fps apart
            if (c.LastQueuedTsUs > 0 && tsUs - c.LastQueuedTsUs < 900_000L / Math.Max(1, cfg.fps)) return;
            c.LastTsUs = tsUs;
            if (c.InFlight >= maxInFlight)
            {
                c.Dropped++;
                return;
            }
            var tex = a.GetTexture();
            if (tex == null) return;
            if (c.Encoder == null && !Open(c, tex)) return;
            if (tex.width != c.Width || tex.height != c.Height)
            {
                c.Dropped++;
                return;
            }

            Pose pose = default;
            var poseOk = true;
            try { pose = a.GetCameraPose(); } catch { poseOk = false; }
            long exposureUs = -1;
            var iso = -1;
            try
            {
                var md = a.GetFrameMetadata(ts);  // Horizon OS v209+; null when not (yet) available
                if (md.HasValue)
                {
                    exposureUs = md.Value.ExposureDuration.Ticks / 10L;
                    iso = (int)md.Value.SensorSensitivity;
                }
            }
            catch { /* older OS / SDK */ }
            var f = RoPlayHandTrackingFeature.Instance;
            var sampleXr = f != null ? f.XrNow() : -1;
            if (c.FirstTsUs < 0) c.FirstTsUs = tsUs;
            if (!c.IntrinsicsWritten) WriteIntrinsics(c, a, tex, pose);

            Graphics.Blit(tex, c.Rt);
            var cs = converter!;
            int kY = cs.FindKernel("LumaKernel"), kC = cs.FindKernel("ChromaKernel");
            cs.SetInt("_Width", c.Width);
            cs.SetInt("_Height", c.Height);
            cs.SetInt("_FlipY", cfg.flipVertical ? 1 : 0);
            cs.SetInt("_EncodeSrgb", c.EncodeSrgb ? 1 : 0);
            foreach (var k in new[] { kY, kC })
            {
                cs.SetTexture(k, "_Src", c.Rt);
                cs.SetBuffer(k, "_Dst", c.Buffer);
            }
            cs.Dispatch(kY, (c.Width / 4 + 7) / 8, (c.Height + 7) / 8, 1);
            cs.Dispatch(kC, (c.Width / 8 + 7) / 8, (c.Height / 2 + 7) / 8, 1);
            c.InFlight++;
            c.LastQueuedTsUs = tsUs;
            var ptsUs = tsUs - c.FirstTsUs;
            var w = c.Width;
            var h = c.Height;
            AsyncGPUReadback.Request(c.Buffer, req =>
            {
                c.InFlight--;
                if (req.hasError || c.Encoder == null)
                {
                    c.Dropped++;
                    return;
                }
                var data = req.GetData<byte>();
                var idx = Queue(c, data, ptsUs);
                if (idx < 0)
                {
                    c.Dropped++;
                    return;
                }
                c.Queued++;
                c.Csv?.Write(string.Join(",", RowWriter.I(idx), RowWriter.I(ptsUs), RowWriter.I(tsUs), RowWriter.I(sampleXr),
                    RowWriter.F(pose.position.x), RowWriter.F(pose.position.y), RowWriter.F(pose.position.z),
                    RowWriter.F(pose.rotation.x), RowWriter.F(pose.rotation.y), RowWriter.F(pose.rotation.z),
                    RowWriter.F(pose.rotation.w), poseOk ? "true" : "false", RowWriter.I(exposureUs), RowWriter.I(iso),
                    RowWriter.I(w), RowWriter.I(h)));
            });
        }

        private int Queue(CameraState c, NativeArray<byte> data, long ptsUs)
        {
            var bb = IntPtr.Zero;
            try
            {
                bb = AndroidJNI.NewDirectByteBuffer(data);
                var args = new jvalue[2];
                args[0].l = bb;
                args[1].j = ptsUs;
                return AndroidJNI.CallIntMethod(c.Encoder!.GetRawObject(), c.QueueMethod, args);
            }
            catch (Exception ex)
            {
                Debug.LogError($"[RoPlay] {c.Name} queueFrame: {ex.Message}");
                return -1;
            }
            finally
            {
                if (bb != IntPtr.Zero) AndroidJNI.DeleteLocalRef(bb);
            }
        }

        private bool Open(CameraState c, Texture tex)
        {
            c.Width = tex.width - tex.width % 8;
            c.Height = tex.height - tex.height % 2;
            if (c.Width != cfg.width || c.Height != cfg.height)
            {
                Debug.LogWarning($"[RoPlay] {c.Name} camera runs at {tex.width}x{tex.height}, asked {cfg.width}x{cfg.height}");
            }
            c.Rt = new RenderTexture(tex.width, tex.height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear)
            {
                enableRandomWrite = false
            };
            c.Rt.Create();
            // Blit decodes an sRGB source into this linear target; the shader encodes it back
            c.EncodeSrgb = QualitySettings.activeColorSpace == ColorSpace.Linear && tex.isDataSRGB;
            c.Buffer = new ComputeBuffer(c.Width * c.Height * 3 / 2 / 4, sizeof(uint));
            var path = Path.Combine(sessionDir, $"{c.Name}_camera.mp4");
            try
            {
                c.Encoder = new AndroidJavaObject("com.roplay.capture.RoPlayH264Encoder", path, c.Width, c.Height,
                    cfg.fps, cfg.bitrateMbps * 1_000_000, cfg.keyframeIntervalS);
                c.QueueMethod = AndroidJNIHelper.GetMethodID(c.Encoder.GetRawClass(), "queueFrame", "(Ljava/nio/ByteBuffer;J)I");
            }
            catch (Exception ex)
            {
                Debug.LogError($"[RoPlay] {c.Name} encoder: {ex.Message}");
                c.Enabled = false;
                c.Release();
                return false;
            }
            c.Csv = new RowWriter(Path.Combine(sessionDir, $"{c.Name}_camera_frames.csv"),
                "frame_index,pts_us,timestamp_us_realtime,sample_xr_time_ns,pose_px,pose_py,pose_pz," +
                "pose_qx,pose_qy,pose_qz,pose_qw,pose_ok,exposure_us,iso,width,height");
            return true;
        }

        private void WriteIntrinsics(CameraState c, PassthroughCameraAccess a, Texture tex, Pose pose)
        {
            c.IntrinsicsWritten = true;
            var ci = CultureInfo.InvariantCulture;
            string V2(Vector2 v) => $"[{v.x.ToString("R", ci)}, {v.y.ToString("R", ci)}]";
            string V2I(Vector2Int v) => $"[{v.x}, {v.y}]";
            var sb = new StringBuilder("{\n");
            sb.Append($"  \"camera\": \"{c.Name}\",\n");
            try
            {
                var k = a.Intrinsics;
                sb.Append($"  \"focal_length\": {V2(k.FocalLength)},\n");
                sb.Append($"  \"principal_point\": {V2(k.PrincipalPoint)},\n");
                sb.Append($"  \"sensor_resolution\": {V2I(k.SensorResolution)},\n");
                var lo = k.LensOffset;
                sb.Append($"  \"lens_offset\": {{\"position\": [{lo.position.x.ToString("R", ci)}, {lo.position.y.ToString("R", ci)}, {lo.position.z.ToString("R", ci)}], " +
                          $"\"rotation\": [{lo.rotation.x.ToString("R", ci)}, {lo.rotation.y.ToString("R", ci)}, {lo.rotation.z.ToString("R", ci)}, {lo.rotation.w.ToString("R", ci)}]}},\n");
            }
            catch (Exception ex)
            {
                sb.Append($"  \"intrinsics_error\": \"{ex.Message.Replace("\"", "'")}\",\n");
            }
            sb.Append($"  \"current_resolution\": {V2I(a.CurrentResolution)},\n");
            sb.Append($"  \"texture_size\": [{tex.width}, {tex.height}],\n");
            sb.Append($"  \"encoded_size\": [{c.Width}, {c.Height}],\n");
            sb.Append($"  \"flip_vertical\": {(cfg.flipVertical ? "true" : "false")},\n");
            sb.Append($"  \"texture_srgb\": {(tex.isDataSRGB ? "true" : "false")},\n");
            sb.Append($"  \"graphics_api\": \"{SystemInfo.graphicsDeviceType}\",\n");
            sb.Append("  \"viewport_rays\": [");
            var inv = Quaternion.Inverse(pose.rotation);
            var first = true;
            foreach (var vy in new[] { 0.1f, 0.5f, 0.9f })
            {
                foreach (var vx in new[] { 0.1f, 0.5f, 0.9f })
                {
                    try
                    {
                        var ray = a.ViewportPointToRay(new Vector2(vx, vy));
                        var d = inv * ray.direction;  // in the camera's own frame (x right, y up, z forward)
                        sb.Append(first ? "\n" : ",\n");
                        first = false;
                        sb.Append($"    {{\"viewport\": [{vx.ToString("R", ci)}, {vy.ToString("R", ci)}], " +
                                  $"\"dir\": [{d.x.ToString("R", ci)}, {d.y.ToString("R", ci)}, {d.z.ToString("R", ci)}]}}");
                    }
                    catch { /* leave it out */ }
                }
            }
            sb.Append("\n  ]\n}\n");
            File.WriteAllText(Path.Combine(sessionDir, $"{c.Name}_camera_intrinsics.json"), sb.ToString());
        }

        private void OnDestroy() => StopRecording();

        private sealed class CameraState
        {
            public CameraState(PassthroughCameraAccess.CameraPositionType pos, string name)
            {
                Position = pos;
                Name = name;
            }

            public PassthroughCameraAccess.CameraPositionType Position { get; }
            public string Name { get; }
            public bool Enabled;
            public PassthroughCameraAccess? Access;
            public AndroidJavaObject? Encoder;
            public IntPtr QueueMethod;
            public RowWriter? Csv;
            public RenderTexture? Rt;
            public ComputeBuffer? Buffer;
            public bool EncodeSrgb;
            public int Width, Height;
            public long LastTsUs, LastQueuedTsUs, FirstTsUs = -1;
            public int InFlight, Queued, Dropped;
            public bool IntrinsicsWritten;

            public void Reset()
            {
                LastTsUs = LastQueuedTsUs = 0;
                FirstTsUs = -1;
                InFlight = Queued = Dropped = 0;
                IntrinsicsWritten = false;
            }

            public void Release()
            {
                if (Rt != null) { Rt.Release(); UnityEngine.Object.Destroy(Rt); Rt = null; }
                Buffer?.Release();
                Buffer = null;
            }
        }
    }
}
