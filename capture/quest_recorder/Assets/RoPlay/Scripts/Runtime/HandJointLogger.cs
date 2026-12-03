// RoPlay addition to QuestRealityCapture (MIT).
// Writes, into the session directory:
//   hands.csv       per hand per new capture: xr_time_ns (asked), capture_time_ns (tracker),
//                   unextrapolated, hand (0 left, 1 right), is_active, confidence (OVR: 1 high,
//                   0 low, -1 unknown), then 26 x (px py pz qx qy qz qw r flags), OpenXR app space
//   head_xr.csv     the VIEW space in the same app space at the same xr times (fits it onto Unity's
//                   world in the converter)
//   clock_sync.csv  CLOCK_MONOTONIC / BOOTTIME / REALTIME, XrTime(monotonic), OVR seconds, Unity UTC
// Polled every frame (72-120 Hz); a hand row is written only when its capture time moves on, so the
// file holds the tracker's own rate.

#nullable enable

using System;
using System.Text;
using UnityEngine;

namespace RoPlay.Capture
{
    public sealed class HandJointLogger : MonoBehaviour
    {
        private RowWriter? hands;
        private RowWriter? head;
        private RowWriter? clock;
        private RoPlayCaptureConfig.HandsConfig cfg = new();
        private float clockPeriod = 0.5f;
        private float nextClock;
        private readonly long[] lastCapture = new long[2];
        private readonly RoPlayHandTrackingFeature.XrHandJointLocationEXT[] joints =
            new RoPlayHandTrackingFeature.XrHandJointLocationEXT[RoPlayHandTrackingFeature.JointCount];
        private readonly StringBuilder sb = new(4096);

        public int RowsWritten { get; private set; }
        public bool IsLogging => hands != null || clock != null;

        public static string HandsHeader()
        {
            var h = new StringBuilder("xr_time_ns,capture_time_ns,unextrapolated,hand,is_active,confidence");
            for (var j = 0; j < RoPlayHandTrackingFeature.JointCount; ++j)
            {
                foreach (var c in new[] { "px", "py", "pz", "qx", "qy", "qz", "qw", "r", "flags" })
                {
                    h.Append($",j{j}_{c}");
                }
            }
            return h.ToString();
        }

        public void StartLogging(string sessionDir, RoPlayCaptureConfig config)
        {
            StopLogging();
            cfg = config.hands;
            clockPeriod = Mathf.Max(0.05f, config.clockSyncPeriodS);
            clock = new RowWriter(System.IO.Path.Combine(sessionDir, "clock_sync.csv"),
                "mono_ns,boot_ns,realtime_ns,xr_time_ns,ovr_time_s,unity_utc_us");
            WriteClockRow();
            if (!cfg.enabled) return;
            var f = RoPlayHandTrackingFeature.Instance;
            if (f == null || !f.enabled)
            {
                Debug.LogError("[RoPlay] RoPlay Hand Joint Logger OpenXR feature is not enabled: no hands.csv " +
                               "(Project Settings > XR Plug-in Management > OpenXR > Android)");
                return;
            }
            hands = new RowWriter(System.IO.Path.Combine(sessionDir, "hands.csv"), HandsHeader());
            if (cfg.logHead)
            {
                head = new RowWriter(System.IO.Path.Combine(sessionDir, "head_xr.csv"),
                    "xr_time_ns,flags,px,py,pz,qx,qy,qz,qw");
            }
            lastCapture[0] = lastCapture[1] = 0;
            RowsWritten = 0;
        }

        public void StopLogging()
        {
            if (clock != null) WriteClockRow();
            hands?.Dispose();
            head?.Dispose();
            clock?.Dispose();
            hands = head = clock = null;
        }

        private void WriteClockRow()
        {
            if (clock == null) return;
            // read the clocks back to back; XrTime from the monotonic reading itself
            var mono = RoPlayHandTrackingFeature.MonotonicNs();
            var boot = RoPlayHandTrackingFeature.BoottimeNs();
            var real = RoPlayHandTrackingFeature.RealtimeNs();
            var utcUs = (DateTime.UtcNow.Ticks - DateTime.UnixEpoch.Ticks) / 10L;
            var ovr = OVRPlugin.GetTimeInSeconds();
            var f = RoPlayHandTrackingFeature.Instance;
            var xr = f != null ? f.XrTimeFromMonotonic(mono) : -1;
            clock.Write(string.Join(",", RowWriter.I(mono), RowWriter.I(boot), RowWriter.I(real), RowWriter.I(xr),
                RowWriter.F(ovr), RowWriter.I(utcUs)));
        }

        private void Update()
        {
            if (clock != null && Time.realtimeSinceStartup >= nextClock)
            {
                nextClock = Time.realtimeSinceStartup + clockPeriod;
                WriteClockRow();
            }
            var f = RoPlayHandTrackingFeature.Instance;
            if (hands == null || f == null || !f.Ready) return;
            var now = f.XrNow();
            for (var h = 0; h < 2; ++h)
            {
                var s = f.LocateHand(h, now, cfg.unextrapolated, joints);
                if (!s.ok) continue;
                // without unextrapolated poses every frame is a new (predicted) sample
                if (s.unextrapolated && s.captureTime == lastCapture[h]) continue;
                lastCapture[h] = s.captureTime;
                WriteHand(h, s, Confidence(h));
            }
            if (head != null && f.LocateHead(now, out var loc))
            {
                var p = loc.pose;
                head.Write(string.Join(",", RowWriter.I(now), RowWriter.I((long)loc.locationFlags),
                    RowWriter.F(p.position.x), RowWriter.F(p.position.y), RowWriter.F(p.position.z),
                    RowWriter.F(p.orientation.x), RowWriter.F(p.orientation.y), RowWriter.F(p.orientation.z),
                    RowWriter.F(p.orientation.w)));
            }
        }

        private static int Confidence(int hand)
        {
            // OVRPlugin's per-hand confidence (Meta XR Core SDK); -1 if it isn't tracking hands
            var state = new OVRPlugin.HandState();
            var ok = OVRPlugin.GetHandState(OVRPlugin.Step.Render,
                hand == 0 ? OVRPlugin.Hand.HandLeft : OVRPlugin.Hand.HandRight, ref state);
            if (!ok) return -1;
            return state.HandConfidence == OVRPlugin.TrackingConfidence.High ? 1 : 0;
        }

        private void WriteHand(int hand, RoPlayHandTrackingFeature.HandSample s, int confidence)
        {
            sb.Clear();
            sb.Append(RowWriter.I(s.time)).Append(',').Append(RowWriter.I(s.captureTime)).Append(',')
              .Append(s.unextrapolated ? '1' : '0').Append(',').Append(hand).Append(',')
              .Append(s.isActive ? '1' : '0').Append(',').Append(confidence);
            foreach (var j in s.joints)
            {
                var p = j.pose;
                sb.Append(',').Append(RowWriter.F(p.position.x)).Append(',').Append(RowWriter.F(p.position.y))
                  .Append(',').Append(RowWriter.F(p.position.z)).Append(',').Append(RowWriter.F(p.orientation.x))
                  .Append(',').Append(RowWriter.F(p.orientation.y)).Append(',').Append(RowWriter.F(p.orientation.z))
                  .Append(',').Append(RowWriter.F(p.orientation.w)).Append(',').Append(RowWriter.F(j.radius))
                  .Append(',').Append(RowWriter.I((long)j.locationFlags));
            }
            hands?.Write(sb.ToString());
            RowsWritten++;
        }

        private void OnDestroy() => StopLogging();
    }
}
