// RoPlay addition to QuestRealityCapture (MIT). Logs OpenXR hand joints for Vid2Sim.
//
// An OpenXR feature that talks to the runtime directly (no OVRSkeleton / XR Hands package in
// between), so we get exactly what the logger needs:
//   XR_EXT_hand_tracking                       26 joints per hand (pose + radius + flags), isActive
//   XR_META_hand_tracking_unextrapolated_poses the un-predicted pose and its captureTime (XrTime)
//   XR_META_hand_tracking_frequency_hint       HIGH
//   XR_KHR_convert_timespec_time               CLOCK_MONOTONIC <-> XrTime, for clock_sync.csv
// Joints and the head (VIEW space) are located in Unity's app space (OnAppSpaceChange), the space
// Unity reports its own tracking poses in; the converter fits that space onto Unity's world with
// hmd_poses.csv.
//
// Struct layouts and enum values are from the Khronos openxr.h (OpenXR-SDK main, checked
// 2026-12-02). NOT VERIFIED ON A HEADSET (no Unity / Quest here): that the Meta runtime lets a
// second set of hand trackers coexist with OVRPlugin's own, and that IL2CPP marshals these
// delegates as written. See capture/README.md, "Unverified".

#nullable enable

using System;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.XR.OpenXR;
using UnityEngine.XR.OpenXR.Features;
#if UNITY_EDITOR
using UnityEditor;
using UnityEditor.XR.OpenXR.Features;
#endif

namespace RoPlay.Capture
{
#if UNITY_EDITOR
    [OpenXRFeature(
        UiName = "RoPlay Hand Joint Logger",
        BuildTargetGroups = new[] { BuildTargetGroup.Android },
        Company = "RoPlay",
        Desc = "Logs XR_EXT_hand_tracking joints (unextrapolated, HIGH frequency) for Vid2Sim capture.",
        OpenxrExtensionStrings = ExtensionStrings,
        Version = "1.0.0",
        FeatureId = FeatureId)]
#endif
    public sealed class RoPlayHandTrackingFeature : OpenXRFeature
    {
        public const string FeatureId = "com.roplay.capture.handjoints";
        public const string ExtHandTracking = "XR_EXT_hand_tracking";
        public const string ExtUnextrapolated = "XR_META_hand_tracking_unextrapolated_poses";
        public const string ExtFrequencyHint = "XR_META_hand_tracking_frequency_hint";
        public const string ExtConvertTimespec = "XR_KHR_convert_timespec_time";
        public const string ExtensionStrings = ExtHandTracking + " " + ExtUnextrapolated + " " + ExtFrequencyHint + " " + ExtConvertTimespec;

        public const int JointCount = 26;

        // --- OpenXR constants (openxr.h) ---
        private const int XR_SUCCESS = 0;
        private const int XR_TYPE_REFERENCE_SPACE_CREATE_INFO = 37;
        private const int XR_TYPE_SPACE_LOCATION = 42;
        private const int XR_TYPE_HAND_TRACKER_CREATE_INFO_EXT = 1000051001;
        private const int XR_TYPE_HAND_JOINTS_LOCATE_INFO_EXT = 1000051002;
        private const int XR_TYPE_HAND_JOINT_LOCATIONS_EXT = 1000051003;
        private const int XR_TYPE_HAND_TRACKING_UNEXTRAPOLATED_POSES_REQUEST_META = 1000693000;
        private const int XR_TYPE_HAND_TRACKING_UNEXTRAPOLATED_POSES_META = 1000693001;
        private const int XR_HAND_LEFT_EXT = 1;
        private const int XR_HAND_RIGHT_EXT = 2;
        private const int XR_HAND_JOINT_SET_DEFAULT_EXT = 0;
        private const int XR_REFERENCE_SPACE_TYPE_VIEW = 1;
        private const int XR_HAND_TRACKING_FREQUENCY_HINT_HIGH_META = 2;
        private const int CLOCK_REALTIME = 0;
        private const int CLOCK_MONOTONIC = 1;
        private const int CLOCK_BOOTTIME = 7;

        // --- OpenXR structs ---
        [StructLayout(LayoutKind.Sequential)]
        public struct XrQuaternionf { public float x, y, z, w; }

        [StructLayout(LayoutKind.Sequential)]
        public struct XrVector3f { public float x, y, z; }

        [StructLayout(LayoutKind.Sequential)]
        public struct XrPosef { public XrQuaternionf orientation; public XrVector3f position; }

        [StructLayout(LayoutKind.Sequential)]
        public struct XrHandJointLocationEXT
        {
            public ulong locationFlags;
            public XrPosef pose;
            public float radius;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct XrHandTrackerCreateInfoEXT
        {
            public int type;
            public IntPtr next;
            public int hand;
            public int handJointSet;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct XrHandJointsLocateInfoEXT
        {
            public int type;
            public IntPtr next;
            public ulong baseSpace;
            public long time;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct XrHandJointLocationsEXT
        {
            public int type;
            public IntPtr next;
            public uint isActive;
            public uint jointCount;
            public IntPtr jointLocations;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct XrHandTrackingUnextrapolatedPosesRequestMETA
        {
            public int type;
            public IntPtr next;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct XrHandTrackingUnextrapolatedPosesMETA
        {
            public int type;
            public IntPtr next;
            public long captureTime;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct XrReferenceSpaceCreateInfo
        {
            public int type;
            public IntPtr next;
            public int referenceSpaceType;
            public XrPosef poseInReferenceSpace;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct XrSpaceLocation
        {
            public int type;
            public IntPtr next;
            public ulong locationFlags;
            public XrPosef pose;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct Timespec { public long tv_sec; public long tv_nsec; }

        // --- function pointer types ---
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int GetInstanceProcAddrFn(ulong instance, [MarshalAs(UnmanagedType.LPStr)] string name, out IntPtr function);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int CreateHandTrackerFn(ulong session, ref XrHandTrackerCreateInfoEXT info, out ulong tracker);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int DestroyHandTrackerFn(ulong tracker);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int LocateHandJointsFn(ulong tracker, ref XrHandJointsLocateInfoEXT info, ref XrHandJointLocationsEXT locations);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int SetFrequencyHintFn(ulong session, int hint);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int CreateReferenceSpaceFn(ulong session, ref XrReferenceSpaceCreateInfo info, out ulong space);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int DestroySpaceFn(ulong space);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int LocateSpaceFn(ulong space, ulong baseSpace, long time, ref XrSpaceLocation location);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int ConvertTimespecFn(ulong instance, ref Timespec timespec, out long time);

        [DllImport("libc", EntryPoint = "clock_gettime")]
        private static extern int clock_gettime(int clockId, out Timespec ts);

        public static RoPlayHandTrackingFeature? Instance { get; private set; }

        private ulong instance;
        private ulong session;
        private ulong appSpace;
        private ulong viewSpace;
        private readonly ulong[] trackers = new ulong[2];
        private IntPtr jointBuffer = IntPtr.Zero;
        private IntPtr unextrapolatedOut = IntPtr.Zero;
        private IntPtr unextrapolatedRequest = IntPtr.Zero;

        private CreateHandTrackerFn? createHandTracker;
        private DestroyHandTrackerFn? destroyHandTracker;
        private LocateHandJointsFn? locateHandJoints;
        private SetFrequencyHintFn? setFrequencyHint;
        private CreateReferenceSpaceFn? createReferenceSpace;
        private DestroySpaceFn? destroySpace;
        private LocateSpaceFn? locateSpace;
        private ConvertTimespecFn? convertTimespec;

        public bool HasHandTracking { get; private set; }
        public bool HasUnextrapolated { get; private set; }
        public bool HasFrequencyHint { get; private set; }
        public bool FrequencyHintSet { get; private set; }
        public bool HasConvertTimespec { get; private set; }
        public bool Ready => session != 0 && appSpace != 0 && trackers[0] != 0 && trackers[1] != 0;
        public string LastError { get; private set; } = string.Empty;

        protected override bool OnInstanceCreate(ulong xrInstance)
        {
            instance = xrInstance;
            Instance = this;
            HasHandTracking = OpenXRRuntime.IsExtensionEnabled(ExtHandTracking);
            HasUnextrapolated = OpenXRRuntime.IsExtensionEnabled(ExtUnextrapolated);
            HasFrequencyHint = OpenXRRuntime.IsExtensionEnabled(ExtFrequencyHint);
            HasConvertTimespec = OpenXRRuntime.IsExtensionEnabled(ExtConvertTimespec);
            Debug.Log($"[RoPlay] hand tracking ext={HasHandTracking} unextrapolated={HasUnextrapolated} " +
                      $"frequencyHint={HasFrequencyHint} convertTimespec={HasConvertTimespec}");
            if (!HasHandTracking)
            {
                LastError = "XR_EXT_hand_tracking is not enabled by the runtime";
                return true; // don't fail the whole XR instance: the rest of the recorder still works
            }

            var gipa = Marshal.GetDelegateForFunctionPointer<GetInstanceProcAddrFn>(xrGetInstanceProcAddr);
            createHandTracker = Load<CreateHandTrackerFn>(gipa, "xrCreateHandTrackerEXT");
            destroyHandTracker = Load<DestroyHandTrackerFn>(gipa, "xrDestroyHandTrackerEXT");
            locateHandJoints = Load<LocateHandJointsFn>(gipa, "xrLocateHandJointsEXT");
            createReferenceSpace = Load<CreateReferenceSpaceFn>(gipa, "xrCreateReferenceSpace");
            destroySpace = Load<DestroySpaceFn>(gipa, "xrDestroySpace");
            locateSpace = Load<LocateSpaceFn>(gipa, "xrLocateSpace");
            if (HasFrequencyHint)
            {
                setFrequencyHint = Load<SetFrequencyHintFn>(gipa, "xrSetHandTrackingFrequencyHintMETA");
            }
            if (HasConvertTimespec)
            {
                convertTimespec = Load<ConvertTimespecFn>(gipa, "xrConvertTimespecTimeToTimeKHR");
            }

            jointBuffer = Marshal.AllocHGlobal(Marshal.SizeOf<XrHandJointLocationEXT>() * JointCount);
            unextrapolatedOut = Marshal.AllocHGlobal(Marshal.SizeOf<XrHandTrackingUnextrapolatedPosesMETA>());
            unextrapolatedRequest = Marshal.AllocHGlobal(Marshal.SizeOf<XrHandTrackingUnextrapolatedPosesRequestMETA>());
            Marshal.StructureToPtr(new XrHandTrackingUnextrapolatedPosesRequestMETA
            {
                type = XR_TYPE_HAND_TRACKING_UNEXTRAPOLATED_POSES_REQUEST_META,
                next = IntPtr.Zero
            }, unextrapolatedRequest, false);
            return true;
        }

        private T? Load<T>(GetInstanceProcAddrFn gipa, string name) where T : Delegate
        {
            var r = gipa(instance, name, out var fn);
            if (r != XR_SUCCESS || fn == IntPtr.Zero)
            {
                LastError = $"{name}: XrResult {r}";
                Debug.LogError($"[RoPlay] could not load {name}: XrResult {r}");
                return null;
            }
            return Marshal.GetDelegateForFunctionPointer<T>(fn);
        }

        protected override void OnSessionCreate(ulong xrSession)
        {
            session = xrSession;
            if (!HasHandTracking || createHandTracker == null)
            {
                return;
            }

            for (var h = 0; h < 2; ++h)
            {
                var info = new XrHandTrackerCreateInfoEXT
                {
                    type = XR_TYPE_HAND_TRACKER_CREATE_INFO_EXT,
                    next = IntPtr.Zero,
                    hand = h == 0 ? XR_HAND_LEFT_EXT : XR_HAND_RIGHT_EXT,
                    handJointSet = XR_HAND_JOINT_SET_DEFAULT_EXT
                };
                var r = createHandTracker(session, ref info, out trackers[h]);
                if (r != XR_SUCCESS)
                {
                    LastError = $"xrCreateHandTrackerEXT({(h == 0 ? "left" : "right")}): XrResult {r}";
                    Debug.LogError("[RoPlay] " + LastError);
                    trackers[h] = 0;
                }
            }

            if (setFrequencyHint != null)
            {
                var r = setFrequencyHint(session, XR_HAND_TRACKING_FREQUENCY_HINT_HIGH_META);
                FrequencyHintSet = r == XR_SUCCESS;
                if (!FrequencyHintSet)
                {
                    Debug.LogWarning($"[RoPlay] xrSetHandTrackingFrequencyHintMETA(HIGH): XrResult {r}");
                }
            }

            if (createReferenceSpace != null)
            {
                var info = new XrReferenceSpaceCreateInfo
                {
                    type = XR_TYPE_REFERENCE_SPACE_CREATE_INFO,
                    next = IntPtr.Zero,
                    referenceSpaceType = XR_REFERENCE_SPACE_TYPE_VIEW,
                    poseInReferenceSpace = new XrPosef { orientation = new XrQuaternionf { w = 1f } }
                };
                if (createReferenceSpace(session, ref info, out viewSpace) != XR_SUCCESS)
                {
                    viewSpace = 0;
                }
            }
        }

        protected override void OnAppSpaceChange(ulong xrSpace)
        {
            appSpace = xrSpace;
        }

        protected override void OnSessionDestroy(ulong xrSession)
        {
            for (var h = 0; h < 2; ++h)
            {
                if (trackers[h] != 0)
                {
                    destroyHandTracker?.Invoke(trackers[h]);
                    trackers[h] = 0;
                }
            }
            if (viewSpace != 0)
            {
                destroySpace?.Invoke(viewSpace);
                viewSpace = 0;
            }
            session = 0;
            appSpace = 0;
        }

        protected override void OnInstanceDestroy(ulong xrInstance)
        {
            if (jointBuffer != IntPtr.Zero) Marshal.FreeHGlobal(jointBuffer);
            if (unextrapolatedOut != IntPtr.Zero) Marshal.FreeHGlobal(unextrapolatedOut);
            if (unextrapolatedRequest != IntPtr.Zero) Marshal.FreeHGlobal(unextrapolatedRequest);
            jointBuffer = unextrapolatedOut = unextrapolatedRequest = IntPtr.Zero;
            instance = 0;
            if (Instance == this) Instance = null;
        }

        // --- clocks ---------------------------------------------------------------------------

        public static long ClockNs(int clockId)
        {
            return clock_gettime(clockId, out var ts) == 0 ? ts.tv_sec * 1_000_000_000L + ts.tv_nsec : -1;
        }

        public static long MonotonicNs() => ClockNs(CLOCK_MONOTONIC);
        public static long BoottimeNs() => ClockNs(CLOCK_BOOTTIME);
        public static long RealtimeNs() => ClockNs(CLOCK_REALTIME);

        /// <summary>XrTime for a CLOCK_MONOTONIC time (XR_KHR_convert_timespec_time), or -1.</summary>
        public long XrTimeFromMonotonic(long monoNs)
        {
            if (convertTimespec == null || instance == 0 || monoNs < 0) return -1;
            var ts = new Timespec { tv_sec = monoNs / 1_000_000_000L, tv_nsec = monoNs % 1_000_000_000L };
            return convertTimespec(instance, ref ts, out var t) == XR_SUCCESS ? t : -1;
        }

        /// <summary>XrTime now: through the timespec conversion, else OVRPlugin's clock (assumed to
        /// be XrTime in seconds on the OpenXR backend: unverified).</summary>
        public long XrNow()
        {
            var t = XrTimeFromMonotonic(MonotonicNs());
            return t > 0 ? t : (long)(OVRPlugin.GetTimeInSeconds() * 1e9);
        }

        // --- locating ---------------------------------------------------------------------------

        public struct HandSample
        {
            public bool ok;
            public bool isActive;
            public bool unextrapolated;
            public long time;         // the XrTime the joints were asked for
            public long captureTime;  // when the tracker captured them (unextrapolated), else = time
            public XrHandJointLocationEXT[] joints;
        }

        /// <summary>Locate one hand's 26 joints in the app space. hand: 0 left, 1 right.</summary>
        public HandSample LocateHand(int hand, long time, bool requestUnextrapolated, XrHandJointLocationEXT[] joints)
        {
            var s = new HandSample { time = time, captureTime = time, joints = joints };
            if (!Ready || locateHandJoints == null || jointBuffer == IntPtr.Zero) return s;
            var useUnex = requestUnextrapolated && HasUnextrapolated;
            var info = new XrHandJointsLocateInfoEXT
            {
                type = XR_TYPE_HAND_JOINTS_LOCATE_INFO_EXT,
                next = useUnex ? unextrapolatedRequest : IntPtr.Zero,
                baseSpace = appSpace,
                time = time
            };
            if (useUnex)
            {
                Marshal.StructureToPtr(new XrHandTrackingUnextrapolatedPosesMETA
                {
                    type = XR_TYPE_HAND_TRACKING_UNEXTRAPOLATED_POSES_META,
                    next = IntPtr.Zero,
                    captureTime = 0
                }, unextrapolatedOut, false);
            }
            var locs = new XrHandJointLocationsEXT
            {
                type = XR_TYPE_HAND_JOINT_LOCATIONS_EXT,
                next = useUnex ? unextrapolatedOut : IntPtr.Zero,
                isActive = 0,
                jointCount = JointCount,
                jointLocations = jointBuffer
            };
            var r = locateHandJoints(trackers[hand], ref info, ref locs);
            if (r != XR_SUCCESS)
            {
                LastError = $"xrLocateHandJointsEXT: XrResult {r}";
                return s;
            }
            s.ok = true;
            s.isActive = locs.isActive != 0;
            var size = Marshal.SizeOf<XrHandJointLocationEXT>();
            for (var j = 0; j < JointCount; ++j)
            {
                joints[j] = Marshal.PtrToStructure<XrHandJointLocationEXT>(jointBuffer + j * size);
            }
            if (useUnex)
            {
                var o = Marshal.PtrToStructure<XrHandTrackingUnextrapolatedPosesMETA>(unextrapolatedOut);
                if (o.captureTime > 0)
                {
                    s.captureTime = o.captureTime;
                    s.unextrapolated = true;
                }
            }
            return s;
        }

        /// <summary>The head (VIEW space) in the app space at an XrTime.</summary>
        public bool LocateHead(long time, out XrSpaceLocation loc)
        {
            loc = new XrSpaceLocation { type = XR_TYPE_SPACE_LOCATION };
            if (locateSpace == null || viewSpace == 0 || appSpace == 0) return false;
            return locateSpace(viewSpace, appSpace, time, ref loc) == XR_SUCCESS;
        }
    }
}
