// RoPlay addition to QuestRealityCapture (MIT).
// Turns the "RoPlay Hand Joint Logger" OpenXR feature on for Android whenever the project loads, so a
// fresh checkout builds with hand logging without a trip to Project Settings. Check it once anyway:
// Project Settings > XR Plug-in Management > OpenXR > Android tab > OpenXR Feature Groups.

using UnityEditor;
using UnityEngine;
using UnityEngine.XR.OpenXR;

namespace RoPlay.Capture.Editor
{
    [InitializeOnLoad]
    internal static class RoPlayFeatureEnabler
    {
        static RoPlayFeatureEnabler()
        {
            EditorApplication.delayCall += Enable;
        }

        [MenuItem("RoPlay/Enable hand joint logger (Android)")]
        private static void Enable()
        {
            var settings = OpenXRSettings.GetSettingsForBuildTargetGroup(BuildTargetGroup.Android);
            if (settings == null) return;
            var feature = settings.GetFeature<RoPlayHandTrackingFeature>();
            if (feature == null)
            {
                Debug.LogWarning("[RoPlay] RoPlayHandTrackingFeature not found in the Android OpenXR settings yet; " +
                                 "open Project Settings > XR Plug-in Management > OpenXR once so Unity registers it.");
                return;
            }
            if (!feature.enabled)
            {
                feature.enabled = true;
                EditorUtility.SetDirty(settings);
                AssetDatabase.SaveAssets();
                Debug.Log("[RoPlay] enabled the RoPlay Hand Joint Logger OpenXR feature for Android");
            }
        }
    }
}
