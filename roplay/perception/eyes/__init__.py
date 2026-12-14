"""The robot's eyes (A2): what the space is like (scene layer, geometry only) and what is in it
(object layer, geometry + semantics). Design: docs/vision_plan.md."""

from roplay.perception.eyes.scene import (  # noqa: F401
    HeadFrames,
    RaisedRegion,
    SceneMap,
    SceneView,
    SupportSurface,
    VoxelMap,
    build_scene,
    load_head_frames,
)
