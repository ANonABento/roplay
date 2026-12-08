"""Resolve a twin model and its collision semantics from the robot configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile

if TYPE_CHECKING:
    from roplay.sim.scene import Scene


BodyRole = Literal["left", "right", "shoulder", "trunk"]


@dataclass(frozen=True)
class CollisionGeometry:
    roles: Mapping[str, BodyRole]
    tools: frozenset[str]
    contact_surfaces: frozenset[str]
    keepout_bodies: frozenset[str]

    def validate(self, model: mujoco.MjModel, base_frame: str) -> None:
        """Every colliding body in the robot subtree needs a declared role."""
        if set(self.roles.values()) - {"left", "right", "shoulder", "trunk"}:
            raise ValueError("unknown robot collision role")
        if not self.contact_surfaces <= self.tools <= self.roles.keys():
            raise ValueError("contact surfaces must belong to a declared tool")
        if not self.keepout_bodies <= self.roles.keys():
            raise ValueError("keepout bodies must have declared robot roles")
        names = {model.body(i).name for i in range(model.nbody)}
        missing = self.roles.keys() - names
        if missing:
            raise ValueError(f"collision geometry refers to absent bodies: {sorted(missing)}")
        root = model.body(base_frame).id
        subtree = {root}
        for i in range(root + 1, model.nbody):
            if int(model.body_parentid[i]) in subtree:
                subtree.add(i)
        colliding = {model.body(int(model.geom_bodyid[i])).name for i in range(model.ngeom)
                     if int(model.geom_bodyid[i]) in subtree and (model.geom_contype[i] or model.geom_conaffinity[i])}
        if not self.roles.keys() <= {model.body(i).name for i in subtree}:
            raise ValueError("robot collision roles refer to bodies outside the robot subtree")
        undeclared = colliding - self.roles.keys()
        if undeclared:
            raise ValueError(f"robot collision bodies missing roles: {sorted(undeclared)}")


class TwinModelProvider(Protocol):
    def load_twin(self, profile: EmbodimentProfile) -> mujoco.MjSpec: ...

    def add_grip_pairs(self, spec: mujoco.MjSpec, items: dict[str, float]) -> int: ...

    def initial_controls(self, model: mujoco.MjModel, profile: EmbodimentProfile,
                         scene: Scene, overrides: dict[str, float] | None = None) -> np.ndarray: ...

    def collision_geometry(self, model: mujoco.MjModel, base_frame: str) -> CollisionGeometry: ...


def provider(profile: EmbodimentProfile) -> TwinModelProvider:
    """Choose the model provider. An unsupported profile cannot silently use the G2 model."""
    if profile.robot_model == "agibot_g2" and profile.embodiment_id == "agibot_g2_omnipicker":
        from roplay.sim import g2_model

        return g2_model
    if profile.robot_model == "roplay_bench_arm":
        from roplay.sim import bench_arm_model

        return bench_arm_model
    raise ValueError(f"no twin model provider for {profile.embodiment_id} ({profile.robot_model})")
