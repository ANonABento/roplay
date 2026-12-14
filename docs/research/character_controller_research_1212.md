# Character controller for gestures: what games and social robots do (12-12)

Question: how should the G2 play gestures so they are fast, can be held, can be interrupted and can be layered? It has 2x7-DoF arms, a 3-DoF head and a 5-DoF waist, with joint-position streaming at 100 Hz.

Today's problems: each gesture is a fixed recorded clip (nod 8 s, wave 11 s). The next reply waits for it, speech freezes the arm mid-pose, and clips can't be held or layered.

Note on sources: Furhat and Engineered Arts publish little about their runtime internals. Where a claim could not be checked against a page, it is marked "(unverified)".

## 1. Game animation systems

- **State machines and blend trees.** Each state is a clip or a blend of clips. Transitions have conditions and a blend time. Blend trees mix clips by a parameter, such as walk vs run by speed. This solves "which clip now, and how to get there" in one place. Sources: [Unity Animator layers](https://docs.unity3d.com/Manual/AnimationLayers.html), [Unreal blend nodes](https://dev.epicgames.com/documentation/en-us/unreal-engine/animation-blueprint-blend-nodes-in-unreal-engine).
- **Montages with sections.** One asset is cut into named sections (Enter / Loop / Exit). A section can loop back to itself until code calls `JumpToSection` or sets the next section. This is the standard "hold until event" tool: a reload or an emote loops its middle section until the game says stop. Sources: [Unreal montage docs](https://dev.epicgames.com/documentation/unreal-engine/animation-montage-in-unreal-engine), [Montage_JumpToSection](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/Engine/UAnimInstance/Montage_JumpToSection). One known gotcha: jumps between sections don't blend, so the section edges must line up pose-wise ([forum](https://forums.unrealengine.com/t/blend-anim-montage-sections/332654)).
- **Layers, masks and additive animation.** A layer plays on top of the base layer. An avatar or bone mask limits it to some joints, such as "upper body" or "head". Override layers replace those joints. Additive layers add a delta (clip minus its reference pose), so a nod can sit on any underlying head pose. This solves "wave while walking" and "nod while thinking". Sources: [Unity Avatar Mask](https://docs.unity3d.com/Manual/class-AvatarMask.html), [PlayCanvas layer masks and blending](https://blog.playcanvas.com/anim-layer-masks-and-blending).
- **Inertialization vs crossfade.** A crossfade evaluates both clips for the whole blend and mixes them. Inertialization switches to the new clip at once and decays the old pose offset, and its velocity, to zero over a short time. It is cheaper, reacts on the same frame and keeps motion continuous when interrupted. "Dead blending" goes one step further: it needs only the current pose and velocity, extrapolates them, and fades into the target. That makes it ideal when the source is "wherever the arm happens to be". Sources: Bollo, [Inertialization, GDC 2018 (Gears of War)](https://www.gdcvault.com/play/1025165/Inertialization), [Unreal Inertialization node](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/Engine/FAnimNode_Inertialization), [Holden, Dead Blending](https://theorangeduck.com/page/dead-blending).
- **Motion matching.** Each frame, the system searches a large motion database for the frame that best matches the current pose, velocity and desired future. There are no hand-built transitions. It needs a lot of mocap data, and it mainly suits locomotion. Source: Clavet, [Motion Matching, GDC 2016](https://www.gdcvault.com/play/1023280/Motion-Matching-and-The-Road). Too much for gestures now. It is worth revisiting once we have many gesture recordings or teleop clips.
- **Procedural idle.** Breathing (a slow sine on the torso), low-amplitude Perlin or 1/f noise sway, occasional weight shifts and gaze shifts. These run as an always-on additive layer, so the character never looks frozen. Disney's robot keeps a looping background layer for exactly this (see section 2).
- **Interruptible / cancel windows.** Notify ranges mark where a clip may be cancelled, for example after the stroke. Before that point a new request is queued. After it, the new request starts at once with an inertial blend.
- **Root-motion analogue.** In games, the clip moves the character and the controller decides whether to apply that motion. The robot analogue is a clip that commands the waist or torso and so shifts arm reach and balance. Gate that channel, or apply it relative to the current pose, rather than playing absolute values.
- **Notifies and sync markers.** Notifies are events at clip times, such as "stroke", "loop_start" or "can_cancel", that code listens to. Sync markers line up different clips by phase, not time, such as foot-down in a walk and a run. Source: [Unreal sync groups](https://dev.epicgames.com/documentation/en-us/unreal-engine/animation-sync-groups-in-unreal-engine). For us, the markers would line a gesture's stroke up with a spoken word.

## 2. Speech-driven gesture timing

- **BEAT, BML and SmartBody.** BEAT (Cassell et al., SIGGRAPH 2001) picked gestures from text and timed them to the words. BML gives every gesture sync points: **start, ready, stroke_start, stroke, stroke_end, relax, end**. Ready-to-relax is the "gesture phrase". The time from stroke_end to relax is a **hold**, which the realizer stretches when speech needs more time. SmartBody time-warps each phase on its own when given 3+ sync points, and can chain gestures (`b:start = a:relax`). Sources: [SmartBody BML timing](https://smartbody.ict.usc.edu/HTML/documentation/SB/Timing-BML-Commands_8552820.html), [SmartBody gesture (hold)](https://smartbody.ict.usc.edu/HTML/documentation/SB/Gesture_8552841.html), [Kipp et al. 2010, EMBR realizer](https://www.dfki.de/fileadmin/user_upload/import/5213_kipp_etal2010.pdf). **This is the phase model we want.**
- **NAO/Pepper ALAnimatedSpeech.** Tags in the TTS string: `^start(anim)` starts an animation without blocking speech, `^wait(anim)` pauses speech until it ends, `^run` pauses, plays and resumes, `^stop` cancels. `^startTag(hello)` picks a random clip from a tag group. With no tags, "contextual" mode adds body-language idle while the robot speaks. Lesson: speech and gesture run on parallel tracks, and blocking is opt-in per tag, never the default. Sources: [ALAnimatedSpeech](https://fileadmin.cs.lth.se/robot/nao/doc/naoqi/audio/alanimatedspeech.html), [API](https://fileadmin.cs.lth.se/robot/nao/doc/naoqi/audio/alanimatedspeech-api.html).
- **Furhat.** Gestures are keyframed parameter tracks with frames. They can be played async, and a "persist" option holds the end pose instead of returning (unverified; [docs](https://docs.furhat.io/gestures/) blocked automated fetch). Gaze and attention run as a separate always-on behaviour.
- **Engineered Arts Ameca / Tritium.** Their public docs recommend pose-to-pose animation with layered passes of detail, and keep gaze as a separate live control ([animation principles](https://docs.engineeredarts.co.uk/guide/reference/software/animation_principles), [eye module](https://docs.engineeredarts.co.uk/guide/reference/hardware/eye_module_v4), [Ameca](https://docs.engineeredarts.co.uk/user/ameca)). The runtime mixing of sequences with live look-at and idle is visible in demos, but its internals are not public (unverified).
- **Disney "Design and Control of a Bipedal Robotic Character"** (Grandia et al., [arXiv 2501.05204](https://arxiv.org/abs/2501.05204), RSS 2024 / BD-X). This is the clearest published robot design. The runtime animation engine has three parts:
  1. An **always-on looping background layer**: blinks and antenna motion.
  2. **Operator-triggered clips blended on top**, with linear weight ramps at clip start and end. Body ramps are slower than "show function" ramps (eyes, lights).
  3. **Joystick additive offsets** on head and torso.

  Episodic motions such as a dance run to the end with no further input. Safety comes from a dedicated "motion stop" that freezes setpoints with high gains after 0.5 s, plus a "cancel all animations" button and a "re-enable background" button. Lesson: background layer + triggered layer + live additive layer, with different blend speeds per body part.
- **Co-speech gesture from audio.** Gesticulator (2020) and EMAGE (CVPR 2024, [arXiv 2401.00374](https://arxiv.org/abs/2401.00374)) are offline and need whole utterances. Newer streaming models are fast:
  - [Accelerated Rolling Diffusion](https://arxiv.org/abs/2503.10488): up to 120 FPS.
  - [GestureLSM](https://arxiv.org/abs/2501.18898): real time.
  - [RoboGesture](https://arxiv.org/abs/2608.28693), for humanoids: about 0.25 s inference on the first chunk, about 120 FPS streaming, a 5.6 ms/frame MPC safety filter. It reports that ASR+LLM+TTS, not the gesture model, dominate latency.

  They output human skeletons and still need retargeting plus a safety filter. Worth a later "beat gesture" layer, not the core.

## 3. Robot-specific constraints when layering

- **Self-collision.** Masks that are separate in joint space aren't separate in Cartesian space. A head nod is safe, but a waist lean under an arm clip moves the hand, and two arm clips can cross in front of the chest. Check the **final blended pose** against a collision model, not each clip. Two cheap rules: forbid some layer pairs (only one layer may own the waist), and run a fast capsule check on the composed pose before sending it.
- **Velocity and acceleration limits.** Blending and inertializing can ask for steps the motors can't follow. Put a per-joint limiter after composition (clamp velocity and acceleration, and ideally jerk, as in Ruckig-style online trajectory generation). Then every transition, including an emergency exit, is feasible by construction. Our vendor envelope (about 4 rad/s, about 22 rad/s² on the arms) is the natural cap. MoveIt Servo does the same thing at the end of its pipeline: it scales speed down near collisions and singularities, can halt within the worst-case stopping distance using acceleration limits, and offers an acceleration-limited smoothing plugin ([Servo tutorial](https://moveit.picknik.ai/main/doc/examples/realtime_servo/realtime_servo_tutorial.html), [changelog](https://docs.ros.org/en/latest/changelogs/moveit_servo/changelog.html)).
- **Interruption: freeze vs safe pose.** Disney freezes the setpoints (motion stop) for safety, and has a separate "return to default", only from stop or startup. Games almost never freeze. They exit through a short blend to idle. For a social robot:
  - a hard stop is a decelerate-to-hold (limited deceleration, not an instant freeze, which jerks);
  - a social interruption is a short exit: jump to the clip's "out" phase, or inertialize to the rest/idle pose over about 0.3-0.6 s.

## 4. Recommended minimal architecture for G2

A single 100 Hz **mixer loop** on the Thor owns all gesture joints. Each tick it does steps 1-3 below, then a limiter, then sends the result.

**Clip format (simple now).** A JSON/NPZ file with joint tracks per body-part group plus phase markers:

```
name, groups: [head] | [l_arm, r_arm, torso] ...
markers: start, ready, stroke, hold_start, hold_end, relax, end
hold: {mode: loop|freeze|noise, loop_range: [t0,t1]}
cancel_after: stroke     # before: queue; after: interruptible
additive: true|false     # nod = additive on head; wave = override on r_arm
```

Phases are **in** (start→ready), **stroke**, **hold** (looped or frozen until released), and **out** (relax→end). Re-author the existing clips by cutting them at these markers and time-compressing the in and out phases. Most of the 8-11 s is lead-in and lead-out. Assume `nod` ≈ 1 s and `wave` ≈ 2-3 s plus an optional hold.

**Layers and masks (simple now).** There are four channels: `torso`, `head`, `l_arm`, `r_arm`. The layers, from bottom to top, are:
1. Idle (procedural).
2. Base gesture (override; it claims some channels).
3. Additive accents (nod or head shake on `head`).
4. Live look-at (additive head yaw/pitch).

Per-layer weights ramp in and out at different speeds: head is fast, arms medium, torso slow, as in Disney. Rules: one override owner per channel, and `torso` changes only from the base layer.

**Transitions (simple now).** Use **dead blending** on every switch. Take the current commanded pose and velocity, decay the offset with a critically damped spring over about 0.2-0.4 s, and play the target underneath. It never waits for a clip to end and needs no second clip evaluation. After the mix, a **per-joint velocity/acceleration limiter** at the vendor envelope keeps any request feasible. Later: jerk limiting and a capsule self-collision check on the composed pose.

**Hold-until-event (simple now).** The brain sends `play(gesture, hold=until:<event>)`. The hold phase loops or freezes, with small noise so it reads as alive. It is released by events from the speech and brain state machine: `tts_end`, `next_response_ready`, `user_started_speaking` or `thinking_done`. Example: `thinking` holds while the LLM runs and releases on `next_response_ready`, then the reply's gesture inertializes in. **The tool call returns as soon as the gesture is queued.** Speech never waits for a gesture, which is NAO's lesson: blocking is opt-in.

**Idle layer (simple now).** Torso breathing (about 0.2-0.3 Hz, a few mrad), low-frequency noise sway on the head and waist, and rare small arm settles. Fade it out on the channels a gesture claims.

**Interruption policy (simple now).**
- **Stop word / dead-man:** decelerate all channels to zero velocity within limits (about 0.2 s), then hold. This is not a raw freeze.
- **Other user speech:** if the stroke is already done, jump to **out** (short exit). If it is in in/stroke, finish the stroke only when that takes under about 0.5 s, else exit. Then go to a listening pose: idle plus look-at the speaker.
- **New gesture request:** before `cancel_after`, queue it. After, dead-blend into it.

**Later.**
- Stroke-to-word sync: TTS word timestamps → align markers, BML-style time-warp.
- A streaming co-speech "beat" layer (RoboGesture-class model) with retargeting and a safety filter.
- Motion matching over teleop or video gesture libraries.
- Cartesian self-collision checks between arms.
- Arm look-at / pointing IK as an additive layer.
