// RoPlay teleop page: streams the headset's controller poses (WebXR) to roplay/teleop/webxr.py over a WebSocket.
// Message format and button meaning: the module doc of webxr.py. Poses are sent raw, in WebXR's own frame
// ([x, y, z, qx, qy, qz, qw] in the "local-floor" reference space); the server converts.
// Desk mode sends the same messages from the mouse and keyboard (no headset: for trying the chain).
'use strict';

const PING_MS = 1000;        // how often the round trip to the server is measured
const RECONNECT_MS = 1000;
const DESK_HZ = 60;          // desk mode's message rate (a headset sends one per display frame, 72-90 Hz)
const DESK_M_PER_PX = 0.001; // desk mode: hand travel per pixel dragged
const DESK_M_PER_WHEEL = 0.0005;
const PRESS_MS = 150;        // desk mode: how long a clicked button reads as pressed
const PANEL = {z: -1.2, y: 1.25, w: 0.8, h: 0.6};  // the status panel in the headset: metres, in front of where the session started
const PANEL_PX = {w: 640, h: 480};
const HAPTIC = {strength: 0.6, ms: 80};  // a short buzz when the arm is held (stale stream, a refusal)

const $ = (id) => document.getElementById(id);
let ws = null, seq = 0, rttMs = null, status = {}, viewBitmap = null, panelDirty = true;

// --- the socket ---------------------------------------------------------------------------------------------------
function connect() {
  ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
  ws.binaryType = 'blob';
  ws.onopen = () => { ws.send(JSON.stringify({type: 'hello', agent: navigator.userAgent})); showStatus(); };
  ws.onclose = () => { showStatus(); setTimeout(connect, RECONNECT_MS); };
  ws.onmessage = (ev) => {
    if (typeof ev.data !== 'string') { onView(ev.data); return; }
    const m = JSON.parse(ev.data);
    if (m.type === 'pong') rttMs = performance.now() - m.t;
    else if (m.type === 'status') { onStatus(m); }
  };
}
setInterval(() => { if (ws && ws.readyState === 1) ws.send(JSON.stringify({type: 'ping', t: performance.now()})); }, PING_MS);

function send(head, controllers) {
  if (!ws || ws.readyState !== 1) return;
  ws.send(JSON.stringify({type: 'pose', seq: ++seq, head, controllers, rtt_ms: rttMs}));
}

function onStatus(m) {
  const wasHeld = !!status.held;
  status = m;
  if (m.held && !wasHeld) buzz();
  showStatus();
}

function statusLines() {
  if (!ws || ws.readyState !== 1) return ['not connected to the teleop server'];
  const s = status;
  if (s.state === undefined) return ['connected; waiting for the session'];
  const lines = [`${s.state.toUpperCase()}   layout ${s.layout}   episodes ${s.episodes} (${s.ok} ok)`];
  if (s.state === 'recording') lines.push(`recording ${s.recorded_s} s`);
  if (s.state === 'verdict') lines.push('stopped: X = ok, Y = not ok');
  lines.push(s.held ? `HELD: ${s.held} - release the grip` : (s.engaged ? 'following your hand' : 'hold the grip to move the arm'));
  lines.push(`speed ${s.speed_rad_s} / cap ${s.cap_rad_s} rad/s` + (rttMs === null ? '' : `   link ${rttMs.toFixed(0)} ms`));
  return lines;
}

function showStatus() { $('status').textContent = statusLines().join('\n'); panelDirty = true; }

async function onView(blob) {
  const img = $('view');
  if (img.dataset.url) URL.revokeObjectURL(img.dataset.url);
  img.dataset.url = URL.createObjectURL(blob);
  img.src = img.dataset.url;
  try { viewBitmap = await createImageBitmap(blob); panelDirty = true; } catch (e) { /* a broken frame: keep the last */ }
}

// --- the headset (WebXR) ------------------------------------------------------------------------------------------
let xrSession = null, xrRef = null, gl = null, panel = null, xrMode = null;

async function findMode() {
  if (!window.isSecureContext) { $('note').textContent = 'This page is not in a secure context: WebXR needs https (or http://localhost). See the run sheet.'; return; }
  if (!navigator.xr) { $('note').textContent = 'No WebXR in this browser. Desk mode works.'; return; }
  for (const mode of ['immersive-ar', 'immersive-vr']) {  // passthrough first: the operator sees the room (and the robot)
    if (await navigator.xr.isSessionSupported(mode).catch(() => false)) { xrMode = mode; break; }
  }
  if (xrMode) { $('enter').disabled = false; $('enter').textContent = `Enter (${xrMode === 'immersive-ar' ? 'passthrough' : 'VR'})`; }
  else $('note').textContent = 'WebXR is here but no immersive session is supported on this device. Desk mode works.';
}

function pose7(t) {
  const p = t.position, q = t.orientation;
  return [p.x, p.y, p.z, q.x, q.y, q.z, q.w];
}

async function enterXR() {
  const canvas = document.createElement('canvas');
  gl = canvas.getContext('webgl', {xrCompatible: true, alpha: true});
  xrSession = await navigator.xr.requestSession(xrMode, {requiredFeatures: ['local-floor']});
  await gl.makeXRCompatible();
  xrSession.updateRenderState({baseLayer: new XRWebGLLayer(xrSession, gl)});
  xrRef = await xrSession.requestReferenceSpace('local-floor');
  panel = makePanel(gl);
  xrSession.addEventListener('end', () => { xrSession = null; $('enter').disabled = false; });
  $('enter').disabled = true;
  xrSession.requestAnimationFrame(onXRFrame);
}

function onXRFrame(time, frame) {
  const session = frame.session;
  session.requestAnimationFrame(onXRFrame);
  const viewer = frame.getViewerPose(xrRef);
  const controllers = {};
  for (const src of session.inputSources) {
    if (!src.gripSpace || !src.gamepad || (src.handedness !== 'left' && src.handedness !== 'right')) continue;
    const p = frame.getPose(src.gripSpace, xrRef);
    if (!p) continue;  // not tracked this frame: the hand is left out (the server treats it as released)
    controllers[src.handedness] = {pose: pose7(p.transform), buttons: src.gamepad.buttons.map((b) => [b.pressed ? 1 : 0, b.value])};
  }
  send(viewer ? pose7(viewer.transform) : null, controllers);
  const layer = session.renderState.baseLayer;
  gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
  gl.clearColor(0, 0, 0, xrMode === 'immersive-ar' ? 0 : 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (!viewer) return;
  updatePanel();
  for (const view of viewer.views) {
    const vp = layer.getViewport(view);
    gl.viewport(vp.x, vp.y, vp.width, vp.height);
    drawPanel(mul4(view.projectionMatrix, view.transform.inverse.matrix));
  }
}

function buzz() {
  if (!xrSession) return;
  for (const src of xrSession.inputSources) {
    const h = src.gamepad && src.gamepad.hapticActuators && src.gamepad.hapticActuators[0];
    if (h && h.pulse) h.pulse(HAPTIC.strength, HAPTIC.ms);
  }
}

// --- the panel in the headset: the scene picture + the status lines, one textured quad ----------------------------
function mul4(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    o[c * 4 + r] = s;
  }
  return o;
}

function makePanel(gl) {
  const vs = 'attribute vec3 p; attribute vec2 t; uniform mat4 m; varying vec2 uv; void main(){ uv = t; gl_Position = m * vec4(p, 1.0); }';
  const fs = 'precision mediump float; varying vec2 uv; uniform sampler2D s; void main(){ gl_FragColor = texture2D(s, uv); }';
  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src); gl.compileShader(sh); gl.attachShader(prog, sh);
  }
  gl.linkProgram(prog);
  const x = PANEL.w / 2, y0 = PANEL.y - PANEL.h / 2, y1 = PANEL.y + PANEL.h / 2, z = PANEL.z;
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-x, y0, z, 0, 1,  x, y0, z, 1, 1,  -x, y1, z, 0, 0,  x, y1, z, 1, 0]), gl.STATIC_DRAW);
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  const cv = document.createElement('canvas');
  cv.width = PANEL_PX.w; cv.height = PANEL_PX.h;
  return {prog, buf, tex, cv, ctx: cv.getContext('2d')};
}

function updatePanel() {
  if (!panelDirty) return;
  panelDirty = false;
  const c = panel.ctx, W = PANEL_PX.w, H = PANEL_PX.h;
  c.fillStyle = '#14161a'; c.fillRect(0, 0, W, H);
  const textH = 150;
  if (viewBitmap) c.drawImage(viewBitmap, 0, 0, W, H - textH);
  c.fillStyle = status.held ? '#ffb454' : '#e8e8e8';
  c.font = '26px sans-serif';
  statusLines().forEach((line, i) => c.fillText(line, 12, H - textH + 32 + i * 32));
  gl.bindTexture(gl.TEXTURE_2D, panel.tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, panel.cv);
}

function drawPanel(m) {
  gl.useProgram(panel.prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, panel.buf);
  const p = gl.getAttribLocation(panel.prog, 'p'), t = gl.getAttribLocation(panel.prog, 't');
  gl.enableVertexAttribArray(p); gl.vertexAttribPointer(p, 3, gl.FLOAT, false, 20, 0);
  gl.enableVertexAttribArray(t); gl.vertexAttribPointer(t, 2, gl.FLOAT, false, 20, 12);
  gl.uniformMatrix4fv(gl.getUniformLocation(panel.prog, 'm'), false, m);
  gl.bindTexture(gl.TEXTURE_2D, panel.tex);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

// --- desk mode: the same messages from the mouse and keyboard -------------------------------------------------------
const desk = {on: false, pos: [0.2, 1.0, -0.35], clutch: false, trigger: false, drag: null, pressed: {}};
const DESK_BUTTONS = {start: ['right', 4], stop: ['right', 5], ok: ['left', 4], not_ok: ['left', 5], next_layout: ['left', 3]};

function deskButtons(hand) {
  const b = [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]];
  if (hand === 'right') { b[0] = [desk.trigger ? 1 : 0, desk.trigger ? 1 : 0]; b[1] = [desk.clutch ? 1 : 0, desk.clutch ? 1 : 0]; }
  for (const [name, [h, i]] of Object.entries(DESK_BUTTONS)) if (h === hand && desk.pressed[name]) b[i] = [1, 1];
  return b;
}

function startDesk() {
  if (desk.on) return;
  desk.on = true;
  $('deskui').hidden = false;
  const pad = $('pad');
  pad.addEventListener('pointerdown', (e) => { desk.drag = [e.clientX, e.clientY]; pad.setPointerCapture(e.pointerId); });
  pad.addEventListener('pointerup', () => { desk.drag = null; });
  pad.addEventListener('pointermove', (e) => {
    if (!desk.drag) return;
    desk.pos[0] += (e.clientX - desk.drag[0]) * DESK_M_PER_PX;   // right
    desk.pos[2] += (e.clientY - desk.drag[1]) * DESK_M_PER_PX;   // dragging up = away from you (WebXR -z)
    desk.drag = [e.clientX, e.clientY];
  });
  pad.addEventListener('wheel', (e) => { desk.pos[1] -= e.deltaY * DESK_M_PER_WHEEL; e.preventDefault(); }, {passive: false});
  window.addEventListener('keydown', (e) => { if (e.code === 'Space') { desk.clutch = true; e.preventDefault(); } if (e.code === 'KeyG') desk.trigger = true; });
  window.addEventListener('keyup', (e) => { if (e.code === 'Space') desk.clutch = false; if (e.code === 'KeyG') desk.trigger = false; });
  for (const btn of document.querySelectorAll('[data-sig]')) {
    btn.addEventListener('click', () => { const n = btn.dataset.sig; desk.pressed[n] = true; setTimeout(() => { desk.pressed[n] = false; }, PRESS_MS); });
  }
  setInterval(() => {
    send([0, 1.6, 0, 0, 0, 0, 1], {
      right: {pose: [...desk.pos, 0, 0, 0, 1], buttons: deskButtons('right')},
      left: {pose: [-0.2, 1.0, -0.35, 0, 0, 0, 1], buttons: deskButtons('left')},
    });
  }, 1000 / DESK_HZ);
}

$('enter').addEventListener('click', () => enterXR().catch((e) => { $('note').textContent = 'Could not start the headset session: ' + e; }));
$('desk').addEventListener('click', startDesk);
connect();
findMode();
