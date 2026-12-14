/* A depth image as points, unprojected on the GPU: each pixel's undistorted ray (geom.rays, once per grid) times its
   depth, placed by the camera's pose; coloured by height, by the colour image (the head depth is registered to it:
   same pixel), or by item -- the look's label image, either on the same grid (the look's own depth) or by projecting
   each point into the look's camera (the live depth after the head or the items moved a little). The Thor sends only
   the depth's bytes. */
import * as THREE from 'three'
import { rays } from './geom'

const VERT = /* glsl */`
attribute vec2 ray; attribute vec2 puv; attribute float z;
uniform float size, maxZ, mode, floorOff, sameGrid, focus, hasLabels, hasColor, k3, dim;
uniform sampler2D colorTex, labelTex, palette;
uniform mat4 camPose, lookInv; uniform vec4 lookK, lookLens; uniform vec2 lookSize;
varying vec4 vCol;
vec3 turbo(float x) {
  x = clamp(x, 0.0, 1.0);
  return clamp(vec3(
    0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943)))),
    0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604)))),
    0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))), 0.0, 1.0);
}
void main() {
  if (z <= 0.0 || z > maxZ) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vCol = vec4(0.0); return; }
  vec4 pc = vec4(ray * z, z, 1.0);
  vec4 bp = camPose * pc;  // base_link
  gl_Position = projectionMatrix * modelViewMatrix * pc;
  gl_PointSize = size;
  vec3 c = turbo((bp.z + floorOff) / 1.6);
  float a = 1.0;
  if (mode > 0.5 && mode < 1.5 && hasColor > 0.5) c = texture2D(colorTex, puv).rgb;
  if (mode > 1.5) {
    float lab = 0.0;
    if (hasLabels > 0.5) {
      vec2 luv = puv;
      if (sameGrid < 0.5) {
        vec4 lc = lookInv * bp;
        luv = vec2(-1.0);
        if (lc.z > 0.05) {
          vec2 p = lc.xy / lc.z; float r2 = dot(p, p);
          float rad = 1.0 + r2 * (lookLens.x + r2 * (lookLens.y + r2 * k3));
          vec2 d = vec2(p.x * rad + 2.0 * lookLens.z * p.x * p.y + lookLens.w * (r2 + 2.0 * p.x * p.x),
                        p.y * rad + lookLens.z * (r2 + 2.0 * p.y * p.y) + 2.0 * lookLens.w * p.x * p.y);
          luv = (vec2(lookK.x * d.x + lookK.z, lookK.y * d.y + lookK.w) + 0.5) / lookSize;
        }
      }
      if (luv.x >= 0.0 && luv.x <= 1.0 && luv.y >= 0.0 && luv.y <= 1.0) lab = floor(texture2D(labelTex, luv).r * 255.0 + 0.5);
    }
    if (lab > 0.5) c = texture2D(palette, vec2((lab + 0.5) / 256.0, 0.5)).rgb;
    else { c = vec3(0.30, 0.33, 0.38); a = 0.55; }
    if (focus > 0.5) {
      if (abs(lab - focus) < 0.5) { a = 1.0; gl_PointSize = size * 1.8; }
      else { c *= 0.4; a = 0.22; }
    }
  }
  vCol = vec4(c * dim, a);
}`
const FRAG = /* glsl */`
varying vec4 vCol;
void main() { if (vCol.a < 0.01) discard; gl_FragColor = vCol; }`

export type ColourMode = 'height' | 'rgb' | 'items'
const MODE: Record<ColourMode, number> = { height: 0, rgb: 1, items: 2 }

export class DepthCloud {
  readonly points: THREE.Points
  readonly geo = new THREE.BufferGeometry()
  readonly mat: THREE.ShaderMaterial
  private grid = ''
  private z: Float32Array | null = null
  private blank = new THREE.DataTexture(new Uint8Array(4), 1, 1)

  constructor(size = 2.0) {
    this.mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: true,
      uniforms: {
        size: { value: size * Math.min(devicePixelRatio || 1, 2) }, maxZ: { value: 3.0 }, mode: { value: 0 }, floorOff: { value: 0.040822 },
        sameGrid: { value: 1 }, focus: { value: 0 }, hasLabels: { value: 0 }, hasColor: { value: 0 }, k3: { value: 0 }, dim: { value: 1 },
        colorTex: { value: this.blank }, labelTex: { value: this.blank }, palette: { value: this.blank },
        camPose: { value: new THREE.Matrix4() }, lookInv: { value: new THREE.Matrix4() },
        lookK: { value: new THREE.Vector4(1, 1, 0, 0) }, lookLens: { value: new THREE.Vector4() }, lookSize: { value: new THREE.Vector2(1, 1) },
      },
    })
    this.points = new THREE.Points(this.geo, this.mat)
    this.points.matrixAutoUpdate = false
    this.points.frustumCulled = false
  }

  /** The pixel grid (w x h, intrinsics for it, lens): the rays are made once per grid. */
  setGrid(w: number, h: number, K: number[], lens: number[] | null | undefined) {
    const key = [w, h, ...K, ...(lens || [])].join(',')
    if (key === this.grid) return
    this.grid = key
    const puv = new Float32Array(w * h * 2)
    for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) { const i = (v * w + u) * 2; puv[i] = (u + 0.5) / w; puv[i + 1] = (v + 0.5) / h }
    this.z = new Float32Array(w * h)
    this.geo.setAttribute('ray', new THREE.BufferAttribute(rays(w, h, K, lens), 2))
    this.geo.setAttribute('puv', new THREE.BufferAttribute(puv, 2))
    this.geo.setAttribute('z', new THREE.BufferAttribute(this.z, 1).setUsage(THREE.DynamicDrawUsage))
    this.geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(w * h * 3), 3))  // (three wants one; unused)
    this.geo.setDrawRange(0, w * h)
  }
  /** New depth values (the image's units, scale to m). */
  setDepth(d: Uint16Array, scale = 0.001) {
    const z = this.z
    if (!z || z.length !== d.length) return
    for (let i = 0; i < d.length; i++) z[i] = d[i] * scale
    ;(this.geo.getAttribute('z') as THREE.BufferAttribute).needsUpdate = true
  }
  /** The depth camera's optical frame -> base_link. */
  setPose(m: THREE.Matrix4) { this.points.matrix.copy(m); this.points.matrixWorldNeedsUpdate = true; (this.mat.uniforms.camPose.value as THREE.Matrix4).copy(m) }
  setMode(m: ColourMode) { this.mat.uniforms.mode.value = MODE[m] }
  setColor(tex: THREE.Texture | null) { this.mat.uniforms.colorTex.value = tex || this.blank; this.mat.uniforms.hasColor.value = tex ? 1 : 0 }
  /** The look's labels: on this cloud's own grid (sameGrid), or seen from the look's camera (lookPose: optical -> base). */
  setLabels(tex: THREE.Texture | null, palette: THREE.Texture | null, look?: { pose: THREE.Matrix4; K: number[]; lens: number[] | null; size: [number, number] } | null) {
    const U = this.mat.uniforms
    U.labelTex.value = tex || this.blank; U.palette.value = palette || this.blank; U.hasLabels.value = tex ? 1 : 0
    U.sameGrid.value = look ? 0 : 1
    if (look) {
      ;(U.lookInv.value as THREE.Matrix4).copy(look.pose).invert()
      U.lookK.value.set(look.K[0], look.K[1], look.K[2], look.K[3])
      const L = [...(look.lens || []), 0, 0, 0, 0, 0]
      U.lookLens.value.set(L[0], L[1], L[2], L[3]); U.k3.value = L[4]
      U.lookSize.value.set(look.size[0], look.size[1])
    }
  }
  setFocus(label: number) { this.mat.uniforms.focus.value = label }
  setDim(x: number) { this.mat.uniforms.dim.value = x }
  dispose() { this.geo.dispose(); this.mat.dispose() }
}

export function labelTexture(data: Uint8Array, w: number, h: number): THREE.DataTexture {
  const t = new THREE.DataTexture(data, w, h, THREE.RedFormat, THREE.UnsignedByteType)
  t.magFilter = t.minFilter = THREE.NearestFilter; t.unpackAlignment = 1; t.needsUpdate = true
  return t
}
export function paletteTexture(rgba: Uint8Array): THREE.DataTexture {
  const t = new THREE.DataTexture(rgba, 256, 1, THREE.RGBAFormat, THREE.UnsignedByteType)
  t.magFilter = t.minFilter = THREE.NearestFilter; t.needsUpdate = true
  return t
}
