/* Stained image and vessel traces of one stack: z projections of any slice range, and a 3D view. No dependencies.
   v = vesselViewer(element, {name, shape:[z,y,x], zscale, layers:[{name, color, lines, on, width}], image})
   A line is a flat list of integers: x, y, z, then steps dx, dy, dz, ...
   image: {width, height, slices:[base64 WebP, ...]}, one gray picture per slice; it may be smaller than the stack.
   v.show(data) changes the stack, v.image(image) adds the stain later, v.set({mode, panels, from, to, zoom, yaw, tilt}) changes the view. */
function vesselViewer(root, data) {
  const make = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
  const label = (e, t) => { e.setAttribute('aria-label', t); e.title = t; return e; };
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const S = {mode: '2d', panels: 'both', proj: 'max', bright: 1, even: false, yaw: .6, tilt: 1, zoom: 1, ox: 0, oy: 0};
  const RANGE = {'2d': [1, 20], '3d': [1, Infinity]};        // each view keeps its own slice range
  let d = null, vol = null, evened = null, token = 0, wait = 0, moving = 0, cache = {}, gl = null, version = 0;

  // ---------- controls ----------
  const button = (t, tip, f) => label(make('button', {type: 'button', textContent: t, onclick: f}), tip);
  const group = (key, tip, items, after) => {
    const g = make('div', {className: 'vv-group'}); g.setAttribute('role', 'group'); g.setAttribute('aria-label', tip);
    for (const [v, t] of items) { const b = make('button', {type: 'button', textContent: t, onclick: () => { S[key] = v; if (after) after(); sync(); }}); b.dataset.v = v; g.append(b); }
    g.sync = () => { for (const b of g.children) b.setAttribute('aria-pressed', String(b.dataset.v === S[key])); };
    return g;
  };
  const home = () => { S.zoom = 1; S.ox = S.oy = 0; S.yaw = .6; S.tilt = 1; ask(); };
  const modes = group('mode', 'Kind of view', [['2d', 'Projection'], ['3d', '3D']], () => { S.zoom = 1; S.ox = S.oy = 0; });
  const panels = group('panels', 'What to show', [['both', 'Side by side'], ['stain', 'Stain'], ['over', 'Traces on stain'], ['trace', 'Traces only']]);
  const lo = label(make('input', {type: 'range', min: 1, step: 1}), 'First slice'), hi = label(make('input', {type: 'range', min: 1, step: 1}), 'Last slice');
  const nlo = label(make('input', {type: 'number', min: 1}), 'First slice, number'), nhi = label(make('input', {type: 'number', min: 1}), 'Last slice, number');
  const fill = label(make('div', {className: 'vv-fill'}), 'Drag to move the slice range'), two = make('div', {className: 'vv-two'}, make('div', {className: 'vv-track'}), fill, lo, hi);
  const total = make('span'), thick = label(make('select'), 'Number of slices projected together');
  for (const [v, t] of [['', 'Custom'], [1, '1 slice'], [5, '5 slices'], [10, '10 slices'], [20, '20 slices'], [40, '40 slices'], [1e6, 'All slices']]) thick.append(make('option', {value: v, textContent: t}));
  const proj = label(make('select', {onchange: () => { S.proj = proj.value; ask(); }}), 'How slices are combined');
  proj.append(make('option', {value: 'max', textContent: 'Brightest value'}), make('option', {value: 'mean', textContent: 'Average value'}));
  const bright = label(make('input', {type: 'range', min: -1, max: 3, step: .05, value: 0, oninput: () => { S.bright = 2 ** +bright.value; ask(); }}), 'Brightness of the stain');
  const even = make('input', {type: 'checkbox', onchange: () => { S.even = even.checked; version++; ask(); }});
  const status = make('span', {className: 'vv-status'}); status.setAttribute('role', 'status');
  const field = (t, ...k) => make('label', {className: 'vv-field'}, t, ...k);
  const projField = field('Combine by', proj);
  const bar = make('div', {className: 'vv-bar'}, modes, panels, button('−', 'Zoom out', () => scale(1 / 1.4)), button('+', 'Zoom in', () => scale(1.4)), button('Reset view', 'Reset zoom and angle', home), button('Save picture', 'Save this view as a PNG file', save));
  const slices = make('div', {className: 'vv-bar'}, make('span', {className: 'vv-field'}, 'Slices', nlo, 'to', nhi, total), button('◀', 'Previous slices', () => step(-1)), two, button('▶', 'Next slices', () => step(1)), thick);
  const tone = make('div', {className: 'vv-bar'}, projField, field('Brightness', bright), field(even, 'Brighten deep slices'), status);
  const keys = make('div', {className: 'vv-keys'}), stage = make('div', {className: 'vv-stage'});
  const panel = t => { const c = make('canvas', {tabIndex: 0}); c.setAttribute('role', 'img'); const f = make('div', {className: 'vv-panel'}, make('div', {className: 'vv-title', textContent: t}), c); f.cv = c; return f; };
  const left = panel('Stained image'), right = panel('Traces'); stage.append(left, right);
  root.classList.add('vv'); root.replaceChildren(bar, slices, tone, stage, keys);

  // ---------- slice range ----------
  function range() { const Z = d ? d.shape[0] : 1, [a, b] = RANGE[S.mode], p = clamp(Math.round(a), 1, Z); return [p, clamp(Math.round(Math.min(b, Z)), p, Z)]; }
  function setRange(a, b) { const Z = d.shape[0]; a = clamp(a || 1, 1, Z); b = clamp(b || 1, 1, Z); RANGE[S.mode] = [Math.min(a, b), Math.max(a, b)]; sync(); }
  function moveTo(a) { const [p, q] = range(), n = q - p, s = clamp(a, 1, d.shape[0] - n); setRange(s, s + n); }
  function step(k) { const [a, b] = range(); moveTo(a + k * (b - a + 1)); }
  lo.oninput = () => setRange(Math.min(+lo.value, range()[1]), range()[1]);
  hi.oninput = () => setRange(range()[0], Math.max(+hi.value, range()[0]));
  nlo.onchange = () => setRange(+nlo.value, Math.max(+nlo.value, range()[1])); nhi.onchange = () => setRange(Math.min(+nhi.value, range()[0]), +nhi.value);
  thick.onchange = () => { if (!thick.value) return; const n = Math.min(+thick.value, d.shape[0]), a = clamp(range()[0], 1, d.shape[0] - n + 1); setRange(a, a + n - 1); };
  let grab = null;
  fill.onpointerdown = e => { grab = [e.clientX, range()[0]]; fill.setPointerCapture(e.pointerId); e.preventDefault(); };
  fill.onpointermove = e => { if (grab) moveTo(Math.round(grab[1] + (e.clientX - grab[0]) / Math.max(1, two.clientWidth - 18) * (d.shape[0] - 1))); };
  fill.onpointerup = fill.onpointercancel = () => { grab = null; };

  function sync() {
    if (!d) return;
    const Z = d.shape[0], [a, b] = range(), is3 = S.mode === '3d';
    modes.sync(); panels.sync();
    for (const e of [lo, hi, nlo, nhi]) e.max = Z;
    lo.value = nlo.value = a; hi.value = nhi.value = b; total.textContent = `of ${Z}`;
    lo.style.zIndex = a > Z / 2 ? 3 : 2; hi.style.zIndex = a > Z / 2 ? 2 : 3;
    const at = v => `calc(9px + (100% - 18px) * ${(v - 1) / Math.max(1, Z - 1)})`;
    fill.style.left = at(a); fill.style.right = `calc(100% - (${at(b)}))`;
    const n = b - a + 1; thick.value = n === Z ? '1000000' : [1, 5, 10, 20, 40].includes(n) ? String(n) : '';
    projField.hidden = is3;
    left.hidden = !['both', 'stain'].includes(S.panels); right.hidden = S.panels === 'stain';
    right.firstChild.textContent = S.panels === 'trace' ? 'Traces' : 'Traces on the stained image';
    const how = is3 ? 'Drag or use the arrow keys to turn.' : 'Drag or use the arrow keys to move.';
    left.cv.setAttribute('aria-label', `Stained image, slices ${a} to ${b}. ${how}`); right.cv.setAttribute('aria-label', `Vessel traces, slices ${a} to ${b}. ${how}`);
    ask();
  }

  // ---------- stain ----------
  async function image(im) {
    const me = ++token; vol = evened = null; cache = {}; version++; ask();
    if (!im) { status.textContent = d && d.image === undefined ? '' : 'Loading the stained image…'; return; }
    const {width: w, height: h, slices: s} = im, n = w * h, out = new Uint8Array(n * s.length), c = make('canvas', {width: w, height: h}), g = c.getContext('2d', {willReadFrequently: true});
    try {
      for (let z = 0; z < s.length; z += 8) {
        status.textContent = `Loading the stained image, ${Math.round(100 * z / s.length)}%`;
        const pics = await Promise.all(s.slice(z, z + 8).map(q => { const p = new Image(); p.src = 'data:image/webp;base64,' + q; return p.decode().then(() => p); }));
        if (me !== token) return;
        pics.forEach((p, k) => { g.drawImage(p, 0, 0); const q = g.getImageData(0, 0, w, h).data, o = (z + k) * n; for (let i = 0; i < n; i++) out[o + i] = q[4 * i]; });
      }
    } catch (e) { if (me === token) status.textContent = 'The stained image could not be read by this browser.'; return; }
    vol = {w, h, z: s.length, v: out}; status.textContent = ''; version++; ask();
  }
  function source() {                                       // as recorded, or with every slice brought to a similar brightness
    if (!vol || !S.even) return vol;
    if (evened) return evened;
    const {w, h, z, v} = vol, n = w * h, o = new Uint8Array(v.length);
    for (let k = 0; k < z; k++) {
      const c = new Uint32Array(256), at = k * n; for (let i = 0; i < n; i++) c[v[at + i]]++;
      let t = 255, left = n * .004; while (t > 1 && (left -= c[t]) > 0) t--;
      const f = clamp(230 / t, 1, 8); for (let i = 0; i < n; i++) o[at + i] = Math.min(255, v[at + i] * f);
    }
    return evened = {w, h, z, v: o};
  }
  function project(a, b) {
    const key = [a, b, S.proj, S.bright, S.even, version].join(); if (cache.key === key) return cache.cv;
    const {w, h, v} = source(), n = w * h, acc = S.proj === 'max' ? new Uint8Array(n) : new Float32Array(n);
    for (let z = a - 1; z < b; z++) { const o = z * n; if (S.proj === 'max') { for (let i = 0; i < n; i++) if (v[o + i] > acc[i]) acc[i] = v[o + i]; } else for (let i = 0; i < n; i++) acc[i] += v[o + i]; }
    const f = S.bright / (S.proj === 'max' ? 1 : b - a + 1), im = new ImageData(w, h), q = im.data;
    for (let i = 0; i < n; i++) { q[4 * i] = q[4 * i + 1] = q[4 * i + 2] = acc[i] * f; q[4 * i + 3] = 255; }
    const cv = cache.cv || make('canvas'); cv.width = w; cv.height = h; cv.getContext('2d').putImageData(im, 0, 0); cache = {key, cv}; return cv;
  }

  // ---------- 3D stain: brightest value along each line of sight ----------
  const VERT = '#version 300 es\nvoid main(){vec2 p=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);gl_Position=vec4(p,0.,1.);}';
  const FRAG = `#version 300 es
precision highp float;precision highp sampler3D;uniform sampler3D v;uniform vec2 size,off;uniform float f,gain;uniform vec3 r,u,w,lo,hi,mid,dim;uniform vec2 zr;out vec4 c;
void main(){vec2 p=(vec2(gl_FragCoord.x,size.y-gl_FragCoord.y)-size*.5-off)/f;vec3 o=r*p.x+u*p.y,i=1./w,s=(lo-o)*i,t=(hi-o)*i,n=min(s,t),x=max(s,t);
float a=max(max(n.x,n.y),n.z),b=min(min(x.x,x.y),x.z),m=0.;if(a>=b){c=vec4(0.,0.,0.,0.);return;}
float k=clamp(ceil((b-a)/1.5),1.,600.),d=(b-a)/k;for(int j=0;j<600;j++){if(float(j)>=k)break;vec3 q=(o+w*(a+(float(j)+.5)*d)+mid)/dim;q.z=clamp(q.z,zr.x,zr.y);m=max(m,texture(v,q).r);}
c=vec4(vec3(min(1.,m*gain)),1.);}`;
  function startGL() {
    const cv = make('canvas'), g = cv.getContext('webgl2', {antialias: false, premultipliedAlpha: false}); if (!g) return gl = {bad: true};
    const p = g.createProgram(); for (const [t, s] of [[g.VERTEX_SHADER, VERT], [g.FRAGMENT_SHADER, FRAG]]) { const q = g.createShader(t); g.shaderSource(q, s); g.compileShader(q); g.attachShader(p, q); }
    g.linkProgram(p); if (!g.getProgramParameter(p, g.LINK_STATUS)) return gl = {bad: true};
    g.useProgram(p); g.bindTexture(g.TEXTURE_3D, g.createTexture());
    for (const [k, v] of [[g.TEXTURE_MIN_FILTER, g.LINEAR], [g.TEXTURE_MAG_FILTER, g.LINEAR], [g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE], [g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE], [g.TEXTURE_WRAP_R, g.CLAMP_TO_EDGE]]) g.texParameteri(g.TEXTURE_3D, k, v);
    g.pixelStorei(g.UNPACK_ALIGNMENT, 1); cv.addEventListener('webglcontextlost', () => { gl = {bad: true}; ask(); });
    return gl = {g, cv, at: n => g.getUniformLocation(p, n), max: g.getParameter(g.MAX_3D_TEXTURE_SIZE)};
  }
  function volume(C, W, H, r) {                              // draws the stain with camera C into gl.cv; false when this browser cannot
    const s = source(); if (!s) return false; if (!gl) startGL(); if (gl.bad || Math.max(s.w, s.h, s.z) > gl.max) return false;
    const {g, cv, at} = gl, k = r * (moving ? .5 : 1), w = Math.max(1, Math.round(W * k)), h = Math.max(1, Math.round(H * k));
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    if (gl.key !== version) { g.texImage3D(g.TEXTURE_3D, 0, g.R8, s.w, s.h, s.z, 0, g.RED, g.UNSIGNED_BYTE, s.v); gl.key = version; }
    const [Z, Y, X] = d.shape, nz = v => Math.abs(v) < 1e-5 ? 1e-5 : v, {cy, sy, ct, st, a, b, zs, mx, my, mz} = C;
    g.viewport(0, 0, w, h); g.uniform2f(at('size'), w, h); g.uniform2f(at('off'), S.ox * k, S.oy * k); g.uniform1f(at('f'), C.f * k); g.uniform1f(at('gain'), S.bright);
    g.uniform3f(at('r'), cy, sy, 0); g.uniform3f(at('u'), -sy * ct, cy * ct, st); g.uniform3f(at('w'), nz(sy * st), nz(-cy * st), nz(ct));
    g.uniform3f(at('lo'), -.5 - mx, -.5 - my, (a - 1.5 - mz) * zs); g.uniform3f(at('hi'), X - .5 - mx, Y - .5 - my, (b - .5 - mz) * zs);
    g.uniform3f(at('mid'), mx + .5, my + .5, (mz + .5) * zs); g.uniform3f(at('dim'), X, Y, Z * zs); g.uniform2f(at('zr'), (a - .5) / Z, (b - .5) / Z);
    g.drawArrays(g.TRIANGLES, 0, 3); return true;
  }

  // ---------- drawing ----------
  function ask() { if (!wait) wait = requestAnimationFrame(() => { wait = 0; draw(); }); }
  function draw() {
    if (!d) return;
    const shown = [left, right].filter(p => !p.hidden), r = window.devicePixelRatio || 1, W = shown[0].cv.clientWidth, H = shown[0].cv.clientHeight; if (!W || !H) return;
    const [a, b] = range(), [, Y, X] = d.shape, is3 = S.mode === '3d', yaw = is3 ? S.yaw : 0, tilt = is3 ? S.tilt : 0;
    const C = {a, b, f: (is3 ? .98 * Math.min(W, H) / Math.hypot(X, Y) : Math.min(W / X, H / Y)) * S.zoom, zs: (d.zscale || 1) * 2, cy: Math.cos(yaw), sy: Math.sin(yaw), ct: Math.cos(tilt), st: Math.sin(tilt), mx: (X - 1) / 2, my: (Y - 1) / 2, mz: (a + b) / 2 - 1};
    const needs = S.panels !== 'trace' && !!vol, solid = needs && is3 && volume(C, W, H, r);
    if (vol) status.textContent = needs && is3 && !solid ? 'This browser cannot draw the stain in 3D (WebGL 2 is needed). Traces are shown.' : '';
    for (const p of shown) {
      const cv = p.cv, g = cv.getContext('2d'), w = Math.round(W * r), h = Math.round(H * r); if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
      g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H); g.fillStyle = '#05070a'; g.fillRect(0, 0, W, H);
      g.globalAlpha = p === right ? .7 : 1; g.imageSmoothingEnabled = true;
      if (solid) g.drawImage(gl.cv, 0, 0, W, H);
      else if (needs && !is3) g.drawImage(project(a, b), W / 2 + S.ox - C.f * X / 2, H / 2 + S.oy - C.f * Y / 2, C.f * X, C.f * Y);
      g.globalAlpha = 1; if (p === right || is3) lines(g, C, W, H, p === right); if (!is3) ruler(g, C, H);
    }
  }
  function lines(g, C, W, H, traces) {
    const {a, b, f, zs, cy, sy, ct, st, mx, my, mz} = C, [, Y, X] = d.shape;
    const px = (x, y) => W / 2 + S.ox + f * ((x - mx) * cy + (y - my) * sy), py = (x, y, z) => H / 2 + S.oy + f * ((-(x - mx) * sy + (y - my) * cy) * ct + (z - mz) * zs * st);
    g.lineCap = g.lineJoin = 'round'; g.strokeStyle = '#4a566b'; g.lineWidth = 1; g.beginPath();
    for (const z of [a - 1, b - 1]) { g.moveTo(px(0, 0), py(0, 0, z)); for (const [x, y] of [[X, 0], [X, Y], [0, Y], [0, 0]]) g.lineTo(px(x, y), py(x, y, z)); }
    g.stroke(); if (!traces) return;
    for (const l of d.layers) {
      if (!l.on) continue;
      g.strokeStyle = l.color; g.lineWidth = (l.width || 1.4) * Math.min(2.2, Math.sqrt(S.zoom)); g.beginPath();
      for (const q of l.lines) {
        let x = q[0], y = q[1], z = q[2], pen = false;
        for (let i = 3; i < q.length; i += 3) {
          const u = x + q[i], v = y + q[i + 1], w = z + q[i + 2], m = (z + w) / 2 + 1;
          if (m >= a - .5 && m <= b + .5) { if (!pen) g.moveTo(px(x, y), py(x, y, z)); g.lineTo(px(u, v), py(u, v, w)); pen = true; } else pen = false;
          x = u; y = v; z = w;
        }
      }
      g.stroke();
    }
  }
  function ruler(g, C, H) {                                 // length bar; micrometers when the voxel size is known
    const u = d.pixel || 1, want = 110 / C.f * u, p = 10 ** Math.floor(Math.log10(want)), n = [5, 2, 1].map(k => k * p).find(k => k <= want), w = n / u * C.f, t = `${+n.toPrecision(2)} ${d.pixel ? 'µm' : 'pixels'}`;
    g.font = '13px system-ui,sans-serif'; g.fillStyle = 'rgba(5,7,10,.72)'; g.fillRect(8, H - 40, Math.max(w, g.measureText(t).width) + 16, 32); g.fillStyle = '#fff'; g.fillRect(16, H - 16, w, 3); g.fillText(t, 16, H - 22);
  }
  function save() {
    draw(); const c = [left, right].filter(p => !p.hidden).map(p => p.cv), o = make('canvas', {width: c.reduce((s, e) => s + e.width, 0) + 8 * (c.length - 1), height: c[0].height}), g = o.getContext('2d'), [a, b] = range(); let x = 0;
    g.fillStyle = '#fff'; g.fillRect(0, 0, o.width, o.height); for (const e of c) { g.drawImage(e, x, 0); x += e.width + 8; }
    o.toBlob(q => { const l = make('a', {href: URL.createObjectURL(q), download: `${d.name || 'stack'}_slices_${a}-${b}_${S.mode}.png`}); l.click(); setTimeout(() => URL.revokeObjectURL(l.href), 5000); });
  }

  // ---------- mouse, touch and keys ----------
  function scale(k, cx = 0, cy = 0) { const n = clamp(S.zoom * k, 1, 14), q = n / S.zoom; S.ox = cx - (cx - S.ox) * q; S.oy = cy - (cy - S.oy) * q; S.zoom = n; if (n === 1) S.ox = S.oy = 0; soften(); }
  function pan(x, y) { S.ox += x; S.oy += y; const c = (left.hidden ? right : left).cv, m = Math.max(c.clientWidth, c.clientHeight) * S.zoom / 2; S.ox = clamp(S.ox, -m, m); S.oy = clamp(S.oy, -m, m); }
  function turn(y, t) { S.yaw += y; S.tilt = clamp(S.tilt + t, 0, 1.57); }
  function soften() { clearTimeout(moving); moving = setTimeout(() => { moving = 0; ask(); }, 180); ask(); }      // coarser 3D while moving
  const held = new Map(), centre = (cv, e) => { const q = cv.getBoundingClientRect(); return [e.clientX - q.left - q.width / 2, e.clientY - q.top - q.height / 2]; };
  for (const {cv} of [left, right]) {
    cv.onpointerdown = e => { held.set(e.pointerId, [e.clientX, e.clientY]); cv.setPointerCapture(e.pointerId); };
    cv.onpointermove = e => {
      const o = held.get(e.pointerId); if (!o) return; const now = [e.clientX, e.clientY], dx = now[0] - o[0], dy = now[1] - o[1];
      if (held.size === 2) { const [q] = [...held].filter(([i]) => i !== e.pointerId).map(([, p]) => p), far = p => Math.hypot(p[0] - q[0], p[1] - q[1]); scale(far(now) / Math.max(1, far(o)), ...centre(cv, {clientX: (now[0] + q[0]) / 2, clientY: (now[1] + q[1]) / 2})); }
      else if (S.mode === '2d' || e.shiftKey) pan(dx, dy); else turn(-dx * .008, -dy * .008);
      held.set(e.pointerId, now); soften();
    };
    cv.onpointerup = cv.onpointercancel = e => held.delete(e.pointerId);
    cv.addEventListener('wheel', e => { if (e.ctrlKey || e.metaKey) { e.preventDefault(); scale(Math.exp(-e.deltaY * .004), ...centre(cv, e)); } }, {passive: false});
    cv.onkeydown = e => {
      const k = {ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1]}[e.key];
      if (k) { if (S.mode === '2d' || e.shiftKey) pan(k[0] * 40, k[1] * 40); else turn(k[0] * .1, k[1] * .1); } else if (e.key === '+' || e.key === '=') scale(1.4); else if (e.key === '-') scale(1 / 1.4); else if (e.key === '[') step(-1); else if (e.key === ']') step(1); else return;
      e.preventDefault(); soften();
    };
  }

  function show(next) {
    d = next; keys.replaceChildren(); panels.hidden = tone.hidden = d.image === undefined; if (d.image === undefined) S.panels = 'trace';
    for (const l of d.layers) {
      const c = make('input', {type: 'checkbox', checked: !!l.on, onchange: () => { l.on = c.checked; ask(); }}), s = make('i'); s.style.background = l.color;
      keys.append(make('label', {}, c, s, l.name));
    }
    image(d.image); sync();
  }
  function set(o) { for (const k of ['mode', 'panels', 'zoom', 'yaw', 'tilt']) if (k in o) S[k] = o[k]; if (d && (o.from || o.to)) setRange(o.from || 1, o.to || d.shape[0]); sync(); }
  new ResizeObserver(ask).observe(stage);
  if (data) show(data);
  return {show, image, set};
}
