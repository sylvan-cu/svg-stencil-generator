// ── Seeded PRNG (Mulberry32) ──────────────────────────────────────────
function mulberry32(seed) {
  let s = seed | 0;
  return function () {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashString(str) {
  let h = 0;
  for (let i = 0; i < str.length; i++) {
    h = (Math.imul(31, h) + str.charCodeAt(i)) | 0;
  }
  return h;
}

// ── Metaball charges (normalized 0-1 coordinate space) ────────────────
function placeCharges(rng, count, minR, maxR) {
  // Everything in [0,1] space — canvas size is irrelevant
  const refSize = 800;
  const charges = [];
  for (let i = 0; i < count; i++) {
    charges.push({
      x: rng(),
      y: rng(),
      r: (minR + rng() * (maxR - minR)) / refSize,
    });
  }
  return charges;
}

// ── Scalar field evaluation (normalized space, tiles at x ± 1) ────────
function evalField(x, y, charges) {
  let sum = 0;
  for (const c of charges) {
    const dy = y - c.y;
    const r2 = c.r * c.r;
    const dx0 = x - c.x;
    sum += r2 / (dx0 * dx0 + dy * dy + 1e-6);
    const dxL = x - (c.x - 1);
    sum += r2 / (dxL * dxL + dy * dy + 1e-6);
    const dxR = x - (c.x + 1);
    sum += r2 / (dxR * dxR + dy * dy + 1e-6);
  }
  // Normalize by charge count so thresholds stay stable as count changes
  return sum / charges.length;
}

// ── Gradient magnitude (normalized space) ─────────────────────────────
function gradientMag(x, y, charges, step) {
  const fx1 = evalField(x + step, y, charges);
  const fx0 = evalField(x - step, y, charges);
  const fy1 = evalField(x, y + step, charges);
  const fy0 = evalField(x, y - step, charges);
  const gx = (fx1 - fx0) / (2 * step);
  const gy = (fy1 - fy0) / (2 * step);
  return Math.sqrt(gx * gx + gy * gy);
}

// ── Marching Squares contour extraction ───────────────────────────────
function marchingSquares(field, cols, rows, threshold) {
  const segments = [];

  function lerp(v1, v2, t1, t2) {
    if (Math.abs(t2 - t1) < 1e-10) return 0.5;
    return (threshold - t1) / (t2 - t1);
  }

  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < cols - 1; i++) {
      const tl = field[j * cols + i];
      const tr = field[j * cols + i + 1];
      const br = field[(j + 1) * cols + i + 1];
      const bl = field[(j + 1) * cols + i];

      const code =
        (tl >= threshold ? 8 : 0) |
        (tr >= threshold ? 4 : 0) |
        (br >= threshold ? 2 : 0) |
        (bl >= threshold ? 1 : 0);

      if (code === 0 || code === 15) continue;

      // Edge midpoints with linear interpolation
      const top    = { x: i + lerp(tl, tr, tl, tr), y: j };
      const right  = { x: i + 1, y: j + lerp(tr, br, tr, br) };
      const bottom = { x: i + lerp(bl, br, bl, br), y: j + 1 };
      const left   = { x: i, y: j + lerp(tl, bl, tl, bl) };

      const addSeg = (a, b) => segments.push([a, b]);

      switch (code) {
        case 1:  addSeg(left, bottom); break;
        case 2:  addSeg(bottom, right); break;
        case 3:  addSeg(left, right); break;
        case 4:  addSeg(top, right); break;
        case 5:  addSeg(left, top); addSeg(bottom, right); break;
        case 6:  addSeg(top, bottom); break;
        case 7:  addSeg(left, top); break;
        case 8:  addSeg(top, left); break;
        case 9:  addSeg(top, bottom); break;
        case 10: addSeg(top, right); addSeg(left, bottom); break;
        case 11: addSeg(top, right); break;
        case 12: addSeg(left, right); break;
        case 13: addSeg(bottom, right); break;
        case 14: addSeg(left, bottom); break;
      }
    }
  }

  return segments;
}

// ── Chain segments into polylines ─────────────────────────────────────
function chainSegments(segments, eps) {
  if (segments.length === 0) return [];
  eps = eps || 0.01;

  const used = new Array(segments.length).fill(false);
  const chains = [];

  function ptEq(a, b) {
    return Math.abs(a.x - b.x) < eps && Math.abs(a.y - b.y) < eps;
  }

  for (let start = 0; start < segments.length; start++) {
    if (used[start]) continue;
    used[start] = true;

    const chain = [segments[start][0], segments[start][1]];

    // Extend forward
    let changed = true;
    while (changed) {
      changed = false;
      const tail = chain[chain.length - 1];
      for (let i = 0; i < segments.length; i++) {
        if (used[i]) continue;
        if (ptEq(tail, segments[i][0])) {
          chain.push(segments[i][1]);
          used[i] = true;
          changed = true;
          break;
        } else if (ptEq(tail, segments[i][1])) {
          chain.push(segments[i][0]);
          used[i] = true;
          changed = true;
          break;
        }
      }
    }

    // Extend backward
    changed = true;
    while (changed) {
      changed = false;
      const head = chain[0];
      for (let i = 0; i < segments.length; i++) {
        if (used[i]) continue;
        if (ptEq(head, segments[i][1])) {
          chain.unshift(segments[i][0]);
          used[i] = true;
          changed = true;
          break;
        } else if (ptEq(head, segments[i][0])) {
          chain.unshift(segments[i][1]);
          used[i] = true;
          changed = true;
          break;
        }
      }
    }

    if (chain.length >= 2) chains.push(chain);
  }

  return chains;
}

// ── Smooth polyline → cubic bezier SVG path ───────────────────────────
function smoothPath(points) {
  if (points.length < 2) return '';
  if (points.length === 2) {
    return `M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)} L ${points[1].x.toFixed(2)} ${points[1].y.toFixed(2)}`;
  }

  let d = `M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`;

  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[Math.max(0, i - 1)];
    const p1 = points[i];
    const p2 = points[i + 1];
    const p3 = points[Math.min(points.length - 1, i + 2)];

    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = p1.y + (p2.y - p0.y) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = p2.y - (p3.y - p1.y) / 6;

    d += ` C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`;
  }

  return d;
}

// ── Compute ribbon geometry (left/right point arrays) ─────────────────
function ribbonGeometry(points, widths) {
  if (points.length < 2) return null;

  const left = [];
  const right = [];

  for (let i = 0; i < points.length; i++) {
    const prev = points[Math.max(0, i - 1)];
    const next = points[Math.min(points.length - 1, i + 1)];
    const dx = next.x - prev.x;
    const dy = next.y - prev.y;
    const len = Math.sqrt(dx * dx + dy * dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const w = widths[i] * 0.5;

    left.push({ x: points[i].x + nx * w, y: points[i].y + ny * w });
    right.push({ x: points[i].x - nx * w, y: points[i].y - ny * w });
  }

  return { left, right };
}

// ── Convert ribbon geometry to SVG path string ────────────────────────
function ribbonToSVGPath(ribbon) {
  const { left, right } = ribbon;

  let d = `M ${left[0].x.toFixed(2)} ${left[0].y.toFixed(2)}`;

  for (let i = 0; i < left.length - 1; i++) {
    const p0 = left[Math.max(0, i - 1)];
    const p1 = left[i];
    const p2 = left[i + 1];
    const p3 = left[Math.min(left.length - 1, i + 2)];
    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = p1.y + (p2.y - p0.y) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = p2.y - (p3.y - p1.y) / 6;
    d += ` C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`;
  }

  const rr = right.slice().reverse();
  d += ` L ${rr[0].x.toFixed(2)} ${rr[0].y.toFixed(2)}`;

  for (let i = 0; i < rr.length - 1; i++) {
    const p0 = rr[Math.max(0, i - 1)];
    const p1 = rr[i];
    const p2 = rr[i + 1];
    const p3 = rr[Math.min(rr.length - 1, i + 2)];
    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = p1.y + (p2.y - p0.y) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = p2.y - (p3.y - p1.y) / 6;
    d += ` C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`;
  }

  d += ' Z';
  return d;
}

// ── Draw ribbon on Canvas 2D with Catmull-Rom smoothing ───────────────
function drawRibbonOnCanvas(ctx, ribbon) {
  const { left, right } = ribbon;

  ctx.beginPath();
  ctx.moveTo(left[0].x, left[0].y);

  for (let i = 0; i < left.length - 1; i++) {
    const p0 = left[Math.max(0, i - 1)];
    const p1 = left[i];
    const p2 = left[i + 1];
    const p3 = left[Math.min(left.length - 1, i + 2)];
    ctx.bezierCurveTo(
      p1.x + (p2.x - p0.x) / 6, p1.y + (p2.y - p0.y) / 6,
      p2.x - (p3.x - p1.x) / 6, p2.y - (p3.y - p1.y) / 6,
      p2.x, p2.y
    );
  }

  const rr = right.slice().reverse();
  ctx.lineTo(rr[0].x, rr[0].y);

  for (let i = 0; i < rr.length - 1; i++) {
    const p0 = rr[Math.max(0, i - 1)];
    const p1 = rr[i];
    const p2 = rr[i + 1];
    const p3 = rr[Math.min(rr.length - 1, i + 2)];
    ctx.bezierCurveTo(
      p1.x + (p2.x - p0.x) / 6, p1.y + (p2.y - p0.y) / 6,
      p2.x - (p3.x - p1.x) / 6, p2.y - (p3.y - p1.y) / 6,
      p2.x, p2.y
    );
  }

  ctx.closePath();
  ctx.fill();
}

// ── Compute ribbon paths from params (shared by all export modes) ─────
function computeRibbons(params) {
  const {
    seed, chargeCount, minRadius, maxRadius,
    gridRes, isoLevels, isoSpacing,
    baseWidth, widthVariation,
    width, height,
  } = params;

  const seedNum = typeof seed === 'number' ? seed : hashString(String(seed));
  const rng = mulberry32(seedNum);

  // All field math in normalized [0,1] space — canvas size only affects final scaling
  const charges = placeCharges(rng, chargeCount, minRadius, maxRadius);
  const aspect = height / width;

  // Grid in normalized space
  const cols = Math.ceil(width / gridRes) + 1;
  const rows = Math.ceil(height / gridRes) + 1;
  const field = new Float64Array(cols * rows);
  const dx = 1 / (cols - 1);
  const dy = aspect / (rows - 1);

  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < cols; i++) {
      field[j * cols + i] = evalField(i * dx, j * dy, charges);
    }
  }

  // Expand iso-levels outward (below center) and inward (above center)
  const center = 0.8;
  const thresholds = [center];
  for (let lv = 1; lv <= Math.floor(isoLevels / 2); lv++) {
    thresholds.push(center + lv * isoSpacing);
    thresholds.push(center - lv * isoSpacing);
  }
  // If odd count, add one more outward
  if (isoLevels % 2 === 0 && isoLevels > 1) {
    thresholds.push(center + (Math.floor(isoLevels / 2) + 1) * isoSpacing);
  }
  // Filter out negative thresholds
  const validThresholds = thresholds.filter(t => t > 0).slice(0, isoLevels);

  const ribbonPaths = [];
  const normGradStep = 1 / (cols - 1);

  for (const threshold of validThresholds) {
    const segs = marchingSquares(field, cols, rows, threshold);
    const chains = chainSegments(segs, 0.1);

    for (const chain of chains) {
      // Convert grid indices → normalized coords → pixel coords
      const scaled = chain.map(p => ({
        x: (p.x / (cols - 1)) * width,
        y: (p.y / (rows - 1)) * height,
      }));
      if (scaled.length < 3) continue;

      let pts = scaled;
      if (pts.length > 200) {
        const step = Math.floor(pts.length / 150);
        const sub = [pts[0]];
        for (let i = step; i < pts.length - 1; i += step) sub.push(pts[i]);
        sub.push(pts[pts.length - 1]);
        pts = sub;
      }

      const widths = pts.map(p => {
        // Convert back to normalized space for gradient sampling
        const nx = p.x / width;
        const ny = (p.y / height) * aspect;
        const g = gradientMag(nx, ny, charges, normGradStep);
        const gNorm = Math.min(g, 2) / 2;
        return Math.max(0.3, baseWidth + widthVariation * (1 - gNorm));
      });

      const geo = ribbonGeometry(pts, widths);
      if (geo) ribbonPaths.push(geo);
    }
  }

  return ribbonPaths;
}

// ── SVG builders ──────────────────────────────────────────────────────
function svgHead(width, height, shadowBlur) {
  let s = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`;
  s += `<defs>`;
  if (shadowBlur > 0) {
    s += `<filter id="sBlur" x="-10%" y="-10%" width="120%" height="120%">`;
    s += `<feGaussianBlur stdDeviation="${shadowBlur}"/>`;
    s += `</filter>`;
  }
  s += `<clipPath id="canvas"><rect width="${width}" height="${height}"/></clipPath>`;
  s += `</defs>`;
  return s;
}

function shadowLayerSVG(ribbons, params) {
  const { shadowColor, shadowOpacity, shadowDepth, shadowBlur } = params;
  const filterAttr = shadowBlur > 0 ? ' filter="url(#sBlur)"' : '';
  let s = `<g clip-path="url(#canvas)" fill="${shadowColor}" opacity="${shadowOpacity}" transform="translate(${shadowDepth},${shadowDepth})"${filterAttr}>`;
  for (const r of ribbons) s += `<path d="${ribbonToSVGPath(r)}"/>`;
  s += `</g>`;
  return s;
}

function lightLayerSVG(ribbons, params) {
  const { lightColor, lightOpacity, lightOffset } = params;
  let s = `<g clip-path="url(#canvas)" fill="${lightColor}" opacity="${lightOpacity}" transform="translate(${-lightOffset},${-lightOffset})">`;
  for (const r of ribbons) s += `<path d="${ribbonToSVGPath(r)}"/>`;
  s += `</g>`;
  return s;
}

// Combined SVG (for export)
function generateSVG(params) {
  const ribbons = computeRibbons(params);
  const { bgColor, shadowBlur, width, height } = params;

  let svg = svgHead(width, height, shadowBlur);
  svg += `<rect width="${width}" height="${height}" fill="${bgColor}"/>`;
  svg += shadowLayerSVG(ribbons, params);
  svg += lightLayerSVG(ribbons, params);
  svg += `</svg>`;
  return svg;
}

// Single-layer SVG (for stencil export)
function generateLayerSVG(params, layer) {
  const ribbons = computeRibbons(params);
  const { shadowBlur, width, height } = params;

  let svg = svgHead(width, height, shadowBlur);
  svg += `<rect width="${width}" height="${height}" fill="white"/>`;
  if (layer === 'shadow') {
    svg += shadowLayerSVG(ribbons, { ...params, shadowColor: '#000000', shadowOpacity: 1 });
  } else {
    svg += lightLayerSVG(ribbons, { ...params, lightColor: '#000000', lightOpacity: 1 });
  }
  svg += `</svg>`;
  return svg;
}

// ── Canvas 2D live preview renderer ───────────────────────────────────
function renderToCanvas(canvas, params) {
  const { bgColor, shadowColor, lightColor,
    shadowOpacity, shadowDepth, shadowBlur,
    lightOpacity, lightOffset, width, height } = params;

  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');

  const ribbons = computeRibbons(params);

  // Background
  ctx.fillStyle = bgColor;
  ctx.fillRect(0, 0, width, height);

  // Shadow layer
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, width, height);
  ctx.clip();
  ctx.translate(shadowDepth, shadowDepth);
  ctx.globalAlpha = shadowOpacity;
  if (shadowBlur > 0) ctx.filter = `blur(${shadowBlur}px)`;
  ctx.fillStyle = shadowColor;
  for (const r of ribbons) drawRibbonOnCanvas(ctx, r);
  ctx.restore();

  // Light layer
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, width, height);
  ctx.clip();
  ctx.translate(-lightOffset, -lightOffset);
  ctx.globalAlpha = lightOpacity;
  ctx.fillStyle = lightColor;
  for (const r of ribbons) drawRibbonOnCanvas(ctx, r);
  ctx.restore();
}

// ── UI Wiring ─────────────────────────────────────────────────────────
const $ = (id) => document.getElementById(id);

function readParams() {
  return {
    seed: $('seed').value,
    chargeCount: +$('chargeCount').value,
    minRadius: +$('minRadius').value,
    maxRadius: +$('maxRadius').value,
    gridRes: +$('gridRes').value,
    isoLevels: +$('isoLevels').value,
    isoSpacing: +$('isoSpacing').value / 100,
    bgColor: $('bgColor').value,
    shadowColor: $('shadowColor').value,
    lightColor: $('lightColor').value,
    shadowDepth: +$('shadowDepth').value,
    shadowBlur: +$('shadowBlur').value,
    shadowOpacity: +$('shadowOpacity').value / 100,
    lightOffset: +$('lightOffset').value,
    lightOpacity: +$('lightOpacity').value / 100,
    baseWidth: +$('baseWidth').value,
    widthVariation: +$('widthVariation').value,
    width: Math.max(400, Math.min(3000, +$('canvasWidth').value || 800)),
    height: Math.max(400, Math.min(2000, +$('canvasHeight').value || 600)),
  };
}

function updateValueDisplays() {
  $('chargeCountVal').textContent = $('chargeCount').value;
  $('minRadiusVal').textContent = $('minRadius').value + 'px';
  $('maxRadiusVal').textContent = $('maxRadius').value + 'px';
  $('gridResVal').textContent = $('gridRes').value + 'px';
  $('isoLevelsVal').textContent = $('isoLevels').value;
  $('isoSpacingVal').textContent = (+$('isoSpacing').value / 100).toFixed(2);
  $('shadowDepthVal').textContent = $('shadowDepth').value + 'px';
  $('shadowBlurVal').textContent = $('shadowBlur').value + 'px';
  $('shadowOpacityVal').textContent = $('shadowOpacity').value + '%';
  $('lightOffsetVal').textContent = $('lightOffset').value + 'px';
  $('lightOpacityVal').textContent = $('lightOpacity').value + '%';
  $('baseWidthVal').textContent = $('baseWidth').value + 'px';
  $('widthVariationVal').textContent = $('widthVariation').value + 'px';
}

let renderQueued = false;

function render() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    updateValueDisplays();
    const params = readParams();
    let canvas = $('previewCanvas');
    if (!canvas) {
      canvas = document.createElement('canvas');
      canvas.id = 'previewCanvas';
      $('preview').innerHTML = '';
      $('preview').appendChild(canvas);
    }
    renderToCanvas(canvas, params);
  });
}

document.querySelectorAll('.sidebar input').forEach(el => {
  el.addEventListener('input', render);
  el.addEventListener('change', render);
});

$('randomize').addEventListener('click', () => {
  $('seed').value = Math.floor(Math.random() * 999999);
  render();
});

function randBetween(min, max) {
  return min + Math.random() * (max - min);
}

function randHex() {
  const h = Math.floor(Math.random() * 360);
  const s = 30 + Math.random() * 50;
  const l = 20 + Math.random() * 40;
  // HSL to hex
  const c = (1 - Math.abs(2 * l / 100 - 1)) * s / 100;
  const x = c * (1 - Math.abs((h / 60) % 2 - 1));
  const m = l / 100 - c / 2;
  let r, g, b;
  if (h < 60) { r = c; g = x; b = 0; }
  else if (h < 120) { r = x; g = c; b = 0; }
  else if (h < 180) { r = 0; g = c; b = x; }
  else if (h < 240) { r = 0; g = x; b = c; }
  else if (h < 300) { r = x; g = 0; b = c; }
  else { r = c; g = 0; b = x; }
  const toHex = v => Math.round((v + m) * 255).toString(16).padStart(2, '0');
  return '#' + toHex(r) + toHex(g) + toHex(b);
}

$('randomizeAll').addEventListener('click', () => {
  $('seed').value = Math.floor(Math.random() * 999999);
  $('chargeCount').value = Math.round(randBetween(10, 40));
  const minR = Math.round(randBetween(30, 80));
  $('minRadius').value = minR;
  $('maxRadius').value = Math.round(randBetween(minR + 20, Math.min(minR + 120, 300)));
  $('gridRes').value = Math.round(randBetween(4, 10));
  $('isoLevels').value = Math.round(randBetween(2, 6));
  $('isoSpacing').value = Math.round(randBetween(10, 50));
  $('baseWidth').value = randBetween(0.8, 3.5).toFixed(1);
  $('widthVariation').value = randBetween(1, 7).toFixed(1);
  $('shadowDepth').value = randBetween(1, 6).toFixed(1);
  $('lightOffset').value = randBetween(0.5, 4).toFixed(1);
  render();
});

function downloadSVG(svgContent, filename) {
  const blob = new Blob([svgContent], { type: 'image/svg+xml' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function downloadPNG(svgContent, filename, w, h) {
  const blob = new Blob([svgContent], { type: 'image/svg+xml' });
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = () => {
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0);
    canvas.toBlob(pngBlob => {
      const pngUrl = URL.createObjectURL(pngBlob);
      const a = document.createElement('a');
      a.href = pngUrl;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(pngUrl);
    }, 'image/png');
    URL.revokeObjectURL(url);
  };
  img.src = url;
}

$('exportSVG').addEventListener('click', () => {
  const p = readParams();
  downloadSVG(generateSVG(p), `stencil-${p.seed}-combined.svg`);
});

$('exportPNG').addEventListener('click', () => {
  const p = readParams();
  downloadPNG(generateSVG(p), `stencil-${p.seed}-combined.png`, p.width, p.height);
});

$('exportShadowSVG').addEventListener('click', () => {
  const p = readParams();
  downloadSVG(generateLayerSVG(p, 'shadow'), `stencil-${p.seed}-shadow.svg`);
});

$('exportShadowPNG').addEventListener('click', () => {
  const p = readParams();
  downloadPNG(generateLayerSVG(p, 'shadow'), `stencil-${p.seed}-shadow.png`, p.width, p.height);
});

$('exportLightSVG').addEventListener('click', () => {
  const p = readParams();
  downloadSVG(generateLayerSVG(p, 'light'), `stencil-${p.seed}-light.svg`);
});

$('exportLightPNG').addEventListener('click', () => {
  const p = readParams();
  downloadPNG(generateLayerSVG(p, 'light'), `stencil-${p.seed}-light.png`, p.width, p.height);
});

updateValueDisplays();
render();
