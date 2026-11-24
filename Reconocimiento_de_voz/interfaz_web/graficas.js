// Gráficas en canvas: onda con recorte, energía Mel con estados del HMM y MFCC.
// Colores tomados de las variables CSS para que funcionen en modo claro y oscuro.

const MARGEN = { izq: 58, der: 10 };
const tooltip = () => document.getElementById('tooltip');

export function css(nombre) {
  return getComputedStyle(document.documentElement).getPropertyValue(nombre).trim();
}

function hexARgb(hex) {
  const h = hex.replace('#', '');
  const n = parseInt(h.length === 3 ? h.split('').map((c) => c + c).join('') : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function rampa(colores) {
  const rgb = colores.map(hexARgb);
  return (t) => {
    t = Number.isFinite(t) ? Math.max(0, Math.min(1, t)) : 0;
    const x = t * (rgb.length - 1), i = Math.min(rgb.length - 2, Math.floor(x)), f = x - i;
    return rgb[i].map((c, k) => Math.round(c + (rgb[i + 1][k] - c) * f));
  };
}

export function rgbTexto([r, g, b]) { return `rgb(${r},${g},${b})`; }
export function luminancia([r, g, b]) { return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255; }

export function gradienteCss(colores) { return `linear-gradient(90deg, ${colores.join(', ')})`; }
export const coloresSonograma = () => [css('--son-0'), css('--son-1'), css('--son-2')];
export const coloresMfcc = () => [css('--div-neg'), css('--div-mid'), css('--div-pos')];

function preparar(lienzo) {
  const dpr = window.devicePixelRatio || 1;
  const w = lienzo.clientWidth;
  if (!lienzo._altoCss) lienzo._altoCss = Number(lienzo.getAttribute('height'));
  const alto = lienzo._altoCss;
  lienzo.style.height = alto + 'px';
  if (lienzo.width !== Math.round(w * dpr)) lienzo.width = Math.round(w * dpr);
  if (lienzo.height !== Math.round(alto * dpr)) lienzo.height = Math.round(alto * dpr);
  const ctx = lienzo.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, alto);
  ctx.font = `12px ${css('--sans')}`;
  return { ctx, w, h: alto };
}

function pasoEje(rango, objetivo = 8) {
  const pasos = [0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2];
  return pasos.find((p) => rango / p <= objetivo) || 2;
}

function ejeTiempo(ctx, x0, x1, y, t0, t1) {
  const paso = pasoEje(t1 - t0);
  ctx.fillStyle = css('--tinta-3');
  ctx.strokeStyle = css('--linea-fuerte');
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let t = Math.ceil(t0 / paso - 1e-9) * paso; t <= t1 + 1e-9; t += paso) {
    const x = x0 + ((t - t0) / (t1 - t0)) * (x1 - x0);
    ctx.beginPath(); ctx.moveTo(x + 0.5, y); ctx.lineTo(x + 0.5, y + 4); ctx.stroke();
    ctx.fillText(`${t.toFixed(paso < 0.1 ? 2 : paso < 1 ? 1 : 0)} s`, x, y + 6);
  }
}

function conTooltip(lienzo, describir) {
  lienzo.onmousemove = (e) => {
    const r = lienzo.getBoundingClientRect();
    const texto = describir(e.clientX - r.left, e.clientY - r.top);
    const tip = tooltip();
    if (!texto) { tip.hidden = true; return; }
    tip.textContent = texto;
    tip.hidden = false;
    const ancho = tip.offsetWidth;
    tip.style.left = Math.min(window.innerWidth - ancho - 8, e.clientX + 14) + 'px';
    tip.style.top = (e.clientY + 16) + 'px';
  };
  lienzo.onmouseleave = () => { tooltip().hidden = true; };
}

// Imagen fuera de pantalla: una celda por trama y banda; se escala sin suavizar.
function mapaCalor(matriz, colorDe, invertirFilas = true) {
  const T = matriz.length, F = matriz[0].length;
  const off = document.createElement('canvas');
  off.width = T; off.height = F;
  const ctx = off.getContext('2d');
  const img = ctx.createImageData(T, F);
  for (let t = 0; t < T; t++) {
    for (let f = 0; f < F; f++) {
      const fila = invertirFilas ? F - 1 - f : f;
      const [r, g, b] = colorDe(matriz[t][f]);
      const i = (fila * T + t) * 4;
      img.data[i] = r; img.data[i + 1] = g; img.data[i + 2] = b; img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return off;
}

// ---------------------------------------------------------------- señal
export function dibujarOnda(lienzo, a, cabezal = null) {
  const { ctx, w, h } = preparar(lienzo);
  const x0 = MARGEN.izq, x1 = w - MARGEN.der, y0 = 6, y1 = h - 24;
  const dur = a.onda.duracion;
  const X = (t) => x0 + (t / dur) * (x1 - x0);
  const n = a.onda.min.length, medio = (y0 + y1) / 2, amp = (y1 - y0) / 2;
  ctx.fillStyle = css('--papel');
  ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
  ctx.fillStyle = css('--hoja');
  ctx.fillRect(X(a.recorte.inicio), y0, X(a.recorte.fin) - X(a.recorte.inicio), y1 - y0);
  const ancho = (x1 - x0) / n;
  for (let i = 0; i < n; i++) {
    const t = (i + 0.5) / n * dur;
    const dentro = t >= a.recorte.inicio && t <= a.recorte.fin;
    ctx.fillStyle = dentro ? css('--tinta') : css('--tinta-3');
    const ya = medio - a.onda.max[i] * amp, yb = medio - a.onda.min[i] * amp;
    ctx.fillRect(x0 + i * ancho, ya, Math.max(1, ancho), Math.max(1, yb - ya));
  }
  ctx.strokeStyle = css('--guinda');
  ctx.lineWidth = 1.5;
  for (const t of [a.recorte.inicio, a.recorte.fin]) {
    ctx.beginPath(); ctx.moveTo(Math.round(X(t)) + 0.5, y0); ctx.lineTo(Math.round(X(t)) + 0.5, y1); ctx.stroke();
  }
  ctx.fillStyle = css('--tinta-3');
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  ctx.fillText('+0.95', x0 - 8, y0 + 6); ctx.fillText('0', x0 - 8, medio); ctx.fillText('−0.95', x0 - 8, y1 - 6);
  ejeTiempo(ctx, x0, x1, y1, 0, dur);
  if (cabezal !== null) {
    ctx.strokeStyle = css('--guinda'); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(X(cabezal), y0); ctx.lineTo(X(cabezal), y1); ctx.stroke();
  }
  conTooltip(lienzo, (x, y) => {
    if (x < x0 || x > x1 || y < y0 || y > y1) return null;
    const t = ((x - x0) / (x1 - x0)) * dur;
    const zona = t < a.recorte.inicio || t > a.recorte.fin ? 'fuera del recorte' : 'dentro del recorte';
    return `${t.toFixed(3)} s\n${zona}`;
  });
}

// Centros de las 26 bandas Mel de acustica.py (80 a 3 900 Hz).
function centrosMel() {
  const mel = (hz) => 2595 * Math.log10(1 + hz / 700);
  const a = mel(80), b = mel(3900);
  return Array.from({ length: 26 }, (_, i) => 700 * (10 ** ((a + (i + 1) * (b - a) / 27) / 2595) - 1));
}
const CENTROS = centrosMel();

function rangoTiempo(a) {
  const T = a.logmel.length;
  return { t0: a.recorte.inicio, t1: a.recorte.inicio + T * a.salto, T };
}

function segmentos(ruta) {
  const seg = [];
  ruta.forEach((s, i) => {
    if (!seg.length || seg[seg.length - 1].estado !== s) seg.push({ estado: s, desde: i, hasta: i + 1 });
    else seg[seg.length - 1].hasta = i + 1;
  });
  return seg;
}

// ---------------------------------------------------------------- energía Mel + HMM
export function dibujarMel(lienzo, a, palabra, cabezal = null) {
  const { ctx, w, h } = preparar(lienzo);
  const x0 = MARGEN.izq, x1 = w - MARGEN.der, franja = 22, y0 = franja + 6, y1 = h - 24;
  const { t0, t1, T } = rangoTiempo(a);
  const valores = a.logmel.flat();
  const max = Math.max(...valores), min = Math.max(Math.min(...valores), max - 14);
  const color = rampa(coloresSonograma());
  if (!a._imgMel || a._imgMelTema !== css('--son-2')) {
    a._imgMel = mapaCalor(a.logmel, (v) => color(Math.pow(Math.max(0, (v - min) / ((max - min) || 1)), 1.1)));
    a._imgMelTema = css('--son-2');
  }
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(a._imgMel, x0, y0, x1 - x0, y1 - y0);
  const X = (i) => x0 + (i / T) * (x1 - x0);
  // Estados del HMM elegido.
  const ruta = a.hmm.rutas[palabra];
  const segs = segmentos(ruta);
  segs.forEach((s, k) => {
    ctx.fillStyle = k % 2 ? css('--hmm-suave') : css('--papel');
    ctx.fillRect(X(s.desde), 2, X(s.hasta) - X(s.desde), franja);
    ctx.fillStyle = css('--tinta');
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.font = `600 12px ${css('--sans')}`;
    if (X(s.hasta) - X(s.desde) > 12) ctx.fillText(String(s.estado + 1), (X(s.desde) + X(s.hasta)) / 2, 2 + franja / 2);
    if (k > 0) {
      const x = Math.round(X(s.desde)) + 0.5;
      ctx.strokeStyle = css('--hoja'); ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke();
      ctx.strokeStyle = css('--hmm'); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x, 2); ctx.lineTo(x, y1); ctx.stroke();
    }
  });
  ctx.font = `12px ${css('--sans')}`;
  ctx.fillStyle = css('--tinta-3');
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  ctx.fillText('estado', x0 - 8, 2 + franja / 2);
  const altoBanda = (y1 - y0) / 26;
  for (const hz of [250, 500, 1000, 2000, 3500]) {
    const i = CENTROS.findIndex((c) => c >= hz);
    const y = y1 - (i + 0.5) * altoBanda;
    ctx.fillText(hz >= 1000 ? `${hz / 1000} kHz` : `${hz} Hz`, x0 - 8, y);
  }
  ejeTiempo(ctx, x0, x1, y1, t0, t1);
  if (cabezal !== null && cabezal >= t0 && cabezal <= t1) {
    const x = x0 + ((cabezal - t0) / (t1 - t0)) * (x1 - x0);
    ctx.strokeStyle = css('--guinda'); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x, 2); ctx.lineTo(x, y1); ctx.stroke();
  }
  conTooltip(lienzo, (x, y) => {
    if (x < x0 || x > x1 || y < 2 || y > y1) return null;
    const i = Math.min(T - 1, Math.floor(((x - x0) / (x1 - x0)) * T));
    const estado = `estado ${ruta[i] + 1} de 5 en el HMM de «${palabra}»`;
    if (y < y0) return `${(t0 + i * a.salto).toFixed(2)} s\n${estado}`;
    const banda = Math.min(25, Math.floor((y1 - y) / altoBanda));
    return `${(t0 + i * a.salto).toFixed(2)} s, trama ${i + 1}\nbanda ${banda + 1} (≈ ${Math.round(CENTROS[banda])} Hz)\nlog-energía ${a.logmel[i][banda].toFixed(2)}\n${estado}`;
  });
}

// ---------------------------------------------------------------- MFCC
export function dibujarMfcc(lienzo, a, cabezal = null) {
  const { ctx, w, h } = preparar(lienzo);
  const x0 = MARGEN.izq, x1 = w - MARGEN.der, y0 = 4, y1 = h - 24;
  const { t0, t1, T } = rangoTiempo(a);
  const abs = a.mfcc.flat().map(Math.abs).sort((p, q) => p - q);
  const escala = abs[Math.floor(abs.length * 0.98)] || 1;
  const color = rampa(coloresMfcc());
  if (!a._imgMfcc || a._imgMfccTema !== css('--div-mid')) {
    a._imgMfcc = mapaCalor(a.mfcc, (v) => color(0.5 + 0.5 * Math.max(-1, Math.min(1, v / escala))), false);
    a._imgMfccTema = css('--div-mid');
  }
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(a._imgMfcc, x0, y0, x1 - x0, y1 - y0);
  const alto = (y1 - y0) / 13;
  ctx.fillStyle = css('--tinta-3');
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (const c of [1, 4, 7, 10, 13]) ctx.fillText(`c${c}`, x0 - 8, y0 + (c - 0.5) * alto);
  ejeTiempo(ctx, x0, x1, y1, t0, t1);
  if (cabezal !== null && cabezal >= t0 && cabezal <= t1) {
    const x = x0 + ((cabezal - t0) / (t1 - t0)) * (x1 - x0);
    ctx.strokeStyle = css('--guinda'); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke();
  }
  conTooltip(lienzo, (x, y) => {
    if (x < x0 || x > x1 || y < y0 || y > y1) return null;
    const i = Math.min(T - 1, Math.floor(((x - x0) / (x1 - x0)) * T));
    const c = Math.min(12, Math.floor((y - y0) / alto));
    return `${(t0 + i * a.salto).toFixed(2)} s, trama ${i + 1}\nc${c + 1} = ${a.mfcc[i][c].toFixed(2)}`;
  });
}
