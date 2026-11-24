// Captura del micrófono en el navegador y conversión de archivos a WAV PCM de 16 bits.
// No se aplica cancelación de eco, supresión de ruido ni control de ganancia: el
// preprocesamiento lo hace acustica.py, igual que con grabar.py.

const CODIGO_PROCESADOR = `
class Captura extends AudioWorkletProcessor {
  process(entradas) {
    const canales = entradas[0];
    if (canales && canales.length) {
      const n = canales[0].length, mezcla = new Float32Array(n);
      for (const c of canales) for (let i = 0; i < n; i++) mezcla[i] += c[i] / canales.length;
      this.port.postMessage(mezcla, [mezcla.buffer]);
    }
    return true;
  }
}
registerProcessor('captura', Captura);`;

export function wavDesdeMuestras(muestras, fs) {
  const n = muestras.length;
  const buffer = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buffer);
  const texto = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  texto(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); texto(8, 'WAVE');
  texto(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, fs, true); v.setUint32(28, fs * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  texto(36, 'data'); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const x = Math.max(-1, Math.min(1, muestras[i]));
    v.setInt16(44 + i * 2, Math.round(x * 32767), true);
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

export function describirMuestras(muestras, fs) {
  let pico = 0, saturadas = 0;
  for (const x of muestras) {
    const a = Math.abs(x);
    if (a > pico) pico = a;
    if (a >= 0.995) saturadas++;
  }
  return { duracion: muestras.length / fs, pico, saturadas: saturadas / Math.max(1, muestras.length), fs };
}

async function decodificar(arrayBuffer) {
  const ctx = new OfflineAudioContext(1, 1, 48000);
  const buf = await ctx.decodeAudioData(arrayBuffer);
  const mezcla = new Float32Array(buf.length);
  for (let c = 0; c < buf.numberOfChannels; c++) {
    const canal = buf.getChannelData(c);
    for (let i = 0; i < buf.length; i++) mezcla[i] += canal[i] / buf.numberOfChannels;
  }
  return { muestras: mezcla, fs: buf.sampleRate };
}

// Un WAV se envía tal cual (mismo resultado que en la terminal); otros formatos se convierten.
export async function prepararArchivo(archivo) {
  const esWav = /\.wav$/i.test(archivo.name) || /wav/.test(archivo.type);
  const bytes = await archivo.arrayBuffer();
  let info = null, blob = archivo, convertido = false;
  try {
    const { muestras, fs } = await decodificar(bytes.slice(0));
    info = describirMuestras(muestras, fs);
    if (!esWav) { blob = wavDesdeMuestras(muestras, fs); convertido = true; }
  } catch (e) {
    if (!esWav) throw new Error(`El navegador no pudo leer «${archivo.name}». Prueba con WAV, M4A, MP3 u OGG.`);
  }
  return { blob, info, convertido, nombre: archivo.name };
}

function mensajeMicrofono(error) {
  if (!navigator.mediaDevices) return 'Este navegador solo permite el micrófono en direcciones locales. Abre la interfaz desde http://127.0.0.1.';
  if (error?.name === 'NotAllowedError') return 'El navegador no tiene permiso para usar el micrófono. Actívalo desde el icono junto a la dirección y vuelve a intentar.';
  if (error?.name === 'NotFoundError') return 'No se encontró ningún micrófono conectado.';
  if (error?.name === 'NotReadableError') return 'Otro programa está usando el micrófono. Ciérralo y vuelve a intentar.';
  return `No se pudo abrir el micrófono: ${error?.message || error}`;
}

class Microfono {
  async abrir() {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error(mensajeMicrofono());
    try {
      this.flujo = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
    } catch (e) { throw new Error(mensajeMicrofono(e)); }
    this.ctx = new AudioContext();
    await this.ctx.resume();
    this.fuente = this.ctx.createMediaStreamSource(this.flujo);
    this.silencio = this.ctx.createGain();
    this.silencio.gain.value = 0;
    this.silencio.connect(this.ctx.destination);
    if (this.ctx.audioWorklet) {
      const url = URL.createObjectURL(new Blob([CODIGO_PROCESADOR], { type: 'text/javascript' }));
      await this.ctx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);
      this.nodo = new AudioWorkletNode(this.ctx, 'captura');
      this.nodo.port.onmessage = (e) => this.alTrozo?.(e.data);
    } else {
      this.nodo = this.ctx.createScriptProcessor(2048, 1, 1);
      this.nodo.onaudioprocess = (e) => this.alTrozo?.(new Float32Array(e.inputBuffer.getChannelData(0)));
    }
    this.fuente.connect(this.nodo);
    this.nodo.connect(this.silencio);
    return this.ctx.sampleRate;
  }

  cerrar() {
    try { this.fuente?.disconnect(); this.nodo?.disconnect(); } catch (_) { /* ya cerrado */ }
    this.flujo?.getTracks().forEach((t) => t.stop());
    this.ctx?.close().catch(() => {});
    this.alTrozo = null;
  }
}

// Widget completo: botón con anillo de avance, estado, medidor en vivo y duración.
export function crearGrabadora(contenedor, { alTerminar, alError, texto = 'Pulsa el botón y di una sola palabra.' }) {
  contenedor.innerHTML = `
    <button class="boton-grabar" type="button" aria-label="Grabar" data-estado="listo">
      <svg class="anillo" viewBox="0 0 98 98" aria-hidden="true">
        <circle class="fondo" cx="49" cy="49" r="46"></circle>
        <circle class="avance" cx="49" cy="49" r="46" stroke-dasharray="289" stroke-dashoffset="289"></circle>
      </svg>
      <span class="punto"></span>
    </button>
    <div class="estado-grabacion" role="status">${texto}</div>
    <canvas class="medidor" aria-hidden="true"></canvas>
    <div class="opciones-grabacion">
      <label>Duración <select class="duracion">
        <option value="1.5">1.5 s</option><option value="2.5" selected>2.5 s</option><option value="4">4 s</option>
      </select></label>
      <span class="atajo">o pulsa <kbd>Espacio</kbd></span>
    </div>`;
  const boton = contenedor.querySelector('.boton-grabar');
  const estado = contenedor.querySelector('.estado-grabacion');
  const anillo = contenedor.querySelector('.avance');
  const lienzo = contenedor.querySelector('.medidor');
  const selDuracion = contenedor.querySelector('.duracion');
  let mic = null, detener = null, ocupado = false;

  function ponerEstado(t, habla = false) { estado.textContent = t; estado.classList.toggle('habla', habla); }

  function medidor(niveles, total) {
    const dpr = window.devicePixelRatio || 1;
    const w = lienzo.clientWidth, h = lienzo.clientHeight;
    if (lienzo.width !== Math.round(w * dpr)) { lienzo.width = Math.round(w * dpr); lienzo.height = Math.round(h * dpr); }
    const ctx = lienzo.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const estilo = getComputedStyle(document.documentElement);
    ctx.fillStyle = estilo.getPropertyValue('--linea');
    ctx.fillRect(0, h / 2 - 0.5, w, 1);
    const paso = w / total;
    niveles.forEach((nivel, i) => {
      const alto = Math.max(1, Math.min(1, nivel * 1.6) * (h - 4));
      ctx.fillStyle = nivel >= 0.99 ? estilo.getPropertyValue('--mal') : estilo.getPropertyValue('--guinda');
      ctx.fillRect(i * paso, (h - alto) / 2, Math.max(1, paso - 1), alto);
    });
  }

  async function iniciar() {
    if (ocupado) { detener?.(); return; }
    ocupado = true;
    const segundos = parseFloat(selDuracion.value);
    boton.dataset.estado = 'grabando';
    boton.setAttribute('aria-label', 'Detener');
    ponerEstado('Abriendo el micrófono…');
    mic = new Microfono();
    try {
      const fs = await mic.abrir();
      const total = Math.ceil(segundos / 0.02), porBarra = Math.round(fs * 0.02);
      const objetivo = Math.round(segundos * fs);
      const trozos = [], niveles = [];
      let recibidas = 0, acumulado = 0, enBarra = 0, empezo = false;
      await new Promise((resolver) => {
        detener = resolver;
        mic.alTrozo = (trozo) => {
          if (!empezo) { empezo = true; ponerEstado('Habla', true); }
          const falta = objetivo - recibidas;
          const util = trozo.length > falta ? trozo.subarray(0, falta) : trozo;
          trozos.push(util); recibidas += util.length;
          for (const x of util) {
            acumulado = Math.max(acumulado, Math.abs(x)); enBarra++;
            if (enBarra >= porBarra) { niveles.push(acumulado); acumulado = 0; enBarra = 0; }
          }
          anillo.style.strokeDashoffset = String(289 * (1 - recibidas / objetivo));
          medidor(niveles, total);
          if (recibidas >= objetivo) resolver();
        };
      });
      mic.cerrar();
      const muestras = new Float32Array(recibidas);
      let o = 0;
      for (const t of trozos) { muestras.set(t, o); o += t.length; }
      if (recibidas < fs * 0.2) throw new Error('La toma quedó demasiado corta. Graba de nuevo.');
      const info = describirMuestras(muestras, fs);
      ponerEstado(info.pico < 0.005 ? 'Casi no se oyó nada. Acércate al micrófono.' : 'Toma lista. Escúchala antes de usarla.');
      await alTerminar(wavDesdeMuestras(muestras, fs), info);
    } catch (e) {
      mic?.cerrar();
      ponerEstado('No se grabó nada.');
      alError?.(e.message || String(e));
    } finally {
      ocupado = false; detener = null;
      boton.dataset.estado = 'listo';
      boton.setAttribute('aria-label', 'Grabar');
      anillo.style.strokeDashoffset = '289';
    }
  }

  boton.addEventListener('click', iniciar);
  return { iniciar, ponerEstado, get ocupado() { return ocupado; }, limpiar() { medidor([], 1); } };
}
