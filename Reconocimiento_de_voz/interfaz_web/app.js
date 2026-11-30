import { crearGrabadora, prepararArchivo } from './grabadora.js';
import {
  dibujarOnda, dibujarMel, dibujarMfcc, rampa, rgbTexto, luminancia,
  gradienteCss, coloresSonograma, coloresMfcc,
} from './graficas.js';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (t) => String(t ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const q = (o) => new URLSearchParams(Object.entries(o).filter(([, v]) => v != null && v !== '')).toString();
const pct = (x, d = 1) => `${(x * 100).toFixed(d)} %`;
const num = (x, d = 2) => x.toFixed(d).replace('-', '−');

const DIGITOS = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9,
  cero: 0, uno: 1, dos: 2, tres: 3, cuatro: 4, cinco: 5, seis: 6, siete: 7, ocho: 8, nueve: 9, diez: 10, ten: 10,
};
const GLOSA = { zero: 'cero', one: 'uno', two: 'dos', three: 'tres', four: 'cuatro', five: 'cinco', six: 'seis', seven: 'siete', eight: 'ocho', nine: 'nueve' };
const VOCABULARIOS = {
  es: ['cero', 'uno', 'dos', 'tres', 'cuatro', 'cinco', 'seis', 'siete', 'ocho', 'nueve', 'diez'],
  en: ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'],
};
const ordenDigitos = (a, b) => (DIGITOS[a] ?? 99) - (DIGITOS[b] ?? 99) || a.localeCompare(b);
const MODELOS = { HMM: 'es-hmm', HMM_GMM: 'es-gmm', SVM: 'es-svm', MLP: 'es-mlp' };
const NOMBRE = { HMM: 'HMM', HMM_GMM: 'HMM-GMM', SVM: 'SVM', MLP: 'MLP' };
const femenino = (m) => m === 'SVM' || m === 'MLP';
const del = (m) => (femenino(m) ? `de la ${NOMBRE[m] || m}` : `del ${NOMBRE[m] || m}`);
const elModelo = (m) => (femenino(m) ? `la ${NOMBRE[m] || m}` : `el ${NOMBRE[m] || m}`);
// Modelos presentes en un análisis o en una fila de mis_pruebas.csv.
const votosDe = (a) => [
  ['HMM', a.hmm?.prediccion, '5 estados, 1 gaussiana'],
  ['HMM_GMM', a.hmm_gmm?.prediccion, '5 estados, 3 gaussianas'],
  ['SVM', a.svm?.prediccion, 'resumen en tres tercios'],
  ['MLP', a.mlp?.prediccion, 'red neuronal 128-64'],
].filter(([, p]) => p);
const columnasPrueba = (filas) => ['HMM', 'HMM_GMM', 'SVM', 'MLP'].filter((m) => m === 'HMM' || m === 'SVM' || filas.some((f) => f['prediccion_' + m]));
const reconocida = (f) => ['HMM', 'HMM_GMM', 'SVM', 'MLP'].some((m) => f['prediccion_' + m]);

const estado = {
  modelos: null, lista: [], corpus: [], resultados: [], ejemplos: [], vista: 'reconocer',
  analisis: null, palabra: null, fuente: null, urlBlob: null,
};

function pref(clave, valor) {
  try {
    if (valor === undefined) return localStorage.getItem('reconocedor.' + clave);
    localStorage.setItem('reconocedor.' + clave, valor);
  } catch (_) { /* almacenamiento no disponible */ }
  return null;
}

async function api(ruta, { metodo = 'GET', cuerpo = null, json = null } = {}) {
  const opciones = { method: metodo, headers: {} };
  if (metodo === 'POST') opciones.headers['X-Interfaz'] = '1';
  if (json) { opciones.body = JSON.stringify(json); opciones.headers['Content-Type'] = 'application/json'; }
  else if (cuerpo) { opciones.body = cuerpo; opciones.headers['Content-Type'] = 'audio/wav'; }
  let r;
  try { r = await fetch(ruta, opciones); }
  catch (_) { throw new Error('Se perdió la conexión con interfaz.py. Revisa que su ventana siga abierta.'); }
  const datos = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(datos.error || `El servidor respondió ${r.status}.`);
  return datos;
}

let temporizadorAviso = null;
function avisar(texto, error = false) {
  let el = $('.mensaje-flotante');
  if (!el) { el = document.createElement('div'); el.className = 'mensaje-flotante'; el.setAttribute('role', 'status'); document.body.append(el); }
  el.textContent = texto;
  el.classList.toggle('error', error);
  el.hidden = false;
  clearTimeout(temporizadorAviso);
  temporizadorAviso = setTimeout(() => { el.hidden = true; }, error ? 7000 : 3500);
}
const fallo = (e) => avisar(e.message || String(e), true);

const vocabulario = () => (estado.lista.find((m) => m.ruta === estado.modelos)?.palabras || []).slice().sort(ordenDigitos);
const glosa = (p) => (GLOSA[p] ? ` <small>${GLOSA[p]}</small>` : '');

function opciones(select, valores, actual, etiqueta = (v) => v) {
  select.innerHTML = valores.map((v) => `<option value="${esc(v)}">${esc(etiqueta(v))}</option>`).join('');
  if (valores.includes(actual)) select.value = actual;
}

// ================================================================ pestañas
function mostrarVista(nombre) {
  estado.vista = nombre;
  $$('.pestana').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.vista === nombre)));
  $$('main > .vista').forEach((v) => { v.hidden = v.id !== `vista-${nombre}`; });
  if (history.replaceState) history.replaceState(null, '', '#' + nombre);
  if (nombre === 'pruebas') cargarMisPruebas().catch(fallo);
  if (nombre === 'resultados') cargarResultados().catch(fallo);
  if (nombre === 'corpus') cargarCorpus().catch(fallo);
  if (nombre === 'reconocer') requestAnimationFrame(() => dibujarCadena());
}

// ================================================================ estado general
async function cargarEstado() {
  const e = await api('/api/estado');
  Object.assign(estado, { lista: e.modelos, corpus: e.corpus, resultados: e.resultados, ejemplos: e.ejemplos });
  const sel = $('#modelos');
  if (!e.modelos.length) {
    sel.innerHTML = '<option value="">Sin modelos: entrena primero</option>';
    estado.modelos = null;
  } else {
    sel.innerHTML = e.modelos.map((m) => `<option value="${esc(m.ruta)}">${esc(m.carpeta)}${m.error ? ' (no se pudo abrir)' : ''}</option>`).join('');
    const guardado = pref('modelos');
    const elegido = [estado.modelos, guardado].find((r) => e.modelos.some((m) => m.ruta === r && !m.error))
      || e.modelos.find((m) => !m.error)?.ruta || e.modelos[0].ruta;
    sel.value = elegido;
    estado.modelos = elegido;
  }
  actualizarTituloModelos();
  llenarSelectorCorpus();
  pintarEjemplos();
  llenarDicha();
}

function actualizarTituloModelos() {
  const m = estado.lista.find((x) => x.ruta === estado.modelos);
  $('#modelos').title = m ? `${m.ruta}\nVocabulario: ${(m.palabras || []).slice().sort(ordenDigitos).join(', ')}\nEntrenados: ${m.fecha}` : '';
}

async function cambiarModelos(ruta) {
  estado.modelos = ruta;
  pref('modelos', ruta);
  actualizarTituloModelos();
  llenarDicha();
  llenarPalabraPruebas();
  const f = estado.fuente;
  if (!f) return;
  try {
    if (f.tipo === 'ruta') await analizarRuta(f.ruta, true);
    else await analizarBlob(f.blob, f.origen, true);
  } catch (e) { fallo(e); }
}

// ================================================================ reconocer
const grabReconocer = crearGrabadora($('#grab-reconocer'), {
  texto: 'Pulsa el botón y di una palabra del vocabulario seleccionado.',
  alTerminar: (blob) => analizarBlob(blob, { etiqueta: 'Grabación del micrófono' }).catch(fallo),
  alError: fallo,
});

async function analizarRuta(ruta, conservar = false) {
  if (!estado.modelos) throw new Error('No hay modelos entrenados. Entrena en «Corpus y entrenamiento».');
  const a = await api('/api/analizar?' + q({ ruta, modelos: estado.modelos }));
  estado.fuente = { tipo: 'ruta', ruta };
  mostrarAnalisis(a, '/api/audio?' + q({ ruta }), null, conservar);
}

async function analizarBlob(blob, origen, conservar = false) {
  if (!estado.modelos) throw new Error('No hay modelos entrenados. Entrena en «Corpus y entrenamiento».');
  const a = await api('/api/analizar?' + q({ modelos: estado.modelos }), { metodo: 'POST', cuerpo: blob });
  estado.fuente = { tipo: 'blob', blob, origen };
  if (estado.urlBlob && !conservar) URL.revokeObjectURL(estado.urlBlob);
  if (!conservar || !estado.urlBlob) estado.urlBlob = URL.createObjectURL(blob);
  mostrarAnalisis(a, estado.urlBlob, origen, conservar);
}

function mostrarAnalisis(a, urlAudio, origen, conservar = false) {
  const anterior = estado.analisis;
  estado.analisis = a;
  a.origen = origen;
  estado.palabra = a.hmm.prediccion;
  llenarDicha(conservar && anterior ? $('#dicha').value : a.referencia);
  $('#resultado-vacio').hidden = true;
  $('#resultado-lleno').hidden = false;
  $('#puntajes').hidden = false;
  $('#cadena').hidden = false;
  const audio = $('#reproductor');
  if (audio.getAttribute('src') !== urlAudio) audio.src = urlAudio;
  pintarResultado();
  dibujarCadena();
}

function llenarDicha(valor) {
  const sel = $('#dicha');
  const actual = valor === undefined ? sel.value : valor;
  const voc = vocabulario();
  sel.innerHTML = '<option value="">sin indicar</option>' + voc.map((p) => `<option value="${esc(p)}">${esc(p)}</option>`).join('');
  sel.value = voc.includes(actual) ? actual : '';
}

function pintarResultado() {
  const a = estado.analisis;
  if (!a) return;
  const ref = $('#dicha').value || null;
  const votos = votosDe(a);
  $('#veredicto').style.gridTemplateColumns = `repeat(${votos.length}, 1fr)`;
  $('#veredicto').classList.toggle('muchos', votos.length > 2);
  $('#veredicto').innerHTML = votos.map(([m, p, sub]) => {
    const cifra = DIGITOS[p];
    const marca = ref ? `<span class="marca-acierto ${p === ref ? 'si' : 'no'}">${p === ref ? 'Acierta' : 'Falla'}</span>` : '';
    return `<div class="voto ${MODELOS[m]}">
      <div class="modelo">${NOMBRE[m]} <small>${sub}</small></div>${marca}
      <div class="cifra ${cifra === undefined ? 'palabra-larga' : ''}" aria-hidden="true">${cifra ?? esc(p)}</div>
      <div class="nombre">${esc(p)}${glosa(p)}</div></div>`;
  }).join('');
  const lista = (ms) => ms.map(elModelo).join(', ').replace(/, ([^,]*)$/, ' y $1');
  const todos = votos.length === 2 ? 'Los dos modelos' : `Los ${votos.length} modelos`;
  let mensaje;
  if (ref) {
    const bien = votos.filter(([, p]) => p === ref).map(([m]) => m);
    const mal = votos.filter(([, p]) => p !== ref).map(([m, p]) => `${elModelo(m)} eligió «${p}»`);
    if (!mal.length) mensaje = `${todos} aciertan: la palabra es «${ref}».`;
    else if (!bien.length) mensaje = `Ninguno acierta. La palabra es «${ref}»: ${mal.join(', ')}.`;
    else mensaje = `Aciertan ${lista(bien)}; ${mal.join(', ')} en lugar de «${ref}».`;
  } else {
    const distintas = new Set(votos.map(([, p]) => p));
    mensaje = distintas.size === 1 ? `${todos} eligen «${votos[0][1]}».`
      : 'Los modelos no coinciden. Escucha la toma e indica la palabra dicha para ver cuál acierta.';
  }
  $('#mensaje').textContent = mensaje;
  const avisos = [...a.advertencias.map((t) => `<div class="aviso">${esc(t)}</div>`)];
  if (a.nota) avisos.push(`<div class="aviso nota">${esc(a.nota)}</div>`);
  $('#avisos').innerHTML = avisos.join('');
  const datos = [
    ['Origen', a.archivo || a.origen?.etiqueta || 'Audio subido'],
    a.hablante ? ['Voz', a.hablante] : null,
    ['Original', `${a.entrada.fs / 1000} kHz${a.entrada.canales > 1 ? `, ${a.entrada.canales} canales` : ''}`],
    ['Duración', `${a.entrada.duracion.toFixed(2)} s`],
    ['Recorte', `${a.recorte.inicio.toFixed(2)} a ${a.recorte.fin.toFixed(2)} s, ${a.logmel.length} tramas`],
  ].filter(Boolean);
  $('#datos-toma').innerHTML = datos.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join('');
  pintarPuntajes(ref);
}

function pintarPuntajes(ref) {
  const a = estado.analisis;
  const hmm = Object.entries(a.hmm.puntajes).sort((x, y) => y[1] - x[1]);
  const max = hmm[0][1], min = hmm[hmm.length - 1][1];
  $('#barras-hmm').innerHTML = hmm.map(([p, v], i) => `
    <li class="elegible ${i === 0 ? 'gana' : ''} ${p === estado.palabra ? 'seleccion' : ''}" data-palabra="${esc(p)}" tabindex="0"
        title="Ver la alineación del HMM de «${esc(p)}»">
      <span class="etiqueta">${esc(p)}${p === ref ? '<span class="ref">dicha</span>' : ''}</span>
      <span class="pista"><span class="relleno" style="width:${(6 + 94 * (v - min) / ((max - min) || 1)).toFixed(1)}%"></span></span>
      <span class="valor">${num(v)}</span></li>`).join('');
  $('#explica-hmm').textContent = `Log-verosimilitud media por trama del mejor camino de Viterbi en el HMM de cada palabra; gana el valor más alto. Ventaja sobre la segunda opción: ${num(hmm[0][1] - hmm[1][1])}. Elige una palabra para ver cómo la alinea su HMM.`;
  const svm = Object.entries(a.svm.puntajes).sort((x, y) => y[1] - x[1]);
  const n = svm.length, tope = Math.max(n - 1, svm[0][1]);
  $('#barras-svm').innerHTML = svm.map(([p, v]) => `
    <li class="${p === a.svm.prediccion ? 'gana' : ''}">
      <span class="etiqueta">${esc(p)}${p === ref ? '<span class="ref">dicha</span>' : ''}</span>
      <span class="pista"><span class="relleno" style="width:${(100 * Math.max(0, v) / tope).toFixed(1)}%"></span></span>
      <span class="valor">${num(v, 1)}</span></li>`).join('');
  $('#explica-svm').textContent = `La SVM compara cada par de palabras (${n * (n - 1) / 2} fronteras). El valor indica cuántos duelos gana cada palabra, de 0 a ${n - 1}, con un ajuste por la distancia a la frontera. Ventaja sobre la segunda: ${num(svm[0][1] - svm[1][1], 1)}.`;
}

function elegirAlineacion(palabra) {
  estado.palabra = palabra;
  pintarPuntajes($('#dicha').value || null);
  dibujarCadena();
}

function dibujarCadena(cabezal = null) {
  const a = estado.analisis;
  if (!a || $('#cadena').hidden || estado.vista !== 'reconocer') return;
  dibujarOnda($('#lienzo-onda'), a, cabezal);
  dibujarMel($('#lienzo-mel'), a, estado.palabra, cabezal);
  dibujarMfcc($('#lienzo-mfcc'), a, cabezal);
  $('#rampa-mel').style.background = gradienteCss(coloresSonograma());
  $('#rampa-mfcc').style.background = gradienteCss(coloresMfcc());
  const gana = estado.palabra === a.hmm.prediccion;
  $('#explica-alineacion').textContent = `Energía de la palabra recortada, con frecuencias graves abajo. La franja superior muestra cómo el HMM de «${estado.palabra}»${gana ? ', el ganador,' : ''} reparte las tramas entre sus 5 estados: cada estado cubre una etapa de la palabra y puede alargarse si esa etapa dura más.`;
}

function animarCabezal() {
  const audio = $('#reproductor');
  const paso = () => {
    dibujarCadena(audio.currentTime);
    if (!audio.paused && !audio.ended) requestAnimationFrame(paso);
  };
  requestAnimationFrame(paso);
}

function llenarSelectorCorpus() {
  const sel = $('#sc-corpus');
  const actual = sel.value || 'datos';
  opciones(sel, estado.corpus.map((c) => c.ruta), actual);
  cambiarCorpusSelector().catch(fallo);
}

let arbolCorpus = null;
async function cambiarCorpusSelector() {
  const ruta = $('#sc-corpus').value;
  if (!ruta) { $('#sc-analizar').disabled = true; return; }
  arbolCorpus = await api('/api/corpus?' + q({ ruta }));
  const particiones = ['prueba', 'entrenamiento'].filter((p) => Object.keys(arbolCorpus.particiones[p]).length);
  opciones($('#sc-particion'), particiones, $('#sc-particion').value);
  cambiarParticionSelector();
}
function cambiarParticionSelector() {
  const voces = Object.keys(arbolCorpus.particiones[$('#sc-particion').value] || {}).sort();
  opciones($('#sc-voz'), voces, $('#sc-voz').value);
  cambiarVozSelector();
}
function cambiarVozSelector() {
  const palabras = Object.keys(arbolCorpus.particiones[$('#sc-particion').value]?.[$('#sc-voz').value] || {}).sort(ordenDigitos);
  opciones($('#sc-palabra'), palabras, $('#sc-palabra').value);
  cambiarPalabraSelector();
}
function cambiarPalabraSelector() {
  const tomas = arbolCorpus.particiones[$('#sc-particion').value]?.[$('#sc-voz').value]?.[$('#sc-palabra').value] || [];
  opciones($('#sc-toma'), tomas, $('#sc-toma').value, (t) => `toma ${t.replace('.wav', '')}`);
  $('#sc-analizar').disabled = !tomas.length;
}
function rutaSelector() {
  return [$('#sc-corpus').value, $('#sc-particion').value, $('#sc-voz').value, $('#sc-palabra').value, $('#sc-toma').value].join('/');
}

function pintarEjemplos() {
  $('#ejemplos').innerHTML = estado.ejemplos.map((e) =>
    `<button class="ejemplo" data-ruta="${esc(e.ruta)}">${esc(e.titulo)}<span>${esc(e.ruta)}</span></button>`).join('');
}

async function abrirArchivo(archivo) {
  if (!archivo) return;
  const r = await prepararArchivo(archivo);
  await analizarBlob(r.blob, {
    etiqueta: r.convertido ? `${r.nombre} (convertido a WAV en el navegador)` : r.nombre,
  });
}

// ================================================================ mis pruebas
const mp = { filas: [], blob: null, info: null, reproductor: new Audio() };

const grabPruebas = crearGrabadora($('#grab-pruebas'), {
  texto: 'Elige la palabra, pulsa el botón y dila una vez.',
  alTerminar: (blob, info) => previaPrueba(blob, info, 'Grabación del micrófono'),
  alError: fallo,
});

async function cargarMisPruebas() {
  const d = await api('/api/mis_pruebas');
  mp.filas = d.filas;
  llenarPalabraPruebas();
  pintarTablaPruebas();
}

function llenarPalabraPruebas() {
  const sel = $('#mp-palabra');
  const voc = vocabulario();
  const hechas = new Set(mp.filas.filter(reconocida).map((f) => f.referencia));
  const actual = voc.includes(sel.value) ? sel.value : (voc.find((p) => !hechas.has(p)) || voc[0]);
  opciones(sel, voc, actual, (p) => `${p}${hechas.has(p) ? '  (ya grabada)' : ''}`);
}

function chipsCalidad(info) {
  if (!info) return '<span class="chip">No se pudo medir el nivel; se revisará al guardar.</span>';
  const chips = [`<span class="chip">${info.duracion.toFixed(2)} s</span>`, `<span class="chip">${info.fs / 1000} kHz</span>`];
  if (info.pico < 0.005) chips.push('<span class="chip mal">Volumen insuficiente</span>');
  else chips.push(`<span class="chip">pico ${pct(info.pico, 0)}</span>`);
  if (info.saturadas > 0.001) chips.push('<span class="chip aviso">Posible saturación: escucha si hay distorsión</span>');
  return chips.join('');
}

function previaPrueba(blob, info, origen) {
  mp.blob = blob; mp.info = info;
  const audio = $('#mp-audio');
  if (audio.src.startsWith('blob:')) URL.revokeObjectURL(audio.src);
  audio.src = URL.createObjectURL(blob);
  $('#mp-chips').innerHTML = `<span class="chip">${esc(origen)}</span>` + chipsCalidad(info);
  $('#mp-guardar').disabled = Boolean(info && info.pico < 0.005);
  $('#mp-previa').hidden = false;
  $('#mp-ultimo').hidden = true;
  $('#mp-guardar').focus();
}

function descartarPrueba() {
  mp.blob = null;
  $('#mp-previa').hidden = true;
  grabPruebas.limpiar();
  grabPruebas.ponerEstado('Toma descartada. Graba de nuevo cuando quieras.');
}

async function guardarPrueba() {
  if (!mp.blob) return;
  const boton = $('#mp-guardar');
  boton.disabled = true;
  try {
    const referencia = $('#mp-palabra').value;
    const r = await api('/api/mis_pruebas?' + q({ referencia, modelos: estado.modelos, observacion: $('#mp-observacion').value }),
      { metodo: 'POST', cuerpo: mp.blob });
    mp.blob = null;
    $('#mp-previa').hidden = true;
    $('#mp-observacion').value = '';
    grabPruebas.limpiar();
    grabPruebas.ponerEstado(`Guardada como ${r.fila.archivo}.`);
    $('#mp-palabra').selectedIndex = -1;
    const marca = (p) => `<span class="${p === referencia ? 'si' : 'no'}">${p === referencia ? '✓' : '✗'}</span>`;
    $('#mp-ultimo').innerHTML = `
      <strong>${esc(r.fila.archivo)}: dijiste «${esc(referencia)}»</strong>
      <div class="fila">${votosDe(r.analisis).map(([m, p]) => `<span class="pred ${MODELOS[m]}">${NOMBRE[m]}: ${esc(p)} ${marca(p)}</span>`).join(' ')}</div>
      <button class="boton chico" id="mp-ver">Ver análisis completo</button>`;
    $('#mp-ultimo').hidden = false;
    $('#mp-ver').onclick = () => {
      estado.fuente = { tipo: 'ruta', ruta: r.analisis.archivo };
      mostrarVista('reconocer');
      mostrarAnalisis(r.analisis, '/api/audio?' + q({ ruta: r.analisis.archivo }));
    };
    await cargarMisPruebas();
  } catch (e) { fallo(e); } finally { boton.disabled = false; }
}

function pintarTablaPruebas() {
  const marca = (p, ref) => (p ? `<span class="pred">${esc(p)} <span class="${p === ref ? 'si' : 'no'}">${p === ref ? '✓' : '✗'}</span></span>` : '<span class="texto-3">sin dato</span>');
  const cols = columnasPrueba(mp.filas);
  $('#mp-cabecera').innerHTML = `<th>Palabra</th><th>Archivo</th><th></th>${cols.map((m) => `<th class="${MODELOS[m]}">${NOMBRE[m]}</th>`).join('')}<th>Observación</th><th></th>`;
  $('#mp-tabla').innerHTML = mp.filas.map((f, i) => {
    const hecha = reconocida(f);
    let accion = '';
    if (f.ruta && !hecha) accion = `<button class="boton chico" data-reconocer="${esc(f.archivo)}">Reconocer</button>`;
    else if (!f.ruta && !hecha) accion = `<button class="boton chico" data-grabar="${esc(f.referencia)}">Grabar</button>`;
    else if (f.ruta) accion = `<button class="boton discreto chico" data-analizar="${esc(f.ruta)}">Ver análisis</button>`;
    return `<tr class="${hecha ? '' : 'pendiente'}">
      <td><strong>${esc(f.referencia)}</strong></td>
      <td>${esc(f.archivo)}</td>
      <td>${f.ruta ? `<button class="reproducir" data-sonar="${esc(f.ruta)}" aria-label="Escuchar ${esc(f.archivo)}">▶</button>` : ''}</td>
      ${cols.map((m) => `<td>${hecha ? marca(f['prediccion_' + m], f.referencia) : ''}</td>`).join('')}
      <td><input type="text" data-observacion="${esc(f.archivo)}" value="${esc(f.observacion)}" aria-label="Observación de ${esc(f.archivo)}"></td>
      <td>${accion}</td></tr>`;
  }).join('') || `<tr><td colspan="${cols.length + 5}" class="texto-2">mis_pruebas.csv está vacío. La primera toma que guardes crea la tabla.</td></tr>`;
  const validas = mp.filas.filter((f) => f.referencia && reconocida(f));
  const n = validas.length;
  const aciertos = (col) => validas.filter((f) => f[col] === f.referencia).length;
  $('#resumen-pruebas').innerHTML = n ? cols.map((m) => `
    <div class="cifra-resumen ${MODELOS[m]}"><strong>${aciertos('prediccion_' + m)} de ${n}</strong><span>aciertos ${del(m)}</span></div>`).join('')
    : '<span class="texto-2">Aún no hay tomas reconocidas.</span>';
}

// ================================================================ resultados
const res = { datos: null, filtro: 'todas', voz: '', celda: null, visibles: 30 };

async function cargarResultados(carpeta) {
  const sel = $('#res-carpeta');
  const elegido = carpeta || sel.value || pref('resultados') || estado.resultados[0];
  opciones(sel, estado.resultados, elegido);
  if (!estado.resultados.length) {
    $('#res-contenido').innerHTML = '<div class="panel"><h3>Sin resultados</h3><p class="texto-2">Entrena y evalúa un corpus en «Corpus y entrenamiento» para generar metricas.json.</p></div>';
    return;
  }
  res.datos = await api('/api/resultados?' + q({ ruta: sel.value }));
  pref('resultados', sel.value);
  Object.assign(res, { filtro: 'todas', voz: '', celda: null, visibles: 30 });
  pintarResultados();
}

function pintarResultados() {
  const d = res.datos;
  const modelos = Object.keys(d.metricas);
  const usar = d.modelos && d.modelos !== estado.modelos
    ? `<button class="boton chico" id="res-usar">Usar estos modelos para reconocer</button>` : '';
  const resumen = modelos.map((m) => {
    const x = d.metricas[m];
    return `<div class="resumen-modelo ${MODELOS[m] || ''}">
      <div class="nombre">${m}</div>
      <div class="grande">${(x.accuracy * 100).toFixed(1)}<small> %</small></div>
      <dl><div><dt>Aciertos</dt><dd>${x.aciertos} de ${x.N}</dd></div><div><dt>WER</dt><dd>${pct(x.WER)}</dd></div><div><dt>Sustituciones</dt><dd>${x.S}</dd></div></dl></div>`;
  }).join('');
  const voces = {};
  for (const p of d.predicciones) {
    const v = (voces[p.hablante] ||= { N: 0 });
    v.N++;
    for (const m of modelos) v[m] = (v[m] || 0) + (p[m] === p.referencia ? 1 : 0);
  }
  const porVoz = Object.entries(voces).sort().map(([voz, v]) => `
    <div class="hablante-fila"><span class="nombre-voz">${esc(voz)}</span><div class="pares">
      ${modelos.map((m) => `<div class="par ${MODELOS[m] || ''}" title="${m}: ${v[m]} de ${v.N}">
        <span class="pista"><span class="relleno" style="width:${(100 * v[m] / v.N).toFixed(1)}%"></span></span>
        <span class="valor">${m} ${pct(v[m] / v.N, 0)}</span></div>`).join('')}
    </div></div>`).join('');
  const leyenda = `<div class="leyenda-modelos">${modelos.map((m) => `<span class="${MODELOS[m] || ''}">${m}</span>`).join('')}</div>`;
  $('#res-contenido').innerHTML = `
    <section class="panel">
      <div class="fila" style="justify-content:space-between;margin-bottom:16px"><h3>Aciertos con voces nuevas</h3>${usar}</div>
      <div class="resumen-modelos">${resumen}</div>
    </section>
    <section class="panel">
      <div class="fila" style="justify-content:space-between;margin-bottom:6px"><h3>Por voz de prueba</h3>${leyenda}</div>
      <p class="texto-2" style="margin-bottom:16px">Las voces de prueba nunca se usaron para ajustar los modelos.</p>
      <div class="por-hablante">${porVoz || '<span class="texto-2">Sin predicciones.</span>'}</div>
    </section>
    <div class="matrices">${modelos.filter((m) => d.confusion[m]).map((m) => matrizHtml(m, d.confusion[m])).join('')}</div>
    <section class="panel" id="res-tabla-panel"></section>`;
  $('#res-usar')?.addEventListener('click', async () => { $('#modelos').value = d.modelos; await cambiarModelos(d.modelos); pintarResultados(); avisar(`Ahora se reconoce con ${d.modelos}.`); });
  $$('.celda', $('#res-contenido')).forEach((c) => c.addEventListener('click', () => {
    const clave = `${c.dataset.modelo}|${c.dataset.real}|${c.dataset.pred}`;
    res.celda = res.celda === clave ? null : clave;
    res.visibles = 30;
    $$('.celda').forEach((x) => x.classList.toggle('activa', res.celda === `${x.dataset.modelo}|${x.dataset.real}|${x.dataset.pred}`));
    pintarTablaResultados();
    if (res.celda) $('#res-tabla-panel').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }));
  pintarTablaResultados();
}

function coloresMatriz(modelo) {
  const oscuro = matchMedia('(prefers-color-scheme: dark)').matches;
  if (modelo === 'HMM_GMM') return oscuro ? ['#16302a', '#1f6b57', '#2fa387', '#9fe0cd'] : ['#e4f5f0', '#86d1bd', '#1f8a6f', '#0b4a3a'];
  if (modelo === 'MLP') return oscuro ? ['#2a1d36', '#5b3a85', '#9466d1', '#d3bcf2'] : ['#f1eafb', '#bfa2e8', '#7a4cc2', '#3d1f6e'];
  if (modelo === 'SVM') return oscuro ? ['#2e2018', '#7a3415', '#d95926', '#f6b493'] : ['#fdeee6', '#f3a27f', '#d4541f', '#7a2b0b'];
  return oscuro ? ['#18263a', '#24528f', '#3987e5', '#9ec5f4'] : ['#e8f1fc', '#86b6ef', '#2a78d6', '#0d366b'];
}

function matrizHtml(modelo, { etiquetas, matriz }) {
  const orden = etiquetas.map((e, i) => [e, i]).sort((a, b) => ordenDigitos(a[0], b[0]));
  const color = rampa(coloresMatriz(modelo));
  const n = orden.length;
  const corto = (e) => (DIGITOS[e] !== undefined ? String(DIGITOS[e]) : e.slice(0, 4));
  let celdas = `<span></span>${orden.map(([e]) => `<span class="cab" title="${esc(e)}">${esc(corto(e))}</span>`).join('')}`;
  for (const [real, i] of orden) {
    const total = matriz[i].reduce((s, v) => s + v, 0) || 1;
    celdas += `<span class="cab fila-cab" title="${esc(real)}">${esc(real)}</span>`;
    for (const [pred, j] of orden) {
      const v = matriz[i][j];
      const fondo = color(v / total);
      const estilo = v ? `background:${rgbTexto(fondo)};color:${luminancia(fondo) < 0.55 ? '#fff' : '#1c2230'}` : 'background:var(--papel)';
      celdas += `<span class="celda ${v ? '' : 'cero'}" style="${estilo}" data-modelo="${modelo}" data-real="${esc(real)}" data-pred="${esc(pred)}"
        title="Real «${esc(real)}», predicha «${esc(pred)}»: ${v} de ${total} (${pct(v / total, 0)})">${v}</span>`;
    }
  }
  return `<section class="panel matriz ${MODELOS[modelo] || ''}">
    <h3>Confusiones ${del(modelo)}</h3>
    <p class="explica">Filas: palabra dicha. Columnas: palabra elegida. La diagonal son los aciertos; elige una celda para ver esas tomas.</p>
    <div class="rejilla" style="grid-template-columns:64px repeat(${n}, minmax(0,1fr))">${celdas}</div>
    <p class="eje-matriz" style="text-align:right;margin-top:6px">columnas: palabra elegida (0 a 9)</p></section>`;
}

function pintarTablaResultados() {
  const d = res.datos;
  const modelos = Object.keys(d.metricas);
  let filas = d.predicciones;
  if (res.celda) {
    const [m, real, pred] = res.celda.split('|');
    filas = filas.filter((p) => p.referencia === real && p[m] === pred);
  } else {
    if (res.filtro === 'HMM' || res.filtro === 'SVM') filas = filas.filter((p) => p[res.filtro] !== p.referencia);
    if (res.filtro === 'desacuerdo') filas = filas.filter((p) => p.HMM !== p.SVM);
  }
  if (res.voz) filas = filas.filter((p) => p.hablante === res.voz);
  const voces = [...new Set(d.predicciones.map((p) => p.hablante))].sort();
  const marca = (p, ref) => `<span class="pred">${esc(p)} <span class="${p === ref ? 'si' : 'no'}">${p === ref ? '✓' : '✗'}</span></span>`;
  const filtros = [['todas', 'Todas'], ['HMM', 'Errores del HMM'], ['SVM', 'Errores de la SVM'], ['desacuerdo', 'Desacuerdos']];
  let titulo = `${filas.length} tomas`;
  if (res.celda) { const [m, real, pred] = res.celda.split('|'); titulo = `${filas.length} tomas de «${real}» que ${elModelo(m)} leyó como «${pred}»`; }
  $('#res-tabla-panel').innerHTML = `
    <div class="fila" style="justify-content:space-between;margin-bottom:12px"><h3>${esc(titulo)}</h3>
      ${d.corpus ? '' : '<span class="texto-2 pequeno">No encontré el corpus de estas tomas en el proyecto; no se pueden escuchar.</span>'}</div>
    <div class="filtros">
      ${res.celda ? '<button class="boton chico" id="res-quitar">Quitar el filtro de la matriz</button>' : `<div class="segmentado" role="group" aria-label="Filtrar tomas">${filtros.map(([k, t]) => `<button aria-pressed="${res.filtro === k}" data-filtro="${k}">${t}</button>`).join('')}</div>`}
      <select id="res-voz" aria-label="Voz"><option value="">todas las voces</option>${voces.map((v) => `<option ${v === res.voz ? 'selected' : ''}>${esc(v)}</option>`).join('')}</select>
    </div>
    <div class="tabla-desplazable"><table>
      <thead><tr><th></th><th>Archivo</th><th>Voz</th><th>Dicha</th>${modelos.map((m) => `<th class="${MODELOS[m] || ''}">${m}</th>`).join('')}<th></th></tr></thead>
      <tbody>${filas.slice(0, res.visibles).map((p) => `<tr>
        <td>${d.corpus ? `<button class="reproducir" data-sonar="${esc(d.corpus + '/' + p.archivo)}" aria-label="Escuchar">▶</button>` : ''}</td>
        <td>${esc(p.archivo)}</td><td>${esc(p.hablante)}</td><td><strong>${esc(p.referencia)}</strong></td>
        ${modelos.map((m) => `<td>${marca(p[m], p.referencia)}</td>`).join('')}
        <td>${d.corpus ? `<button class="boton discreto chico" data-analizar="${esc(d.corpus + '/' + p.archivo)}">Analizar</button>` : ''}</td></tr>`).join('')}</tbody>
    </table></div>
    ${filas.length > res.visibles ? `<div class="fila" style="margin-top:12px"><button class="boton chico" id="res-mas">Mostrar más (${filas.length - res.visibles} restantes)</button></div>` : ''}`;
  $$('[data-filtro]', $('#res-tabla-panel')).forEach((b) => b.addEventListener('click', () => { res.filtro = b.dataset.filtro; res.visibles = 30; pintarTablaResultados(); }));
  $('#res-voz').addEventListener('change', (e) => { res.voz = e.target.value; res.visibles = 30; pintarTablaResultados(); });
  $('#res-mas')?.addEventListener('click', () => { res.visibles += 100; pintarTablaResultados(); });
  $('#res-quitar')?.addEventListener('click', () => { res.celda = null; $$('.celda').forEach((x) => x.classList.remove('activa')); pintarTablaResultados(); });
}

// ================================================================ corpus y entrenamiento
const cg = { datos: null, ronda: 1, orden: [], indice: 0, blob: null };

const grabCorpus = crearGrabadora($('#grab-corpus'), {
  texto: 'Pulsa el botón y di la palabra indicada.',
  alTerminar: (blob, info) => previaCorpus(blob, info),
  alError: fallo,
});

function mezclar(lista) {
  const a = lista.slice();
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

function corpusElegido() {
  const v = $('#cg-corpus').value;
  return v === '__nuevo' ? $('#cg-nuevo').value.trim() : v;
}

function vocabCorpus() {
  return VOCABULARIOS[$('#cg-vocab').value] || cg.datos.palabras.slice().sort(ordenDigitos);
}

async function cargarCorpus() {
  await cargarEstado();
  const editables = estado.corpus.filter((c) => !c.protegido).map((c) => c.ruta);
  const sel = $('#cg-corpus');
  const previo = sel.value || pref('corpus');
  sel.innerHTML = editables.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join('') + '<option value="__nuevo">Nuevo corpus…</option>';
  sel.value = editables.includes(previo) ? previo : (editables[0] || '__nuevo');
  const en = $('#en-datos');
  opciones(en, estado.corpus.map((c) => c.ruta), en.value || 'datos', (c) => `${c}${estado.corpus.find((x) => x.ruta === c)?.protegido ? ' (FSDD original)' : ''}`);
  sugerirSalida();
  await cambiarCorpusGrabacion(false);
  estadoEntrenamiento().catch(() => {});
}

async function cambiarCorpusGrabacion(reiniciar = true) {
  const nuevo = $('#cg-corpus').value === '__nuevo';
  $('#cg-nuevo-campo').hidden = !nuevo;
  cg.datos = null;
  if (!nuevo) {
    pref('corpus', $('#cg-corpus').value);
    cg.datos = await api('/api/corpus?' + q({ ruta: $('#cg-corpus').value }));
  }
  const tienePalabras = Boolean(cg.datos?.palabras?.length);
  $('#cg-vocab option[value="corpus"]').hidden = !tienePalabras;
  const guardado = pref('vocab.' + corpusElegido());
  $('#cg-vocab').value = guardado in VOCABULARIOS ? guardado : (tienePalabras ? 'corpus' : 'es');
  if (reiniciar || !cg.orden.length) nuevaRonda(1);
  pintarConteo();
}

function nuevaRonda(numero) {
  cg.blob = null;
  $('#cg-previa').hidden = true;
  cg.ronda = numero;
  cg.orden = mezclar(vocabCorpus());
  cg.indice = 0;
  pintarConsigna();
}

function pintarConsigna() {
  const palabra = cg.orden[cg.indice];
  $('#cg-ronda').textContent = `Ronda ${cg.ronda}, palabra ${cg.indice + 1} de ${cg.orden.length}. Di:`;
  $('#cg-di').textContent = palabra;
  $('#cg-pips').innerHTML = cg.orden.map((_, i) => `<span class="${i < cg.indice ? 'hecha' : i === cg.indice ? 'actual' : ''}"></span>`).join('');
}

function avanzarConsigna() {
  cg.indice++;
  if (cg.indice >= cg.orden.length) { nuevaRonda(cg.ronda + 1); avisar(`Ronda completa. Empieza la ronda ${cg.ronda} con otro orden.`); }
  else pintarConsigna();
}

function previaCorpus(blob, info) {
  cg.blob = blob;
  const audio = $('#cg-audio');
  if (audio.src.startsWith('blob:')) URL.revokeObjectURL(audio.src);
  audio.src = URL.createObjectURL(blob);
  $('#cg-chips').innerHTML = chipsCalidad(info);
  $('#cg-guardar').disabled = info.pico < 0.005;
  $('#cg-previa').hidden = false;
  $('#cg-guardar').focus();
}

async function guardarCorpus() {
  if (!cg.blob) return;
  const corpus = corpusElegido();
  const particion = $('input[name="cg-particion"]:checked').value;
  const boton = $('#cg-guardar');
  boton.disabled = true;
  try {
    const r = await api('/api/corpus/grabar?' + q({ corpus, particion, hablante: $('#cg-voz').value.trim(), palabra: cg.orden[cg.indice] }),
      { metodo: 'POST', cuerpo: cg.blob });
    cg.blob = null;
    $('#cg-previa').hidden = true;
    grabCorpus.limpiar();
    grabCorpus.ponerEstado(`Guardada en ${r.archivo}.`);
    cg.datos = r.corpus;
    if ($('#cg-corpus').value === '__nuevo') {
      pref('corpus', corpus);
      await cargarEstado();
      const sel = $('#cg-corpus');
      sel.insertAdjacentHTML('afterbegin', `<option value="${esc(corpus)}">${esc(corpus)}</option>`);
      sel.value = corpus;
      $('#cg-nuevo-campo').hidden = true;
      pref('vocab.' + corpus, $('#cg-vocab').value);
      $('#cg-vocab option[value="corpus"]').hidden = false;
      opciones($('#en-datos'), estado.corpus.map((c) => c.ruta), corpus);
      sugerirSalida();
    }
    pintarConteo();
    avanzarConsigna();
  } catch (e) { fallo(e); } finally { boton.disabled = false; }
}

function pintarConteo() {
  const d = cg.datos;
  const nombre = corpusElegido() || 'corpus nuevo';
  $('#cg-titulo-conteo').textContent = `Tomas en ${nombre}`;
  if (!d || !d.palabras.length) {
    $('#cg-conteo').innerHTML = `<p class="texto-2">Todavía no hay tomas. La primera que guardes crea <code>${esc(nombre)}/</code>.</p>`;
    $('#cg-estado').innerHTML = '';
    return;
  }
  const palabras = [...new Set([...d.palabras, ...cg.orden])].sort(ordenDigitos);
  let filas = '';
  for (const p of ['entrenamiento', 'prueba']) {
    const voces = Object.keys(d.particiones[p]).sort();
    filas += `<tr class="particion"><td colspan="${palabras.length + 2}">${p}${voces.length ? '' : ': sin voces todavía'}</td></tr>`;
    for (const v of voces) {
      const cuenta = palabras.map((w) => d.particiones[p][v][w]?.length || 0);
      filas += `<tr><td>${esc(v)}</td>${cuenta.map((c) => `<td class="${c ? '' : 'vacia'}">${c}</td>`).join('')}<td><strong>${cuenta.reduce((s, c) => s + c, 0)}</strong></td></tr>`;
    }
  }
  $('#cg-conteo').innerHTML = `<table class="conteo"><thead><tr><th>Voz</th>${palabras.map((w) => `<th>${esc(w)}</th>`).join('')}<th>Total</th></tr></thead><tbody>${filas}</tbody></table>`;
  $('#cg-estado').innerHTML = d.problemas.length
    ? `<ul class="problemas">${d.problemas.map((t) => `<li>${esc(t)}</li>`).join('')}</ul>`
    : '<p class="listo">✓ El corpus tiene la estructura que necesita voz.py para entrenar.</p>';
}

function sugerirSalida() {
  const datos = $('#en-datos').value;
  const sufijo = datos === 'datos' ? 'repetidos' : datos.replace(/^datos_?/, '') || datos;
  $('#en-salida').value = `resultados_${sufijo}`;
}

let sondeo = null;
async function iniciarEntrenamiento() {
  try {
    await api('/api/entrenar', { metodo: 'POST', json: { datos: $('#en-datos').value, salida: $('#en-salida').value.trim(), sobrescribir: $('#en-reemplazar').checked } });
    $('#en-fin').innerHTML = '';
    estadoEntrenamiento();
  } catch (e) { fallo(e); }
}

async function estadoEntrenamiento() {
  clearTimeout(sondeo);
  const t = await api('/api/entrenar');
  if (!t.inicio) return;
  $('#en-log').hidden = false;
  $('#en-log').textContent = t.log.join('\n');
  $('#en-log').scrollTop = $('#en-log').scrollHeight;
  $('#en-progreso').hidden = !t.activo;
  $('#en-iniciar').disabled = t.activo;
  $('#en-tiempo').textContent = t.activo ? `Entrenando ${t.datos}: ${t.segundos} s` : `Última corrida: ${t.datos} en ${t.segundos} s`;
  if (t.activo) { sondeo = setTimeout(() => estadoEntrenamiento().catch(fallo), 700); return; }
  if (t.codigo === 0) {
    const ruta = `${t.salida}/modelos.joblib`;
    let resumen = '';
    try {
      const r = await api('/api/resultados?' + q({ ruta: t.salida }));
      resumen = Object.entries(r.metricas).map(([m, x]) => `<span class="pred ${MODELOS[m] || ''}"><strong>${m}</strong> ${pct(x.accuracy)} (${x.aciertos} de ${x.N})</span>`).join('');
    } catch (_) { /* sin métricas */ }
    $('#en-fin').innerHTML = `<div class="ultimo"><strong>Listo: resultados en ${esc(t.salida)}/</strong><div class="fila">${resumen}</div>
      <div class="fila"><button class="boton principal chico" id="en-usar">Usar estos modelos</button><button class="boton chico" id="en-ver">Ver resultados</button></div></div>`;
    $('#en-usar').onclick = async () => { await cargarEstado(); $('#modelos').value = ruta; await cambiarModelos(ruta); avisar(`Ahora se reconoce con ${ruta}.`); };
    $('#en-ver').onclick = async () => { await cargarEstado(); mostrarVista('resultados'); await cargarResultados(t.salida); };
  } else if (t.codigo !== null) {
    const ultima = t.log.filter(Boolean).pop() || 'Revisa el registro.';
    $('#en-fin').innerHTML = `<div class="aviso error">El entrenamiento no terminó: ${esc(ultima)}</div>`;
  }
}

// ================================================================ eventos
function conectar() {
  $$('.pestana').forEach((b) => b.addEventListener('click', () => mostrarVista(b.dataset.vista)));
  $('.pestanas').addEventListener('keydown', (e) => {
    if (!['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
    const tabs = $$('.pestana'), i = tabs.findIndex((t) => t.getAttribute('aria-selected') === 'true');
    const j = (i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length;
    tabs[j].focus(); mostrarVista(tabs[j].dataset.vista);
  });
  $('#modelos').addEventListener('change', (e) => cambiarModelos(e.target.value));

  $('#archivo').addEventListener('change', (e) => { abrirArchivo(e.target.files[0]).catch(fallo); e.target.value = ''; });
  const zona = $('#zona-archivo');
  zona.addEventListener('dragover', (e) => { e.preventDefault(); zona.classList.add('encima'); });
  zona.addEventListener('dragleave', () => zona.classList.remove('encima'));
  zona.addEventListener('drop', (e) => { e.preventDefault(); zona.classList.remove('encima'); abrirArchivo(e.dataTransfer.files[0]).catch(fallo); });
  $('#sc-corpus').addEventListener('change', () => cambiarCorpusSelector().catch(fallo));
  $('#sc-particion').addEventListener('change', cambiarParticionSelector);
  $('#sc-voz').addEventListener('change', cambiarVozSelector);
  $('#sc-palabra').addEventListener('change', cambiarPalabraSelector);
  $('#sc-analizar').addEventListener('click', () => analizarRuta(rutaSelector()).catch(fallo));
  $('#ejemplos').addEventListener('click', (e) => { const b = e.target.closest('[data-ruta]'); if (b) analizarRuta(b.dataset.ruta).catch(fallo); });
  $('#dicha').addEventListener('change', pintarResultado);
  $('#barras-hmm').addEventListener('click', (e) => { const li = e.target.closest('[data-palabra]'); if (li) elegirAlineacion(li.dataset.palabra); });
  $('#barras-hmm').addEventListener('keydown', (e) => { const li = e.target.closest('[data-palabra]'); if (li && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); elegirAlineacion(li.dataset.palabra); } });
  const audio = $('#reproductor');
  audio.addEventListener('play', animarCabezal);
  audio.addEventListener('ended', () => dibujarCadena());
  audio.addEventListener('seeked', () => dibujarCadena(audio.currentTime));

  $('#mp-palabra').addEventListener('change', () => { $('#mp-previa').hidden = true; mp.blob = null; });
  $('#mp-guardar').addEventListener('click', guardarPrueba);
  $('#mp-repetir').addEventListener('click', descartarPrueba);
  $('#mp-archivo').addEventListener('change', async (e) => {
    const f = e.target.files[0]; e.target.value = '';
    if (!f) return;
    try { const r = await prepararArchivo(f); previaPrueba(r.blob, r.info, r.convertido ? `${r.nombre}, convertido a WAV` : r.nombre); } catch (err) { fallo(err); }
  });
  document.body.addEventListener('click', (e) => {
    const sonar = e.target.closest('[data-sonar]');
    if (sonar) { mp.reproductor.src = '/api/audio?' + q({ ruta: sonar.dataset.sonar }); mp.reproductor.play().catch(fallo); return; }
    const analizar = e.target.closest('[data-analizar]');
    if (analizar) { mostrarVista('reconocer'); analizarRuta(analizar.dataset.analizar).then(() => window.scrollTo({ top: 0, behavior: 'smooth' })).catch(fallo); return; }
    const grabar = e.target.closest('[data-grabar]');
    if (grabar) { $('#mp-palabra').value = grabar.dataset.grabar; $('#grab-pruebas').scrollIntoView({ block: 'center' }); grabPruebas.iniciar(); return; }
    const reconocer = e.target.closest('[data-reconocer]');
    if (reconocer) {
      api('/api/mis_pruebas/reconocer', { metodo: 'POST', json: { archivo: reconocer.dataset.reconocer, modelos: estado.modelos } })
        .then(() => cargarMisPruebas()).catch(fallo);
    }
  });
  $('#mp-tabla').addEventListener('change', (e) => {
    const campo = e.target.closest('[data-observacion]');
    if (campo) api('/api/mis_pruebas/observacion', { metodo: 'POST', json: { archivo: campo.dataset.observacion, observacion: campo.value } })
      .then(() => avisar('Observación guardada en mis_pruebas.csv.')).catch(fallo);
  });

  $('#res-carpeta').addEventListener('change', () => cargarResultados().catch(fallo));

  $('#cg-corpus').addEventListener('change', () => cambiarCorpusGrabacion().catch(fallo));
  $('#cg-nuevo').addEventListener('change', () => pintarConteo());
  $('#cg-vocab').addEventListener('change', () => {
    pref('vocab.' + corpusElegido(), $('#cg-vocab').value);
    nuevaRonda(1);
    pintarConteo();
  });
  $('#cg-guardar').addEventListener('click', guardarCorpus);
  $('#cg-repetir').addEventListener('click', () => { cg.blob = null; $('#cg-previa').hidden = true; grabCorpus.limpiar(); grabCorpus.ponerEstado('Toma descartada. Graba de nuevo.'); });
  $('#cg-saltar').addEventListener('click', () => { $('#cg-previa').hidden = true; cg.blob = null; avanzarConsigna(); });
  $('#en-datos').addEventListener('change', sugerirSalida);
  $('#en-iniciar').addEventListener('click', iniciarEntrenamiento);

  // Barra espaciadora: graba en la pestaña visible.
  document.addEventListener('keydown', (e) => {
    if (e.code !== 'Space' || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target.closest('input, select, textarea, audio, [tabindex], button:not(.pestana)')) return;
    const g = { reconocer: grabReconocer, pruebas: grabPruebas, corpus: grabCorpus }[estado.vista];
    if (g) { e.preventDefault(); g.iniciar(); }
  });

  let espera = null;
  window.addEventListener('resize', () => { clearTimeout(espera); espera = setTimeout(() => dibujarCadena(), 120); });
  matchMedia('(prefers-color-scheme: dark)').addEventListener?.('change', () => {
    dibujarCadena();
    if (estado.vista === 'resultados' && res.datos) pintarResultados();
  });
}

async function iniciar() {
  conectar();
  try { await cargarEstado(); } catch (e) { fallo(e); }
  const inicial = location.hash.slice(1);
  mostrarVista(['reconocer', 'pruebas', 'resultados', 'corpus'].includes(inicial) ? inicial : 'reconocer');
}

iniciar();
