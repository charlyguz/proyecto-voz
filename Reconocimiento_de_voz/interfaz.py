"""Interfaz local del reconocedor, en el navegador.

Uso:  python interfaz.py                  (abre http://127.0.0.1:8765)
      python interfaz.py --puerto 9000 --sin-navegador

Todo ocurre en esta PC: el servidor solo acepta conexiones de 127.0.0.1, no usa
internet y reutiliza el mismo código que voz.py (acustica.py y modelos.py).
"""
import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import gcd
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from acustica import FS, SALTO, cmvn, espectro, leer, recortar, resumen
from modelos import predecir_hmm, predecir_hmm_gmm, viterbi

RAIZ = Path(__file__).resolve().parent
WEB = RAIZ / 'interfaz_web'
MIS_AUDIOS = RAIZ / 'mis_audios'
MIS_PRUEBAS = RAIZ / 'mis_pruebas.csv'
CAMPOS = ['archivo', 'referencia', 'prediccion_HMM', 'prediccion_HMM_GMM', 'prediccion_SVM',
          'prediccion_MLP', 'observacion']
PARTICIONES = ('entrenamiento', 'prueba')
OCULTAS = {'.venv', 'venv', '.git', '__pycache__', 'interfaz_web', 'node_modules'}
RESERVADAS = OCULTAS | {'mis_audios', 'datos'}
NOMBRE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_\-]{0,39}$')
LIMITE_SUBIDA = 40 * 1024 * 1024
EJEMPLOS = [('datos/prueba/theo/seven/0.wav', 'Ejemplo: «seven» de theo'),
            ('datos/prueba/lucas/nine/10.wav', 'Ejemplo: «nine» de lucas, los modelos no coinciden')]
TIPOS = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
         '.css': 'text/css; charset=utf-8', '.woff2': 'font/woff2', '.svg': 'image/svg+xml',
         '.txt': 'text/plain; charset=utf-8', '.ico': 'image/x-icon'}


class Problema(Exception):
    """Error que se muestra tal cual en la interfaz."""
    def __init__(self, mensaje, estado=400):
        super().__init__(mensaje)
        self.mensaje, self.estado = mensaje, estado


# ---------------------------------------------------------------- rutas seguras

def dentro(relativa, existe=True):
    """Convierte una ruta relativa del proyecto en Path, sin salir de la carpeta."""
    if not relativa:
        raise Problema('Falta indicar la ruta.')
    ruta = (RAIZ / relativa).resolve()
    if ruta != RAIZ and RAIZ not in ruta.parents:
        raise Problema('Solo se pueden usar archivos dentro de la carpeta del proyecto.', 403)
    if set(ruta.relative_to(RAIZ).parts) & {'.venv', 'venv', '.git'}:
        raise Problema('Esa carpeta no está disponible desde la interfaz.', 403)
    if existe and not ruta.exists():
        raise Problema(f'No existe {relativa}.', 404)
    return ruta


def rel(ruta):
    return ruta.relative_to(RAIZ).as_posix()


def nombre_valido(valor, que):
    if not valor or not NOMBRE.match(valor):
        raise Problema(f'{que} solo admite letras sin acentos, números, "_" y "-" (máx. 40).')
    return valor


def carpetas():
    return sorted(p for p in RAIZ.iterdir() if p.is_dir() and p.name not in OCULTAS)


# ---------------------------------------------------------------- modelos y audio

_cache_modelos = {}
_cerrojo_modelos = threading.Lock()
_cerrojo_archivos = threading.Lock()


def cargar_modelos(relativa):
    ruta = dentro(relativa or 'resultados/modelos.joblib')
    if ruta.suffix != '.joblib':
        raise Problema('El archivo de modelos debe terminar en .joblib.')
    clave = (ruta, ruta.stat().st_mtime_ns)
    with _cerrojo_modelos:
        if clave not in _cache_modelos:
            m = joblib.load(ruta)
            if not {'escalador', 'hmm', 'svm'} <= set(m):
                raise Problema(f'{relativa} no contiene los modelos que genera voz.py.')
            _cache_modelos[clave] = m
        return _cache_modelos[clave]


def a_flotante(raw):
    if raw.dtype.kind == 'u':
        return (raw.astype(float) - 128) / 128
    if raw.dtype.kind == 'i':
        return raw.astype(float) / (2 ** (8 * raw.dtype.itemsize - 1))
    return raw.astype(float)


def leer_wav(datos):
    try:
        return wavfile.read(io.BytesIO(datos))
    except Exception as e:
        raise Problema('El archivo no es un WAV PCM legible. Si viene del celular (M4A, MP3, OGG), '
                       'súbelo con «Abrir archivo»: la interfaz lo convierte a WAV.', 422) from e


def calidad(datos):
    """Datos de la toma original, antes de normalizar, para avisar de problemas."""
    fs, raw = leer_wav(datos)
    x = a_flotante(raw)
    canales = 1 if x.ndim == 1 else x.shape[1]
    pico = float(np.max(np.abs(x))) if x.size else 0.0
    saturadas = float(np.mean(np.abs(x) >= 0.995)) if x.size else 0.0
    return dict(fs=int(fs), canales=int(canales), duracion=len(x) / fs, pico=pico,
                saturadas=saturadas, formato=str(raw.dtype))


def a_wav16k(datos):
    """Igual que grabar.py: mono, 16 kHz y PCM de 16 bits, sin otros cambios."""
    fs, raw = leer_wav(datos)
    x = a_flotante(raw)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if fs != FS:
        g = gcd(FS, fs)
        x = resample_poly(x, FS // g, fs // g)
    salida = io.BytesIO()
    wavfile.write(salida, FS, np.rint(np.clip(x, -1, 1) * 32767).astype(np.int16))
    return salida.getvalue()


def envolvente(audio, puntos=900):
    tramos = np.array_split(audio, min(puntos, len(audio)))
    return ([round(float(t.min()), 3) for t in tramos], [round(float(t.max()), 3) for t in tramos])


def matriz(m, decimales=2):
    return np.round(m, decimales).tolist()


def analizar(datos, ruta_modelos, origen=None):
    """Todo lo que la interfaz dibuja: señal, recorte, MFCC, puntajes y alineación HMM."""
    info = calidad(datos)
    audio, _ = leer(io.BytesIO(datos))
    inicio, fin = recortar(audio)
    logmel, mfcc = espectro(audio[inicio:fin])
    if len(mfcc) < 5:
        raise Problema('Señal demasiado breve tras el recorte.', 422)
    m = cargar_modelos(ruta_modelos)
    xs = m['escalador'].transform(cmvn(mfcc) if m.get('cmvn') else mfcc)
    # Las dos predicciones se obtienen con las mismas funciones que usa voz.py reconocer.
    pred_hmm = str(predecir_hmm(xs, m['hmm']))
    puntos_hmm = {str(w): float(viterbi(xs, mod)) for w, mod in m['hmm'].items()}
    rutas = {str(w): viterbi(xs, mod, alinear=True).tolist() for w, mod in m['hmm'].items()}
    r = resumen(mfcc)
    pred_svm = str(m['svm'].predict([r])[0])
    clases = [str(c) for c in m['svm'].classes_]
    d = np.atleast_1d(m['svm'].decision_function([r])[0])
    puntos_svm = ({clases[1]: float(d[0]), clases[0]: -float(d[0])} if len(clases) == 2
                  else dict(zip(clases, map(float, d))))
    # Modelos agregados en la versión 2; los .joblib anteriores no los traen.
    hmm_gmm = dict(prediccion=str(predecir_hmm_gmm(xs, m['hmm_gmm']))) if 'hmm_gmm' in m else None
    mlp = None
    if 'mlp' in m:
        prob = m['mlp'].predict_proba([r])[0]
        mlp = dict(prediccion=str(m['mlp'].predict([r])[0]),
                   puntajes={str(c): float(p) for c, p in zip(m['mlp'].classes_, prob)})
    avisos = []
    if info['pico'] < 0.005:
        avisos.append('Nivel muy bajo: la voz casi no se distingue del ruido.')
    if info['saturadas'] > 0.001:
        avisos.append(f'Posible saturación: {info["saturadas"]:.1%} de las muestras tocan el límite.')
    if (fin - inicio) / len(audio) > 0.92 and len(audio) / FS > 1.2:
        avisos.append('El recorte no encontró silencio alrededor de la palabra; '
                      'un ruido constante puede quedar dentro del análisis.')
    if info['duracion'] > 4:
        avisos.append('La toma dura más de 4 s; el sistema espera una sola palabra aislada.')
    resultado = dict(
        entrada=info, palabras=sorted(puntos_hmm), modelos=ruta_modelos,
        onda=dict(zip(('min', 'max'), envolvente(audio)), duracion=len(audio) / FS),
        recorte=dict(inicio=inicio / FS, fin=fin / FS), salto=SALTO / FS,
        logmel=matriz(logmel), mfcc=matriz(mfcc),
        hmm=dict(prediccion=pred_hmm, puntajes=puntos_hmm, rutas=rutas),
        svm=dict(prediccion=pred_svm, puntajes=puntos_svm), hmm_gmm=hmm_gmm, mlp=mlp,
        advertencias=avisos, archivo=None, referencia=None, hablante=None, nota=None)
    if origen is not None:
        resultado.update(contexto(origen))
    return resultado


def contexto(ruta):
    """Referencia y hablante que se deducen de la ubicación de un WAV del proyecto."""
    partes = ruta.relative_to(RAIZ).parts
    info = dict(archivo=rel(ruta))
    if len(partes) >= 5 and partes[1] in PARTICIONES:
        info.update(referencia=partes[-2], hablante=partes[-3])
        if partes[1] == 'entrenamiento':
            info['nota'] = (f'Esta toma pertenece a {partes[0]}/entrenamiento: si los modelos se '
                            'entrenaron con ese corpus, ya la conocen y no cuenta como prueba.')
    elif partes[0] == 'mis_audios':
        fila = next((f for f in leer_mis_pruebas() if f['archivo'] == ruta.name), None)
        info['referencia'] = (fila or {}).get('referencia') or ruta.stem.rsplit('_', 1)[0]
    return info


# ---------------------------------------------------------------- mis pruebas

def leer_mis_pruebas():
    if not MIS_PRUEBAS.exists():
        return []
    with MIS_PRUEBAS.open(encoding='utf-8-sig', newline='') as f:
        return [{c: (fila.get(c) or '').strip() for c in CAMPOS} for fila in csv.DictReader(f)]


def escribir_mis_pruebas(filas):
    temporal = MIS_PRUEBAS.with_suffix('.tmp')
    with temporal.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        w.writerows(filas)
    try:
        os.replace(temporal, MIS_PRUEBAS)
    except PermissionError as e:
        temporal.unlink(missing_ok=True)
        raise Problema('No se puede escribir mis_pruebas.csv. Si está abierto en Excel, ciérralo y '
                       'repite la acción.', 423) from e


def predicciones(res):
    return {f'prediccion_{nombre}': (res.get(clave) or {}).get('prediccion', '')
            for nombre, clave in (('HMM', 'hmm'), ('HMM_GMM', 'hmm_gmm'), ('SVM', 'svm'), ('MLP', 'mlp'))}


def actualizar_fila(archivo, referencia, res):
    filas = leer_mis_pruebas()
    fila = next((f for f in filas if f['archivo'] == archivo), None)
    if fila is None:
        fila = dict.fromkeys(CAMPOS, '')
        fila['archivo'] = archivo
        filas.append(fila)
    fila.update(referencia=referencia, **predicciones(res))
    escribir_mis_pruebas(filas)
    return fila


def siguiente_nombre(palabra):
    usadas = {f['archivo'] for f in leer_mis_pruebas() if f['prediccion_HMM'] or f['prediccion_SVM']}
    n = 1
    while (MIS_AUDIOS / f'{palabra}_{n:02d}.wav').exists() or f'{palabra}_{n:02d}.wav' in usadas:
        n += 1
    return f'{palabra}_{n:02d}.wav'


def validar_toma(wav16):
    info = calidad(wav16)
    if info['pico'] < 0.005:
        raise Problema('Volumen insuficiente. Acércate al micrófono y repite.', 422)
    audio, _ = leer(io.BytesIO(wav16))
    inicio, fin = recortar(audio)
    if len(espectro(audio[inicio:fin])[1]) < 5:
        raise Problema('La palabra quedó demasiado breve tras el recorte. Repite la toma.', 422)


def api_mis_pruebas(h, q):
    filas = []
    for f in leer_mis_pruebas():
        ruta = MIS_AUDIOS / f['archivo'] if f['archivo'] else None
        filas.append(dict(f, ruta=rel(ruta) if ruta and ruta.is_file() else None))
    # WAV que están en mis_audios/ pero aún no tienen fila (p. ej. grabados con grabar.py).
    conocidos = {f['archivo'] for f in filas}
    for wav in sorted(MIS_AUDIOS.glob('*.wav')) if MIS_AUDIOS.is_dir() else []:
        if wav.name not in conocidos:
            filas.append(dict(dict.fromkeys(CAMPOS, ''), archivo=wav.name,
                              referencia=wav.stem.rsplit('_', 1)[0], ruta=rel(wav)))
    return dict(filas=filas, csv=rel(MIS_PRUEBAS), carpeta=rel(MIS_AUDIOS))


def api_mis_pruebas_guardar(h, q):
    referencia = nombre_valido(q.get('referencia'), 'La palabra')
    m = cargar_modelos(q.get('modelos'))
    if referencia not in m['hmm']:
        raise Problema(f'«{referencia}» no está en el vocabulario de estos modelos.')
    wav16 = a_wav16k(h.cuerpo())
    validar_toma(wav16)
    try:
        with MIS_PRUEBAS.open('a', encoding='utf-8'):
            pass
    except PermissionError as e:
        raise Problema('No se puede escribir mis_pruebas.csv. Si está abierto en Excel, ciérralo y '
                       'vuelve a guardar la toma.', 423) from e
    with _cerrojo_archivos:
        archivo = siguiente_nombre(referencia)
        MIS_AUDIOS.mkdir(exist_ok=True)
        with (MIS_AUDIOS / archivo).open('xb') as f:
            f.write(wav16)
        res = analizar(wav16, q.get('modelos'), MIS_AUDIOS / archivo)
        fila = actualizar_fila(archivo, referencia, res)
        nota = q.get('observacion', '').strip()
        if nota:
            filas = leer_mis_pruebas()
            for f in filas:
                if f['archivo'] == archivo:
                    f['observacion'] = nota
            escribir_mis_pruebas(filas)
    return dict(fila=fila, analisis=res)


def api_mis_pruebas_reconocer(h, q):
    datos = h.json()
    archivo = Path(datos.get('archivo', '')).name
    ruta = dentro(f'mis_audios/{archivo}')
    res = analizar(ruta.read_bytes(), datos.get('modelos'), ruta)
    with _cerrojo_archivos:
        fila = actualizar_fila(archivo, res['referencia'], res)
    return dict(fila=fila, analisis=res)


def api_mis_pruebas_observacion(h, q):
    datos = h.json()
    with _cerrojo_archivos:
        filas = leer_mis_pruebas()
        for f in filas:
            if f['archivo'] == datos.get('archivo'):
                f['observacion'] = str(datos.get('observacion', ''))[:300].replace('\n', ' ')
                break
        else:
            raise Problema('No encontré esa fila en mis_pruebas.csv.', 404)
        escribir_mis_pruebas(filas)
    return dict(ok=True)


# ---------------------------------------------------------------- corpus

def describir_corpus(ruta):
    particiones = {}
    for nombre in PARTICIONES:
        hablantes = {}
        base = ruta / nombre
        if base.is_dir():
            for wav in sorted(base.glob('*/*/*.wav')):
                hablantes.setdefault(wav.parents[1].name, {}).setdefault(wav.parent.name, []).append(wav.name)
        for palabras in hablantes.values():
            for lista in palabras.values():
                lista.sort(key=lambda n: (len(n), n))
        particiones[nombre] = hablantes
    problemas = []
    voces = [set(particiones[p]) for p in PARTICIONES]
    for voz in sorted(voces[0] & voces[1]):
        problemas.append(f'La voz «{voz}» aparece en entrenamiento y en prueba.')
    palabras = [{w for h in particiones[p].values() for w in h} for p in PARTICIONES]
    for p, conjunto in zip(PARTICIONES, palabras):
        if not conjunto:
            problemas.append(f'La partición {p} todavía no tiene tomas.')
    if all(palabras) and palabras[0] != palabras[1]:
        faltan = sorted(palabras[0] ^ palabras[1])
        problemas.append('Entrenamiento y prueba deben tener las mismas palabras; difieren en: '
                         + ', '.join(faltan) + '.')
    return dict(ruta=rel(ruta), particiones=particiones, protegido=ruta.name == 'datos',
                palabras=sorted(palabras[0] | palabras[1]), problemas=problemas,
                listo=not problemas)


def es_corpus(ruta):
    return any((ruta / p).is_dir() for p in PARTICIONES)


def api_corpus(h, q):
    ruta = dentro(q.get('ruta', 'datos'))
    if not es_corpus(ruta):
        raise Problema(f'{rel(ruta)} no tiene las carpetas entrenamiento/ y prueba/.', 404)
    return describir_corpus(ruta)


def api_corpus_grabar(h, q):
    corpus = nombre_valido(q.get('corpus'), 'El nombre del corpus')
    if corpus in RESERVADAS or corpus.startswith('resultados'):
        raise Problema('datos/ conserva el corpus FSDD original sin cambios. Graba en un corpus '
                       'nuevo, por ejemplo datos_es.' if corpus == 'datos' else
                       f'«{corpus}» es una carpeta del proyecto con otro uso; elige otro nombre.')
    particion = q.get('particion')
    if particion not in PARTICIONES:
        raise Problema('La partición debe ser entrenamiento o prueba.')
    hablante = nombre_valido(q.get('hablante'), 'El identificador de la voz')
    palabra = nombre_valido(q.get('palabra'), 'La palabra')
    raiz = dentro(corpus, existe=False)
    if raiz.exists() and any(raiz.iterdir()) and not es_corpus(raiz):
        raise Problema(f'{corpus}/ ya existe y no tiene forma de corpus; elige otro nombre.')
    otra = PARTICIONES[1 - PARTICIONES.index(particion)]
    if (raiz / otra / hablante).is_dir():
        raise Problema(f'«{hablante}» ya tiene tomas en {otra}. Cada voz va en una sola partición '
                       'para que la prueba mida voces nuevas.')
    wav16 = a_wav16k(h.cuerpo())
    validar_toma(wav16)
    carpeta = raiz / particion / hablante / palabra
    with _cerrojo_archivos:
        carpeta.mkdir(parents=True, exist_ok=True)
        usados = {int(p.stem) for p in carpeta.glob('*.wav') if p.stem.isdigit()}
        n = max(usados, default=0) + 1
        destino = carpeta / f'{n:02d}.wav'
        with destino.open('xb') as f:
            f.write(wav16)
    return dict(archivo=rel(destino), corpus=describir_corpus(raiz))


# ---------------------------------------------------------------- resultados

def leer_tabla(ruta):
    with ruta.open(encoding='utf-8', newline='') as f:
        return list(csv.reader(f))


def api_resultados(h, q):
    carpeta = dentro(q.get('ruta', 'resultados'))
    if not (carpeta / 'metricas.json').exists():
        raise Problema(f'{rel(carpeta)} no contiene metricas.json. Entrena primero.', 404)
    metricas = json.loads((carpeta / 'metricas.json').read_text(encoding='utf-8'))
    confusion = {}
    for nombre in metricas:
        archivo = carpeta / f'confusion_{nombre}.csv'
        if archivo.exists():
            tabla = leer_tabla(archivo)
            confusion[nombre] = dict(etiquetas=tabla[0][1:],
                                     matriz=[[int(v) for v in fila[1:]] for fila in tabla[1:]])
    predicciones = []
    if (carpeta / 'predicciones.csv').exists():
        with (carpeta / 'predicciones.csv').open(encoding='utf-8', newline='') as f:
            predicciones = list(csv.DictReader(f))
    # predicciones.csv guarda rutas relativas al corpus; se busca cuál corpus las contiene.
    corpus = None
    if predicciones:
        sufijo = carpeta.name.replace('resultados', '', 1)
        candidatos = sorted((p for p in carpetas() if es_corpus(p)),
                            key=lambda p: (p.name != 'datos' + sufijo, p.name != 'datos', p.name))
        corpus = next((rel(p) for p in candidatos if (p / predicciones[0]['archivo']).exists()), None)
    modelos = carpeta / 'modelos.joblib'
    return dict(ruta=rel(carpeta), metricas=metricas, confusion=confusion,
                predicciones=predicciones, corpus=corpus,
                modelos=rel(modelos) if modelos.exists() else None)


# ---------------------------------------------------------------- entrenamiento

_trabajo = dict(activo=False, log=[], codigo=None, datos=None, salida=None, inicio=None, fin=None)
_cerrojo_trabajo = threading.Lock()


def _ejecutar(datos, salida):
    entorno = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
    orden = [sys.executable, '-u', str(RAIZ / 'voz.py'), 'experimentar', '--datos', datos,
             '--salida', salida]
    _trabajo['log'].append('$ python voz.py experimentar --datos ' + datos + ' --salida ' + salida)
    try:
        proceso = subprocess.Popen(orden, cwd=RAIZ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace', env=entorno)
        for linea in proceso.stdout:
            _trabajo['log'].append(linea.rstrip('\n'))
        codigo = proceso.wait()
    except OSError as e:
        _trabajo['log'].append(f'No se pudo iniciar Python: {e}')
        codigo = -1
    with _cerrojo_trabajo:
        _trabajo.update(activo=False, codigo=codigo, fin=time.time())


def api_entrenar(h, q):
    datos = h.json()
    corpus = dentro(datos.get('datos', ''))
    if not all((corpus / p).is_dir() for p in PARTICIONES):
        raise Problema(f'{rel(corpus)} necesita las carpetas entrenamiento/ y prueba/.')
    salida = nombre_valido(datos.get('salida', ''), 'La carpeta de resultados')
    destino = dentro(salida, existe=False)
    if salida in RESERVADAS or es_corpus(destino):
        raise Problema(f'«{salida}» no puede usarse como carpeta de resultados.')
    if destino.exists() and any(destino.iterdir()) and not datos.get('sobrescribir'):
        raise Problema(f'{salida}/ ya tiene archivos. Marca «Reemplazar» o elige otro nombre.', 409)
    with _cerrojo_trabajo:
        if _trabajo['activo']:
            raise Problema('Ya hay un entrenamiento en curso.', 409)
        _trabajo.update(activo=True, log=[], codigo=None, datos=rel(corpus), salida=salida,
                        inicio=time.time(), fin=None)
    threading.Thread(target=_ejecutar, args=(rel(corpus), salida), daemon=True).start()
    return api_entrenar_estado(h, q)


def api_entrenar_estado(h, q):
    with _cerrojo_trabajo:
        estado = dict(_trabajo, log=list(_trabajo['log']))
    fin = estado['fin'] or time.time()
    estado['segundos'] = round(fin - estado['inicio'], 1) if estado['inicio'] else None
    return estado


# ---------------------------------------------------------------- estado general

def api_estado(h, q):
    modelos, corpus, resultados = [], [], []
    for carpeta in carpetas():
        archivo = carpeta / 'modelos.joblib'
        if archivo.exists():
            entrada = dict(ruta=rel(archivo), carpeta=carpeta.name,
                           fecha=datetime.fromtimestamp(archivo.stat().st_mtime).strftime('%Y-%m-%d %H:%M'))
            try:
                entrada['palabras'] = sorted(str(w) for w in cargar_modelos(rel(archivo))['hmm'])
            except Exception as e:
                entrada['error'] = f'No se pudo abrir: {e}'
            metricas = carpeta / 'metricas.json'
            if metricas.exists():
                entrada['metricas'] = json.loads(metricas.read_text(encoding='utf-8'))
            modelos.append(entrada)
        if (carpeta / 'metricas.json').exists():
            resultados.append(carpeta.name)
        if es_corpus(carpeta):
            cuenta = {p: sum(1 for _ in (carpeta / p).glob('*/*/*.wav')) for p in PARTICIONES}
            corpus.append(dict(ruta=carpeta.name, protegido=carpeta.name == 'datos', **cuenta))
    modelos.sort(key=lambda m: (m['carpeta'] != 'resultados', m['carpeta']))
    resultados.sort(key=lambda r: (r != 'resultados', r))
    ejemplos = [dict(ruta=r, titulo=t) for r, t in EJEMPLOS if (RAIZ / r).exists()]
    return dict(modelos=modelos, corpus=corpus, resultados=resultados, ejemplos=ejemplos,
                proyecto=RAIZ.name)


def api_analizar_archivo(h, q):
    ruta = dentro(q.get('ruta'))
    if ruta.suffix.lower() != '.wav':
        raise Problema('Solo se analizan archivos .wav del proyecto.')
    return analizar(ruta.read_bytes(), q.get('modelos'), ruta)


def api_analizar_subida(h, q):
    res = analizar(h.cuerpo(), q.get('modelos'))
    if q.get('referencia'):
        res['referencia'] = q['referencia']
    return res


def api_audio(h, q):
    ruta = dentro(q.get('ruta'))
    if ruta.suffix.lower() != '.wav' or not ruta.is_file():
        raise Problema('Solo se reproducen archivos .wav del proyecto.')
    return Binario(ruta.read_bytes(), 'audio/wav')


class Binario:
    def __init__(self, datos, tipo):
        self.datos, self.tipo = datos, tipo


RUTAS = {
    ('GET', '/api/estado'): api_estado,
    ('GET', '/api/analizar'): api_analizar_archivo,
    ('POST', '/api/analizar'): api_analizar_subida,
    ('GET', '/api/audio'): api_audio,
    ('GET', '/api/mis_pruebas'): api_mis_pruebas,
    ('POST', '/api/mis_pruebas'): api_mis_pruebas_guardar,
    ('POST', '/api/mis_pruebas/reconocer'): api_mis_pruebas_reconocer,
    ('POST', '/api/mis_pruebas/observacion'): api_mis_pruebas_observacion,
    ('GET', '/api/corpus'): api_corpus,
    ('POST', '/api/corpus/grabar'): api_corpus_grabar,
    ('GET', '/api/resultados'): api_resultados,
    ('GET', '/api/entrenar'): api_entrenar_estado,
    ('POST', '/api/entrenar'): api_entrenar,
}


# ---------------------------------------------------------------- servidor HTTP

class Manejador(BaseHTTPRequestHandler):
    server_version = 'ReconocedorVoz/1.0'

    def log_message(self, formato, *args):
        pass

    def do_GET(self):
        self.atender('GET')

    def do_POST(self):
        self.atender('POST')

    def cuerpo(self):
        largo = int(self.headers.get('Content-Length') or 0)
        if not largo:
            raise Problema('No llegó ningún audio.')
        if largo > LIMITE_SUBIDA:
            raise Problema('El archivo supera 40 MB; recorta la toma a una sola palabra.', 413)
        return self.rfile.read(largo)

    def json(self):
        try:
            return json.loads(self.cuerpo() or b'{}')
        except json.JSONDecodeError as e:
            raise Problema('La petición no es JSON válido.') from e

    def enviar(self, estado, datos, tipo):
        self.send_response(estado)
        self.send_header('Content-Type', tipo)
        self.send_header('Content-Length', str(len(datos)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(datos)

    def responder_json(self, objeto, estado=200):
        self.enviar(estado, json.dumps(objeto, ensure_ascii=False).encode('utf-8'),
                    'application/json; charset=utf-8')

    def atender(self, metodo):
        puerto = self.server.server_address[1]
        if self.headers.get('Host') not in {f'127.0.0.1:{puerto}', f'localhost:{puerto}'}:
            return self.responder_json({'error': 'Host no permitido.'}, 403)
        url = urlparse(self.path)
        consulta = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            if url.path.startswith('/api/'):
                if metodo == 'POST' and self.headers.get('X-Interfaz') != '1':
                    raise Problema('Petición rechazada.', 403)
                funcion = RUTAS.get((metodo, url.path))
                if funcion is None:
                    raise Problema('Ruta desconocida.', 404)
                resultado = funcion(self, consulta)
                if isinstance(resultado, Binario):
                    return self.enviar(200, resultado.datos, resultado.tipo)
                return self.responder_json(resultado)
            if metodo != 'GET':
                raise Problema('Método no permitido.', 405)
            nombre = url.path.lstrip('/') or 'index.html'
            archivo = (WEB / nombre).resolve()
            if WEB not in archivo.parents or not archivo.is_file():
                raise Problema('No encontrado.', 404)
            self.enviar(200, archivo.read_bytes(),
                        TIPOS.get(archivo.suffix, 'application/octet-stream'))
        except Problema as e:
            self.responder_json({'error': e.mensaje}, e.estado)
        except (ValueError, OSError) as e:
            self.responder_json({'error': str(e)}, 422)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            self.responder_json({'error': f'Error interno: {e}'}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--puerto', type=int, default=8765)
    parser.add_argument('--sin-navegador', action='store_true', help='no abrir el navegador')
    args = parser.parse_args()
    servidor = None
    for puerto in range(args.puerto, args.puerto + 20):
        try:
            servidor = ThreadingHTTPServer(('127.0.0.1', puerto), Manejador)
            break
        except OSError:
            continue
    if servidor is None:
        sys.exit(f'Los puertos {args.puerto}–{args.puerto + 19} están ocupados. Usa --puerto.')
    servidor.daemon_threads = True
    url = f'http://127.0.0.1:{servidor.server_address[1]}/'
    print(f'Interfaz lista en {url}')
    print('Deja esta ventana abierta mientras la usas. Para cerrarla, pulsa Ctrl+C.', flush=True)
    if not args.sin_navegador:
        threading.Timer(0.7, webbrowser.open, [url]).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print('\nInterfaz cerrada.')
    finally:
        servidor.server_close()


if __name__ == '__main__':
    main()
