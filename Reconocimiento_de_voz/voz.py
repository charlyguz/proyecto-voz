"""Entrena, reconoce un WAV o evalúa modelos guardados sobre una partición de prueba."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from acustica import extraer, resumen, cmvn
from modelos import ajustar_hmm, predecir_hmm, ajustar_hmm_gmm, predecir_hmm_gmm


def leer_corpus(raiz):
    conjuntos = []
    for nombre in ('entrenamiento', 'prueba'):
        archivos = sorted((raiz / nombre).glob('*/*/*.wav'))
        if not archivos:
            raise ValueError(f'Faltan archivos en {raiz}/{nombre}/hablante/palabra/*.wav')
        conjuntos.append(archivos)
    train, test = conjuntos
    if {p.parents[1].name for p in train} & {p.parents[1].name for p in test}:
        raise ValueError('Una voz aparece en ambos conjuntos. Revisa los identificadores.')
    if {p.parent.name for p in train} != {p.parent.name for p in test}:
        raise ValueError('Entrenamiento y prueba deben contener las mismas palabras.')
    def huellas(lista):
        return {hashlib.sha256(p.read_bytes()).digest() for p in lista}
    if huellas(train) & huellas(test):
        raise ValueError('Hay WAV idénticos en ambos conjuntos.')
    return conjuntos

def guardar_csv(ruta, encabezado, filas):
    with ruta.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(encabezado)
        w.writerows(filas)

def rasgos(p):
    try:
        return extraer(p)
    except (ValueError, OSError) as e:
        raise ValueError(f'{p}: {e}') from e

def experimentar(raiz, salida):
    train, test = leer_corpus(raiz)
    ytrain = np.array([p.parent.name for p in train])
    palabras = sorted(set(ytrain))
    print(f'{len(train)} tomas de entrenamiento. Extrayendo MFCC...', flush=True)
    xtrain = [rasgos(p) for p in train]
    # Los HMM trabajan con MFCC normalizados por grabación (CMVN) y luego estandarizados.
    escalador = StandardScaler().fit(np.concatenate([cmvn(x) for x in xtrain]))
    seq = [escalador.transform(cmvn(x)) for x in xtrain]
    hmm = {}
    for palabra in palabras:
        hmm[palabra] = ajustar_hmm([x for x, y in zip(seq, ytrain) if y == palabra])
    print('Entrenando HMM con GMM (3 gaussianas por estado)...', flush=True)
    hmm_gmm = {}
    for palabra in palabras:
        hmm_gmm[palabra] = ajustar_hmm_gmm([x for x, y in zip(seq, ytrain) if y == palabra])
    resumenes = [resumen(x) for x in xtrain]
    svm = make_pipeline(StandardScaler(), SVC(C=10, kernel='rbf', gamma='scale'))
    svm.fit(resumenes, ytrain)
    # Red neuronal feedforward (perceptrón multicapa) sobre el mismo vector que la SVM.
    print('Entrenando red neuronal (MLP)...', flush=True)
    mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-2,
                        max_iter=300, random_state=0))
    mlp.fit(resumenes, ytrain)
    print(f'{len(test)} tomas reservadas. Evaluando los cuatro modelos...', flush=True)
    salida.mkdir(parents=True, exist_ok=True)
    modelos = dict(escalador=escalador, cmvn=True, hmm=hmm, hmm_gmm=hmm_gmm, svm=svm, mlp=mlp)
    evaluar_tomas(raiz, test, modelos, salida)
    joblib.dump(modelos, salida/'modelos.joblib', compress=3)
    for nombre, lista in [('entrenamiento',train), ('prueba',test)]:
        print(nombre, dict(Counter(p.parents[1].name for p in lista)))

def predecir(x, modelos):
    secuencia = cmvn(x) if modelos.get('cmvn') else x
    xs = modelos['escalador'].transform(secuencia)
    vector = [resumen(x)]
    salida = {'HMM': predecir_hmm(xs, modelos['hmm'])}
    if 'hmm_gmm' in modelos:
        salida['HMM_GMM'] = predecir_hmm_gmm(xs, modelos['hmm_gmm'])
    salida['SVM'] = modelos['svm'].predict(vector)[0]
    if 'mlp' in modelos:
        salida['MLP'] = modelos['mlp'].predict(vector)[0]
    return salida


def evaluar_tomas(raiz, archivos, modelos, salida):
    predecibles = {'HMM': 'hmm', 'HMM_GMM': 'hmm_gmm', 'SVM': 'svm', 'MLP': 'mlp'}
    nombres = [nombre for nombre, clave in predecibles.items() if clave in modelos]
    palabras = sorted(modelos['hmm'])
    filas = []
    for p in archivos:
        palabra = p.parent.name
        if palabra not in palabras:
            raise ValueError(f'{p}: la etiqueta «{palabra}» está fuera del vocabulario.')
        hipotesis = predecir(rasgos(p), modelos)
        filas.append([p.relative_to(raiz).as_posix(), p.parents[1].name, palabra,
                      *(hipotesis[nombre] for nombre in nombres)])
    guardar_csv(salida/'predicciones.csv', ['archivo','hablante','referencia', *nombres], filas)
    verdad = [r[2] for r in filas]
    metricas = {}
    for col, modelo in enumerate(nombres, start=3):
        hip = [r[col] for r in filas]
        aciertos = sum(a == b for a, b in zip(verdad, hip))
        sustituciones = len(filas)-aciertos
        # Cada referencia y cada hipótesis tienen exactamente una palabra.
        metricas[modelo] = dict(N=len(filas), aciertos=aciertos, S=sustituciones, D=0, I=0,
                                 accuracy=aciertos/len(filas), WER=sustituciones/len(filas))
        matriz = confusion_matrix(verdad, hip, labels=palabras)
        guardar_csv(salida/f'confusion_{modelo}.csv', ['real/predicha']+palabras,
                    ([p, *r] for p,r in zip(palabras, matriz)))
    (salida/'metricas.json').write_text(json.dumps(metricas, indent=2), encoding='utf-8')
    print(json.dumps(metricas, indent=2))

def evaluar_guardados(raiz, ruta_modelos, salida):
    archivos = sorted((raiz / 'prueba').glob('*/*/*.wav'))
    if not archivos:
        raise ValueError(f'Faltan tomas en {raiz}/prueba/voz/palabra/*.wav.')
    modelos = joblib.load(ruta_modelos)
    # Calcula y escribe en una carpeta temporal para conservar resultados anteriores
    # si un WAV falla o se interrumpe la evaluación.
    if salida.exists():
        raise ValueError(f'{salida} ya existe. Elige un nombre nuevo con --salida.')
    salida.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=salida.parent) as temporal:
        carpeta = Path(temporal) / 'resultados'
        carpeta.mkdir()
        evaluar_tomas(raiz, archivos, modelos, carpeta)
        carpeta.rename(salida)
    print(f'{len(archivos)} tomas de {len({p.parents[1].name for p in archivos})} voces. Archivos en {salida}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='accion', required=True)
    exp = sub.add_parser('experimentar', help='entrena desde cero y evalúa el corpus')
    exp.add_argument('--datos', type=Path, default=Path('datos'))
    exp.add_argument('--salida', type=Path, default=Path('resultados'))
    rec = sub.add_parser('reconocer', help='imprime las hipótesis de cada modelo para un WAV')
    rec.add_argument('wav', type=Path)
    rec.add_argument('--modelos', type=Path, default=Path('resultados/modelos.joblib'))
    ev = sub.add_parser('evaluar', help='evalúa modelos guardados con las tomas de prueba, sin reentrenar')
    ev.add_argument('--datos', type=Path, required=True)
    ev.add_argument('--modelos', type=Path, required=True)
    ev.add_argument('--salida', type=Path, required=True)
    args = parser.parse_args()
    if args.accion == 'experimentar':
        experimentar(args.datos, args.salida)
    elif args.accion == 'evaluar':
        evaluar_guardados(args.datos, args.modelos, args.salida)
    else:
        x = rasgos(args.wav)
        m = joblib.load(args.modelos)
        for nombre, palabra in predecir(x, m).items():
            print(f'{nombre}: {palabra}')

if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(str(error))
