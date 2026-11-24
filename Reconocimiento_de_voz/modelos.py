"""HMM de izquierda a derecha entrenado por alineación de Viterbi."""
import numpy as np

ESTADOS = 5

def estadisticas(secuencias, rutas):
    frames = np.concatenate(secuencias)
    grupos = np.concatenate(rutas)
    medias, varianzas, transiciones = [], [], []
    for estado in range(ESTADOS):
        datos = frames[grupos == estado]
        medias.append(datos.mean(axis=0))
        varianzas.append(np.maximum(datos.var(axis=0), 0.05))
        # Cada toma sale una vez de cada estado (del último sale al fin).
        salidas = len(secuencias)
        avanza = (salidas + 1) / (len(datos) + 2)
        transiciones.append([np.log1p(-avanza), np.log(avanza)])
    return np.array(medias), np.array(varianzas), np.array(transiciones)

def viterbi(x, modelo, alinear=False):
    medias, var, trans = modelo
    emisiones = -0.5 * (((x[:, None, :] - medias)**2 / var).sum(axis=2)
                        + np.log(2 * np.pi * var).sum(axis=1))
    prev = np.full(ESTADOS, -np.inf)
    prev[0] = emisiones[0, 0]
    origen = np.zeros((len(x), ESTADOS), dtype=bool) if alinear else None
    for t in range(1, len(x)):
        queda = prev + trans[:, 0]
        avanza = np.r_[-np.inf, prev[:-1] + trans[:-1, 1]]
        if alinear:
            origen[t] = avanza > queda
        prev = emisiones[t] + np.maximum(queda, avanza)
    if not alinear:
        return (prev[-1] + trans[-1, 1]) / len(x)
    ruta = np.full(len(x), ESTADOS-1)
    for t in range(len(x)-1, 0, -1):
        ruta[t-1] = ruta[t] - int(origen[t, ruta[t]])
    return ruta

def ajustar_hmm(secuencias, iteraciones=4):
    rutas = [np.arange(len(x))*ESTADOS//len(x) for x in secuencias]
    for _ in range(iteraciones):
        modelo = estadisticas(secuencias, rutas)
        rutas = [viterbi(x, modelo, alinear=True) for x in secuencias]
    return estadisticas(secuencias, rutas)

def predecir_hmm(x, modelos):
    return max(modelos, key=lambda palabra: viterbi(x, modelos[palabra]))


# ------------------------------------------------------------------ HMM con GMM
# Misma topología (5 estados, izquierda a derecha), pero cada estado emite con una
# mezcla de gaussianas (GMM) en lugar de una sola gaussiana. Así un estado puede
# cubrir varias formas de pronunciar la misma etapa de la palabra.
from sklearn.mixture import GaussianMixture

COMPONENTES = 3

def _mejor_camino(emisiones, trans, alinear=False):
    """Viterbi sobre una matriz de emisiones ya calculada (tramas x estados)."""
    prev = np.full(ESTADOS, -np.inf)
    prev[0] = emisiones[0, 0]
    origen = np.zeros((len(emisiones), ESTADOS), dtype=bool) if alinear else None
    for t in range(1, len(emisiones)):
        queda = prev + trans[:, 0]
        avanza = np.r_[-np.inf, prev[:-1] + trans[:-1, 1]]
        if alinear:
            origen[t] = avanza > queda
        prev = emisiones[t] + np.maximum(queda, avanza)
    if not alinear:
        return (prev[-1] + trans[-1, 1]) / len(emisiones)
    ruta = np.full(len(emisiones), ESTADOS-1)
    for t in range(len(emisiones)-1, 0, -1):
        ruta[t-1] = ruta[t] - int(origen[t, ruta[t]])
    return ruta

def _emisiones_gmm(x, mezclas):
    return np.column_stack([g.score_samples(x) for g in mezclas])

def _estadisticas_gmm(secuencias, rutas, componentes, semilla):
    frames, grupos = np.concatenate(secuencias), np.concatenate(rutas)
    mezclas, transiciones = [], []
    for estado in range(ESTADOS):
        datos = frames[grupos == estado]
        k = max(1, min(componentes, len(datos) // 20))
        mezclas.append(GaussianMixture(k, covariance_type='diag', reg_covar=0.05,
                                       random_state=semilla).fit(datos))
        avanza = (len(secuencias) + 1) / (len(datos) + 2)
        transiciones.append([np.log1p(-avanza), np.log(avanza)])
    return mezclas, np.array(transiciones)

def ajustar_hmm_gmm(secuencias, componentes=COMPONENTES, iteraciones=3, semilla=0):
    # Arranca con la alineación del HMM de una gaussiana y la refina con las mezclas.
    base = ajustar_hmm(secuencias)
    rutas = [viterbi(x, base, alinear=True) for x in secuencias]
    for _ in range(iteraciones):
        mezclas, trans = _estadisticas_gmm(secuencias, rutas, componentes, semilla)
        rutas = [_mejor_camino(_emisiones_gmm(x, mezclas), trans, alinear=True) for x in secuencias]
    return _estadisticas_gmm(secuencias, rutas, componentes, semilla)

def puntaje_hmm_gmm(x, modelo):
    mezclas, trans = modelo
    return _mejor_camino(_emisiones_gmm(x, mezclas), trans)

def predecir_hmm_gmm(x, modelos):
    return max(modelos, key=lambda palabra: puntaje_hmm_gmm(x, modelos[palabra]))
