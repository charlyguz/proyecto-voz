"""Procesamiento común para entrenamiento e inferencia, sin modelos externos.

Las etapas están separadas (leer, recortar, espectro) para que la interfaz pueda
mostrar cada una; extraer() las encadena exactamente igual que antes.
"""
from math import gcd
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.fft import dct
from numpy.lib.stride_tricks import sliding_window_view

FS, VENTANA, SALTO, FFT = 16000, 400, 160, 512

def filtros_mel():
    # Se conserva la banda compartida con las grabaciones originales de 8 kHz.
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    puntos = 700 * (10 ** (np.linspace(mel(80), mel(3900), 28) / 2595) - 1)
    hz = np.fft.rfftfreq(FFT, 1 / FS)
    banco = []
    for a, b, c in zip(puntos, puntos[1:], puntos[2:]):
        banco.append(np.maximum(0, np.minimum((hz-a)/(b-a), (c-hz)/(c-b))))
    return np.array(banco)

BANCO = filtros_mel()

def tramas(x):
    sobrante = (-(len(x) - VENTANA)) % SALTO
    return sliding_window_view(np.pad(x, (0, sobrante)), VENTANA)[::SALTO]

def leer(archivo):
    """Señal mono a 16 kHz, sin componente continua y con pico 0.95; también la fs original."""
    fs, raw = wavfile.read(archivo)
    if raw.dtype.kind == 'u':
        audio = (raw.astype(float) - 128) / 128
    elif raw.dtype.kind == 'i':
        audio = raw.astype(float) / (2 ** (8 * raw.dtype.itemsize - 1))
    else:
        audio = raw.astype(float)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or not 0.06 <= len(audio)/fs <= 10 or not np.all(np.isfinite(audio)):
        raise ValueError("Se necesita una palabra aislada en un WAV de 0.06 a 10 segundos.")
    audio -= np.mean(audio)
    if np.max(np.abs(audio)) < 1e-4:
        raise ValueError("Volumen insuficiente o silencio. Repite la toma.")
    if fs != FS:
        divisor = gcd(fs, FS)
        audio = resample_poly(audio, FS // divisor, fs // divisor)
    audio *= 0.95 / max(np.max(np.abs(audio)), 1e-10)
    return audio, fs

def recortar(audio):
    """Inicio y fin, en muestras, del tramo con energía (con margen para las consonantes)."""
    bloques = tramas(audio)
    rms = np.sqrt((bloques ** 2).mean(axis=1))
    activas = np.flatnonzero(rms >= rms.max() * 0.055)
    inicio = max(0, (activas[0] - 4) * SALTO)
    fin = min(len(audio), (activas[-1] + 4) * SALTO + VENTANA)
    return inicio, fin

def espectro(audio):
    """Energía logarítmica en 26 bandas Mel y MFCC 1–13 de la señal ya recortada."""
    enfasis = np.r_[audio[0], audio[1:] - 0.97 * audio[:-1]]
    potencia = abs(np.fft.rfft(tramas(enfasis) * np.hamming(VENTANA), n=FFT))**2 / FFT
    ruido = np.percentile(potencia, 10, axis=0)
    limpia = np.maximum(potencia - 0.8 * ruido, 0.1 * potencia)
    logmel = np.log(np.maximum(limpia @ BANCO.T, 1e-10))
    mfcc = dct(logmel, type=2, axis=1, norm='ortho')[:, 1:14]
    return logmel, mfcc

def extraer(archivo, detalle=False):
    audio, _ = leer(archivo)
    inicio, fin = recortar(audio)
    audio = audio[inicio:fin]
    logmel, mfcc = espectro(audio)
    if len(mfcc) < 5:
        raise ValueError("Señal demasiado breve tras el recorte.")
    return (audio, logmel, mfcc) if detalle else mfcc

def cmvn(secuencia):
    """Normalización de media y varianza por grabación (CMVN).

    A cada coeficiente se le resta su media y se divide entre su desviación a lo largo
    de la grabación. Así se cancela buena parte de lo que es propio del micrófono y de
    la voz (un timbre más grave o un canal distinto desplazan los MFCC de forma casi
    constante) y queda la forma en que cambian a lo largo de la palabra.
    Se aplica solo a los modelos secuenciales (HMM y HMM-GMM).
    """
    return (secuencia - secuencia.mean(axis=0)) / (secuencia.std(axis=0) + 1e-8)

def resumen(secuencia):
    # Tres tercios distinguen inicio, núcleo y terminación de cada palabra.
    return np.concatenate([v for tramo in np.array_split(secuencia, 3)
                           for v in (tramo.mean(axis=0), tramo.std(axis=0))])
