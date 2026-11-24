"""Genera un corpus SINTÉTICO de dígitos con el sintetizador libre eSpeak NG
(síntesis por formantes, local, sin internet ni modelos neuronales) y le aplica
aumentación de datos para que cada toma sea distinta.

Uso:
    python generar_corpus_tts.py --idioma es        (crea datos_es_tts/, cero a diez)
    python generar_corpus_tts.py --idioma en        (crea datos_en_tts/, zero a nine)
    opciones: --tomas 8 --versiones 3 --salida carpeta --semilla 7

Requiere el programa espeak-ng (Linux: sudo apt install espeak-ng;
Windows: instalador .msi de https://github.com/espeak-ng/espeak-ng/releases).

Cada "voz" combina un acento con una variante de eSpeak (timbre masculino o
femenino) y un tono base propio. Por cada síntesis (velocidad y tono al azar) se
guardan varias versiones con aumentaciones aleatorias:
  - ruido de fondo blanco o rosa (SNR de 5 a 35 dB)
  - reverberación (respuesta al impulso sintética, RT60 de 0.1 a 0.6 s)
  - distorsión suave por saturación (tanh)
  - canal telefónico (paso banda 300-3400 Hz)
  - volumen y silencios al inicio y al final
La versión 0 de cada síntesis solo lleva ruido leve. Las últimas voces de la
lista se reservan completas para prueba. Salida: WAV mono de 16 kHz y 16 bits.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, butter, sosfilt, fftconvolve, lfilter

FS = 16000
PALABRAS = {
    'es': ['cero', 'uno', 'dos', 'tres', 'cuatro', 'cinco', 'seis', 'siete', 'ocho', 'nueve', 'diez'],
    'en': ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'],
}
ACENTOS = {'es': ['es-419', 'es'], 'en': ['en-us', 'en-gb']}
VARIANTES = ['male1', 'female1', 'male2', 'female2', 'male3', 'female3', 'klatt', 'male4',
             'female4', 'Pablo', 'male6', 'Andrea', 'male7', 'klatt3',   # entrenamiento
             'male5', 'female5', 'Annie']                                 # prueba
VOCES_PRUEBA = 3


def sintetizar(texto, voz, velocidad, tono, tmp):
    salida = Path(tmp) / 't.wav'
    subprocess.run(['espeak-ng', '-v', voz, '-s', str(velocidad), '-p', str(tono),
                    '-w', str(salida), texto], check=True, capture_output=True)
    fs, x = wavfile.read(salida)
    return resample_poly(x.astype(float) / 32768, FS, fs)


def ruido(rng, n, rosa):
    r = rng.standard_normal(n)
    if rosa:  # filtro de Paul Kellet aproximado: espectro ~1/f
        r = lfilter([0.049922035, -0.095993537, 0.050612699, -0.004408786],
                    [1, -2.494956002, 2.017265875, -0.522189400], r)
    return r / (np.std(r) + 1e-12)


def reverberar(rng, x):
    rt60 = rng.uniform(0.1, 0.6)
    t = np.arange(int(rt60 * FS)) / FS
    rir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)
    rir[0] = 1.0
    humedo = fftconvolve(x, rir)[:len(x)]
    mezcla = rng.uniform(0.2, 0.6)
    return (1 - mezcla) * x + mezcla * humedo / (np.abs(humedo).max() + 1e-12) * np.abs(x).max()


def aumentar(rng, x, limpia):
    x = np.r_[np.zeros(int(rng.uniform(0.05, 0.35) * FS)), x,
              np.zeros(int(rng.uniform(0.05, 0.35) * FS))]
    x /= np.abs(x).max() + 1e-12
    if not limpia:
        if rng.random() < 0.5:
            x = reverberar(rng, x)
        if rng.random() < 0.3:
            drive = rng.uniform(1.5, 5)
            x = np.tanh(drive * x) / np.tanh(drive)
        if rng.random() < 0.25:
            x = sosfilt(butter(4, [300, 3400], 'bandpass', fs=FS, output='sos'), x)
    snr = rng.uniform(25, 40) if limpia else rng.uniform(5, 35)
    potencia = np.mean(x[np.abs(x) > 0.02 * np.abs(x).max()] ** 2)
    x = x + ruido(rng, len(x), rosa=rng.random() < 0.5) * np.sqrt(potencia / 10 ** (snr / 10))
    x *= rng.uniform(0.3, 0.9) / (np.abs(x).max() + 1e-12)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--idioma', choices=PALABRAS, default='es')
    ap.add_argument('--tomas', type=int, default=8, help='síntesis distintas por palabra y voz')
    ap.add_argument('--versiones', type=int, default=3, help='versiones aumentadas por síntesis')
    ap.add_argument('--salida', type=Path)
    ap.add_argument('--semilla', type=int, default=7)
    a = ap.parse_args()
    raiz = a.salida or Path(f'datos_{a.idioma}_tts')
    rng = np.random.default_rng(a.semilla)
    voces = [(f'{a.idioma}{i+1:02d}', f'{ACENTOS[a.idioma][i % 2]}+{v}') for i, v in enumerate(VARIANTES)]
    total = 0
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        for i, (vid, voz) in enumerate(voces):
            particion = 'prueba' if i >= len(voces) - VOCES_PRUEBA else 'entrenamiento'
            base_tono = rng.integers(30, 70)
            for palabra in PALABRAS[a.idioma]:
                carpeta = raiz / particion / vid / palabra
                carpeta.mkdir(parents=True, exist_ok=True)
                for n in range(a.tomas):
                    x = sintetizar(palabra, voz, int(rng.integers(110, 200)),
                                   int(np.clip(base_tono + rng.integers(-12, 13), 0, 99)), tmp)
                    for k in range(a.versiones):
                        y = aumentar(rng, x.copy(), limpia=(k == 0))
                        wavfile.write(carpeta / f'{n:02d}_{k}.wav', FS, (np.clip(y, -1, 1) * 32767).astype(np.int16))
                        total += 1
            print(f'{vid} ({voz}) -> {particion}', flush=True)
    print(f'{total} archivos en {raiz}/')


if __name__ == '__main__':
    main()
