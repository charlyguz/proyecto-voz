"""Graba un WAV mono desde el micrófono de la PC. Uso: python grabar.py mi_voz.wav"""
from pathlib import Path
import argparse
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archivo', type=Path)
    args = p.parse_args()
    if args.archivo.suffix.lower() != '.wav' or args.archivo.exists():
        sys.exit('Elige un nombre .wav nuevo para conservar las tomas existentes.')
    try:
        import sounddevice as sd
    except ImportError:
        sys.exit('Para usar el micrófono instala el complemento: python -m pip install sounddevice')
    try:
        fs = int(sd.query_devices(kind='input')['default_samplerate'])
        input('Acerca el micrófono. Pulsa Enter y espera a ver HABLA. ')
        toma = sd.rec(round(2.5*fs), samplerate=fs, channels=1, dtype='float32')
        print('HABLA. Di una palabra y espera.', flush=True)
        sd.wait()
    except (sd.PortAudioError, ValueError, OSError) as e:
        sys.exit(f'No se pudo abrir el micrófono. Revisa los permisos o importa un WAV. {e}')
    pico = float(np.max(np.abs(toma)))
    if pico < 0.005:
        sys.exit('Volumen insuficiente. Acércate al micrófono y repite.')
    if pico > 0.995:
        print('La toma pudo saturarse. Escúchala y repite más lejos si oyes distorsión.')
    g = gcd(16000, fs)
    x = resample_poly(toma[:, 0], 16000 // g, fs // g)
    args.archivo.parent.mkdir(parents=True, exist_ok=True)
    with args.archivo.open('xb') as f:
        wavfile.write(f, 16000, np.rint(np.clip(x,-1,1)*32767).astype(np.int16))
    print('Guardado:', args.archivo)

if __name__ == '__main__':
    main()
