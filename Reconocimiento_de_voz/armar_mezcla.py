"""Arma un corpus combinado para medir si los audios sintéticos ayudan con voces reales.

Uso:
    python armar_mezcla.py --entrenar datos datos_en_tts --probar datos --salida datos_en_mezcla --solo-limpias
    python voz.py experimentar --datos datos_en_mezcla --salida resultados_en_mezcla

Toma la carpeta entrenamiento/ de cada corpus de --entrenar y la carpeta prueba/ de
--probar. Las voces se renombran con el nombre del corpus de origen para no chocar.
"""
import argparse
from pathlib import Path
import shutil

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--entrenar', type=Path, nargs='+', required=True)
ap.add_argument('--probar', type=Path, required=True)
ap.add_argument('--salida', type=Path, required=True)
ap.add_argument('--solo-limpias', action='store_true',
                help='de los corpus sintéticos, usar solo la versión 0 (sin aumentación fuerte) de cada síntesis')
a = ap.parse_args()
if a.salida.exists():
    raise SystemExit(f'{a.salida} ya existe; bórrala o elige otro nombre.')
for origen, particion in [*((c, 'entrenamiento') for c in a.entrenar), (a.probar, 'prueba')]:
    for wav in sorted((origen / particion).glob('*/*/*.wav')):
        if a.solo_limpias and particion == 'entrenamiento' and '_' in wav.stem and not wav.stem.endswith('_0'):
            continue
        voz, palabra = wav.parents[1].name, wav.parent.name
        destino = a.salida / particion / f'{origen.name}-{voz}' / palabra / wav.name
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(wav, destino)
print('Listo:', a.salida)
