"""Validación dejando una voz fuera sobre un corpus con voces identificadas.

Uso:
    python validacion_por_voz.py --datos datos_es_real --salida resultados_es_real_por_voz
    python validacion_por_voz.py --datos datos_es_real --extra datos_es_tts --salida resultados_es_mezcla_por_voz

Junta las voces de entrenamiento/ y prueba/ de --datos. En cada iteración reserva una
voz para prueba y entrena los cuatro modelos con las demás (y, si se indica, con la
versión limpia _0 de cada síntesis de --extra/entrenamiento). Así cada grabación se
evalúa una vez con modelos que nunca escucharon esa voz. Usa voz.py experimentar.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

MODELOS = ('HMM', 'HMM_GMM', 'SVM', 'MLP')

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--datos', type=Path, required=True)
ap.add_argument('--extra', type=Path, help='corpus sintético que se suma al entrenamiento de cada iteración')
ap.add_argument('--salida', type=Path, required=True)
a = ap.parse_args()
if a.salida.exists():
    raise SystemExit(f'{a.salida} ya existe; elige otro nombre.')

voces = {v.name: v.resolve() for particion in ('entrenamiento', 'prueba')
         for v in sorted((a.datos / particion).iterdir()) if v.is_dir()}
filas, total = [], {m: [0, 0] for m in MODELOS}
with TemporaryDirectory() as tmp:
    for reservada in sorted(voces):
        datos = Path(tmp) / reservada / 'datos'
        for voz, origen in voces.items():
            destino = datos / ('prueba' if voz == reservada else 'entrenamiento') / voz
            destino.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(origen, destino)
        if a.extra:
            for wav in sorted((a.extra / 'entrenamiento').glob('*/*/*_0.wav')):
                destino = datos / 'entrenamiento' / f'extra-{wav.parents[1].name}' / wav.parent.name / wav.name
                destino.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(wav.resolve(), destino)
        res = Path(tmp) / reservada / 'res'
        subprocess.run([sys.executable, 'voz.py', 'experimentar', '--datos', str(datos), '--salida', str(res)],
                       cwd=Path(__file__).parent, check=True, stdout=subprocess.DEVNULL)
        m = json.loads((res / 'metricas.json').read_text(encoding='utf-8'))
        filas.append([reservada, *(f"{m[k]['aciertos']}/{m[k]['N']}" for k in MODELOS)])
        for k in MODELOS:
            total[k][0] += m[k]['aciertos']
            total[k][1] += m[k]['N']
        print(*filas[-1], flush=True)

filas.append(['total', *(f'{c}/{n} = {100 * c / n:.1f} %' for c, n in total.values())])
a.salida.mkdir(parents=True)
with (a.salida / 'por_voz.csv').open('w', encoding='utf-8', newline='') as f:
    csv.writer(f).writerows([['voz_reservada', *MODELOS], *filas])
print(*filas[-1])
