"""Genera las figuras del informe a partir de las carpetas resultados*/.
Uso: python graficas_informe.py   (requiere matplotlib; crea figuras/)"""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELOS = ['HMM', 'HMM_GMM', 'SVM', 'MLP']
NOMBRES = {'HMM': 'HMM', 'HMM_GMM': 'HMM-GMM', 'SVM': 'SVM', 'MLP': 'MLP'}
COLORES = {'HMM': '#2a78d6', 'HMM_GMM': '#1f8a6f', 'SVM': '#eb6834', 'MLP': '#7a4cc2'}
ESCENARIOS = [('resultados_solo_tts_en', 'Solo sintético'),
              ('resultados', 'Solo humano (FSDD)'),
              ('resultados_en_mezcla', 'Humano + sintético')]
salida = Path('figuras'); salida.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

# Figura: aciertos con voces humanas reservadas (lucas y theo) según el entrenamiento.
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ancho = 0.2
for i, m in enumerate(MODELOS):
    v = [json.loads((Path(c) / 'metricas.json').read_text())[m]['accuracy'] * 100 for c, _ in ESCENARIOS]
    xs = np.arange(len(ESCENARIOS)) + (i - 1.5) * ancho
    ax.bar(xs, v, ancho * 0.92, color=COLORES[m], label=NOMBRES[m])
    for x, y in zip(xs, v):
        ax.text(x, y + 1, f'{y:.0f}', ha='center', fontsize=8)
ax.set_xticks(range(len(ESCENARIOS)), [n for _, n in ESCENARIOS])
ax.set_ylabel('Accuracy (%)'); ax.set_ylim(0, 105)
ax.axhline(10, color='#999', lw=0.8, ls='--'); ax.text(2.45, 12, 'azar', color='#777', fontsize=8)
ax.legend(ncol=4, frameon=False, loc='upper left')
ax.set_title('Prueba con voces humanas reservadas (1,000 audios)', fontsize=10)
fig.tight_layout(); fig.savefig(salida / 'comparacion_modelos.png', dpi=200); plt.close(fig)

# Figura: matrices de confusión del mejor entrenamiento.
carpeta = Path('resultados_en_mezcla')
fig, ejes = plt.subplots(1, 4, figsize=(11, 3.2))
for ax, m in zip(ejes, MODELOS):
    filas = list(csv.reader((carpeta / f'confusion_{m}.csv').open(encoding='utf-8')))
    etiquetas = filas[0][1:]
    mat = np.array([[int(v) for v in f[1:]] for f in filas[1:]])
    orden = np.argsort([['zero','one','two','three','four','five','six','seven','eight','nine'].index(e) for e in etiquetas])
    mat = mat[np.ix_(orden, orden)]
    ax.imshow(mat, cmap='Blues', vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(mat):
        if v: ax.text(j, i, v, ha='center', va='center', fontsize=6, color='white' if v > 60 else '#333')
    ax.set_xticks(range(10), range(10), fontsize=7); ax.set_yticks(range(10), range(10), fontsize=7)
    ax.set_title(f'{NOMBRES[m]}: {np.trace(mat)} / {mat.sum()}', fontsize=9)
    ax.set_xlabel('predicho', fontsize=8)
ejes[0].set_ylabel('real', fontsize=8)
fig.tight_layout(); fig.savefig(salida / 'confusion_mezcla.png', dpi=200); plt.close(fig)
print('Figuras en', salida)
