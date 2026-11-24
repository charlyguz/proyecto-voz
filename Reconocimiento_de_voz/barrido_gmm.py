"""Barrido opcional: cuántas gaussianas por estado conviene usar en el HMM-GMM.
Uso: python barrido_gmm.py   (tarda ~1 min; imprime aciertos por número de componentes)"""
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from voz import leer_corpus, rasgos
from acustica import cmvn
from modelos import ajustar_hmm_gmm, predecir_hmm_gmm

train, test = leer_corpus(Path('datos'))
ytrain = np.array([p.parent.name for p in train]); ytest = [p.parent.name for p in test]
xtrain = [cmvn(rasgos(p)) for p in train]; xtest = [cmvn(rasgos(p)) for p in test]
esc = StandardScaler().fit(np.concatenate(xtrain))
seq = [esc.transform(x) for x in xtrain]; seqt = [esc.transform(x) for x in xtest]
for k in (1, 2, 3, 4):
    modelos = {w: ajustar_hmm_gmm([x for x, y in zip(seq, ytrain) if y == w], componentes=k)
               for w in sorted(set(ytrain))}
    ok = sum(predecir_hmm_gmm(x, modelos) == y for x, y in zip(seqt, ytest))
    ok_tr = sum(predecir_hmm_gmm(x, modelos) == y for x, y in zip(seq[::4], ytrain[::4]))
    print(f'{k} gaussianas por estado: prueba {ok/len(ytest):.1%}  entrenamiento (muestra) {ok_tr/len(seq[::4]):.1%}', flush=True)
