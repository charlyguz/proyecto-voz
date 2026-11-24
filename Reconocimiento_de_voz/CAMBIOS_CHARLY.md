# Cambios de Charly sobre la versión de Diego (24 nov)

## 1. Dos modelos nuevos (ahora se comparan cuatro)

- **HMM-GMM** (`modelos.py`, al final): el mismo HMM de 5 estados, pero cada estado usa una mezcla de 3 gaussianas.
- **MLP** (`voz.py`): una red neuronal feedforward 128-64, que recibe el mismo vector de 78 valores que la SVM.
- `voz.py experimentar` entrena y evalúa los cuatro modelos. `voz.py reconocer` imprime las cuatro predicciones.
- `barrido_gmm.py` compara 1, 2, 3 y 4 gaussianas por estado. Sirve para justificar en el informe por qué la GMM no mejora.

Resultados con el corpus FSDD en inglés (1,000 audios de dos voces que no se usaron para entrenar):

| Modelo | Aciertos |
|---|---|
| HMM | 85.3 % |
| SVM | 82.4 % |
| HMM-GMM | 80.9 % |
| MLP | 77.0 % |

`resultados/` ya contiene los cuatro modelos. Los resultados originales de Diego (solo HMM y SVM) quedaron en `resultados_hmm_svm_diego/`.

## 2. Corpus SINTÉTICOS en español e inglés, con aumentación

- `generar_corpus_tts.py --idioma es` crea `datos_es_tts/`: cero a diez, 17 voces de eSpeak NG y 4,488 WAV.
- `generar_corpus_tts.py --idioma en` crea `datos_en_tts/`: zero a nine, 17 voces y 4,080 WAV.
- Cada síntesis varía velocidad y tono, y se guarda en 3 versiones con ruido blanco o rosa, eco (reverberación), distorsión y canal telefónico.
- Se entrena con 14 voces y se prueba con 3.
- `armar_mezcla.py` combina corpus para probar si los sintéticos ayudan con voces humanas.

| Experimento | HMM | HMM-GMM | SVM | MLP | Carpeta |
|---|---|---|---|---|---|
| Español sintético | 67.4 % | 79.7 % | 78.8 % | 81.3 % | `resultados_es_tts/` |
| Inglés sintético | 74.0 % | 75.8 % | 78.2 % | 77.5 % | `resultados_en_tts/` |
| Solo sintético, probado con humanos | 20.8 % | 31.3 % | 47.1 % | 52.7 % | `resultados_solo_tts_en/` |
| FSDD + sintético, probado con humanos | 69.2 % | 83.9 % | 79.6 % | 80.5 % | `resultados_en_mezcla/` |
| Solo FSDD (humanos) | **85.3 %** | 80.9 % | 82.4 % | 77.0 % | `resultados/` |

**Lo que hay que decir en la defensa:** son voces de sintetizador, NO de personas. Solas no sirven para reconocer humanos. Mezcladas con humanos ayudan a los modelos flexibles (HMM-GMM y MLP) y perjudican al HMM simple. Faltan grabaciones reales de ustedes, sobre todo en español.

En la interfaz, elijan `resultados_es_tts` en el selector **Modelos** para reconocer en español.

```sh
python generar_corpus_tts.py --idioma es
python voz.py experimentar --datos datos_es_tts --salida resultados_es_tts
python armar_mezcla.py --entrenar datos datos_en_tts --probar datos --salida datos_en_mezcla
python voz.py experimentar --datos datos_en_mezcla --salida resultados_en_mezcla
```

## 3. Interfaz

- No hubo cambios funcionales. Solo se agregó «diez» al orden de las palabras.
- La pestaña Resultados ya muestra los cuatro modelos (métricas y matrices).
- Las pestañas Reconocer y Mis pruebas siguen mostrando solo HMM y SVM. Pendiente (Diego): agregar HMM_GMM y MLP ahí.

## 4. Informe

`Seccion_modelos_y_resultados.docx` (y `.md`) contiene el texto listo para pegar en `Informe_tecnico.docx`: desarrollo de los modelos, tablas de resultados, barrido de gaussianas, errores más comunes, conclusiones y referencias nuevas. Ya incluye el experimento en español.
