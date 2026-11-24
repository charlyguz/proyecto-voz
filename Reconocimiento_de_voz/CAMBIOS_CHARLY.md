# Cambios de la versión 2 (24 nov)

## Resumen de resultados (prueba con 1,000 audios de 2 voces humanas que no se usaron para entrenar)

| Entrenamiento | HMM | HMM-GMM | SVM | MLP | Carpeta |
|---|---|---|---|---|---|
| Versión 1 de Diego (sin CMVN, 2 modelos) | 85.3 % | — | 82.4 % | — | `resultados_hmm_svm_diego/` |
| Solo humano (FSDD) | 88.6 % | 87.4 % | 82.4 % | 77.0 % | `resultados/` |
| **Humano + sintético limpio (el mejor)** | 91.3 % | **92.3 %** | 83.7 % | 85.3 % | `resultados_en_mezcla/` |
| Solo sintético | 48.5 % | 45.9 % | 47.1 % | 52.7 % | `resultados_solo_tts_en/` |

Corpus sintéticos probados contra sí mismos: español (cero a diez) entre 76.8 % y 81.3 %, en `resultados_es_tts/`; inglés entre 76.8 % y 78.3 %, en `resultados_en_tts/`.

## Qué cambió

1. **Dos modelos nuevos.**
   - **HMM-GMM** (`modelos.py`): 5 estados con 3 gaussianas por estado.
   - **MLP** (`voz.py`): red neuronal 128-64 sobre el mismo vector de 78 valores que la SVM.
   - `voz.py experimentar` entrena y evalúa los cuatro modelos.
2. **CMVN en los HMM** (`acustica.py`, función `cmvn`). Normaliza cada grabación a media cero y varianza uno antes del HMM y del HMM-GMM. Así se cancela la diferencia de voz y de micrófono. Con esto, el HMM sube de 85.3 % a 88.6 %. La SVM y la MLP no lo usan porque con CMVN empeoran.
3. **Corpus sintéticos** (`generar_corpus_tts.py`).
   - Usan eSpeak NG, con 17 voces por idioma y variaciones de velocidad y tono.
   - Cada síntesis se guarda en 3 versiones: una limpia y dos con ruido, eco, distorsión o canal telefónico.
   - Requieren `espeak-ng` instalado. No se suben al repo porque pesan 340 MB.
4. **Mezcla de corpus** (`armar_mezcla.py --solo-limpias`). Agrega a FSDD solo la versión limpia de cada síntesis. Esta dosis es la que mejora los cuatro modelos. Con toda la aumentación, el HMM simple bajaba a 69 %.
5. **Interfaz.**
   - La pestaña Reconocer muestra los 4 modelos.
   - Mis pruebas guarda las 4 predicciones.
   - Resultados ya mostraba todo lo que hay en `metricas.json`.
   - El segundo ejemplo ahora es `lucas/nine/10.wav` (los HMM dicen nine; la SVM y la MLP dicen five).
6. **Informe** (`Informe_tecnico_v2.docx` y `.pdf`).
   - Tiene las secciones que pide el PDF: Portada, Índice, Introducción, Estado del arte, Desarrollo, Conclusiones y Referencias en formato IEEE.
   - En Word: llenar la portada y actualizar el índice (clic derecho → Actualizar campo).
   - Las figuras salen de `graficas_informe.py` (necesita `pip install matplotlib`).
   - `barrido_gmm.py` justifica el número de gaussianas.

## Comandos para reproducir todo

```sh
python voz.py experimentar                                      # FSDD -> resultados/
python generar_corpus_tts.py --idioma en                        # -> datos_en_tts/
python generar_corpus_tts.py --idioma es                        # -> datos_es_tts/
python armar_mezcla.py --entrenar datos datos_en_tts --probar datos --salida datos_en_mezcla --solo-limpias
python voz.py experimentar --datos datos_en_mezcla --salida resultados_en_mezcla
python voz.py experimentar --datos datos_es_tts --salida resultados_es_tts
python graficas_informe.py
```

## Pendiente

- Grabaciones reales en español (cero a diez) de varias personas, para probar `resultados_es_tts` con voces humanas y reentrenar mezclando.
- Diapositivas para la exposición.
