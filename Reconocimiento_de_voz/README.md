# Reconocimiento de dígitos hablados desde cero

Proyecto final de Reconocimiento de Voz, ESCOM-IPN.

Reconocedor de palabras aisladas (dígitos) sin APIs externas ni modelos preentrenados. El pipeline es preprocesamiento, MFCC y cuatro modelos clásicos (HMM, HMM-GMM, SVM y una red neuronal MLP), evaluados con accuracy y WER.

- **Cómo usarlo:** [EMPIEZA_AQUI.md](EMPIEZA_AQUI.md)
- **Qué cambió en la versión 2:** [CAMBIOS_CHARLY.md](CAMBIOS_CHARLY.md)
- **Informe:** `Informe_tecnico_v2.docx` / `.pdf`
- **Figuras del informe:** `python graficas_informe.py` (requiere `pip install matplotlib`)

## Arranque rápido

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip ...
.venv/bin/python voz.py experimentar             # entrena y evalúa con FSDD (inglés)
.venv/bin/python interfaz.py                     # interfaz en http://127.0.0.1:8765
```

## Corpus

| Carpeta | Contenido | En el repo |
|---|---|---|
| `datos/` | FSDD v1.0.10: 3,000 audios humanos en inglés, 6 voces (CC BY-SA 4.0) | Sí |
| `datos_es_tts/`, `datos_en_tts/` | Corpus sintéticos con eSpeak NG y aumentación | No; se generan con `python generar_corpus_tts.py --idioma es` (o `en`) |

Los modelos ya entrenados (`resultados*/modelos.joblib`) sí están en el repo, así que la interfaz funciona sin regenerar nada.

## Equipo

Charly y Diego.
