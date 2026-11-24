# Reconocimiento de diez palabras en una PC

Abre primero **Informe_tecnico.pdf** si quieres entender o consultar el proyecto desde el celular. Para presentar, usa la PC, extrae el ZIP completo y conserva la estructura de carpetas. **Informe_tecnico.docx** es la versión editable. Completa la portada con los datos de tu equipo, grupo, docente y fecha real.

## 1. Usar la interfaz (lo más fácil)

La interfaz hace lo mismo que los comandos de abajo, pero en una ventana del navegador: grabar con el micrófono, abrir archivos, ver los resultados y entrenar. Todo corre en tu PC con el mismo código de `voz.py`; no usa internet ni paquetes adicionales.

- **Windows:** doble clic en **iniciar_interfaz.bat**. La primera vez crea `.venv` e instala `requirements.txt` (necesita internet solo esa vez). Después abre el navegador en `http://127.0.0.1:8765`.
- **macOS o Linux:** `sh iniciar_interfaz.sh`.
- **Si ya tienes el entorno:** `python interfaz.py` (opciones: `--puerto 9000`, `--sin-navegador`).

Deja abierta la ventana negra mientras la usas; ciérrala con Ctrl+C. La primera vez que grabes, el navegador pide permiso para el micrófono: acéptalo. Usa Chrome, Edge o Firefox.

| Pestaña | Qué haces ahí |
| --- | --- |
| Reconocer | Graba un dígito (botón o barra espaciadora), abre un WAV/M4A/MP3 o elige una toma del corpus. Ves la palabra que elige cada modelo, sus puntajes, la señal recortada, la energía Mel con los 5 estados del HMM y los MFCC. Al reproducir, una línea sigue el audio sobre las gráficas. |
| Mis pruebas | La sección 3 de esta guía, guiada: eliges la palabra, grabas, escuchas y decides si la toma es válida antes de ver la predicción. Guarda en `mis_audios/` y llena `mis_pruebas.csv` con los aciertos de cada modelo. |
| Resultados | Métricas, aciertos por voz y matrices de confusión. Al elegir una celda ves esas tomas y puedes escucharlas o analizarlas. |
| Corpus y entrenamiento | Graba un corpus propio por rondas (sección 4) y ejecuta `voz.py experimentar` con un botón. `datos/` no se puede modificar desde aquí. |

El selector **Modelos** (arriba a la derecha) elige qué `modelos.joblib` se usa para reconocer, por ejemplo `resultados` (inglés) o `resultados_es` si entrenaste un corpus en español.

Para la exposición, la pestaña Reconocer con los dos ejemplos de la izquierda («seven» y el desacuerdo en «nine») cubre el minuto 3:00–4:00 de la sección 6. En «nine», elige *nine* y luego *five* en los puntajes del HMM para comparar sus alineaciones.

## 2. Primera ejecución en la PC (terminal)

Instala Python 3.12 de 64 bits. Abre una terminal en la carpeta que contiene voz.py (en Windows, abre esa carpeta en el Explorador, escribe powershell en la barra de dirección y presiona Enter). La instalación inicial de paquetes necesita conexión o copias locales. Después, el entrenamiento y el reconocimiento funcionan sin internet.

**Windows, PowerShell.** Estos comandos usan el Python del entorno sin activar scripts.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe voz.py reconocer datos/prueba/theo/seven/0.wav
```

**macOS o Linux.**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python voz.py reconocer datos/prueba/theo/seven/0.wav
```

En los pasos siguientes, donde diga `python`, usa `.\.venv\Scripts\python.exe` en Windows o el `python` del entorno activado en macOS/Linux. Para el ejemplo anterior, la salida verificada es `seven` en HMM, HMM_GMM y SVM, y `six` en la MLP. Los modelos incluidos proceden del código y del corpus del paquete. Para reconstruirlos y conservar los archivos originales:

```sh
python voz.py experimentar --datos datos --salida resultados_repetidos
python voz.py reconocer datos/prueba/lucas/nine/10.wav --modelos resultados_repetidos/modelos.joblib
```

Este segundo WAV contiene “nine”. Los dos HMM predicen “nine”; la SVM y la MLP predicen “five”. Escucha la grabación, compara las dos salidas y busca su fila en predicciones.csv. Ya forma parte del conjunto de prueba.

## 3. Grabar tu voz para una demostración

**Tu aportación más sencilla.** Graba un primer lote de diez archivos, una pronunciación por dígito en inglés, y mantenlo fuera de las carpetas de entrenamiento y prueba. Puedes presentar esta pequeña evaluación como una comprobación adicional con tu voz. Los 3,000 audios públicos ya permiten cumplir el experimento obligatorio.

1. En la PC instala el complemento con `python -m pip install sounddevice`. Permite a la terminal el uso del micrófono. Si tu sistema Linux pide PortAudio, instala el paquete de tu distribución o usa la opción del celular.
2. Ejecuta `python grabar.py mis_audios/seven_01.wav`. Pulsa Enter y espera a que aparezca HABLA. Di “seven” una sola vez, a volumen normal y a unos 15–20 cm. El programa captura 2.5 segundos y guarda un WAV mono a 16 kHz.
3. Reproduce el archivo. Debes oír el inicio y el final de la palabra. Si se cortó o saturó, vuelve a grabar con un nombre nuevo. Conserva también las predicciones equivocadas de las tomas válidas.
4. Ejecuta `python voz.py reconocer mis_audios/seven_01.wav`. Anota las salidas en **mis_pruebas.csv**. Repite con zero, one, two, three, four, five, six, seven, eight y nine, en cualquier orden. Cuenta por separado los aciertos de cada modelo y divide entre diez. Informa cuántas tomas y cuántas personas participaron.
5. Para la exposición, guarda una captura de la terminal con el comando y la salida, y un WAV que puedas reproducir. Con una sola voz, el resultado describe tu caso.

**Con tu celular.** Usa Notas de Voz o cualquier grabadora, crea un archivo por palabra, compártelo a tu PC y conserva el original. Si el archivo es M4A, puedes abrirlo en un editor local que admita el formato y exportar audio WAV PCM de 16 bits o utilizar FFmpeg si está instalado:

```sh
ffmpeg -i seven_01.m4a -ac 1 -ar 16000 -c:a pcm_s16le seven_01.wav
python voz.py reconocer seven_01.wav
```

Cambiar únicamente la extensión deja los datos en el formato anterior. Un ruido persistente, una frase o un dígito dicho en español puede recibir cualquiera de las diez etiquetas inglesas. El sistema siempre elige una palabra para una entrada procesable.

## 4. Si quieren construir el proyecto en español

Este es un experimento adicional o una sustitución completa del corpus. Usa las etiquetas **cero, uno, dos, tres, cuatro, cinco, seis, siete, ocho, nueve**. Propuesta viable para un equipo: cinco personas × diez palabras × diez tomas = **500 archivos**. Cuatro personas aportan 400 archivos para entrenamiento y la quinta 100 para prueba. Acuerden la partición antes de entrenar y pidan permiso a cada participante para usar sus audios. Con una sola persona pueden probar el prototipo con el corpus incluido; evaluar voces nuevas en español requiere personas diferentes.

- Cada participante elige un identificador (p01 a p05). Haz diez rondas. En cada ronda cada persona dice las diez palabras una vez, cambiando el orden. Reparte cinco rondas por sesión en dos momentos distintos. Cada archivo contiene una palabra completa.
- Asegura que los diez dígitos aparezcan en cada voz. Anota micrófono, habitación y sesión. Conserva las repeticiones válidas aunque produzcan errores. Decide los criterios de descarte por calidad antes de ver predicciones.
- Usa la estructura `datos_es/entrenamiento/p01/cero/01.wav` hasta `10.wav`, y `datos_es/prueba/p05/cero/01.wav`. Repite con las diez etiquetas. Puedes dar esta ruta directamente a grabar.py. El programa de entrenamiento comprueba los identificadores compartidos y archivos idénticos entre particiones.
- Entrena y prueba con el mismo código. Mantén una carpeta de resultados propia:

```sh
python voz.py experimentar --datos datos_es --salida resultados_es
python voz.py reconocer demostracion_es.wav --modelos resultados_es/modelos.joblib
```

Sustituye demostracion_es.wav por una toma nueva. Si entregas la versión española, actualiza corpus, etiquetas, conteos, tablas y conclusiones del informe con los datos de esa corrida. Puedes conservar el experimento inglés como referencia si lo identificas por separado. Para comparar idiomas intervendrían también las voces, la cantidad de tomas y los micrófonos.

## 5. Qué contiene la entrega

| Archivo | Para qué sirve |
| --- | --- |
| acustica.py | Conversión, recorte, reducción de ruido y cálculo de los MFCC. |
| interfaz.py e interfaz_web/ | Interfaz en el navegador (sección 1). Solo escucha en 127.0.0.1. |
| iniciar_interfaz.bat / .sh | Preparan el entorno la primera vez y abren la interfaz. |
| modelos.py | Estimación de los HMM (1 gaussiana y mezclas GMM) y búsqueda del camino de Viterbi. |
| voz.py | Entrenamiento de los cuatro modelos, evaluación e inferencia por archivo. |
| grabar.py | Captura opcional con el micrófono de la PC. |
| datos/ | Audios humanos de FSDD ya organizados por partición, hablante y palabra. |
| resultados/modelos.joblib | Los cuatro modelos (HMM, HMM-GMM, SVM y MLP) entrenados con el corpus incluido. `resultados_en_mezcla/` trae el mejor entrenamiento (humano + sintético). |
| resultados/metricas.json | Valores exactos de aciertos, sustituciones y tasas. |
| resultados/predicciones.csv | Las 1,000 palabras de referencia y la salida de cada sistema. |
| resultados/confusion_HMM.csv y confusion_SVM.csv | Filas reales, columnas predichas, con sus etiquetas. |
| Informe_tecnico.docx y .pdf | Fundamentos, arquitectura, resultados y análisis de errores. |
| mis_pruebas.csv | Hoja para completar con tus diez grabaciones adicionales. |

## 6. Cómo explicarlo en cuatro minutos

- **0:00–0:40.** Define el alcance. “El sistema recibe un archivo que contiene uno de diez dígitos en inglés y escribe la palabra reconocida”. Muestra una grabación.
- **0:40–1:30.** Sigue la figura del informe. La onda se divide en tramas cortas. El banco Mel agrupa la energía en bandas y los MFCC resumen cómo se reparte. Una palabra completa deja una secuencia de vectores.
- **1:30–2:15.** Explica la comparación. El HMM alinea cinco estados en orden y permite alargar una etapa. La SVM resume tres tercios de la palabra y aprende una frontera entre clases.
- **2:15–3:00.** Da los conteos antes que los porcentajes. Las dos voces de prueba nunca se usaron para ajustar los modelos. Explica por qué, con una palabra por archivo, cada error equivale a una sustitución.
- **3:00–4:00.** Ejecuta el ejemplo de “seven”, muestra el desacuerdo real en “nine” y, si grabaste una toma, pruébala en directo. Cierra con qué experimento harías para investigar la diferencia entre voces.

**Antes de entregar:** completa la portada, abre el informe editable y expórtalo de nuevo a PDF si hiciste cambios. Ejecuta al menos el ejemplo en la PC de la exposición y comprueba que tú puedes explicar un acierto y un error. El documento de la materia considera opcional la presentación de diapositivas.

## Créditos del corpus

Grabaciones de Free Spoken Digit Dataset (FSDD) v1.0.10, de Zohar Jackson y colaboradores, con las voces identificadas en esa versión como george, jackson, lucas, nicolas, theo y yweweler. Fuente: https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10 . Licencia de las grabaciones: Creative Commons Attribution-ShareAlike 4.0 International, https://creativecommons.org/licenses/by-sa/4.0/ . Se incluyen los WAV originales sin modificar; se reorganizaron rutas y etiquetas y se definió una partición por hablante para el experimento. FSDD_original.md conserva la documentación de la versión de origen.
