# Grabar las once palabras en español

## Antes de invitar a tus compañeros

Abre la carpeta del repositorio en Visual Studio Code. En Terminal → Nueva terminal ejecuta estos comandos desde la raíz de proyecto-voz. Se usa Python 3.12 y el servidor se ejecuta en tu Mac. La primera instalación necesita conexión.

```sh
cd Reconocimiento_de_voz
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python interfaz.py
```

Deja abierta la terminal. El navegador abrirá la dirección local que imprime Python. Si ya preparaste el entorno, en sesiones posteriores basta con el último comando desde la misma carpeta. Si macOS indica que falta Python 3.12, instala la versión 3.12 para macOS y abre una terminal nueva. El micrófono se usa desde el navegador. Dale permiso tanto al sitio local como al navegador en Configuración del Sistema → Privacidad y seguridad → Micrófono.

En **Reconocer**, con **Modelos → resultados**, pulsa el ejemplo «nine» de lucas. Debes obtener HMM y HMM-GMM = nine, SVM y MLP = five. Esto comprueba los cuatro modelos con un WAV conocido. A continuación cambia **Modelos** a **resultados_es_tts** para trabajar en español.

## Una toma por palabra

1. Elige un lugar tranquilo. Usa el mismo micrófono en toda la ronda. Si van a subir voces a GitHub, explica a cada participante quién podrá oírlas y pídele permiso para ese uso. Anota un identificador por persona, por ejemplo p01, p02 y p03.
2. Abre **Corpus y entrenamiento → Grabar tomas**. En **Corpus** elige **Nuevo corpus…** y escribe `datos_es_real`. En **Voz (identificador)** escribe `p01`. Marca **prueba** y elige **Español: cero a diez**. Para las siguientes personas selecciona el mismo corpus y cambia el identificador.
3. La interfaz te mostrará una palabra al azar. Si dice **siete**, pulsa el botón redondo, permite el micrófono y espera a leer **Habla**. Deja una pausa corta, di «siete» una vez, con voz natural, y deja que terminen los 2.5 segundos. Coloca el micrófono a unos 15–20 cm como punto de partida.
4. Escucha la vista previa. Si se oye la palabra completa, sin otra voz ni distorsión, pulsa **Guardar toma**. Si se cortó, alguien te indicó la respuesta en voz alta o pronunciaron otra palabra, pulsa **Descartar** y repite. La decisión se toma antes de conocer las predicciones.
5. Tras guardar, la interfaz muestra la ruta y pide la siguiente palabra. Por ejemplo, la primera toma de «siete» de p01 queda en `datos_es_real/prueba/p01/siete/01.wav`. El proyecto crea carpetas y convierte cada toma a WAV mono de 16 kHz y 16 bits.
6. Completa una ronda de once palabras. Antes de reunir más personas, comprueba una toma guardada en **Reconocer → Tomar un audio del corpus**. Elige `datos_es_real`, `prueba`, `p01`, la palabra y el archivo. Pulsa **Analizar toma**. Verás cuatro predicciones y podrás volver a escucharla.
7. Como meta de equipo, proponemos tres personas y tres rondas por persona. Son 33 archivos por voz y 99 en total. En **Tomas por voz y palabra** cada una de las once columnas debe marcar 3 para esa persona. Si interrumpes una ronda, usa el conteo para completar lo que falta. Con una sola voz puedes comenzar con 11 y describir la prueba como piloto.

**Guion que puedes leer antes de grabar**
«Te aparecerá un número en la pantalla. Cuando veas “Habla”, dilo una sola vez a tu ritmo. Yo te aviso si necesitamos repetir porque se cortó. Cada archivo lleva un código de participante.»

**Palabras**
cero · uno · dos · tres · cuatro · cinco · seis · siete · ocho · nueve · diez

## Evaluar sin reentrenar

Para contrastar el modelo español sintético con personas reales, reserva todas estas voces en **prueba**. Es normal que la pantalla de entrenamiento indique que falta esa partición de entrenamiento. Si más adelante quieren mezclar voces humanas y sintéticas, utilicen otras personas para el ajuste y conserven este grupo para la comparación final.

Desde **otra terminal**, situada en `Reconocimiento_de_voz`, ejecuta lo siguiente. El comando compara cada predicción con el nombre de la carpeta de la palabra, evalúa los cuatro modelos guardados y conserva los WAV.

```sh
.venv/bin/python voz.py evaluar --datos datos_es_real --modelos resultados_es_tts/modelos.joblib --salida resultados_es_real
```

Obtendrás `predicciones.csv` con una fila por archivo, `metricas.json` con aciertos, número de tomas, accuracy y WER, y una matriz de confusión por modelo. Si hiciste una prueba piloto, usa `--salida resultados_piloto` para dejar libre el nombre de la corrida definitiva. En la interfaz, vuelve a la pestaña **Resultados** y elige la carpeta creada. La opción **Modelos** para reconocer sigue siendo **resultados_es_tts**.

En el informe registra cuántas personas participaron, cuántas tomas válidas aportaron y cuántas acertó cada modelo. Para una referencia y una predicción de una palabra por archivo, cada desacierto cuenta como una sustitución y WER = 1 − accuracy. Identifica un ejemplo concreto de desacuerdo y conserva también los errores. Las cifras que ya figuran en `resultados_es_tts` se midieron con voces sintéticas.

## Compartir con el equipo

Completa integrantes, grupo y profesor en `Informe_tecnico_v2.docx`, confirma la fecha, actualiza el índice y vuelve a exportar a PDF después de agregar tus resultados. Desde la raíz del repositorio revisa `git status --short`. En la rama de tu trabajo, añade los archivos del cambio, tu carpeta de resultados y solo las grabaciones que tengas permiso de compartir. Revisa `git diff --cached --stat` antes del commit. Si el repositorio es público y el permiso solo cubre la clase, comparte los WAV por el medio acordado para la clase.
