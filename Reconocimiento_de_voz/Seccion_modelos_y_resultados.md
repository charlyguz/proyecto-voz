---
title: "Sección para el informe: Modelos acústicos, evaluación y conclusiones"
subtitle: "Aporte de Charly. Pegar en Informe_tecnico.docx, reemplazando las secciones equivalentes."
---

# Desarrollo de los modelos acústicos

Se compararon cuatro clasificadores entrenados desde cero con los mismos 2,000 audios de entrenamiento (voces george, jackson, nicolas y yweweler) y evaluados con 1,000 audios de dos voces que el sistema nunca escuchó (lucas y theo). Todos parten de la misma secuencia de 13 coeficientes MFCC por trama (ventana de 25 ms, salto de 10 ms, 26 filtros Mel entre 80 y 3,900 Hz).

Los cuatro modelos se agrupan en dos familias según cómo tratan el tiempo:

| Modelo | Familia | Entrada | Idea principal |
|---|---|---|---|
| HMM (1 gaussiana por estado) | Secuencial | Secuencia completa de MFCC | Un HMM izquierda a derecha de 5 estados por palabra; gana la palabra cuyo modelo da la mayor verosimilitud (Viterbi). |
| HMM-GMM (3 gaussianas por estado) | Secuencial | Secuencia completa de MFCC | Igual que el anterior, pero cada estado emite con una mezcla de gaussianas (GMM). |
| SVM (kernel RBF) | Vector fijo | 78 valores por audio | Clasificador de margen máximo sobre un resumen de la palabra. |
| MLP (red neuronal 128-64) | Vector fijo | 78 valores por audio | Red feedforward de dos capas ocultas entrenada por retropropagación. |

## HMM de izquierda a derecha

Cada palabra tiene su propio HMM de 5 estados. Un estado representa una etapa acústica de la palabra (por ejemplo, el inicio consonántico, la vocal y el final). La topología es de izquierda a derecha: desde cada estado solo se puede permanecer en él o avanzar al siguiente. Eso modela que la palabra siempre ocurre en el mismo orden, pero que cada etapa puede durar más o menos según la persona.

El entrenamiento usa **alineación de Viterbi** (también llamada *segmental k-means*), que es una aproximación del algoritmo de Baum-Welch:

1. Se reparte cada grabación en 5 tramos iguales como alineación inicial.
2. Con esa alineación se estima, por estado, la media y la varianza de los MFCC y la probabilidad de avanzar.
3. Con el modelo nuevo, el algoritmo de Viterbi encuentra la mejor alineación de cada grabación.
4. Se repiten los pasos 2 y 3 cuatro veces.

Para reconocer, se calcula con Viterbi la log-verosimilitud del mejor camino en el HMM de cada una de las diez palabras, dividida entre el número de tramas, y se elige la más alta.

## HMM con mezclas de gaussianas (HMM-GMM)

En el HMM-GMM, la probabilidad de emisión de cada estado es una mezcla de *K* gaussianas de covarianza diagonal, en lugar de una sola. En teoría, esto permite que un estado represente varias formas de pronunciar la misma etapa (por ejemplo, voces graves y agudas). El modelo parte de la alineación del HMM simple; después ajusta las mezclas con el algoritmo EM (`GaussianMixture` de scikit-learn) y repite la alineación de Viterbi tres veces.

## SVM y red neuronal (MLP)

La SVM y la MLP necesitan un vector de tamaño fijo, pero cada audio dura distinto. Para resolverlo, la secuencia de MFCC se divide en tres tercios (inicio, núcleo y final de la palabra), y de cada tercio se toman la media y la desviación estándar de los 13 coeficientes: 3 × 2 × 13 = 78 valores.

- **SVM:** kernel RBF con C = 10. Para diez clases, scikit-learn entrena una SVM por cada par de palabras (45 fronteras) y hace votar a todas.
- **MLP:** perceptrón multicapa con capas ocultas de 128 y 64 neuronas (ReLU), regularización L2 (α = 0.01) y hasta 300 épocas con el optimizador Adam. Se implementó con `MLPClassifier` de scikit-learn, sin pesos preentrenados.

# Evaluación y comparación

Como cada audio contiene exactamente una palabra, no hay inserciones ni eliminaciones, y cada error es una sustitución. Por eso, **WER = S / N = 1 − accuracy**.

| Modelo | Aciertos (de 1,000) | Accuracy | WER | lucas (de 500) | theo (de 500) |
|---|---|---|---|---|---|
| **HMM** | **853** | **85.3 %** | **14.7 %** | 390 | 463 |
| SVM | 824 | 82.4 % | 17.6 % | **394** | 430 |
| HMM-GMM (K = 3) | 809 | 80.9 % | 19.1 % | 352 | 457 |
| MLP | 770 | 77.0 % | 23.0 % | 337 | 433 |

Con diez clases equilibradas, adivinar al azar daría 10 %. Los cuatro modelos quedan muy por encima de ese valor.

## ¿Cuántas gaussianas por estado?

Para justificar *K*, se repitió el entrenamiento del HMM-GMM con distintos valores (`barrido_gmm.py`):

| Gaussianas por estado | Accuracy en prueba | Accuracy en entrenamiento (muestra) |
|---|---|---|
| 1 | 86.4 % | 95.6 % |
| 2 | 83.4 % | 98.2 % |
| 3 | 80.9 % | 99.0 % |
| 4 | 82.2 % | 99.4 % |

Conforme crece *K*, el modelo acierta casi todo en entrenamiento y empeora con voces nuevas. Es **sobreajuste**: con solo 4 voces de entrenamiento, las gaussianas extra aprenden las particularidades de esas 4 personas en lugar de la palabra. La GMM ayuda cuando hay muchos hablantes; con este corpus, una sola gaussiana generaliza mejor. (Con K = 1 se obtiene 86.4 % y no 85.3 % como el HMM base, porque esta versión hace tres alineaciones adicionales y regulariza la varianza de otra forma.)

## Errores más frecuentes

| Modelo | Confusiones más comunes (real → predicha, número de casos) |
|---|---|
| HMM | one → four (22), zero → four (22), eight → six (19), two → three (18), nine → five (14) |
| SVM | two → six (27), eight → six (22), nine → five (22), six → five (9), two → three (9) |

Las confusiones tienen sentido acústico: *nine* y *five* comparten el diptongo /aɪ/; *eight* y *six* terminan con consonantes sordas parecidas (/t/, /ks/); *two* y *three* empiezan con /t/ o /θ/ seguidas de vocal cerrada. Además, la SVM confunde palabras que el HMM separa (*two → six*), porque al promediar cada tercio pierde el orden fino dentro de la palabra.

La voz de **lucas** es la más difícil para los cuatro modelos (entre 337 y 394 de 500). Theo se reconoce mejor (430 a 463). La diferencia entre modelos depende del hablante: con lucas, la SVM supera ligeramente al HMM.

# Experimentos con corpus sintéticos (español e inglés)

## Construcción del corpus sintético

Como el corpus libre solo está en inglés, se generaron dos corpus adicionales con el sintetizador libre eSpeak NG (síntesis por formantes, ejecutada en la PC, sin modelos neuronales): uno en español (*cero* a *diez*, 11 palabras) y otro en inglés (*zero* a *nine*). El script es `generar_corpus_tts.py`.

- **Voces:** 17 voces por idioma, cada una con su acento (España o latinoamericano; EE. UU. o Reino Unido), un timbre de eSpeak (masculino o femenino) y un tono base propio. Se entrena con 14 voces y se prueba con 3 voces reservadas.
- **Variación por toma:** 8 síntesis por palabra y voz, con velocidad (110 a 200 palabras por minuto) y tono aleatorios.
- **Aumentación de datos:** de cada síntesis se guardan 3 versiones. Una lleva solo ruido leve. Las otras dos combinan al azar ruido blanco o rosa (SNR de 5 a 35 dB), reverberación con una respuesta al impulso sintética (RT60 de 0.1 a 0.6 s), distorsión por saturación (tanh) y canal telefónico (300 a 3,400 Hz).
- **Tamaño:** 4,488 audios en español y 4,080 en inglés, WAV mono a 16 kHz.

## Resultados

| Experimento | Entrenamiento | Prueba | HMM | HMM-GMM | SVM | MLP |
|---|---|---|---|---|---|---|
| A. Español sintético | 14 voces sintéticas | 3 voces sintéticas (792) | 67.4 % | 79.7 % | 78.8 % | **81.3 %** |
| B. Inglés sintético | 14 voces sintéticas | 3 voces sintéticas (720) | 74.0 % | 75.8 % | **78.2 %** | 77.5 % |
| C. Solo sintético → humano | 14 voces sintéticas (inglés) | lucas y theo, FSDD (1,000) | 20.8 % | 31.3 % | 47.1 % | **52.7 %** |
| D. Humano + sintético → humano | FSDD + 14 voces sintéticas | lucas y theo, FSDD (1,000) | 69.2 % | **83.9 %** | 79.6 % | 80.5 % |
| Referencia: solo humano | FSDD (4 voces) | lucas y theo, FSDD (1,000) | **85.3 %** | 80.9 % | 82.4 % | 77.0 % |

## Análisis

- **Dentro del corpus sintético (A y B),** dos de las tres voces de prueba se reconocen entre 90 % y 100 %. La tercera (variante *Annie* de eSpeak, de tono muy agudo) baja a entre 19 % y 46 % y arrastra el promedio. Es el mismo fenómeno que con *lucas* en FSDD: una voz muy distinta a las de entrenamiento es el caso difícil.
- **Las voces sintéticas solas no sirven para reconocer personas (C).** Ningún modelo pasa de 53 %. Los formantes de eSpeak son demasiado regulares comparados con una voz humana. Los modelos de vector fijo (SVM y MLP) toleran mejor ese cambio de dominio que los HMM.
- **Mezclar datos sintéticos con humanos (D) ayuda a los modelos flexibles y perjudica al simple.** El HMM-GMM sube de 80.9 % a 83.9 % y la MLP de 77.0 % a 80.5 %, porque usan las gaussianas o neuronas extra para cubrir más variedad. El HMM de una gaussiana baja de 85.3 % a 69.2 %, porque su única gaussiana por estado queda en un promedio entre voz humana y sintética que no representa bien a ninguna.
- **Conclusión del experimento:** agregar datos sintéticos no hace el entrenamiento "más fino" automáticamente. Funciona como aumentación de datos para modelos con capacidad suficiente. El mejor resultado con personas sigue siendo el HMM entrenado solo con voces humanas. Para mejorar en español, lo indicado son grabaciones de personas reales, aunque sean pocas.

# Conclusiones

1. **El mejor modelo fue el HMM de una gaussiana por estado (85.3 %).** Modela explícitamente el orden temporal de la palabra y tiene pocos parámetros, así que generaliza bien a voces nuevas con poco corpus.
2. **Más complejidad no siempre ayuda.** El HMM-GMM y la red neuronal tienen más parámetros y sobreajustan a las 4 voces de entrenamiento. Con más hablantes (por ejemplo AudioMNIST, de 60 voces), se esperaría que la GMM y la MLP mejoraran.
3. **Representar el tiempo importa.** Los modelos secuenciales (HMM) conservan el orden de las tramas; los de vector fijo (SVM y MLP) lo resumen en tres tercios y pierden detalle.
4. **El mayor reto es la variación entre hablantes**, no el ruido. La misma palabra cambia más entre personas que entre repeticiones de una persona.
5. **El mismo sistema funciona en español** (11 palabras) sin cambiar el código. Las voces sintéticas solas no generalizan a voces humanas, pero como complemento de datos reales mejoran el HMM-GMM y la MLP.
6. **Trabajo futuro:** más hablantes, normalización por hablante (CMVN por grabación), coeficientes delta y delta-delta, y un corpus en español grabado por personas reales.

# Referencias adicionales (formato IEEE)

[5] L. R. Rabiner y B.-H. Juang, *Fundamentals of Speech Recognition*. Englewood Cliffs, NJ, EE. UU.: Prentice Hall, 1993.

[6] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.

[7] D. E. Rumelhart, G. E. Hinton y R. J. Williams, "Learning representations by back-propagating errors," *Nature*, vol. 323, pp. 533–536, 1986.

[8] S. Becker, J. Vielhaben, M. Ackermann, K.-R. Müller, S. Lapuschkin y W. Samek, "AudioMNIST: Exploring explainable artificial intelligence for audio analysis on a simple benchmark," *J. Franklin Inst.*, vol. 361, no. 1, pp. 418–428, 2024.

[9] eSpeak NG, "eSpeak NG text-to-speech," GitHub, 2024. [En línea]. Disponible: https://github.com/espeak-ng/espeak-ng
