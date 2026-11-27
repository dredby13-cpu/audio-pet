# Audio Pet

Laboratorio local para grabar o cargar audio, visualizar la señal, probar filtros
DSP e identificar cuatro tipos de sonido: aplausos, conversación, risas y música.

## Ejecutar en Windows

Se recomienda Python 3.12. La primera instalación de PyTorch y la primera descarga
del modelo pueden ocupar varios cientos de MB.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

Abre <http://127.0.0.1:8000>. La primera clasificación descarga el modelo
preentrenado de Hugging Face; las siguientes usan la copia en caché local.
Detén el servidor con `Ctrl+C`.

## Flujo y privacidad

- El botón de grabación captura audio hasta que se pulsa **Detener y analizar**.
- También se puede elegir un archivo. El navegador lo decodifica y lo convierte
  temporalmente a WAV mono de 16 kHz.
- FastAPI recibe el WAV, valida una duración de entre 0.3 y 120 segundos y ejecuta
  el clasificador Audio Spectrogram Transformer (AST) con clases de AudioSet.
- El audio se procesa en memoria y no se escribe en una carpeta del proyecto. La
  carga multipart puede usar un archivo temporal administrado por FastAPI, que se
  cierra después de leerlo y antes de ejecutar el análisis.
- El audio se envía al backend local de esta computadora; no se envía a Hugging
  Face ni a otro servicio. Hugging Face solo se consulta para descargar el modelo
  la primera vez.
- El filtro DSP actual afecta la reproducción y las gráficas del navegador. La
  clasificación analiza el audio original, sin alterar.

La aplicación agrupa clases de AudioSet en las cuatro categorías visibles. Los
puntajes son estimaciones del modelo, no probabilidades calibradas ni una garantía
de precisión. Sonidos mezclados, grabaciones ruidosas o clases poco representadas
pueden producir resultados incorrectos. Un uso especializado requeriría evaluar
el modelo con grabaciones representativas y posiblemente ajustarlo con datos
propios.

## Alternativa: Google Colab

El notebook [audio_pet_colab.ipynb](./audio_pet_colab.ipynb) contiene el flujo
**Grabar → Detener → Enviar audio → ver clasificación**. Ábrelo en Colab, ejecuta
las celdas en orden y permite el acceso al micrófono. La última celda muestra los
botones; la clasificación empieza al pulsar **Enviar audio**. No descarga el
archivo a tu computadora ni lo guarda en Drive.

Esta alternativa sí transmite la grabación a la sesión remota de Colab para
procesarla. El backend FastAPI local y el notebook de Colab son dos formas
alternativas de ejecutar el clasificador; Colab no sirve como backend permanente
para la página local.
