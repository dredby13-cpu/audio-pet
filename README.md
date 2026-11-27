# Audio Pet

Aplicación de escritorio para grabar o cargar audio y clasificarlo localmente
como aplausos, conversación, risas o música.

## Ejecutar en Windows

Se recomienda Python 3.12. Tkinter suele venir incluido con Python para Windows.
La primera instalación de PyTorch y la primera descarga del modelo pueden ocupar
varios cientos de MB.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py   <------- "para abrir copia esto y pega en terminal"
```

La primera clasificación requiere internet para descargar el modelo preentrenado.
Después, el modelo se reutiliza desde la caché local.

## Uso

- **Grabar** inicia la captura del micrófono.
- **Detener** termina la grabación. La captura se limita a 120 segundos.
- **Abrir audio** permite seleccionar WAV, FLAC, OGG o AIFF.
- **Analizar** clasifica el audio seleccionado y muestra la categoría y puntajes.

El audio activo se mantiene solo en memoria y se descarta al terminar el análisis
o al cargar/grabar otro. No se guarda en el proyecto ni se envía a Colab. El
modelo AST de AudioSet se ejecuta en esta computadora; solo su descarga inicial
requiere conexión a Hugging Face.

Los puntajes son estimaciones, no probabilidades calibradas ni garantía de
precisión. Audio mezclado, ruidoso o distinto de los ejemplos del modelo puede
clasificarse incorrectamente.
