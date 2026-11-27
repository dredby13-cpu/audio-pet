from __future__ import annotations

import logging
import math
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import ASTFeatureExtractor, ASTForAudioClassification


MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
MODEL_SAMPLE_RATE = 16_000
WINDOW_SECONDS = 10
HOP_SECONDS = 5
MAX_DURATION_SECONDS = 120
MAX_FILE_BYTES = 100 * 1024 * 1024
MIN_PREDICTION_SCORE = 0.20

CATEGORIES = {
    "aplausos": {
        "label": "Aplausos",
        "matches": ("applause", "clapping"),
    },
    "conversacion": {
        "label": "Conversación",
        "matches": ("speech", "conversation", "narration", "monologue", "chatter"),
    },
    "risas": {
        "label": "Risas",
        "matches": ("laughter", "laugh", "giggle", "snicker", "chuckle"),
    },
    "musica": {
        "label": "Música",
        "matches": ("music", "musical instrument", "singing", "choir", "song"),
    },
}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
_MODEL_LOCK = threading.Lock()
_MODEL: ASTForAudioClassification | None = None
_FEATURE_EXTRACTOR: ASTFeatureExtractor | None = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model() -> tuple[ASTFeatureExtractor, ASTForAudioClassification]:
    global _MODEL, _FEATURE_EXTRACTOR

    with _MODEL_LOCK:
        if _MODEL is None or _FEATURE_EXTRACTOR is None:
            _FEATURE_EXTRACTOR = ASTFeatureExtractor.from_pretrained(MODEL_ID)
            _MODEL = ASTForAudioClassification.from_pretrained(MODEL_ID).to(_DEVICE)
            _MODEL.eval()
        return _FEATURE_EXTRACTOR, _MODEL


def classify_waveform(waveform: np.ndarray, sample_rate: int) -> dict[str, Any]:
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError("El audio no contiene muestras válidas.")
    if sample_rate <= 0:
        raise ValueError("La frecuencia de muestreo no es válida.")
    if not np.all(np.isfinite(waveform)):
        raise ValueError("El audio contiene valores no válidos.")
    if float(np.max(np.abs(waveform))) < 1e-5:
        raise ValueError("El audio está vacío o es demasiado silencioso.")

    if sample_rate != MODEL_SAMPLE_RATE:
        divisor = math.gcd(sample_rate, MODEL_SAMPLE_RATE)
        waveform = resample_poly(
            waveform,
            MODEL_SAMPLE_RATE // divisor,
            sample_rate // divisor,
        )

    duration = len(waveform) / MODEL_SAMPLE_RATE
    if duration < 0.3:
        raise ValueError("El audio debe durar al menos 0.3 segundos.")
    if duration > MAX_DURATION_SECONDS:
        raise ValueError(f"El audio no puede superar {MAX_DURATION_SECONDS} segundos.")

    feature_extractor, model = load_model()
    window_samples = WINDOW_SECONDS * MODEL_SAMPLE_RATE
    hop_samples = HOP_SECONDS * MODEL_SAMPLE_RATE
    starts = list(range(0, max(1, len(waveform) - window_samples + 1), hop_samples))
    final_start = max(0, len(waveform) - window_samples)
    if starts[-1] != final_start:
        starts.append(final_start)

    all_scores = []
    with torch.inference_mode():
        for start in starts:
            inputs = feature_extractor(
                waveform[start:start + window_samples],
                sampling_rate=MODEL_SAMPLE_RATE,
                return_tensors="pt",
            )
            inputs = {key: value.to(_DEVICE) for key, value in inputs.items()}
            logits = model(**inputs).logits[0]
            if model.config.problem_type == "single_label_classification":
                probabilities = torch.softmax(logits, dim=-1)
            else:
                probabilities = torch.sigmoid(logits)
            all_scores.append(probabilities.cpu().numpy())

    class_scores = np.max(np.stack(all_scores), axis=0)
    labels = {
        int(index): label
        for index, label in model.config.id2label.items()
    }
    categories = []
    for key, category in CATEGORIES.items():
        matching = [
            (float(class_scores[index]), label)
            for index, label in labels.items()
            if any(term in label.lower() for term in category["matches"])
        ]
        score, evidence = max(matching, default=(0.0, ""))
        categories.append({
            "category": key,
            "label": category["label"],
            "score": round(score, 4),
            "evidence": evidence,
        })

    categories.sort(key=lambda item: item["score"], reverse=True)
    best = categories[0]
    prediction = best if best["score"] >= MIN_PREDICTION_SCORE else None
    return {
        "prediction": prediction,
        "categories": categories,
        "duration_seconds": round(duration, 2),
    }


class AudioPetApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Audio Pet · Identificador de sonidos")
        self.root.geometry("680x520")
        self.root.minsize(580, 460)

        self.recording_lock = threading.Lock()
        self.recording_chunks: list[np.ndarray] = []
        self.recording_warnings: list[str] = []
        self.stream: sd.InputStream | None = None
        self.recording_timer: str | None = None
        self.audio_data: np.ndarray | None = None
        self.sample_rate: int | None = None
        self.source_name = tk.StringVar(value="Ningún audio seleccionado")
        self.status = tk.StringVar(value="Graba un sonido o abre un archivo de audio.")
        self.result = tk.StringVar(
            value="El clasificador reconoce aplausos, conversación, risas y música."
        )
        self.worker_events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.busy = False
        self.closing = False

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self._poll_worker_events)

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=22)
        container.pack(fill="both", expand=True)

        ttk.Label(
            container,
            text="Audio Pet",
            font=("Segoe UI", 22, "bold"),
        ).pack(anchor="w")
        ttk.Label(
            container,
            text="Graba o carga un audio y analiza el sonido localmente.",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(3, 18))

        controls = ttk.Frame(container)
        controls.pack(anchor="w", fill="x")

        self.record_button = ttk.Button(
            controls,
            text="Grabar",
            command=self.start_recording,
        )
        self.record_button.pack(side="left", padx=(0, 8))
        self.stop_button = ttk.Button(
            controls,
            text="Detener",
            command=self.stop_recording,
            state="disabled",
        )
        self.stop_button.pack(side="left", padx=(0, 8))
        self.open_button = ttk.Button(
            controls,
            text="Abrir audio",
            command=self.open_audio,
        )
        self.open_button.pack(side="left", padx=(0, 8))
        self.analyze_button = ttk.Button(
            controls,
            text="Analizar",
            command=self.analyze_audio,
            state="disabled",
        )
        self.analyze_button.pack(side="left")

        ttk.Label(
            container,
            textvariable=self.source_name,
            wraplength=620,
        ).pack(anchor="w", pady=(14, 4))
        ttk.Label(
            container,
            textvariable=self.status,
            wraplength=620,
            foreground="#315f94",
        ).pack(anchor="w", pady=(0, 16))

        ttk.Separator(container).pack(fill="x", pady=(0, 14))
        ttk.Label(
            container,
            text="Resultado",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w", pady=(0, 8))
        ttk.Label(
            container,
            textvariable=self.result,
            wraplength=620,
            justify="left",
        ).pack(anchor="w")

        ttk.Label(
            container,
            text=(
                "El audio se procesa en esta computadora y no se guarda. "
                "La primera clasificación descarga el modelo y requiere internet."
            ),
            wraplength=620,
            foreground="#687386",
        ).pack(anchor="w", side="bottom", pady=(18, 0))

    def _on_audio_chunk(
        self,
        indata: np.ndarray,
        _frames: int,
        _time_info: Any,
        status: Any,
    ) -> None:
        del _frames, _time_info
        with self.recording_lock:
            self.recording_chunks.append(indata.copy())
            if status and not self.recording_warnings:
                self.recording_warnings.append(str(status))

    def start_recording(self) -> None:
        if self.busy or self.stream is not None:
            return

        self._clear_audio()
        try:
            device = sd.query_devices(kind="input")
            sample_rate = int(device["default_samplerate"])
            if sample_rate <= 0:
                raise ValueError("El micrófono no informó una frecuencia de muestreo válida.")

            with self.recording_lock:
                self.recording_chunks = []
                self.recording_warnings = []

            self.stream = sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                callback=self._on_audio_chunk,
            )
            self.stream.start()
            self.sample_rate = sample_rate
            self.recording_timer = self.root.after(
                MAX_DURATION_SECONDS * 1000,
                self._stop_recording_at_limit,
            )

            self.record_button.configure(state="disabled")
            self.stop_button.configure(state="normal")
            self.open_button.configure(state="disabled")
            self.analyze_button.configure(state="disabled")
            self.source_name.set("Grabando desde el micrófono…")
            self.status.set("La grabación continúa hasta que pulses «Detener».")
            self.result.set("Esperando que termines la grabación.")
        except (OSError, ValueError, sd.PortAudioError) as error:
            if self.stream is not None:
                try:
                    self.stream.close()
                except sd.PortAudioError:
                    logger.exception("No se pudo cerrar el flujo de audio.")
                self.stream = None
            self._restore_idle_controls()
            self.status.set(f"No se pudo iniciar la grabación: {error}")
            messagebox.showerror("Error del micrófono", str(error), parent=self.root)

    def _stop_recording_at_limit(self) -> None:
        self.recording_timer = None
        self.stop_recording(automatic=True)

    def stop_recording(self, automatic: bool = False) -> None:
        if self.recording_timer is not None:
            self.root.after_cancel(self.recording_timer)
            self.recording_timer = None

        stream, self.stream = self.stream, None
        if stream is None:
            return

        stream_error: sd.PortAudioError | None = None
        try:
            stream.stop()
        except sd.PortAudioError as error:
            stream_error = error
            logger.exception("Error al detener el flujo del micrófono.")
        try:
            stream.close()
        except sd.PortAudioError as error:
            if stream_error is None:
                stream_error = error
            logger.exception("Error al cerrar el flujo del micrófono.")

        with self.recording_lock:
            chunks = self.recording_chunks
            warnings = self.recording_warnings
            self.recording_chunks = []
            self.recording_warnings = []

        self._restore_idle_controls()
        if stream_error is not None:
            self.status.set(f"Error al detener la grabación: {stream_error}")
            messagebox.showerror("Error del micrófono", str(stream_error), parent=self.root)
            return
        if not chunks:
            self._clear_audio()
            self.status.set("La grabación no produjo muestras de audio.")
            messagebox.showwarning("Sin audio", self.status.get(), parent=self.root)
            return

        waveform = np.concatenate(chunks, axis=0).reshape(-1)
        self.audio_data = waveform
        self.source_name.set("Grabación temporal")
        duration = len(waveform) / (self.sample_rate or MODEL_SAMPLE_RATE)
        if automatic:
            self.status.set(f"Se alcanzó el límite de {MAX_DURATION_SECONDS} segundos.")
        else:
            self.status.set(f"Grabación detenida · {duration:.1f} segundos.")
        if warnings:
            self.status.set(f"{self.status.get()} · El micrófono reportó: {warnings[0]}")
        self.result.set("Pulsa «Analizar» para identificar el sonido.")
        self.analyze_button.configure(state="normal")

    def open_audio(self) -> None:
        if self.busy or self.stream is not None:
            return

        path = filedialog.askopenfilename(
            parent=self.root,
            title="Selecciona un archivo de audio",
            filetypes=[
                ("Audio compatible", "*.wav *.flac *.ogg *.aiff *.aif"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if not path:
            return

        self._clear_audio()
        try:
            if Path(path).stat().st_size > MAX_FILE_BYTES:
                raise ValueError("El archivo supera el límite de 100 MB.")
            audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
            if audio.size == 0:
                raise ValueError("El archivo no contiene audio.")
            waveform = np.mean(audio, axis=1, dtype=np.float32)
            duration = len(waveform) / sample_rate
            if duration > MAX_DURATION_SECONDS:
                raise ValueError(f"El audio no puede superar {MAX_DURATION_SECONDS} segundos.")
            if not np.all(np.isfinite(waveform)) or float(np.max(np.abs(waveform))) < 1e-5:
                raise ValueError("El archivo está vacío o es demasiado silencioso.")
        except (OSError, RuntimeError, ValueError) as error:
            self.status.set(f"No se pudo abrir el audio: {error}")
            messagebox.showerror("Archivo no compatible", str(error), parent=self.root)
            return

        self.audio_data = waveform
        self.sample_rate = sample_rate
        self.source_name.set(Path(path).name)
        self.status.set(f"Audio cargado · {duration:.1f} segundos.")
        self.result.set("Pulsa «Analizar» para identificar el sonido.")
        self.analyze_button.configure(state="normal")

    def analyze_audio(self) -> None:
        if self.busy or self.audio_data is None or self.sample_rate is None:
            return

        waveform = self.audio_data.copy()
        sample_rate = self.sample_rate
        self.busy = True
        self._set_busy_controls()
        self.status.set("Cargando el modelo y analizando el audio…")
        self.result.set("La primera ejecución puede tardar mientras descarga el modelo.")
        threading.Thread(
            target=self._classify_in_background,
            args=(waveform, sample_rate),
            daemon=True,
        ).start()

    def _classify_in_background(self, waveform: np.ndarray, sample_rate: int) -> None:
        try:
            result = classify_waveform(waveform, sample_rate)
            self.worker_events.put(("success", result))
        except Exception as error:
            logger.exception("Falló la clasificación del audio.")
            self.worker_events.put(("error", str(error)))

    def _poll_worker_events(self) -> None:
        if self.closing:
            return
        try:
            while True:
                event, payload = self.worker_events.get_nowait()
                self.busy = False
                self._clear_audio()
                self._restore_idle_controls()
                if event == "success":
                    self._show_result(payload)
                else:
                    self.status.set(f"No se pudo analizar el audio: {payload}")
                    self.result.set(str(payload))
                    messagebox.showerror("Error de clasificación", str(payload), parent=self.root)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_worker_events)

    def _show_result(self, result: dict[str, Any]) -> None:
        prediction = result["prediction"]
        if prediction is None:
            summary = "No se identificó una categoría con suficiente coincidencia."
        else:
            summary = (
                f"Resultado: {prediction['label']} "
                f"({prediction['score']:.1%} de coincidencia estimada)\n"
                f"Etiqueta del modelo: {prediction['evidence']}"
            )

        score_lines = [
            f"{item['label']}: {item['score']:.1%}"
            for item in result["categories"]
        ]
        self.result.set(f"{summary}\n\n" + "\n".join(score_lines))
        self.status.set(
            f"Análisis completado · {result['duration_seconds']:.1f} segundos. "
            "El audio temporal se descartó."
        )

    def _set_busy_controls(self) -> None:
        self.record_button.configure(state="disabled")
        self.stop_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
        self.analyze_button.configure(state="disabled")

    def _restore_idle_controls(self) -> None:
        self.record_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.open_button.configure(state="normal")
        self.analyze_button.configure(
            state="normal" if self.audio_data is not None else "disabled"
        )

    def _clear_audio(self) -> None:
        self.audio_data = None
        self.sample_rate = None
        self.source_name.set("Ningún audio seleccionado")

    def close(self) -> None:
        self.closing = True
        if self.recording_timer is not None:
            self.root.after_cancel(self.recording_timer)
            self.recording_timer = None
        if self.stream is not None:
            stream, self.stream = self.stream, None
            try:
                stream.stop()
            except sd.PortAudioError:
                logger.exception("Error al detener el micrófono al cerrar la aplicación.")
            try:
                stream.close()
            except sd.PortAudioError:
                logger.exception("Error al cerrar el micrófono.")
        with self.recording_lock:
            self.recording_chunks.clear()
            self.recording_warnings.clear()
        self._clear_audio()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    AudioPetApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
