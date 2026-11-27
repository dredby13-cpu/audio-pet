const AudioContextClass = window.AudioContext || window.webkitAudioContext;

const elements = {
  micButton: document.querySelector("#mic-button"),
  fileInput: document.querySelector("#file-input"),
  audioPlayer: document.querySelector("#audio-player"),
  sourceName: document.querySelector("#source-name"),
  sourceState: document.querySelector("#source-state"),
  statusIndicator: document.querySelector("#status-indicator"),
  livePill: document.querySelector(".live-pill"),
  liveLabel: document.querySelector("#live-label"),
  petStatus: document.querySelector("#pet-status"),
  filterType: document.querySelector("#filter-type"),
  frequency: document.querySelector("#frequency"),
  frequencyValue: document.querySelector("#frequency-value"),
  quality: document.querySelector("#quality"),
  qualityValue: document.querySelector("#quality-value"),
  waveformCanvas: document.querySelector("#waveform-canvas"),
  spectrumCanvas: document.querySelector("#spectrum-canvas"),
  spectrogramCanvas: document.querySelector("#spectrogram-canvas"),
  waveformEmpty: document.querySelector("#waveform-empty"),
  spectrumEmpty: document.querySelector("#spectrum-empty"),
  spectrogramEmpty: document.querySelector("#spectrogram-empty"),
  classificationResult: document.querySelector("#classification-result"),
  classificationLabel: document.querySelector("#classification-label"),
  classificationDetail: document.querySelector("#classification-detail"),
  classificationState: document.querySelector("#classification-state"),
  classificationList: document.querySelector("#classification-list"),
};

const state = {
  context: null,
  mediaElementSource: null,
  inputAnalyser: null,
  outputAnalyser: null,
  filter: null,
  animationFrame: 0,
  activeSource: null,
  objectUrl: null,
  mediaRecorder: null,
  recordingStream: null,
  recordingChunks: [],
  recordingTimer: 0,
  isAnalyzing: false,
};

function setStatus(message, active = false) {
  elements.sourceState.textContent = message;
  elements.statusIndicator.classList.toggle("active", active);
  elements.livePill.classList.toggle("is-live", active);
  elements.liveLabel.textContent = active ? "SEÑAL ACTIVA" : "ESPERANDO SEÑAL";
  elements.petStatus.textContent = active ? "Escuchando tu audio" : "Listo para escuchar";
}

function ensureAudioGraph() {
  if (!AudioContextClass) {
    throw new Error("Este navegador no es compatible con Web Audio.");
  }
  if (state.context) return;

  state.context = new AudioContextClass();
  state.inputAnalyser = state.context.createAnalyser();
  state.outputAnalyser = state.context.createAnalyser();
  state.filter = state.context.createBiquadFilter();
  state.inputAnalyser.fftSize = 2048;
  state.outputAnalyser.fftSize = 2048;
  state.inputAnalyser.smoothingTimeConstant = 0.72;
  state.outputAnalyser.smoothingTimeConstant = 0.78;
  state.filter.type = elements.filterType.value;
  state.filter.frequency.value = Number(elements.frequency.value);
  state.filter.Q.value = Number(elements.quality.value);
  state.inputAnalyser.connect(state.filter);
  state.filter.connect(state.outputAnalyser);
}

function closeRecordingStream() {
  if (state.recordingStream) {
    state.recordingStream.getTracks().forEach((track) => track.stop());
    state.recordingStream = null;
  }
}

function setClassificationStatus(label, detail, stateName, stateClass = "") {
  elements.classificationLabel.textContent = label;
  elements.classificationDetail.textContent = detail;
  elements.classificationState.textContent = stateName;
  elements.classificationState.className = `classification-state ${stateClass}`.trim();
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeText = (offset, value) => {
    for (let index = 0; index < value.length; index += 1) {
      view.setUint8(offset + index, value.charCodeAt(index));
    }
  };
  writeText(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeText(8, "WAVE");
  writeText(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeText(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let index = 0; index < samples.length; index += 1) {
    const sample = Math.max(-1, Math.min(1, samples[index]));
    view.setInt16(44 + index * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

async function convertToWav(blob) {
  const OfflineAudioContextClass = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  if (!AudioContextClass || !OfflineAudioContextClass) {
    throw new Error("Este navegador no permite preparar el audio para su análisis.");
  }
  const context = new AudioContextClass();
  try {
    const audioBuffer = await context.decodeAudioData(await blob.arrayBuffer());
    if (audioBuffer.duration > 120) {
      throw new Error("El audio no puede superar los 120 segundos.");
    }
    if (audioBuffer.duration < 0.3) {
      throw new Error("El audio es demasiado corto.");
    }
    const sampleRate = 16000;
    const offline = new OfflineAudioContextClass(1, Math.ceil(audioBuffer.duration * sampleRate), sampleRate);
    const source = offline.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(offline.destination);
    source.start();
    const monoAudio = await offline.startRendering();
    return encodeWav(monoAudio.getChannelData(0), sampleRate);
  } finally {
    await context.close();
  }
}

function renderClassification(result) {
  const prediction = result.prediction;
  if (prediction) {
    setClassificationStatus(
      prediction.label,
      `Coincidencia estimada: ${(prediction.score * 100).toFixed(1)}% · AudioSet: ${prediction.evidence}`,
      "RESULTADO",
    );
  } else {
    setClassificationStatus(
      "No se identificó una categoría clara",
      "Prueba con un audio más nítido; los puntajes son estimaciones del modelo.",
      "SIN COINCIDENCIA",
    );
  }
  elements.classificationList.replaceChildren();
  result.categories.forEach((category) => {
    const item = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = category.label;
    const bar = document.createElement("span");
    bar.className = "classification-bar";
    const fill = document.createElement("span");
    fill.style.width = `${Math.max(0, Math.min(100, category.score * 100))}%`;
    bar.append(fill);
    const score = document.createElement("span");
    score.className = "classification-score";
    score.textContent = `${(category.score * 100).toFixed(0)}%`;
    item.append(label, bar, score);
    elements.classificationList.append(item);
  });
}

async function analyzeAudio(blob, displayName) {
  if (state.isAnalyzing) return;
  if (blob.size > 50 * 1024 * 1024) {
    throw new Error("El archivo supera el límite de 50 MB.");
  }
  state.isAnalyzing = true;
  elements.micButton.disabled = true;
  elements.fileInput.disabled = true;
  elements.audioPlayer.pause();
  elements.classificationResult.classList.add("is-loading");
  elements.classificationList.replaceChildren();
  setClassificationStatus(
    "Preparando audio…",
    "La grabación se convierte temporalmente a WAV para el análisis local.",
    "PROCESANDO",
    "is-loading",
  );
  setStatus("Preparando audio", false);
  elements.petStatus.textContent = "Preparando audio";
  try {
    const wav = await convertToWav(blob);
    const audioFile = new File([wav], "audio.wav", { type: "audio/wav" });
    await loadFile(audioFile, displayName);
    setClassificationStatus(
      "Analizando audio…",
      "La primera ejecución puede tardar mientras se carga el modelo.",
      "ESPERA",
      "is-loading",
    );
    elements.petStatus.textContent = "Analizando tu audio";
    const formData = new FormData();
    formData.append("audio", wav, "audio.wav");
    const response = await fetch("/api/classify", { method: "POST", body: formData });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || "No se pudo analizar el audio.");
    }
    renderClassification(result);
    setStatus("Análisis completado", false);
    elements.petStatus.textContent = "Análisis completado";
  } finally {
    state.isAnalyzing = false;
    elements.micButton.disabled = false;
    elements.fileInput.disabled = false;
    elements.classificationResult.classList.remove("is-loading");
  }
}

async function startRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error("Este navegador no permite acceder al micrófono. Prueba en localhost o HTTPS.");
  }
  if (!window.MediaRecorder) throw new Error("Este navegador no permite grabar audio.");
  closeRecordingStream();
  elements.audioPlayer.pause();
  elements.audioPlayer.removeAttribute("src");
  elements.audioPlayer.load();
  elements.audioPlayer.hidden = true;
  if (state.objectUrl) {
    URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = null;
  }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  state.recordingStream = stream;
  state.recordingChunks = [];
  const mimeType = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"]
    .find((type) => MediaRecorder.isTypeSupported(type));
  state.mediaRecorder = mimeType
    ? new MediaRecorder(stream, { mimeType })
    : new MediaRecorder(stream);
  state.mediaRecorder.addEventListener("dataavailable", (event) => {
    if (event.data.size) state.recordingChunks.push(event.data);
  });
  state.mediaRecorder.addEventListener("stop", async () => {
    window.clearTimeout(state.recordingTimer);
    state.recordingTimer = 0;
    const recording = new Blob(state.recordingChunks, {
      type: state.mediaRecorder.mimeType || "audio/webm",
    });
    state.recordingChunks = [];
    closeRecordingStream();
    elements.micButton.classList.remove("is-active");
    elements.micButton.querySelector("span").textContent = "Grabar audio";
    if (!recording.size) {
      setClassificationStatus("No se recibió audio", "Intenta grabar de nuevo.", "ERROR", "is-error");
      setStatus("La grabación no produjo audio");
      elements.micButton.disabled = false;
      elements.fileInput.disabled = false;
      return;
    }
    try {
      await analyzeAudio(recording, "Grabación reciente");
    } catch (error) {
      setClassificationStatus("No se pudo analizar", error.message, "ERROR", "is-error");
      setStatus(error.message || "No se pudo analizar el audio");
      elements.petStatus.textContent = "Hubo un problema";
      elements.micButton.disabled = false;
      elements.fileInput.disabled = false;
    }
  });
  state.mediaRecorder.start();
  elements.fileInput.disabled = true;
  state.recordingTimer = window.setTimeout(() => {
    if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
      elements.micButton.disabled = true;
      state.mediaRecorder.stop();
    }
  }, 120_000);
  elements.micButton.classList.add("is-active");
  elements.micButton.querySelector("span").textContent = "Detener y analizar";
  elements.sourceName.textContent = "Grabando temporalmente…";
  setStatus("Grabando audio", true);
  elements.petStatus.textContent = "Grabando audio";
}

function showCharts() {
  elements.waveformEmpty.classList.add("hidden");
  elements.spectrumEmpty.classList.add("hidden");
  elements.spectrogramEmpty.classList.add("hidden");
}

function prepareCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(1, Math.floor(rect.width * ratio));
  const height = Math.max(1, Math.floor(rect.height * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { context, width: rect.width, height: rect.height };
}

function drawWaveform(analyser, canvas, color) {
  const { context, width, height } = prepareCanvas(canvas);
  const samples = new Uint8Array(analyser.fftSize);
  analyser.getByteTimeDomainData(samples);
  context.clearRect(0, 0, width, height);
  context.beginPath();
  context.lineWidth = 1.7;
  context.strokeStyle = color;
  for (let i = 0; i < samples.length; i += 1) {
    const x = (i / (samples.length - 1)) * width;
    const y = ((samples[i] - 128) / 128) * (height * 0.39) + height / 2;
    if (i === 0) context.moveTo(x, y);
    else context.lineTo(x, y);
  }
  context.stroke();
}

function drawSpectrum(analyser, canvas) {
  const { context, width, height } = prepareCanvas(canvas);
  const bins = new Uint8Array(analyser.frequencyBinCount);
  analyser.getByteFrequencyData(bins);
  context.clearRect(0, 0, width, height);
  const usableBins = Math.floor(bins.length * 0.88);
  const barWidth = width / usableBins;
  for (let i = 0; i < usableBins; i += 1) {
    const magnitude = bins[i] / 255;
    const barHeight = magnitude * height * 0.88;
    const hue = 249 - (i / usableBins) * 28;
    context.fillStyle = `hsla(${hue}, 73%, 66%, ${0.45 + magnitude * 0.55})`;
    context.fillRect(i * barWidth, height - barHeight, Math.max(1, barWidth - 1), barHeight);
  }
}

function drawSpectrogram(analyser, canvas) {
  const { context, width, height } = prepareCanvas(canvas);
  const bins = new Uint8Array(analyser.frequencyBinCount);
  analyser.getByteFrequencyData(bins);
  const ratio = window.devicePixelRatio || 1;
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.drawImage(canvas, 1, 0, Math.max(1, canvas.width - 1), canvas.height, 0, 0, Math.max(1, canvas.width - 1), canvas.height);
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  for (let y = 0; y < Math.floor(height); y += 1) {
    const bin = Math.floor(((height - 1 - y) / height) * bins.length * 0.8);
    const strength = bins[bin] / 255;
    const hue = 218 + strength * 100;
    const [red, green, blue] = hslToRgb(hue / 360, 0.78, 0.14 + strength * 0.53);
    context.fillStyle = `rgb(${red}, ${green}, ${blue})`;
    context.fillRect(width - 1 / ratio, y, 1 / ratio, 1);
  }
}

function hslToRgb(h, s, l) {
  const hueToRgb = (p, q, t) => {
    let value = t;
    if (value < 0) value += 1;
    if (value > 1) value -= 1;
    if (value < 1 / 6) return p + (q - p) * 6 * value;
    if (value < 1 / 2) return q;
    if (value < 2 / 3) return p + (q - p) * (2 / 3 - value) * 6;
    return p;
  };
  if (s === 0) return [l * 255, l * 255, l * 255];
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;
  return [
    Math.round(hueToRgb(p, q, h + 1 / 3) * 255),
    Math.round(hueToRgb(p, q, h) * 255),
    Math.round(hueToRgb(p, q, h - 1 / 3) * 255),
  ];
}

function updateMetrics() {
  const samples = new Float32Array(state.inputAnalyser.fftSize);
  state.inputAnalyser.getFloatTimeDomainData(samples);
  let squareSum = 0;
  let crossings = 0;
  for (let i = 0; i < samples.length; i += 1) {
    squareSum += samples[i] * samples[i];
    if (i > 0 && Math.sign(samples[i]) !== Math.sign(samples[i - 1])) crossings += 1;
  }
  const rms = Math.sqrt(squareSum / samples.length);
  const energy = squareSum;
  const spectrum = new Uint8Array(state.inputAnalyser.frequencyBinCount);
  state.inputAnalyser.getByteFrequencyData(spectrum);
  let weightedBins = 0;
  let magnitudeSum = 0;
  for (let i = 0; i < spectrum.length; i += 1) {
    weightedBins += i * spectrum[i];
    magnitudeSum += spectrum[i];
  }
  const centroid = magnitudeSum ? (weightedBins / magnitudeSum) * state.context.sampleRate / state.inputAnalyser.fftSize : 0;
  document.querySelector("#metric-rms").textContent = rms.toFixed(3);
  document.querySelector("#metric-energy").textContent = energy.toFixed(1);
  document.querySelector("#metric-zcr").textContent = (crossings / samples.length).toFixed(3);
  document.querySelector("#metric-centroid").textContent = centroid.toLocaleString("es-ES", { maximumFractionDigits: 0 });
}

function draw() {
  if (!state.activeSource || !state.inputAnalyser) return;
  cancelAnimationFrame(state.animationFrame);
  state.animationFrame = 0;
  drawWaveform(state.inputAnalyser, elements.waveformCanvas, "#4087eb");
  drawSpectrum(state.outputAnalyser, elements.spectrumCanvas);
  drawSpectrogram(state.outputAnalyser, elements.spectrogramCanvas);
  updateMetrics();
  state.animationFrame = requestAnimationFrame(draw);
}

function updateFilter() {
  const type = elements.filterType.value;
  elements.frequencyValue.value = `${Number(elements.frequency.value).toLocaleString("es-ES")} Hz`;
  elements.frequencyValue.textContent = elements.frequencyValue.value;
  elements.qualityValue.value = Number(elements.quality.value).toFixed(1);
  elements.qualityValue.textContent = elements.qualityValue.value;
  if (state.filter) {
    state.filter.type = type;
    state.filter.frequency.setTargetAtTime(Number(elements.frequency.value), state.context.currentTime, 0.02);
    state.filter.Q.setTargetAtTime(Number(elements.quality.value), state.context.currentTime, 0.02);
  }
}

async function loadFile(file, displayName = file.name) {
  if (!file) return;
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  closeRecordingStream();
  cancelAnimationFrame(state.animationFrame);
  state.animationFrame = 0;
  elements.audioPlayer.pause();
  state.objectUrl = URL.createObjectURL(file);
  elements.audioPlayer.src = state.objectUrl;
  elements.audioPlayer.hidden = false;
  elements.sourceName.textContent = displayName;
  ensureAudioGraph();
  await state.context.resume();
  if (!state.mediaElementSource) {
    state.mediaElementSource = state.context.createMediaElementSource(elements.audioPlayer);
  }
  state.mediaElementSource.disconnect();
  state.mediaElementSource.connect(state.inputAnalyser);
  state.outputAnalyser.disconnect();
  state.outputAnalyser.connect(state.context.destination);
  state.activeSource = "file";
  elements.micButton.classList.remove("is-active");
  elements.micButton.querySelector("span").textContent = "Grabar audio";
  setStatus("Archivo cargado · pulsa reproducir", false);
  try {
    await elements.audioPlayer.play();
  } catch (_) {
    setStatus("Archivo listo · pulsa reproducir", false);
  }
}

elements.micButton.addEventListener("click", () => {
  if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
    elements.micButton.disabled = true;
    elements.micButton.querySelector("span").textContent = "Preparando audio…";
    state.mediaRecorder.stop();
    return;
  }
  startRecording().catch((error) => {
    closeRecordingStream();
    setStatus(error.message || "No se pudo iniciar el micrófono");
    elements.micButton.classList.remove("is-active");
    elements.micButton.querySelector("span").textContent = "Grabar audio";
    elements.micButton.disabled = false;
    elements.fileInput.disabled = false;
  });
});

elements.fileInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) return;
  analyzeAudio(file, file.name)
    .catch((error) => {
      setClassificationStatus("No se pudo analizar", error.message, "ERROR", "is-error");
      setStatus(error.message || "No se pudo analizar el audio");
      elements.petStatus.textContent = "Hubo un problema";
    })
    .finally(() => {
      elements.fileInput.value = "";
    });
});

elements.audioPlayer.addEventListener("play", async () => {
  ensureAudioGraph();
  await state.context.resume();
  state.activeSource = "file";
  setStatus("Reproduciendo archivo", true);
  showCharts();
  draw();
});

elements.audioPlayer.addEventListener("pause", () => {
  if (state.activeSource === "file") {
    cancelAnimationFrame(state.animationFrame);
    setStatus("Archivo en pausa", false);
  }
});

elements.audioPlayer.addEventListener("ended", () => {
  cancelAnimationFrame(state.animationFrame);
  setStatus("Reproducción finalizada", false);
});

elements.filterType.addEventListener("change", updateFilter);
elements.frequency.addEventListener("input", updateFilter);
elements.quality.addEventListener("input", updateFilter);
window.addEventListener("beforeunload", () => {
  if (state.recordingStream) {
    state.recordingStream.getTracks().forEach((track) => track.stop());
  }
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
});
window.addEventListener("resize", () => {
  if (state.activeSource) draw();
});

updateFilter();
