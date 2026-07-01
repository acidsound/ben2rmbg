import { pipeline, env } from "@huggingface/transformers";
import "./styles.css";

type Runtime = "wasm" | "webgpu";
type RemoveBackgroundPipeline = (input: string | string[]) => Promise<unknown>;
type IconName = "download" | "image-plus" | "loader" | "rotate" | "sparkles" | "upload";
type PostProcessingSettings = {
  enabled: boolean;
  alphaThreshold: number;
  alphaContrast: number;
  edgeSoftness: number;
};
type ViewerState = {
  zoom: number;
  panX: number;
  panY: number;
  split: number;
  mode: "split" | "side";
};

const MODEL_ID = "onnx-community/BEN2-ONNX";
const isMobileLike = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
const MAX_IMAGE_BYTES = (isMobileLike ? 12 : 24) * 1024 * 1024;
const webgpuAvailable = "gpu" in navigator;
const recommendedRuntime: Runtime = webgpuAvailable ? "webgpu" : "wasm";
const DEFAULT_POST_PROCESSING: PostProcessingSettings = {
  enabled: false,
  alphaThreshold: 0,
  alphaContrast: 1,
  edgeSoftness: 0
};
const DEFAULT_VIEWER: ViewerState = {
  zoom: 1,
  panX: 0,
  panY: 0,
  split: 50,
  mode: "split"
};

env.allowLocalModels = false;
if (env.backends.onnx.wasm) {
  env.backends.onnx.wasm.numThreads = 1;
}

const state = {
  file: null as File | null,
  sourceUrl: "",
  resultUrl: "",
  resultBlob: null as Blob | null,
  originalResult: null as ImageData | null,
  runtime: recommendedRuntime,
  postOpen: false,
  postProcessing: { ...DEFAULT_POST_PROCESSING },
  viewer: { ...DEFAULT_VIEWER },
  stage: "idle",
  detail: webgpuAvailable
    ? "이 브라우저는 WebGPU를 지원해 성능 우선 기본값으로 선택했습니다."
    : "이 브라우저는 WebGPU를 노출하지 않아 WASM fallback을 기본값으로 선택했습니다.",
  progress: 0,
  isBusy: false,
  error: "",
  notice: isMobileLike
    ? "모바일 브라우저는 메모리와 WebGPU 지원이 제한적일 수 있어 WASM과 작은 이미지 처리를 기본으로 둡니다."
    : ""
};

const pipelineCache = new Map<Runtime, Promise<RemoveBackgroundPipeline>>();
const mountElement = document.querySelector<HTMLDivElement>("#app");

if (!mountElement) {
  throw new Error("App mount element was not found.");
}

const app = mountElement;

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function escapeHtml(value: string): string {
  return value.replace(/[&<>"']/g, (character) => {
    const entities: Record<string, string> = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;"
    };
    return entities[character];
  });
}

function renderIcon(name: IconName, className = "icon"): string {
  const paths: Record<IconName, string> = {
    download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="M7 10l5 5 5-5"/><path d="M12 15V3"/>',
    "image-plus": '<path d="M16 5h6"/><path d="M19 2v6"/><path d="M21 11v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h8"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21"/>',
    loader: '<path d="M21 12a9 9 0 1 1-6.2-8.6"/>',
    rotate: '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v6h6"/>',
    sparkles: '<path d="M9.9 2.8 8.4 7.2 4 8.7l4.4 1.5 1.5 4.4 1.5-4.4 4.4-1.5-4.4-1.5-1.5-4.4Z"/><path d="M18 13v3"/><path d="M18 20v2"/><path d="M16.5 18h-2"/><path d="M21.5 18h-2"/>',
    upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="M17 8 12 3 7 8"/><path d="M12 3v12"/>'
  };

  return `<svg class="${className}" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${paths[name]}</svg>`;
}

function revokeUrl(url: string): void {
  if (url) URL.revokeObjectURL(url);
}

function setState(next: Partial<typeof state>): void {
  Object.assign(state, next);
  render();
}

function applyViewerState(): void {
  const stage = document.querySelector<HTMLElement>("#compare-stage");
  if (!stage) return;
  stage.style.setProperty("--zoom", String(state.viewer.zoom));
  stage.style.setProperty("--pan-x", `${state.viewer.panX}px`);
  stage.style.setProperty("--pan-y", `${state.viewer.panY}px`);
  stage.style.setProperty("--split", `${state.viewer.split}%`);

  const zoomValue = document.querySelector<HTMLElement>("#zoom-value");
  if (zoomValue) zoomValue.textContent = `${Math.round(state.viewer.zoom * 100)}%`;
  const splitValue = document.querySelector<HTMLElement>("#split-value");
  if (splitValue) splitValue.textContent = `${state.viewer.split}%`;
}

function cloneImageData(imageData: ImageData): ImageData {
  return new ImageData(new Uint8ClampedArray(imageData.data), imageData.width, imageData.height);
}

function canvasToBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      blob ? resolve(blob) : reject(new Error("PNG export failed."));
    }, "image/png");
  });
}

function imageDataToBlob(imageData: ImageData): Promise<Blob> {
  const canvas = document.createElement("canvas");
  canvas.width = imageData.width;
  canvas.height = imageData.height;
  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("Canvas 2D context is not available.");
  }
  context.putImageData(imageData, 0, 0);
  return canvasToBlob(canvas);
}

function outputToImageData(output: unknown): ImageData {
  const image = output as {
    data?: Uint8ClampedArray | Uint8Array;
    width?: number;
    height?: number;
    channels?: number;
    toCanvas?: () => HTMLCanvasElement;
  };

  if (image.data && image.width && image.height) {
    const channels = image.channels ?? 4;
    const rgba = new Uint8ClampedArray(image.width * image.height * 4);
    for (let source = 0, target = 0; target < rgba.length; source += channels, target += 4) {
      rgba[target] = image.data[source] ?? 0;
      rgba[target + 1] = image.data[source + 1] ?? rgba[target];
      rgba[target + 2] = image.data[source + 2] ?? rgba[target];
      rgba[target + 3] = channels >= 4 ? image.data[source + 3] ?? 255 : 255;
    }
    return new ImageData(rgba, image.width, image.height);
  }

  const canvas = image.toCanvas?.();
  if (!canvas) {
    throw new Error("BEN2 output did not expose image data.");
  }
  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("Canvas 2D context is not available.");
  }
  return context.getImageData(0, 0, canvas.width, canvas.height);
}

function blurAlpha(data: Uint8ClampedArray, width: number, height: number, radius: number): void {
  if (radius <= 0) return;
  const sourceAlpha = new Uint8ClampedArray(width * height);
  for (let pixel = 0; pixel < sourceAlpha.length; pixel += 1) {
    sourceAlpha[pixel] = data[pixel * 4 + 3];
  }

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let sum = 0;
      let count = 0;
      for (let dy = -radius; dy <= radius; dy += 1) {
        const sampleY = y + dy;
        if (sampleY < 0 || sampleY >= height) continue;
        for (let dx = -radius; dx <= radius; dx += 1) {
          const sampleX = x + dx;
          if (sampleX < 0 || sampleX >= width) continue;
          sum += sourceAlpha[sampleY * width + sampleX];
          count += 1;
        }
      }
      data[(y * width + x) * 4 + 3] = Math.round(sum / count);
    }
  }
}

function applyPostProcessing(source: ImageData): ImageData {
  const result = cloneImageData(source);
  const settings = state.postProcessing;
  if (!settings.enabled) {
    return result;
  }

  const threshold = Math.max(0, Math.min(255, settings.alphaThreshold));
  const contrast = Math.max(0.25, Math.min(4, settings.alphaContrast));
  const data = result.data;
  for (let i = 3; i < data.length; i += 4) {
    const contrasted = ((data[i] / 255 - 0.5) * contrast + 0.5) * 255;
    const alpha = Math.max(0, Math.min(255, Math.round(contrasted)));
    data[i] = alpha < threshold ? 0 : alpha;
  }

  blurAlpha(data, result.width, result.height, Math.max(0, Math.min(4, settings.edgeSoftness)));
  return result;
}

async function applyCurrentPostProcessing(detail = "후처리를 적용한 PNG가 준비되었습니다."): Promise<void> {
  if (!state.originalResult) return;
  const processed = applyPostProcessing(state.originalResult);
  const blob = await imageDataToBlob(processed);
  revokeUrl(state.resultUrl);
  setState({
    resultBlob: blob,
    resultUrl: URL.createObjectURL(blob),
    detail
  });
}

function getPipeline(runtime: Runtime): Promise<RemoveBackgroundPipeline> {
  const effectiveRuntime = runtime === "webgpu" && !webgpuAvailable ? "wasm" : runtime;
  const existing = pipelineCache.get(effectiveRuntime);
  if (existing) return existing;

  const task = pipeline("background-removal", MODEL_ID, {
    device: effectiveRuntime,
    progress_callback: (event: unknown) => {
      const progressEvent = event as { status?: string; file?: string; progress?: number; loaded?: number; total?: number };
      const progress =
        typeof progressEvent.progress === "number"
          ? Math.round(progressEvent.progress)
          : progressEvent.total
            ? Math.round((progressEvent.loaded || 0) / progressEvent.total * 100)
            : state.progress;
      setState({
        stage: progressEvent.status || "loading",
        detail: progressEvent.file ? `모델 준비 중: ${progressEvent.file}` : "BEN2 모델을 준비하고 있습니다.",
        progress: Math.max(0, Math.min(100, progress))
      });
    }
  }).then((pipe) => pipe as RemoveBackgroundPipeline);

  pipelineCache.set(effectiveRuntime, task);
  return task;
}

async function runRemoval(runtime: Runtime): Promise<ImageData> {
  const segmenter = await getPipeline(runtime);
  setState({
    stage: "processing",
    detail: "업로드한 이미지를 투명 PNG로 변환하고 있습니다.",
    progress: 0
  });

  const inputUrl = URL.createObjectURL(state.file as File);
  try {
    const output = await segmenter([inputUrl]);
    const item = Array.isArray(output) ? output[0] : output;
    return outputToImageData(item);
  } finally {
    revokeUrl(inputUrl);
  }
}

async function removeBackground(): Promise<void> {
  if (!state.file || state.isBusy) return;

  const requestedRuntime = state.runtime === "webgpu" && !webgpuAvailable ? "wasm" : state.runtime;
  setState({
    isBusy: true,
    error: "",
    resultUrl: "",
    resultBlob: null,
    stage: "loading",
    detail: "BEN2 모델을 준비하고 있습니다.",
    progress: 0
  });

  try {
    let originalResult: ImageData;
    try {
      originalResult = await runRemoval(requestedRuntime);
    } catch (error) {
      if (requestedRuntime !== "webgpu") throw error;
      pipelineCache.delete("webgpu");
      setState({
        runtime: "wasm",
        stage: "fallback",
        detail: "WebGPU 처리에 실패해 WASM fallback으로 다시 시도합니다.",
        progress: 0
      });
      originalResult = await runRemoval("wasm");
    }

    const processed = applyPostProcessing(originalResult);
    const blob = await imageDataToBlob(processed);
    revokeUrl(state.resultUrl);
    setState({
      originalResult,
      resultBlob: blob,
      resultUrl: URL.createObjectURL(blob),
      stage: "done",
      detail: "투명 PNG가 준비되었습니다.",
      isBusy: false
    });
  } catch (error) {
    setState({
      isBusy: false,
      stage: "error",
      error: error instanceof Error
        ? `${error.message} 이미지 크기를 줄이거나 데스크톱 Chrome/Edge에서 다시 시도해 주세요.`
        : "배경 제거 중 알 수 없는 오류가 발생했습니다. 이미지 크기를 줄인 뒤 다시 시도해 주세요.",
      detail: "처리에 실패했습니다."
    });
  }
}

function selectFile(file: File | null): void {
  if (!file) return;

  if (!file.type.startsWith("image/")) {
    setState({ error: "이미지 파일만 업로드할 수 있습니다." });
    return;
  }

  if (file.size > MAX_IMAGE_BYTES) {
    setState({ error: `이미지 크기는 ${formatBytes(MAX_IMAGE_BYTES)} 이하로 제한했습니다.` });
    return;
  }

  revokeUrl(state.sourceUrl);
  revokeUrl(state.resultUrl);
  setState({
    file,
    sourceUrl: URL.createObjectURL(file),
    resultUrl: "",
    resultBlob: null,
    originalResult: null,
    viewer: { ...DEFAULT_VIEWER },
    stage: "ready",
    detail: "처리를 시작할 수 있습니다.",
    progress: 0,
    error: ""
  });
}

function downloadResult(): void {
  if (!state.resultBlob || !state.file) return;
  const baseName = state.file.name.replace(/\.[^.]+$/, "") || "image";
  const anchor = document.createElement("a");
  anchor.href = state.resultUrl;
  anchor.download = `${baseName}-ben2-transparent.png`;
  anchor.click();
}

function reset(): void {
  revokeUrl(state.sourceUrl);
  revokeUrl(state.resultUrl);
  setState({
    file: null,
    sourceUrl: "",
    resultUrl: "",
    resultBlob: null,
    originalResult: null,
    postProcessing: { ...DEFAULT_POST_PROCESSING },
    viewer: { ...DEFAULT_VIEWER },
    stage: "idle",
    detail: webgpuAvailable
      ? "이 브라우저는 WebGPU를 지원해 성능 우선 기본값으로 선택했습니다."
      : "이 브라우저는 WebGPU를 노출하지 않아 WASM fallback을 기본값으로 선택했습니다.",
    progress: 0,
    isBusy: false,
    error: ""
  });
}

function bindEvents(): void {
  const input = document.querySelector<HTMLInputElement>("#file-input");
  const dropzone = document.querySelector<HTMLLabelElement>("#dropzone");
  const processButton = document.querySelector<HTMLButtonElement>("#process-button");
  const downloadButton = document.querySelector<HTMLButtonElement>("#download-button");
  const resetButton = document.querySelector<HTMLButtonElement>("#reset-button");
  const runtimeInputs = document.querySelectorAll<HTMLInputElement>("input[name='runtime']");
  const postPanel = document.querySelector<HTMLDetailsElement>("#post-panel");
  const postEnabled = document.querySelector<HTMLInputElement>("#post-enabled");
  const postInputs = document.querySelectorAll<HTMLInputElement>("[data-post-setting]");
  const zoomInput = document.querySelector<HTMLInputElement>("#zoom-input");
  const splitInput = document.querySelector<HTMLInputElement>("#split-input");
  const viewResetButton = document.querySelector<HTMLButtonElement>("#view-reset-button");
  const viewModeButtons = document.querySelectorAll<HTMLButtonElement>("[data-view-mode]");
  const compareStage = document.querySelector<HTMLElement>("#compare-stage");

  input?.addEventListener("change", (event) => {
    selectFile((event.currentTarget as HTMLInputElement).files?.[0] || null);
  });

  dropzone?.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropzone.classList.add("is-dragging");
  });

  dropzone?.addEventListener("dragleave", () => {
    dropzone.classList.remove("is-dragging");
  });

  dropzone?.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-dragging");
    selectFile(event.dataTransfer?.files?.[0] || null);
  });

  runtimeInputs.forEach((runtimeInput) => {
    runtimeInput.addEventListener("change", () => {
      setState({ runtime: runtimeInput.value as Runtime });
    });
  });

  postPanel?.addEventListener("toggle", () => {
    state.postOpen = postPanel.open;
  });

  postEnabled?.addEventListener("change", () => {
    state.postProcessing.enabled = postEnabled.checked;
    if (state.originalResult) {
      void applyCurrentPostProcessing(
        postEnabled.checked ? "후처리를 적용한 PNG가 준비되었습니다." : "BEN2 원본 matte 결과로 되돌렸습니다."
      );
    } else {
      render();
    }
  });

  postInputs.forEach((postInput) => {
    postInput.addEventListener("change", () => {
      const key = postInput.dataset.postSetting as keyof PostProcessingSettings;
      if (key === "enabled") return;
      if (key === "alphaThreshold" || key === "alphaContrast" || key === "edgeSoftness") {
        state.postProcessing[key] = Number(postInput.value);
      }
      if (state.originalResult) {
        void applyCurrentPostProcessing();
      } else {
        render();
      }
    });
  });

  zoomInput?.addEventListener("input", () => {
    state.viewer.zoom = Number(zoomInput.value);
    applyViewerState();
  });

  splitInput?.addEventListener("input", () => {
    state.viewer.split = Number(splitInput.value);
    applyViewerState();
  });

  viewResetButton?.addEventListener("click", () => {
    state.viewer = { ...DEFAULT_VIEWER };
    render();
  });

  viewModeButtons.forEach((button) => {
    button.addEventListener("click", () => {
      state.viewer.mode = button.dataset.viewMode === "side" ? "side" : "split";
      render();
    });
  });

  if (compareStage) {
    let startX = 0;
    let startY = 0;
    let startPanX = 0;
    let startPanY = 0;
    compareStage.addEventListener("pointerdown", (event) => {
      if (!state.file) return;
      compareStage.setPointerCapture(event.pointerId);
      compareStage.classList.add("is-panning");
      startX = event.clientX;
      startY = event.clientY;
      startPanX = state.viewer.panX;
      startPanY = state.viewer.panY;
    });
    compareStage.addEventListener("pointermove", (event) => {
      if (!compareStage.classList.contains("is-panning")) return;
      state.viewer.panX = startPanX + event.clientX - startX;
      state.viewer.panY = startPanY + event.clientY - startY;
      applyViewerState();
    });
    compareStage.addEventListener("pointerup", (event) => {
      compareStage.releasePointerCapture(event.pointerId);
      compareStage.classList.remove("is-panning");
    });
    compareStage.addEventListener("pointercancel", () => {
      compareStage.classList.remove("is-panning");
    });
  }

  processButton?.addEventListener("click", () => void removeBackground());
  downloadButton?.addEventListener("click", downloadResult);
  resetButton?.addEventListener("click", reset);
  applyViewerState();
}

function renderPostProcessing(): string {
  const settings = state.postProcessing;
  const disabled = state.isBusy || !settings.enabled;
  return `
    <details id="post-panel" class="post-panel" ${state.postOpen ? "open" : ""}>
      <summary>
        <span>Post processing</span>
        <small>${settings.enabled ? "ON" : "OFF"}</small>
      </summary>
      <div class="post-body">
        <label class="toggle-row">
          <input id="post-enabled" type="checkbox" ${settings.enabled ? "checked" : ""} ${state.isBusy ? "disabled" : ""} />
          Enable alpha post processing
        </label>
        <label class="range-row">
          <span>Alpha threshold <strong>${settings.alphaThreshold}</strong></span>
          <input data-post-setting="alphaThreshold" type="range" min="0" max="255" step="1" value="${settings.alphaThreshold}" ${disabled ? "disabled" : ""} />
        </label>
        <label class="range-row">
          <span>Alpha contrast <strong>${settings.alphaContrast.toFixed(1)}</strong></span>
          <input data-post-setting="alphaContrast" type="range" min="0.5" max="3" step="0.1" value="${settings.alphaContrast}" ${disabled ? "disabled" : ""} />
        </label>
        <label class="range-row">
          <span>Edge softness <strong>${settings.edgeSoftness}</strong></span>
          <input data-post-setting="edgeSoftness" type="range" min="0" max="4" step="1" value="${settings.edgeSoftness}" ${disabled ? "disabled" : ""} />
        </label>
      </div>
    </details>
  `;
}

function renderPreview(): string {
  if (!state.file) {
    return `
      <section class="preview empty">
        ${renderIcon("image-plus", "empty-icon")}
        <p>업로드 전</p>
      </section>
    `;
  }

  const splitDisabled = !state.resultUrl || state.isBusy ? "disabled" : "";
  const splitMode = state.viewer.mode === "split";
  return `
    <section class="preview compare-preview">
      <div class="viewer-tools ${splitMode ? "has-split" : "no-split"}">
        <button data-view-mode="${splitMode ? "side" : "split"}" class="split-toggle ${splitMode ? "active" : ""}" ${!state.resultUrl ? "disabled" : ""}>Split</button>
        <label class="viewer-range zoom-range">
          <span>Zoom <strong id="zoom-value">${Math.round(state.viewer.zoom * 100)}%</strong></span>
          <input id="zoom-input" type="range" min="1" max="8" step="0.1" value="${state.viewer.zoom}" />
        </label>
        ${
          splitMode
            ? `<label class="viewer-range split-range">
                <span>Split <strong id="split-value">${state.viewer.split}%</strong></span>
                <input id="split-input" type="range" min="0" max="100" step="1" value="${state.viewer.split}" ${splitDisabled} />
              </label>`
            : ""
        }
        <button id="view-reset-button" title="뷰 초기화">${renderIcon("rotate", "button-icon")}</button>
      </div>
      <div id="compare-stage" class="compare-stage ${splitMode ? "is-split" : "is-side"}">
        ${renderComparisonStage(splitMode)}
      </div>
    </section>
  `;
}

function renderComparisonStage(splitMode: boolean): string {
  if (!state.resultUrl) {
    return `
      <div class="compare-layer compare-source">
        <img class="compare-image" src="${state.sourceUrl}" alt="업로드한 원본 이미지" />
      </div>
      <div class="pending compare-pending">${state.isBusy ? renderIcon("loader", "pending-icon spinner") : renderIcon("sparkles", "pending-icon")}<span>${state.isBusy ? "처리 중" : "결과 대기"}</span></div>
    `;
  }

  if (!splitMode) {
    return `
      <div class="side-pane">
        <div class="side-chip">Original</div>
        <img class="compare-image" src="${state.sourceUrl}" alt="업로드한 원본 이미지" />
      </div>
      <div class="side-pane checker">
        <div class="side-chip">PNG</div>
        <img class="compare-image" src="${state.resultUrl}" alt="배경이 제거된 투명 PNG" />
      </div>
    `;
  }

  return `
    <div class="compare-layer compare-source">
      <img class="compare-image" src="${state.sourceUrl}" alt="업로드한 원본 이미지" />
    </div>
    <div class="compare-layer compare-result checker">
      <img class="compare-image" src="${state.resultUrl}" alt="배경이 제거된 투명 PNG" />
    </div>
    <div class="split-line" aria-hidden="true"></div>
    <div class="split-chip before" aria-hidden="true">Original</div>
    <div class="split-chip after" aria-hidden="true">PNG</div>
  `;
}

function render(): void {
  app.innerHTML = `
    <div class="shell">
      <header class="topbar">
        <div>
          <p class="eyebrow">BEN2 ONNX · browser local</p>
          <h1>투명 PNG 배경제거</h1>
          <p class="top-tip">Tip: 생성형 이미지에는 neutral gray background #a8a8a8 사용을 권장합니다.</p>
          <div class="top-progress ${state.isBusy && state.stage === "processing" ? "indeterminate" : ""}" aria-label="처리 진행률">
            <i style="width:${state.isBusy ? Math.max(8, state.progress) : state.stage === "done" ? 100 : 0}%"></i>
          </div>
          ${state.error ? `<p class="top-message error">${escapeHtml(state.error)}</p>` : ""}
        </div>
        <div class="runtime" role="radiogroup" aria-label="실행 런타임">
          <label>
            <input type="radio" name="runtime" value="wasm" ${state.runtime === "wasm" ? "checked" : ""} ${state.isBusy ? "disabled" : ""} />
            WASM
            ${recommendedRuntime === "wasm" ? '<span class="runtime-badge">추천</span>' : ""}
          </label>
          <label title="${webgpuAvailable ? "WebGPU 런타임" : "이 브라우저에서는 WebGPU를 사용할 수 없습니다."}">
            <input type="radio" name="runtime" value="webgpu" ${state.runtime === "webgpu" ? "checked" : ""} ${state.isBusy || !webgpuAvailable ? "disabled" : ""} />
            WebGPU
            ${recommendedRuntime === "webgpu" ? '<span class="runtime-badge">추천</span>' : ""}
          </label>
        </div>
      </header>

      <section class="workspace">
        <aside class="controls">
          <div class="upload-shell">
            <label id="dropzone" class="dropzone" for="file-input">
              ${renderIcon("upload", "drop-icon")}
              <strong>이미지를 선택하거나 드롭</strong>
              <span>PNG, JPG, WebP · ${formatBytes(MAX_IMAGE_BYTES)} 이하</span>
              <input id="file-input" type="file" accept="image/png,image/jpeg,image/webp" ${state.isBusy ? "disabled" : ""} />
            </label>
            <div class="upload-meta">
              <div>
                <span>파일</span>
                <strong>${state.file ? escapeHtml(state.file.name) : "없음"}</strong>
                <small>${state.file ? `${escapeHtml(state.file.type || "image")} · ${formatBytes(state.file.size)}` : "처리할 이미지를 올려주세요."}</small>
              </div>
              <button id="reset-button" class="reset-inline" ${state.isBusy || !state.file ? "disabled" : ""} title="초기화">
                ${renderIcon("rotate", "button-icon")}
              </button>
            </div>
          </div>

          ${renderPostProcessing()}

          <div class="actions">
            <button id="process-button" class="primary" ${!state.file || state.isBusy ? "disabled" : ""}>
              ${state.isBusy ? renderIcon("loader", "button-icon spinner") : renderIcon("sparkles", "button-icon")}
              배경 제거
            </button>
            <button id="download-button" ${!state.resultBlob || state.isBusy ? "disabled" : ""}>
              ${renderIcon("download", "button-icon")}
              PNG 다운로드
            </button>
          </div>
        </aside>

        ${renderPreview()}
      </section>
    </div>
  `;

  bindEvents();
}

render();
