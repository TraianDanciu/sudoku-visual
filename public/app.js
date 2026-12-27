const byId = (id) => document.getElementById(id);
const elements = Object.fromEntries([
  "file", "camera-file", "choose", "camera", "drop-area", "example", "file-status", "error",
  "result-panel", "result-title", "original-view", "solved-view", "image", "result-status",
  "download", "grids", "editor", "editor-title", "edit-form", "close-editor", "editor-error",
  "grid-crop", "cells", "resubmit",
].map((id) => [id, byId(id)]));

const example = { original: "/example.webp", solved: "/example-solved.webp" };
const accepted = new Set(["image/jpeg", "image/png", "image/webp"]);
let current = null;
let view = "solved";
let transfer = null;
let selectedGrid = null;
let editorButton = null;
let dragDepth = 0;

function showMessage(element, message = "") {
  element.textContent = message;
  element.hidden = !message;
}

function setView(nextView) {
  view = nextView;
  const solved = current ? current.resultUrl : example.solved;
  const original = current ? current.originalUrl : example.original;
  const showSolution = view === "solved" && Boolean(solved);
  elements.image.src = showSolution ? solved : original;
  if (showSolution) {
    elements.image.alt = current?.grids.some((grid) => grid.error)
      ? "Sudoku result with green answers and red outlines around grids that need attention."
      : "Sudoku with the missing digits filled in green.";
  } else {
    elements.image.alt = "Original Sudoku image.";
  }
  elements["original-view"].setAttribute("aria-pressed", String(!showSolution));
  elements["solved-view"].setAttribute("aria-pressed", String(showSolution));
  elements["solved-view"].disabled = !solved;
}

function setBusy(isBusy) {
  elements["result-panel"].setAttribute("aria-busy", String(isBusy));
  elements.resubmit.disabled = isBusy;
  elements.resubmit.textContent = isBusy ? "Solving…" : "Solve again";
}

async function prepareImage(file) {
  const localUrl = URL.createObjectURL(file);
  const image = new Image();
  try {
    image.src = localUrl;
    await image.decode();
    const scale = Math.min(1, 1500 / Math.max(image.naturalWidth, image.naturalHeight),
      Math.sqrt(950000 / (image.naturalWidth * image.naturalHeight)));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.floor(image.naturalWidth * scale));
    canvas.height = Math.max(1, Math.floor(image.naturalHeight * scale));
    const context = canvas.getContext("2d", { alpha: false });
    context.fillStyle = "#fff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!blob) throw new Error("Could not prepare the image.");
    return { canvas, blob };
  } finally {
    URL.revokeObjectURL(localUrl);
  }
}

function resetResult(state) {
  if (current) {
    URL.revokeObjectURL(current.originalUrl);
    if (current.resultUrl) URL.revokeObjectURL(current.resultUrl);
  }
  current = state;
  elements["result-title"].textContent = "Your image";
  elements["result-status"].textContent = "Looking for grids…";
  elements.grids.replaceChildren();
  elements.grids.hidden = true;
  elements.download.hidden = true;
  setView("original");
}

function renderResult(data, state) {
  if (state.resultUrl) URL.revokeObjectURL(state.resultUrl);
  const bytes = Uint8Array.from(atob(data.image), (character) => character.charCodeAt(0));
  state.resultUrl = URL.createObjectURL(new Blob([bytes], { type: "image/png" }));
  state.grids = data.grids;
  const solved = state.grids.filter((grid) => !grid.error).length;
  const total = state.grids.length;
  elements["result-title"].textContent = "Result";
  elements["result-status"].textContent = `${solved} of ${total} ${total === 1 ? "grid" : "grids"} solved.`;
  elements.download.href = state.resultUrl;
  elements.download.download = `${state.name.replace(/\.[^.]+$/, "")}-solved.png`;
  elements.download.hidden = false;
  elements.grids.replaceChildren(...state.grids.map((grid) => {
    const row = document.createElement("li");
    const detail = document.createElement("div");
    const name = document.createElement("strong");
    name.textContent = `Grid ${grid.index}`;
    const status = document.createElement("p");
    status.textContent = grid.error || "Solved";
    status.classList.toggle("failed", Boolean(grid.error));
    const edit = document.createElement("button");
    edit.type = "button";
    edit.className = "button secondary";
    edit.textContent = "Edit detected digits";
    edit.setAttribute("aria-label", `Edit detected digits for grid ${grid.index}`);
    edit.dataset.grid = String(grid.index);
    edit.addEventListener("click", () => openEditor(grid, edit));
    detail.append(name, status);
    row.append(detail, edit);
    return row;
  }));
  elements.grids.hidden = false;
  setView("solved");
}

async function solve(state, signal, edits = state.edits) {
  const response = await fetch("/api/solve", {
    method: "POST",
    headers: { "Content-Type": "image/png", "X-Grid-Edits": JSON.stringify(edits) },
    body: state.blob,
    signal,
  });
  const result = await response.json().catch(() => null);
  if (!response.ok || !result) {
    throw new Error(result?.error || "Could not reach the Sudoku solver. Please try again.");
  }
  return result;
}

async function startFile(file) {
  if (!accepted.has(file.type)) {
    showMessage(elements.error, "Choose a JPG, PNG or WebP image.");
    return;
  }
  transfer?.abort();
  const controller = new AbortController();
  transfer = controller;
  showMessage(elements.error);
  showMessage(elements["file-status"], `Preparing ${file.name}…`);
  setBusy(true);
  try {
    const { blob, canvas } = await prepareImage(file);
    if (controller.signal.aborted) return;
    const state = {
      blob, canvas, name: file.name, edits: {}, grids: [],
      originalUrl: URL.createObjectURL(blob), resultUrl: null,
    };
    resetResult(state);
    showMessage(elements["file-status"], `Solving ${state.name}…`);
    const result = await solve(state, controller.signal);
    if (controller.signal.aborted) return;
    renderResult(result, state);
    showMessage(elements["file-status"], `${file.name} processed.`);
    elements["result-title"].focus();
  } catch (error) {
    if (controller.signal.aborted) return;
    showMessage(elements["file-status"]);
    if (current && !current.resultUrl) elements["result-status"].textContent = "No solution image yet.";
    showMessage(elements.error, error instanceof DOMException
      ? "This image could not be opened. Try another JPG, PNG or WebP."
      : error.message);
  } finally {
    if (transfer === controller) setBusy(false);
  }
}

function openEditor(grid, button) {
  selectedGrid = grid.index;
  editorButton = button;
  elements["editor-title"].textContent = `Edit grid ${grid.index}`;
  showMessage(elements["editor-error"], grid.error);
  const crop = elements["grid-crop"];
  const xs = grid.corners.map(([x]) => x);
  const ys = grid.corners.map(([, y]) => y);
  const left = Math.min(...xs);
  const top = Math.min(...ys);
  crop.width = Math.max(1, Math.max(...xs) - left + 1);
  crop.height = Math.max(1, Math.max(...ys) - top + 1);
  crop.getContext("2d").drawImage(current.canvas, left, top, crop.width, crop.height, 0, 0, crop.width, crop.height);

  elements.cells.replaceChildren(...grid.clues.flatMap((row, rowIndex) => row.map((digit, columnIndex) => {
    const input = document.createElement("input");
    input.inputMode = "numeric";
    input.autocomplete = "off";
    input.maxLength = 1;
    input.value = digit || "";
    input.dataset.row = String(rowIndex);
    input.dataset.column = String(columnIndex);
    input.setAttribute("aria-label", `Row ${rowIndex + 1}, column ${columnIndex + 1}`);
    input.addEventListener("focus", () => input.select());
    input.addEventListener("input", () => {
      input.value = input.value.replace(/[^1-9]/g, "").slice(0, 1);
    });
    return input;
  })));
  const first = elements.cells.firstElementChild;
  first.autofocus = true;
  elements.editor.showModal();
  first.focus();
}

elements.cells.addEventListener("keydown", (event) => {
  const offsets = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
  const offset = offsets[event.key];
  if (!offset) return;
  event.preventDefault();
  const row = Number(event.target.dataset.row) + offset[0];
  const column = Number(event.target.dataset.column) + offset[1];
  if (row >= 0 && row < 9 && column >= 0 && column < 9) elements.cells.children[row * 9 + column].focus();
});

elements["edit-form"].addEventListener("submit", async (event) => {
  event.preventDefault();
  if (elements.resubmit.disabled) return;
  const state = current;
  const index = selectedGrid;
  const digits = Array.from(elements.cells.children, (cell) => Number(cell.value));
  const clues = Array.from({ length: 9 }, (_, row) => digits.slice(row * 9, row * 9 + 9));
  const edits = { ...state.edits, [index]: clues };
  const controller = new AbortController();
  transfer = controller;
  showMessage(elements["editor-error"]);
  setBusy(true);
  try {
    const result = await solve(state, controller.signal, edits);
    if (controller.signal.aborted) return;
    state.edits = edits;
    renderResult(result, state);
    editorButton = elements.grids.querySelector(`[data-grid="${index}"]`);
    elements.editor.close();
  } catch (error) {
    if (!controller.signal.aborted) showMessage(elements["editor-error"], error.message);
  } finally {
    if (transfer === controller) setBusy(false);
  }
});

elements["close-editor"].addEventListener("click", () => elements.editor.close());
elements.editor.addEventListener("close", () => {
  if (elements.resubmit.disabled) {
    transfer?.abort();
    setBusy(false);
  }
  editorButton?.focus();
});
elements["original-view"].addEventListener("click", () => setView("original"));
elements["solved-view"].addEventListener("click", () => setView("solved"));
elements.choose.addEventListener("click", () => elements.file.click());
elements.camera.addEventListener("click", () => elements["camera-file"].click());
for (const input of [elements.file, elements["camera-file"]]) {
  input.addEventListener("change", () => {
    if (input.files.length) startFile(input.files[0]);
    input.value = "";
  });
}

elements.example.addEventListener("click", async () => {
  try {
    const response = await fetch(example.original);
    if (!response.ok) throw new Error();
    await startFile(new File([await response.blob()], "example.webp", { type: "image/webp" }));
  } catch {
    showMessage(elements.error, "The example could not be loaded. Please try again.");
  }
});

const isFileDrag = (event) => event.dataTransfer.types.includes("Files");
const dropArea = elements["drop-area"];
dropArea.addEventListener("dragenter", (event) => {
  if (!isFileDrag(event)) return;
  event.preventDefault();
  dragDepth += 1;
  dropArea.classList.add("is-over");
});
dropArea.addEventListener("dragleave", (event) => {
  if (!isFileDrag(event)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) dropArea.classList.remove("is-over");
});
window.addEventListener("dragover", (event) => {
  if (!isFileDrag(event)) return;
  event.preventDefault();
});
window.addEventListener("drop", (event) => {
  if (!isFileDrag(event)) return;
  event.preventDefault();
  dragDepth = 0;
  dropArea.classList.remove("is-over");
  if (dropArea.contains(event.target) && event.dataTransfer.files.length) startFile(event.dataTransfer.files[0]);
});
