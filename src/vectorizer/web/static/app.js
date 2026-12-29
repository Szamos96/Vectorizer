/** Application state: which image, which stage, which parameters. */

import { getStages, openImage, originalUrl, OutdatedError, pictureUrl, runStage, viewUrl } from "./api.js";
import { buildControls, buildResult, element } from "./panel.js";
import { Viewer } from "./viewer.js";

const CHANGE_DELAY_MS = 150;

const $ = (id) => document.getElementById(id);
const viewer = new Viewer();
const resultBox = element("div");
const state = {
  stages: [], image: null, params: {}, results: {}, status: {},
  selected: null, swatch: null, opening: false, todo: [], views: {}, revision: 0, openings: 0, abort: null, timer: 0,
};

const showMessage = (text) => { $("message").textContent = text; };

function statusText(stage) {
  if (!stage.built) return "Not built yet";
  const status = state.status[stage.id];
  if (status === "running") return "Running…";
  if (status === "failed") return "Failed";
  if (status === "waiting") return "Waiting";
  const result = state.results[stage.id];
  return result ? `Done · ${result.seconds.toFixed(2)} s` : "No image";
}

function drawBusy() {
  if (state.opening) return viewer.setBusy("Opening image");
  const running = state.stages.find(({ id }) => state.status[id] === "running");
  if (!running) return viewer.setBusy(null);
  const step = `${state.todo.indexOf(running.id) + 1} of ${state.todo.length}`;
  const text = `Processing: ${running.title} (${step})`;
  return viewer.setBusy(text, state.status[state.selected] !== "done");
}

function drawStages() {
  drawBusy();
  $("stages").replaceChildren(...state.stages.map((stage, index) => {
    const result = state.results[stage.id];
    const thumb = result
      ? element("img", { className: "thumb checker", alt: "", src: pictureUrl(state.image.id, result, "preview") })
      : element("span", { className: "thumb checker" });
    const button = element("button", { type: "button", disabled: !stage.built, className: state.status[stage.id] ?? "" },
      thumb, element("span", {}, `${index + 1}. ${stage.title}`,
        element("span", { className: "status" }, statusText(stage))));
    button.setAttribute("aria-current", String(stage.id === state.selected));
    button.addEventListener("click", () => selectStage(stage.id));
    return element("li", {}, button);
  }));
}

function selectStage(id) {
  state.selected = id;
  state.swatch = null;
  viewer.clearHighlight();
  drawStages();
  drawPanel();
  showResult();
}

function drawPanel() {
  const stage = state.stages.find(({ id }) => id === state.selected);
  const controls = state.image
    ? buildControls(stage, state.params[stage.id], (name, value, redraw) => {
      state.params[stage.id][name] = value;
      if (redraw) drawPanel();
      schedule(stage.id);
    }, () => {
      state.params[stage.id] = { ...state.image.defaults[stage.id] };
      drawPanel();
      schedule(stage.id);
    })
    : [];
  $("panel").replaceChildren(element("h2", {}, stage.title),
    element("p", { className: "muted" }, stage.summary), ...controls, resultBox);
  const marks = state.image && stage.params.find(({ kind }) => kind === "marks");
  viewer.setPicker(marks ? (x, y) => addMark(stage.id, marks.name, x, y) : null);
  drawResult();
}

/** Switch the clicked area. In the stage's index map, 1 means no and 2 means yes. */
async function addMark(stageId, name, x, y) {
  const { image } = state;
  const result = state.results[stageId];
  if (!result || state.status[stageId] !== "done") return;
  try {
    const value = await viewer.readValue(pictureUrl(image.id, result, "index"), x, y);
    if (value === 0 || image !== state.image) return;
    state.params[stageId][name] = [...state.params[stageId][name], [x, y, value === 1 ? 1 : 0]];
    if (state.selected === stageId) drawPanel();
    schedule(stageId);
  } catch {
    showMessage("Could not read this area. Try again.");
  }
}

function drawResult() {
  const result = state.results[state.selected];
  const content = result ? buildResult(result.info, state.swatch, pickSwatch) : [];
  if (result?.download) {
    const number = result.views.findIndex(({ name }) => name === result.download);
    content.unshift(element("a", {
      className: "download",
      href: viewUrl(state.image.id, result, number),
      download: `${state.image.name.replace(/\.[^.]+$/, "")}.svg`,
    }, "Download SVG"));
  }
  resultBox.replaceChildren(...content);
}

function pickSwatch(index) {
  state.swatch = index;
  if (index === null) return viewer.clearHighlight();
  const url = pictureUrl(state.image.id, state.results[state.selected], "index");
  return viewer.highlight(url, index + 1).catch(() => showMessage("Could not highlight this color"));
}

function showResult() {
  const result = state.results[state.selected];
  $("view-choice").hidden = !result || result.views.length < 2;
  if (!result) return;
  const names = result.views.map(({ name }) => name);
  const number = Math.max(names.indexOf(state.views[result.stage]), 0);
  $("view").replaceChildren(...names.map((name) => element("option", {}, name)));
  $("view").selectedIndex = number;
  const view = result.views[number];
  const url = view ? viewUrl(state.image.id, result, number) : pictureUrl(state.image.id, result, "preview");
  // A replaced result may already be gone from the server; its successor is on the way.
  viewer.show(url, view?.vector).catch(() => {});
}

/** Rerun from the changed stage on, once the slider pauses for a moment. */
function schedule(stageId) {
  state.revision++;
  state.abort?.abort();
  clearTimeout(state.timer);
  state.timer = setTimeout(() => run(stageId), CHANGE_DELAY_MS);
}

async function run(fromStage) {
  const revision = ++state.revision;
  const { image } = state;
  const abort = new AbortController();
  state.abort = abort;
  const built = state.stages.filter((stage) => stage.built);
  const first = built.findIndex(({ id }) => id === fromStage);
  // An earlier stage may still be unfinished from a request this one replaced.
  const open = built.findIndex(({ id }) => state.status[id] !== "done");
  const todo = built.slice(open < 0 ? first : Math.min(first, open));
  todo.forEach(({ id }) => { state.status[id] = "waiting"; });
  state.todo = todo.map(({ id }) => id);
  showMessage("");

  for (const { id } of todo) {
    state.status[id] = "running";
    drawStages();
    try {
      const results = await runStage(image.id, id, revision, state.params, abort.signal);
      if (revision !== state.revision) return;
      state.results[id] = results.at(-1);
      state.status[id] = "done";
    } catch (error) {
      if (error instanceof OutdatedError || revision !== state.revision) return;
      state.status[id] = "failed";
      drawStages();
      showMessage(error.message);
      return;
    }
    drawStages();
    if (id === state.selected) {
      state.swatch = null;
      viewer.clearHighlight();
      drawResult();
      showResult();
    }
  }
}

async function open(file) {
  if (!file) return;
  const opening = ++state.openings;
  state.opening = true;
  drawBusy();
  showMessage("");
  try {
    const image = await openImage(file);
    if (opening !== state.openings) return;
    clearTimeout(state.timer);
    state.abort?.abort();
    Object.assign(state, { image, params: structuredClone(image.defaults), results: {}, status: {}, swatch: null });
    $("file-name").textContent = `${image.name} · ${image.width} × ${image.height}`;
    viewer.open(originalUrl(image.id), image.width, image.height);
    drawPanel();
    run(state.stages[0].id);
  } catch (error) {
    if (opening === state.openings) showMessage(error.message);
  } finally {
    if (opening === state.openings) {
      state.opening = false;
      drawBusy();
    }
  }
}

function listen() {
  $("open").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", () => {
    open($("file").files[0]);
    $("file").value = "";
  });
  addEventListener("dragover", (event) => {
    event.preventDefault();
    $("viewer").classList.add("dropping");
  });
  addEventListener("dragleave", (event) => {
    if (!event.relatedTarget) $("viewer").classList.remove("dropping");
  });
  addEventListener("drop", (event) => {
    event.preventDefault();
    $("viewer").classList.remove("dropping");
    open(event.dataTransfer.files[0]);
  });
  $("view").addEventListener("change", () => {
    state.views[state.selected] = $("view").value;
    showResult();
  });
  $("fit").addEventListener("click", () => viewer.fit());
  $("actual").addEventListener("click", () => viewer.zoomTo(1));
  $("compare").addEventListener("change", () => viewer.setCompare($("compare").checked));
  const drawBackdrop = () => {
    const solid = $("backdrop").value === "solid";
    $("backdrop-color").hidden = !solid;
    $("viewer").classList.toggle("checker", !solid);
    $("viewer").style.background = solid ? $("backdrop-color").value : "";
  };
  $("backdrop").addEventListener("change", drawBackdrop);
  $("backdrop-color").addEventListener("input", drawBackdrop);
}

listen();
try {
  state.stages = await getStages();
  selectStage(state.stages[0].id);
} catch (error) {
  showMessage(error.message);
}
