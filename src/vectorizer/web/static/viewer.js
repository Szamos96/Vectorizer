/** Zoomable image viewer with a before/after divider and a pixel highlight layer. */

const MIN_ZOOM = 0.05;
const MAX_ZOOM = 64;
const SHARP_FROM = 1.5;
const EASING = 0.3;
const PAN_STEP = 60;
const KEY_ZOOM = 1.4;
const CLICK_TOLERANCE = 4;

const $ = (id) => document.getElementById(id);

async function loadImage(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  return image;
}

export class Viewer {
  constructor() {
    this.root = $("viewer");
    this.canvas = $("canvas");
    this.size = null;
    this.view = { x: 0, y: 0, zoom: 1 };
    this.target = { ...this.view };
    this.split = 0.5;
    this.compare = true;
    this.frame = 0;
    this.pictureRequest = 0;
    this.highlightRequest = 0;
    this.onPick = null;
    this.lookup = { url: null, context: null };
    this.#listen();
  }

  /** Start showing a new image and fit it to the window. */
  async open(url, width, height) {
    this.size = { width, height };
    Object.assign(this.canvas.style, { width: `${width}px`, height: `${height}px` });
    this.pictureRequest++;
    this.clearHighlight();
    $("after").removeAttribute("src");
    $("before").src = url;
    this.canvas.hidden = false;
    $("empty").hidden = true;
    this.fit(false);
  }

  /** Show a stage result without touching zoom or position. */
  async show(url, vector = false) {
    const request = ++this.pictureRequest;
    await loadImage(url);
    if (request !== this.pictureRequest) return;
    $("after").src = url;
    // Vector pictures stay smooth at any zoom; pixels are shown sharp.
    $("after").classList.toggle("vector", vector);
  }

  setCompare(enabled) {
    this.compare = enabled;
    this.#draw();
  }

  /** Say what is being worked on, or pass null when done. */
  setBusy(text, outdated = false) {
    this.root.classList.toggle("busy", text !== null);
    this.root.classList.toggle("outdated", text !== null && outdated);
    $("busy-text").textContent = text ?? "";
  }

  /** Call `handler(x, y)` with the image pixel of every click, or pass null to stop. */
  setPicker(handler) {
    this.onPick = handler;
    this.root.classList.toggle("pickable", handler !== null);
  }

  /** Read one value of an index map. */
  async readValue(url, x, y) {
    if (this.lookup.url !== url) {
      const image = await loadImage(url);
      const canvas = document.createElement("canvas");
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      const context = canvas.getContext("2d", { willReadFrequently: true });
      context.drawImage(image, 0, 0);
      this.lookup = { url, context };
    }
    return this.lookup.context.getImageData(x, y, 1, 1).data[0];
  }

  /** Dim everything except pixels whose index map value equals `value`. */
  async highlight(url, value) {
    const request = ++this.highlightRequest;
    const image = await loadImage(url);
    if (request !== this.highlightRequest) return;
    const layer = $("highlight");
    layer.width = image.naturalWidth;
    layer.height = image.naturalHeight;
    const context = layer.getContext("2d", { willReadFrequently: true });
    context.drawImage(image, 0, 0);
    const pixels = context.getImageData(0, 0, layer.width, layer.height);
    const words = new Uint32Array(pixels.data.buffer);
    for (let i = 0; i < words.length; i++) {
      words[i] = (words[i] & 0xff) === value ? 0 : 0xd8101010;
    }
    context.putImageData(pixels, 0, 0);
    layer.hidden = false;
  }

  clearHighlight() {
    this.highlightRequest++;
    $("highlight").hidden = true;
  }

  fit(animate = true) {
    if (!this.size) return;
    const { clientWidth: width, clientHeight: height } = this.root;
    const zoom = Math.min(width / this.size.width, height / this.size.height) * 0.95;
    this.#moveTo({
      zoom,
      x: (width - this.size.width * zoom) / 2,
      y: (height - this.size.height * zoom) / 2,
    }, animate);
  }

  /** Zoom to an absolute scale, keeping the given window point in place. */
  zoomTo(zoom, x = this.root.clientWidth / 2, y = this.root.clientHeight / 2) {
    const next = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom));
    const ratio = next / this.target.zoom;
    this.#moveTo({
      zoom: next,
      x: x - (x - this.target.x) * ratio,
      y: y - (y - this.target.y) * ratio,
    });
  }

  #moveTo(target, animate = true) {
    this.target = target;
    if (!animate) this.view = { ...target };
    if (!this.frame) this.frame = requestAnimationFrame(() => this.#step());
  }

  #step() {
    this.frame = 0;
    let moving = false;
    for (const key of ["x", "y", "zoom"]) {
      const rest = this.target[key] - this.view[key];
      const settled = Math.abs(rest) < (key === "zoom" ? this.target.zoom * 0.001 : 0.2);
      this.view[key] = settled ? this.target[key] : this.view[key] + rest * EASING;
      moving ||= !settled;
    }
    this.#draw();
    if (moving) this.frame = requestAnimationFrame(() => this.#step());
  }

  #draw() {
    if (!this.size) return;
    const { x, y, zoom } = this.view;
    this.canvas.style.transform = `translate(${x}px, ${y}px) scale(${zoom})`;
    this.canvas.classList.toggle("sharp", zoom * devicePixelRatio >= SHARP_FROM);
    $("zoom").value = `${Math.round(zoom * 100)}%`;

    const position = this.split * this.root.clientWidth;
    const cut = Math.min(this.size.width, Math.max(0, (position - x) / zoom));
    $("divider").hidden = !this.compare;
    $("divider").style.left = `${position}px`;
    $("before").hidden = !this.compare;
    $("before").style.clipPath = `inset(0 ${this.size.width - cut}px 0 0)`;
    for (const id of ["after", "highlight"]) {
      $(id).style.clipPath = this.compare ? `inset(0 0 0 ${cut}px)` : "none";
    }
  }

  #pick(event) {
    const box = this.root.getBoundingClientRect();
    const x = Math.floor((event.clientX - box.left - this.view.x) / this.view.zoom);
    const y = Math.floor((event.clientY - box.top - this.view.y) / this.view.zoom);
    const inside = x >= 0 && y >= 0 && x < this.size.width && y < this.size.height;
    if (inside) this.onPick?.(x, y);
  }

  #listen() {
    this.root.addEventListener("wheel", (event) => {
      event.preventDefault();
      const box = this.root.getBoundingClientRect();
      const lines = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 33 : 1;
      const factor = Math.exp(-event.deltaY * lines * 0.002);
      this.zoomTo(this.target.zoom * factor, event.clientX - box.left, event.clientY - box.top);
    }, { passive: false });

    let drag = null;
    this.root.addEventListener("pointerdown", (event) => {
      if (!this.size || event.button > 1) return;
      drag = { divider: event.target.closest("#divider") !== null, x: event.clientX, y: event.clientY,
        startX: event.clientX, startY: event.clientY, moved: false };
      this.root.setPointerCapture(event.pointerId);
      this.root.classList.toggle("panning", !drag.divider);
    });
    this.root.addEventListener("pointermove", (event) => {
      if (!drag) return;
      drag.moved ||= Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) > CLICK_TOLERANCE;
      if (!drag.moved) return;
      if (drag.divider) {
        const box = this.root.getBoundingClientRect();
        this.split = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
        this.#draw();
        return;
      }
      const { x, y, zoom } = this.target;
      this.#moveTo({ zoom, x: x + event.clientX - drag.x, y: y + event.clientY - drag.y }, false);
      Object.assign(drag, { x: event.clientX, y: event.clientY });
    });
    const stop = () => {
      drag = null;
      this.root.classList.remove("panning");
    };
    this.root.addEventListener("pointerup", (event) => {
      const clicked = drag && !drag.moved && !drag.divider && event.button === 0;
      stop();
      if (clicked) this.#pick(event);
    });
    this.root.addEventListener("pointercancel", stop);

    this.root.addEventListener("keydown", (event) => {
      const pan = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
      if (pan) {
        const { x, y, zoom } = this.target;
        this.#moveTo({ zoom, x: x + pan[0] * PAN_STEP, y: y + pan[1] * PAN_STEP });
      } else if (event.key === "+" || event.key === "=") this.zoomTo(this.target.zoom * KEY_ZOOM);
      else if (event.key === "-") this.zoomTo(this.target.zoom / KEY_ZOOM);
      else if (event.key === "0") this.fit();
      else return;
      event.preventDefault();
    });
    new ResizeObserver(() => this.#draw()).observe(this.root);
  }
}
