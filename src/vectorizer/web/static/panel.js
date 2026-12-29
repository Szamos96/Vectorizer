/** Right panel: controls generated from the parameter descriptions, facts and swatches. */

export function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

function sliderControl(spec, value, onChange) {
  const digits = (String(spec.step).split(".")[1] ?? "").length;
  const output = element("output", { value: value.toFixed(digits) });
  const input = element("input", { type: "range", min: spec.min, max: spec.max, step: spec.step });
  input.value = value;
  input.addEventListener("input", () => {
    output.value = Number(input.value).toFixed(digits);
    onChange(Number(input.value));
  });
  return [output, input];
}

function choiceControl(spec, value, onChange) {
  const options = Object.entries(spec.options).map(([id, text]) => element("option", { value: id }, text));
  const input = element("select", {}, ...options);
  input.value = value;
  input.addEventListener("change", () => onChange(input.value));
  return ["", input];
}

function marksControl(_spec, value, onChange) {
  const undo = element("button", { type: "button", disabled: !value.length }, "Undo last");
  const clear = element("button", { type: "button", disabled: !value.length }, "Clear all");
  undo.addEventListener("click", () => onChange(value.slice(0, -1), true));
  clear.addEventListener("click", () => onChange([], true));
  return [String(value.length), element("div", { className: "buttons" }, undo, clear)];
}

const BUILDERS = { slider: sliderControl, choice: choiceControl, marks: marksControl };

/**
 * Build the controls of one stage. `onChange(name, value, redraw)` runs on every edit;
 * `redraw` asks for new controls.
 */
export function buildControls(stage, values, onChange, onReset) {
  const controls = stage.params.map((spec) => {
    const [output, input] = BUILDERS[spec.kind](spec, values[spec.name],
      (value, redraw = false) => onChange(spec.name, value, redraw));
    input.id = `param-${spec.name}`;
    const label = element("label", { htmlFor: input.id }, spec.label);
    return element("div", { className: "control" },
      element("div", { className: "row" }, label, output), input, element("small", {}, spec.help));
  });
  const reset = element("button", { type: "button" }, "Reset to defaults");
  reset.addEventListener("click", onReset);
  return [...controls, reset];
}

/** Build facts and, if present, color swatches. `onPick` gets the swatch index or null. */
export function buildResult(info, selected, onPick) {
  const { swatches, ...facts } = info;
  const list = element("dl", {}, ...Object.entries(facts).flatMap(([name, value]) =>
    [element("dt", {}, name), element("dd", {}, String(value))]));
  if (!swatches) return [list];

  const buttons = swatches.map((swatch, index) => {
    const chip = element("i");
    chip.style.background = swatch.hex;
    const button = element("button", { type: "button", title: `${swatch.pixels} pixels` },
      chip, element("b", {}, swatch.hex), `${(swatch.share * 100).toFixed(2)}%`);
    button.setAttribute("aria-pressed", String(index === selected));
    button.addEventListener("click", () => {
      const active = button.getAttribute("aria-pressed") === "true";
      buttons.forEach((other) => other.setAttribute("aria-pressed", "false"));
      button.setAttribute("aria-pressed", String(!active));
      onPick(active ? null : index);
    });
    return button;
  });
  return [list, element("p", { className: "muted" }, "Click a color to highlight its pixels."),
    element("div", { className: "swatches" }, ...buttons)];
}
