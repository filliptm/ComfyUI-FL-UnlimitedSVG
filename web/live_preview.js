import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Live preview for FL UnlimitedSVG Vectorize: the SVG drawing as it is written (left) and the SVG code (right).
const EVENT = "fl_unlimited_svg.live";
const NODE_CLASS = "FLUnlimitedSVGVectorize";
const MIN_HEIGHT = 300;

const CSS = `
.fl-usvg { display:flex; flex-direction:column; width:100%; height:100%; box-sizing:border-box; gap:4px;
  font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; color:#d8f3f6; }
.fl-usvg-bar { display:flex; align-items:center; gap:8px; padding:3px 8px; border-radius:6px; background:#16727c; white-space:nowrap; overflow:hidden; }
.fl-usvg-dot { width:8px; height:8px; border-radius:50%; background:#8a8a8a; flex:none; }
.fl-usvg-dot.live { background:#7CFFB2; box-shadow:0 0 6px #7CFFB2; animation: fl-usvg-pulse 1s infinite; }
.fl-usvg-dot.done { background:#7CFFB2; }
.fl-usvg-dot.error { background:#ff6b6b; }
@keyframes fl-usvg-pulse { 50% { opacity:.35; } }
.fl-usvg-stats { margin-left:auto; opacity:.85; font-variant-numeric: tabular-nums; }
.fl-usvg-body { flex:1; display:flex; gap:6px; min-height:0; }
.fl-usvg-view { flex:1; position:relative; border-radius:6px; overflow:hidden; min-width:0;
  background-color:#fff; background-image: linear-gradient(45deg,#e6e6e6 25%,transparent 25%),linear-gradient(-45deg,#e6e6e6 25%,transparent 25%),
  linear-gradient(45deg,transparent 75%,#e6e6e6 75%),linear-gradient(-45deg,transparent 75%,#e6e6e6 75%);
  background-size:16px 16px; background-position:0 0,0 8px,8px -8px,-8px 0; }
.fl-usvg-view img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; }
.fl-usvg-empty { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; color:#777; font-size:12px; }
.fl-usvg-code { flex:1; margin:0; padding:6px 8px; border-radius:6px; overflow:auto; min-width:0; background:#0d0b14;
  color:#9fe7ef; font: 10px/1.35 ui-monospace, SFMono-Regular, Consolas, monospace; white-space:pre-wrap; word-break:break-all; }
.fl-usvg-code .cur { display:inline-block; width:6px; height:11px; background:#7CFFB2; vertical-align:text-bottom; animation: fl-usvg-pulse 1s infinite; }
`;

function injectCss() {
  if (document.getElementById("fl-usvg-css")) return;
  const style = document.createElement("style");
  style.id = "fl-usvg-css";
  style.textContent = CSS;
  document.head.appendChild(style);
}

function svgUrl(svg) {
  return "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
}

class LivePanel {
  constructor(node) {
    this.node = node;
    this.root = document.createElement("div");
    this.root.className = "fl-usvg";
    this.root.innerHTML = `
      <div class="fl-usvg-bar"><span class="fl-usvg-dot"></span><span class="fl-usvg-label">Live preview: queue to watch the SVG being written</span><span class="fl-usvg-stats"></span></div>
      <div class="fl-usvg-body">
        <div class="fl-usvg-view"><div class="fl-usvg-empty">SVG</div><img alt="" style="opacity:0"><img alt="" style="opacity:0"></div>
        <pre class="fl-usvg-code"></pre>
      </div>`;
    this.dot = this.root.querySelector(".fl-usvg-dot");
    this.label = this.root.querySelector(".fl-usvg-label");
    this.stats = this.root.querySelector(".fl-usvg-stats");
    this.empty = this.root.querySelector(".fl-usvg-empty");
    this.imgs = [...this.root.querySelectorAll(".fl-usvg-view img")];
    this.front = 0;
    this.pendingSvg = null;
    this.loading = false;
    this.code = this.root.querySelector(".fl-usvg-code");
    this.follow = true;
    this.code.addEventListener("scroll", () => {
      const c = this.code;
      this.follow = c.scrollTop + c.clientHeight >= c.scrollHeight - 24;
    });
    // Let the code pane scroll instead of zooming the canvas.
    this.code.addEventListener("wheel", (e) => {
      if (this.code.scrollHeight > this.code.clientHeight) e.stopPropagation();
    }, { passive: true });
    for (const img of this.imgs) {
      img.addEventListener("load", () => this.onImageLoad(img));
      img.addEventListener("error", () => this.onImageLoad(null));
    }
  }

  setSvg(svg) {
    if (!svg) return;
    this.pendingSvg = svg;
    if (!this.loading) this.loadNext();
  }

  loadNext() {
    if (!this.pendingSvg) return;
    const back = this.imgs[1 - this.front];
    this.loading = true;
    back.src = svgUrl(this.pendingSvg);
    this.pendingSvg = null;
  }

  onImageLoad(img) {
    this.loading = false;
    if (img) {
      // Swap buffers only once the new frame is decoded, so the drawing never flickers.
      img.style.opacity = "1";
      this.imgs[this.front].style.opacity = "0";
      this.front = this.imgs.indexOf(img);
      this.empty.style.display = "none";
    }
    this.loadNext();
  }

  setText(text, live) {
    this.code.textContent = text || "";
    if (live) {
      const cur = document.createElement("span");
      cur.className = "cur";
      this.code.appendChild(cur);
    }
    if (this.follow) this.code.scrollTop = this.code.scrollHeight;
  }

  status(state, label, stats) {
    this.dot.className = "fl-usvg-dot " + state;
    this.label.textContent = label;
    this.stats.textContent = stats || "";
  }

  update(d) {
    const item = d.batch > 1 ? ` (image ${d.index + 1}/${d.batch})` : "";
    if (d.stage === "start") {
      this.follow = true;
      this.setText("", true);
      this.status("live", `Encoding image${item}...`, "");
    } else if (d.stage === "stream") {
      this.setSvg(d.svg);
      this.setText(d.text, true);
      this.status("live", `Writing SVG${item}`, `${d.tokens.toLocaleString()} tokens · ${Math.round(d.tps)} tok/s`);
    } else if (d.stage === "done") {
      this.setSvg(d.svg);
      this.setText(d.svg || d.text, false);
      const note = d.complete === false ? " (token limit hit, closed off)" : "";
      this.status("done", `Done${item}${note}`, `${d.tokens.toLocaleString()} tokens · ${d.seconds.toFixed(1)} s · ${Math.round(d.tps)} tok/s`);
    }
  }

  error(message) {
    this.status("error", "Error: " + (message || "execution failed"), "");
  }
}

// Node ids are only final after a loaded workflow is configured, so resolve the node at event time.
function panelFor(id) {
  if (id == null) return null;
  const key = String(id);
  const graph = app.graph;
  let node = graph?.getNodeById?.(key) ?? graph?.getNodeById?.(Number(key));
  if (!node && key.includes(":")) {
    // Node inside a subgraph: "outer:inner".
    const parts = key.split(":");
    let g = graph;
    for (let i = 0; i < parts.length && g; i++) {
      const n = g.getNodeById?.(parts[i]) ?? g.getNodeById?.(Number(parts[i]));
      if (i === parts.length - 1) node = n;
      else g = n?.subgraph;
    }
  }
  if (node?.__flUsvgPanel) return node.__flUsvgPanel;
  // Fallback: any Vectorize node on the canvas when only one exists.
  const all = (graph?._nodes || []).filter((n) => n.__flUsvgPanel);
  return all.length === 1 ? all[0].__flUsvgPanel : null;
}

app.registerExtension({
  name: "FL-UnlimitedSVG.livePreview",
  nodeCreated(node) {
    if (node.comfyClass !== NODE_CLASS) return;
    injectCss();
    const panel = new LivePanel(node);
    node.addDOMWidget("fl_usvg_live", "fl-usvg-live", panel.root, {
      getMinHeight: () => MIN_HEIGHT,
      hideOnZoom: false,
      serialize: false,
    });
    node.__flUsvgPanel = panel;
    const fit = () => node.setSize([Math.max(node.size[0], 640), Math.max(node.size[1], node.computeSize()[1])]);
    fit();
    const onConfigure = node.onConfigure;
    node.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      fit();
      return r;
    };

    const onExecuted = node.onExecuted;
    node.onExecuted = function (message) {
      const r = onExecuted?.apply(this, arguments);
      const last = message?.fl_unlimited_svg?.[0];
      if (last) panel.update({ stage: "done", ...last });
      return r;
    };
  },
});

api.addEventListener(EVENT, (e) => panelFor(e.detail?.node)?.update(e.detail));
api.addEventListener("execution_error", (e) => panelFor(e.detail?.node_id)?.error(e.detail?.exception_message));
