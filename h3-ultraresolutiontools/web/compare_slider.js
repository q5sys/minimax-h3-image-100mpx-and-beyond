// Swipe view for the "Compare Before / After" node. Works in the classic node view.
//
// After a run the node shows the "before" picture with the "after" picture on top of it.
// Move the mouse across the picture: left of the line is before, right of the line is after.
//
// Functions
//   pictureUrl       address of one saved preview picture
//   addCompareView   builds the view and its mouse handling for one node

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_CLASS = "CompareBeforeAfter";

function pictureUrl(entry) {
  const query = "filename=" + encodeURIComponent(entry.filename) + "&type=" + encodeURIComponent(entry.type) +
    "&subfolder=" + encodeURIComponent(entry.subfolder || "") + "&rand=" + Math.random();
  return api.apiURL("/view?" + query);
}

function addCompareView(node) {
  const root = document.createElement("div");
  root.style.cssText = "position:relative;width:100%;height:100%;min-height:240px;background:#151515;overflow:hidden;" +
    "border-radius:6px;cursor:ew-resize;user-select:none;touch-action:none;";

  const before = document.createElement("img");
  const after = document.createElement("img");
  for (const picture of [before, after]) {
    picture.draggable = false;
    picture.style.cssText = "position:absolute;pointer-events:none;display:none;";
  }

  const line = document.createElement("div");
  line.style.cssText = "position:absolute;pointer-events:none;display:none;width:2px;margin-left:-1px;" +
    "background:#ffffff;box-shadow:0 0 3px rgba(0,0,0,0.9);";

  const beforeTag = document.createElement("div");
  const afterTag = document.createElement("div");
  for (const tag of [beforeTag, afterTag]) {
    tag.style.cssText = "position:absolute;top:6px;padding:2px 6px;font:12px sans-serif;color:#eee;" +
      "background:rgba(0,0,0,0.65);border-radius:3px;pointer-events:none;display:none;";
  }
  beforeTag.textContent = "before";
  beforeTag.style.left = "6px";
  afterTag.textContent = "after";
  afterTag.style.right = "6px";

  const label = document.createElement("div");
  label.style.cssText = "position:absolute;left:0;right:0;bottom:0;padding:3px 6px;font:12px sans-serif;" +
    "color:#eee;background:rgba(0,0,0,0.65);pointer-events:none;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;";

  root.append(before, after, line, beforeTag, afterTag, label);

  let ready = 0;         // how many of the two pictures have been decoded
  let position = 0.5;    // where the line sits, as a share of the picture width

  function redraw() {
    if (ready < 2) {
      for (const element of [before, after, line, beforeTag, afterTag]) element.style.display = "none";
      if (!before.getAttribute("src")) label.textContent = "Run the workflow to compare before and after here.";
      return;
    }
    if (root.clientWidth === 0 || root.clientHeight === 0) return;

    // Fit the picture into the view. Both pictures get the same place, the "after" one is scaled to match.
    const scale = Math.min(root.clientWidth / before.naturalWidth, root.clientHeight / before.naturalHeight);
    const width = before.naturalWidth * scale;
    const height = before.naturalHeight * scale;
    const left = (root.clientWidth - width) / 2;
    const top = (root.clientHeight - height) / 2;

    for (const picture of [before, after]) {
      picture.style.display = "block";
      picture.style.left = left + "px";
      picture.style.top = top + "px";
      picture.style.width = width + "px";
      picture.style.height = height + "px";
    }
    // Hide the left part of the "after" picture, so the "before" picture shows through there.
    after.style.clipPath = "inset(0px 0px 0px " + position * width + "px)";

    line.style.display = "block";
    line.style.left = left + position * width + "px";
    line.style.top = top + "px";
    line.style.height = height + "px";
    beforeTag.style.display = "block";
    afterTag.style.display = "block";

    label.textContent = "move the mouse across the picture  |  " + before.naturalWidth + " x " + before.naturalHeight +
      " px  |  zoom into the graph to see detail";
  }

  for (const picture of [before, after]) {
    picture.addEventListener("load", () => {
      ready += 1;
      redraw();
    });
    picture.addEventListener("error", () => {
      label.textContent = "Could not load the pictures for the comparison.";
    });
  }

  root.addEventListener("pointermove", (event) => {
    if (ready < 2) return;
    // Uses the on-screen rectangle, so it stays right when the graph is zoomed.
    const rect = root.getBoundingClientRect();
    const localX = (event.clientX - rect.left) / rect.width * root.clientWidth;
    const scale = Math.min(root.clientWidth / before.naturalWidth, root.clientHeight / before.naturalHeight);
    const width = before.naturalWidth * scale;
    const left = (root.clientWidth - width) / 2;
    position = Math.min(Math.max((localX - left) / width, 0), 1);
    redraw();
  });

  // Let the mouse wheel zoom the graph as usual while the pointer is over the view.
  root.addEventListener("wheel", (event) => {
    if (app.canvas && app.canvas.processMouseWheel) app.canvas.processMouseWheel(event);
  });

  const resizeWatcher = new ResizeObserver(redraw);
  resizeWatcher.observe(root);

  const previousOnExecuted = node.onExecuted;
  node.onExecuted = function (output) {
    if (previousOnExecuted) previousOnExecuted.apply(this, arguments);
    const beforeFiles = (output && output.before_images) || [];
    const afterFiles = (output && output.after_images) || [];
    if (beforeFiles.length === 0 || afterFiles.length === 0) return;
    ready = 0;
    label.textContent = "Loading the pictures ...";
    before.src = pictureUrl(beforeFiles[0]);
    after.src = pictureUrl(afterFiles[0]);
    redraw();
  };

  const previousOnRemoved = node.onRemoved;
  node.onRemoved = function () {
    resizeWatcher.disconnect();
    if (previousOnRemoved) return previousOnRemoved.apply(this, arguments);
  };

  node.addDOMWidget("compare_view", "region_compare_view", root, {
    serialize: false,
    hideOnZoom: false,
    getMinHeight: () => 240,
  });

  const size = node.size;
  node.setSize([Math.max(size[0], 520), Math.max(size[1], 560)]);
  redraw();
}

app.registerExtension({
  name: "RegionEdit.CompareSlider",
  nodeCreated(node) {
    if (node.comfyClass !== NODE_CLASS) return;
    addCompareView(node);
  },
});
