// Draw-a-box preview for the "Crop Region For Edit" node.
//
// Shows the picture connected to the node's image input (from a Load Image node) and lets you
// drag a box on it with the mouse. The box is written to the node's x, y, width and height.
//
// Two boxes are shown:
//   solid blue    the edit area, exactly as you drew it. Only this part of the picture may change.
//   dashed white  the piece the model looks at: the edit area grown to at least min_side pixels
//                 per side and to a multiple of 32.
//
// Functions
//   sourceImageUrl   address of the picture on the node's image input
//   snapAxis         same rule as snap_axis in region_edit.py: fit one side of the model's piece to the grid
//   readNumber       value of one of the node's number fields
//   writeNumber      set one of the node's number fields
//   snapToBorder     extend a box to the picture's edge where it ends very close to it
//   editArea         the box as drawn, kept inside the picture (same rule as the crop node)
//   modelPiece       the piece of the picture the node will cut out for the model
//   placeBox         put one of the two boxes on the preview
//   addBoxPreview    builds the preview and its mouse handling for one node

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_CLASS = "CropRegionForEdit";
const DEFAULT_MIN_SIDE = 256;   // used when the node has no min_side field (older version of the node)
const BORDER_SNAP = 32;         // same as BORDER_SNAP in region_edit.py, in picture pixels
const SCREEN_SNAP = 8;          // a drawn box that ends this close to the picture's edge on screen is extended to the edge

function sourceImageUrl(node) {
  const input = (node.inputs || []).find((entry) => entry.name === "image");
  if (!input || input.link == null || !node.graph) return null;

  const link = node.graph.getLink ? node.graph.getLink(input.link) : node.graph.links[input.link];
  if (!link) return null;

  const source = node.graph.getNodeById(link.origin_id);
  if (!source || !source.widgets) return null;

  const widget = source.widgets.find((entry) => entry.name === "image" && typeof entry.value === "string");
  if (!widget || !widget.value) return null;

  let filename = widget.value;
  let subfolder = "";
  const slash = filename.lastIndexOf("/");
  if (slash >= 0 && !filename.startsWith("blake3:")) {
    subfolder = filename.slice(0, slash);
    filename = filename.slice(slash + 1);
  }
  const query = "filename=" + encodeURIComponent(filename) + "&type=input&subfolder=" + encodeURIComponent(subfolder);
  return api.apiURL("/view?" + query);
}

function snapAxis(start, length, limit, multiple, minSide) {
  const largest = Math.floor(limit / multiple) * multiple;
  const smallest = Math.ceil(minSide / multiple) * multiple;
  if (largest < smallest) return null;

  start = Math.min(Math.max(start, 0), limit - 1);
  length = Math.min(Math.max(length, 1), limit - start);

  let wanted = Math.ceil(length / multiple) * multiple;
  wanted = Math.min(Math.max(wanted, smallest), largest);

  start = start - Math.floor((wanted - length) / 2);
  start = Math.min(Math.max(start, 0), limit - wanted);
  return [start, wanted];
}

function readNumber(node, name, fallback) {
  const widget = (node.widgets || []).find((entry) => entry.name === name);
  const value = widget ? Number(widget.value) : NaN;
  return Number.isFinite(value) ? value : fallback;
}

function writeNumber(node, name, value) {
  const widget = (node.widgets || []).find((entry) => entry.name === name);
  if (!widget || widget.value === value) return;
  widget.value = value;
  if (widget.callback) widget.callback(value);
}

// Extend a box to the picture's edge on every side where it ends within `distance` pixels of that edge.
function snapToBorder(area, imageWidth, imageHeight, distance) {
  let { x, y, width, height } = area;
  if (x < distance) {
    width = width + x;
    x = 0;
  }
  if (imageWidth - (x + width) < distance) width = imageWidth - x;
  if (y < distance) {
    height = height + y;
    y = 0;
  }
  if (imageHeight - (y + height) < distance) height = imageHeight - y;
  return { x, y, width, height };
}

function editArea(node, imageWidth, imageHeight) {
  const x = Math.min(Math.max(Math.round(readNumber(node, "x", 0)), 0), imageWidth - 1);
  const y = Math.min(Math.max(Math.round(readNumber(node, "y", 0)), 0), imageHeight - 1);
  const width = Math.min(Math.max(Math.round(readNumber(node, "width", 1024)), 1), imageWidth - x);
  const height = Math.min(Math.max(Math.round(readNumber(node, "height", 1024)), 1), imageHeight - y);
  return snapToBorder({ x, y, width, height }, imageWidth, imageHeight, BORDER_SNAP);
}

function modelPiece(node, area, imageWidth, imageHeight) {
  const multiple = Math.max(1, Math.round(readNumber(node, "multiple", 32)));
  const minSide = Math.round(readNumber(node, "min_side", DEFAULT_MIN_SIDE));
  const across = snapAxis(area.x, area.width, imageWidth, multiple, minSide);
  const down = snapAxis(area.y, area.height, imageHeight, multiple, minSide);
  if (!across || !down) return null;
  return { x: across[0], y: down[0], width: across[1], height: down[1] };
}

function placeBox(element, shown, place) {
  element.style.display = "block";
  element.style.left = place.left + shown.x * place.scale + "px";
  element.style.top = place.top + shown.y * place.scale + "px";
  element.style.width = Math.max(shown.width * place.scale, 2) + "px";
  element.style.height = Math.max(shown.height * place.scale, 2) + "px";
}

function addBoxPreview(node) {
  const root = document.createElement("div");
  root.style.cssText = "position:relative;width:100%;height:100%;min-height:240px;background:#151515;overflow:hidden;" +
    "border-radius:6px;cursor:crosshair;user-select:none;touch-action:none;";

  const picture = document.createElement("img");
  picture.draggable = false;
  picture.style.cssText = "position:absolute;pointer-events:none;display:none;";

  // the piece the model looks at: dashed outline, everything outside it is darkened
  const pieceBox = document.createElement("div");
  pieceBox.style.cssText = "position:absolute;pointer-events:none;display:none;box-sizing:border-box;" +
    "border:1px dashed rgba(255,255,255,0.85);box-shadow:0 0 0 4000px rgba(0,0,0,0.5);";

  // the edit area: solid blue
  const box = document.createElement("div");
  box.style.cssText = "position:absolute;pointer-events:none;display:none;box-sizing:border-box;border:2px solid #39c5ff;";

  const label = document.createElement("div");
  label.style.cssText = "position:absolute;left:0;right:0;bottom:0;padding:3px 6px;font:12px sans-serif;" +
    "color:#eee;background:rgba(0,0,0,0.65);pointer-events:none;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;";

  root.append(picture, pieceBox, box, label);

  let currentUrl = null;   // address of the picture being shown
  let loaded = false;      // true once the picture has been decoded
  let drag = null;         // {startX, startY, endX, endY} in picture pixels while the mouse is down
  let lastState = "";      // to redraw only when something changed

  // Where the picture sits inside the preview: scale and offset, in the preview's own pixels.
  function placement() {
    const scale = Math.min(root.clientWidth / picture.naturalWidth, root.clientHeight / picture.naturalHeight);
    const left = (root.clientWidth - picture.naturalWidth * scale) / 2;
    const top = (root.clientHeight - picture.naturalHeight * scale) / 2;
    return { scale, left, top };
  }

  // Mouse position in picture pixels. Uses the on-screen rectangle, so it stays right when the graph is zoomed.
  function picturePoint(event) {
    const rect = root.getBoundingClientRect();
    const localX = (event.clientX - rect.left) / rect.width * root.clientWidth;
    const localY = (event.clientY - rect.top) / rect.height * root.clientHeight;
    const place = placement();
    const x = Math.min(Math.max((localX - place.left) / place.scale, 0), picture.naturalWidth);
    const y = Math.min(Math.max((localY - place.top) / place.scale, 0), picture.naturalHeight);
    return [x, y];
  }

  // The box being dragged, as whole picture pixels. A side that ends within a few screen pixels of the
  // picture's edge is extended to the edge: on a 100 megapixel picture one screen pixel is many picture pixels.
  function draggedArea() {
    const x = Math.min(Math.round(Math.min(drag.startX, drag.endX)), picture.naturalWidth - 1);
    const y = Math.min(Math.round(Math.min(drag.startY, drag.endY)), picture.naturalHeight - 1);
    const width = Math.min(Math.max(1, Math.round(Math.abs(drag.endX - drag.startX))), picture.naturalWidth - x);
    const height = Math.min(Math.max(1, Math.round(Math.abs(drag.endY - drag.startY))), picture.naturalHeight - y);
    const distance = Math.max(BORDER_SNAP, SCREEN_SNAP / placement().scale);
    return snapToBorder({ x, y, width, height }, picture.naturalWidth, picture.naturalHeight, distance);
  }

  function redraw() {
    if (!currentUrl) {
      picture.style.display = "none";
      box.style.display = "none";
      pieceBox.style.display = "none";
      label.textContent = "Connect a Load Image node to the image input to draw the edit area here.";
      return;
    }
    if (!loaded) {
      box.style.display = "none";
      pieceBox.style.display = "none";
      label.textContent = "Loading the picture ...";
      return;
    }
    if (root.clientWidth === 0 || root.clientHeight === 0) return;

    const place = placement();
    picture.style.display = "block";
    picture.style.left = place.left + "px";
    picture.style.top = place.top + "px";
    picture.style.width = picture.naturalWidth * place.scale + "px";
    picture.style.height = picture.naturalHeight * place.scale + "px";

    const area = drag ? draggedArea() : editArea(node, picture.naturalWidth, picture.naturalHeight);
    const piece = modelPiece(node, area, picture.naturalWidth, picture.naturalHeight);
    if (!piece) {
      box.style.display = "none";
      pieceBox.style.display = "none";
      label.textContent = "The picture is smaller than min_side (" + Math.round(readNumber(node, "min_side", DEFAULT_MIN_SIDE)) + " pixels) on one side.";
      return;
    }

    placeBox(pieceBox, piece, place);
    placeBox(box, area, place);

    const megapixels = (piece.width * piece.height / 1000000).toFixed(1);
    label.textContent = "edit area " + area.width + " x " + area.height + " at " + area.x + ", " + area.y +
      "  |  model sees " + piece.width + " x " + piece.height + " (" + megapixels + " MP)" +
      "  |  picture " + picture.naturalWidth + " x " + picture.naturalHeight + "  |  drag to draw the edit area";
  }

  picture.addEventListener("load", () => {
    loaded = true;
    lastState = "";
    redraw();
  });
  picture.addEventListener("error", () => {
    loaded = false;
    box.style.display = "none";
    pieceBox.style.display = "none";
    picture.style.display = "none";
    label.textContent = "Could not load the picture for the preview.";
  });

  root.addEventListener("pointerdown", (event) => {
    if (!loaded || event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    root.setPointerCapture(event.pointerId);
    const point = picturePoint(event);
    drag = { startX: point[0], startY: point[1], endX: point[0], endY: point[1] };
    redraw();
  });

  root.addEventListener("pointermove", (event) => {
    if (!drag) return;
    event.stopPropagation();
    const point = picturePoint(event);
    drag.endX = point[0];
    drag.endY = point[1];
    redraw();
  });

  function finishDrag(event) {
    if (!drag) return;
    event.stopPropagation();
    if (root.hasPointerCapture(event.pointerId)) root.releasePointerCapture(event.pointerId);

    const place = placement();
    const area = draggedArea();
    const movedFarEnough = Math.abs(drag.endX - drag.startX) * place.scale >= 4 && Math.abs(drag.endY - drag.startY) * place.scale >= 4;
    drag = null;

    // A plain click (less than 4 screen pixels of movement) keeps the old box.
    if (movedFarEnough) {
      writeNumber(node, "x", area.x);
      writeNumber(node, "y", area.y);
      writeNumber(node, "width", area.width);
      writeNumber(node, "height", area.height);
      if (node.graph) node.graph.setDirtyCanvas(true, true);
    }
    lastState = "";
    redraw();
  }
  root.addEventListener("pointerup", finishDrag);
  root.addEventListener("pointercancel", finishDrag);

  // Let the mouse wheel zoom the graph as usual while the pointer is over the preview.
  root.addEventListener("wheel", (event) => {
    if (app.canvas && app.canvas.processMouseWheel) app.canvas.processMouseWheel(event);
  });

  // Twice a second: follow a changed picture, typed numbers and a resized node.
  const timer = setInterval(() => {
    const url = sourceImageUrl(node);
    if (url !== currentUrl) {
      currentUrl = url;
      loaded = false;
      lastState = "";
      if (url) picture.src = url;
      else picture.removeAttribute("src");
    }
    const state = [currentUrl, loaded, root.clientWidth, root.clientHeight, readNumber(node, "x", 0), readNumber(node, "y", 0),
      readNumber(node, "width", 0), readNumber(node, "height", 0), readNumber(node, "multiple", 32),
      readNumber(node, "min_side", DEFAULT_MIN_SIDE)].join("|");
    if (state !== lastState && !drag) {
      lastState = state;
      redraw();
    }
  }, 500);

  const previousOnRemoved = node.onRemoved;
  node.onRemoved = function () {
    clearInterval(timer);
    if (previousOnRemoved) return previousOnRemoved.apply(this, arguments);
  };

  node.addDOMWidget("box_preview", "region_box_preview", root, {
    serialize: false,
    hideOnZoom: false,
    getMinHeight: () => 240,
  });

  const size = node.size;
  node.setSize([Math.max(size[0], 520), Math.max(size[1], 640)]);
  redraw();
}

app.registerExtension({
  name: "RegionEdit.BoxPreview",
  nodeCreated(node) {
    if (node.comfyClass !== NODE_CLASS) return;
    addBoxPreview(node);
  },
});
