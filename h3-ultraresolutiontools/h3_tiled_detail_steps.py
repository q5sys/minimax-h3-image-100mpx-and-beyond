"""H3 Tiled Detail Steps: a ComfyUI model patch for MiniMax H3 Image at very large sizes.

Sampling steps whose sigma is at or below `tile_below_sigma` are evaluated on overlapping
tiles of the latent instead of on the whole canvas. Each tile goes through the model as an
image of its own, so the transformer works at its native token spacing. The tile predictions
are blended back into ONE latent before the sampler takes its step, so every step still
updates a single shared canvas and tiles cannot drift apart.

Steps above the threshold run on the full canvas as usual; that is where layout is decided.

Install: copy this file into ComfyUI/custom_nodes/ and restart ComfyUI.
Use:     Load Diffusion Model -> H3 Tiled Detail Steps -> (guider and scheduler as before).

The tile grid is worked out from whatever latent size arrives, so the node works at any canvas
size and aspect ratio. Canvases at or below `active_above_mp` megapixels pass straight through,
so the node can stay in a workflow permanently.

With the H3 Image six-step schedule (sigmas 1.0, 0.968, 0.888, 0.750, 0.534, 0.233, 0):
    tile_below_sigma 0.30 -> only the last step is tiled
    tile_below_sigma 0.60 -> the last two steps are tiled (default)
    tile_below_sigma 0.80 -> the last three steps are tiled

Reference pictures (MiniMax H3 Image Conditioning with images connected):
    The full-canvas steps always see every reference picture, exactly as without this node.
    `tile_references` decides what a TILE sees:
        off              the tile sees the pictures only through the text encoder
        whole picture    every tile gets every whole reference picture
        matching region  each tile gets the part of each reference that lies over it, placed at
                         the same position it had in the full-canvas steps

This file also holds a second, unrelated node: "Prompt (random choices)", a prompt box in which
ComfyUI's {red|blue|green} syntax works. See H3PromptText at the end of the file.
"""

import logging
import math

import torch

import comfy.ldm.minimax.model as h3_model

LATENT_PX = 16      # H3 VAE: one latent cell is 16x16 pixels
POSITION_SPAN = 32.0  # H3 lays every picture onto a map of 32 x 32 units of area
TILE_REFERENCE_MODES = ["off", "whole picture", "matching region"]


def tile_starts(length, tile, min_overlap):
    """Start offsets (in latent cells, always even) of tiles covering `length`, and the tile length."""
    if length <= tile:
        return [0], length
    count = max(2, math.ceil((length - min_overlap) / (tile - min_overlap)))
    span = length - tile
    starts = [int(round(i * span / (count - 1) / 2.0)) * 2 for i in range(count)]
    starts[-1] = span
    return starts, tile


def axis_weights(starts, size, device, dtype):
    """One 1-D blend weight per tile: 1 in the middle, a linear ramp across each overlap."""
    weights = []
    for i, start in enumerate(starts):
        w = torch.ones(size, device=device, dtype=dtype)
        if i > 0:
            overlap = starts[i - 1] + size - start
            if overlap > 0:
                ramp = (torch.arange(overlap, device=device, dtype=dtype) + 1.0) / (overlap + 1.0)
                w[:overlap] *= ramp
        if i < len(starts) - 1:
            overlap = start + size - starts[i + 1]
            if overlap > 0:
                ramp = (torch.arange(overlap, device=device, dtype=dtype) + 1.0) / (overlap + 1.0)
                w[size - overlap:] *= torch.flip(ramp, dims=[0])
        weights.append(w)
    return weights


def even_up(n):
    """The model pads a latent side to an even number of cells (its patches are 2 x 2 cells)."""
    return (n + 1) // 2 * 2


def axis_position(cell, side, sqrt_area):
    """Position of latent cell `cell` on the model's map, along a side of `side` cells.

    Same formula as ComfyUI's _axis_from_sqrt_area: a picture is centred on the map and its
    two sides share out 32 x 32 units of area. `cell` may be a number or a tensor.
    """
    ratio = side / sqrt_area
    return (cell / side * ratio + (1.0 - ratio) / 2.0) * POSITION_SPAN


def axis_cell(position, side, sqrt_area):
    """Inverse of axis_position: which latent cell sits at `position`."""
    ratio = side / sqrt_area
    return (position / POSITION_SPAN - (1.0 - ratio) / 2.0) * side / ratio


def matching_region(ref, canvas_h, canvas_w, y0, x0, tile_h, tile_w):
    """The part of one reference picture that lies over a tile.

    In a full-canvas step the reference and the canvas are laid on the same map, so a canvas
    token and a reference token "match" when they have the same map position. This returns the
    reference cells whose positions fall inside the tile, and the positions those cells get on
    the tile's own map (the tile is run as an image of its own, so its map is a zoomed-in view).

    Returns None when the reference does not reach this tile, otherwise
    (cropped reference, row positions, column positions).
    """
    ref_h = ref["latent_h"]
    ref_w = ref["latent_w"]
    canvas_area = math.sqrt(canvas_h * canvas_w)
    ref_area = math.sqrt(ref_h * ref_w)
    tile_area = math.sqrt(tile_h * tile_w)
    zoom = canvas_area / tile_area
    eps = 1e-6

    # the tile's edges on the canvas map
    top = axis_position(y0, canvas_h, canvas_area)
    bottom = axis_position(y0 + tile_h, canvas_h, canvas_area)
    left = axis_position(x0, canvas_w, canvas_area)
    right = axis_position(x0 + tile_w, canvas_w, canvas_area)

    # reference cells between those edges, widened to whole 2 x 2 patches
    r0 = max(0, math.floor((axis_cell(top, ref_h, ref_area) + eps) / 2.0) * 2)
    r1 = min(ref_h, math.ceil((axis_cell(bottom, ref_h, ref_area) - eps) / 2.0) * 2)
    c0 = max(0, math.floor((axis_cell(left, ref_w, ref_area) + eps) / 2.0) * 2)
    c1 = min(ref_w, math.ceil((axis_cell(right, ref_w, ref_area) - eps) / 2.0) * 2)
    if r1 <= r0 or c1 <= c0:
        return None

    cropped = dict(ref)
    cropped["latent"] = ref["latent"][..., r0:r1, c0:c1]
    cropped["latent_h"] = r1 - r0
    cropped["latent_w"] = c1 - c0

    # where each kept reference token sits on the tile's own map
    rows = torch.arange(r0, r1, 2, dtype=torch.float64)
    cols = torch.arange(c0, c1, 2, dtype=torch.float64)
    tile_top = axis_position(0.0, tile_h, tile_area)
    tile_left = axis_position(0.0, tile_w, tile_area)
    row_positions = tile_top + (axis_position(rows, ref_h, ref_area) - top) * zoom
    col_positions = tile_left + (axis_position(cols, ref_w, ref_area) - left) * zoom
    return cropped, row_positions, col_positions


def tile_payload(payload, mode, text_len, latent_t, canvas_h, canvas_w, y0, x0, tile_h, tile_w):
    """The model's H3 payload for one tile: positions rebuilt for the tile, references per `mode`."""
    out = dict(payload)
    out["layout"] = None        # the cached layout was built for the full canvas; None makes the model rebuild it

    refs = payload.get("refs")
    if not refs or mode == "whole picture":
        return out
    if any(ref.get("kind") != "image" for ref in refs):
        return out              # only still-picture references are handled here

    if mode == "matching region":
        kept = []
        for index, ref in enumerate(refs):
            region = matching_region(ref, canvas_h, canvas_w, y0, x0, tile_h, tile_w)
            if region is not None:
                kept.append((index, region))
        if kept:
            tile_refs = [region[0] for index, region in kept]
            layout = h3_model.PackedLayout(text_len, latent_t, tile_h, tile_w, 0, refs=tile_refs)
            ref_segments = [(a, b) for a, b, kind in layout.segments if kind == "ref_img"]
            for (a, b), (index, region) in zip(ref_segments, kept):
                grid_h, grid_w = torch.meshgrid(region[1], region[2], indexing="ij")
                layout.position_ids[a:b, 0] = float(text_len + index)   # same slot on the time axis as in the full canvas
                layout.position_ids[a:b, 1] = grid_h.reshape(-1)
                layout.position_ids[a:b, 2] = grid_w.reshape(-1)
            a, b, kind = layout.segments[-1]                            # the tile itself is the last segment
            layout.position_ids[a:b, 0] = float(text_len + len(refs))
            out["refs"] = tile_refs
            out["cond_video_latents"] = [ref["latent"] for ref in tile_refs]
            out["layout"] = layout
            return out

    # "off", or no reference reaches this tile
    out["refs"] = None
    out["cond_video_latents"] = []
    return out


def tile_conds(c, mode, latent_t, full_h, full_w, y0, y1, x0, x1):
    """Per-tile copy of the model kwargs."""
    out = {}
    for key, value in c.items():
        # crop any conditioning tensor that has the canvas's spatial size (masks, concat latents)
        if torch.is_tensor(value) and value.ndim >= 2 and value.shape[-2] == full_h and value.shape[-1] == full_w:
            value = value[..., y0:y1, x0:x1]
        out[key] = value
    payload = out.get("minimax_payload")
    if isinstance(payload, dict):
        text = out.get("c_crossattn")
        text_len = text.shape[1] if torch.is_tensor(text) else 0
        out["minimax_payload"] = tile_payload(payload, mode, text_len, latent_t, even_up(full_h), even_up(full_w),
                                              y0, x0, even_up(y1 - y0), even_up(x1 - x0))
    return out


class H3TiledDetailSteps:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "tile_below_sigma": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.01,
                                               "tooltip": "Steps starting at or below this sigma run tile by tile. 0.30 = last step, 0.60 = last two, 0.80 = last three (six-step H3 Image schedule). 0 disables tiling."}),
                "tile_size": ("INT", {"default": 4096, "min": 1024, "max": 8192, "step": 32,
                                      "tooltip": "Tile edge in pixels. 4096 is the model's 16 MP sweet spot."}),
                "min_overlap": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 32,
                                        "tooltip": "Minimum overlap between neighbouring tiles in pixels. Tiles are spread evenly, so the real overlap is at least this."}),
            },
            "optional": {
                "active_above_mp": ("FLOAT", {"default": 24.0, "min": 0.0, "max": 1000.0, "step": 0.5,
                                              "tooltip": "Canvases at or below this many megapixels run normally, with no tiling. The model's own range ends at about 20 MP, so the node can stay in the workflow at every size."}),
                "tile_references": (TILE_REFERENCE_MODES, {"default": "off",
                                                           "tooltip": "What a tile sees of the reference pictures. The full-canvas steps always see them whole. off: tiles see them only through the text encoder. whole picture: every tile gets every whole reference (a person, object or style to carry over). matching region: each tile gets the part of the reference that lies over it (an edit that keeps the picture's composition)."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model/patch/minimax"
    DESCRIPTION = "Runs the late, low-noise sampling steps of MiniMax H3 Image on overlapping tiles and blends them back into one latent each step."

    def patch(self, model, tile_below_sigma, tile_size, min_overlap, active_above_mp=24.0, tile_references="off"):
        tile = max(2, (tile_size // LATENT_PX) // 2 * 2)
        overlap = max(2, min(min_overlap // LATENT_PX, tile // 2) // 2 * 2)
        threshold = float(tile_below_sigma)
        min_cells = float(active_above_mp) * 1e6 / (LATENT_PX * LATENT_PX)
        mode = tile_references

        def wrapper(apply_model, args):
            x, t, c = args["input"], args["timestep"], args["c"]
            sigma = float(t.flatten()[0])
            full_h, full_w = x.shape[-2], x.shape[-1]
            if sigma > threshold or full_h * full_w <= min_cells or (full_h <= tile and full_w <= tile):
                return apply_model(x, t, **c)

            latent_t = x.shape[2] if x.ndim == 5 else 1
            ys, th = tile_starts(full_h, tile, overlap)
            xs, tw = tile_starts(full_w, tile, overlap)
            logging.info("H3 tiled step at sigma %.3f: %d x %d tiles of %d x %d px, tile references: %s",
                         sigma, len(xs), len(ys), tw * LATENT_PX, th * LATENT_PX, mode)

            out = None
            total = None
            wy = wx = None
            for iy, y0 in enumerate(ys):
                for ix, x0 in enumerate(xs):
                    y1, x1 = y0 + th, x0 + tw
                    pred = apply_model(x[..., y0:y1, x0:x1], t, **tile_conds(c, mode, latent_t, full_h, full_w, y0, y1, x0, x1))
                    if out is None:
                        out = torch.zeros(tuple(x.shape), device=pred.device, dtype=pred.dtype)
                        total = torch.zeros((full_h, full_w), device=pred.device, dtype=pred.dtype)
                        wy = axis_weights(ys, th, pred.device, pred.dtype)
                        wx = axis_weights(xs, tw, pred.device, pred.dtype)
                    weight = wy[iy][:, None] * wx[ix][None, :]
                    out[..., y0:y1, x0:x1] += pred * weight
                    total[y0:y1, x0:x1] += weight
                    del pred
            return out / total

        patched = model.clone()
        patched.set_model_unet_function_wrapper(wrapper)
        return (patched,)


class H3PromptText:
    """A prompt box that supports ComfyUI's {red|blue|green} random choices.

    ComfyUI's browser side picks one option each time you queue, but only for text boxes that
    are flagged for it. The stock "Text (Multiline)" node is not flagged; this one is.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "dynamicPrompts": True,
                                    "tooltip": "Prompt text. {red|blue|green} picks one option at random each time you queue."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    CATEGORY = "utils/text"
    DESCRIPTION = "A multiline prompt box with ComfyUI's {a|b|c} random choices switched on."

    def run(self, text):
        return (text,)


NODE_CLASS_MAPPINGS = {"H3TiledDetailSteps": H3TiledDetailSteps, "H3PromptText": H3PromptText}
NODE_DISPLAY_NAME_MAPPINGS = {"H3TiledDetailSteps": "H3 Tiled Detail Steps", "H3PromptText": "Prompt (random choices)"}
