"""H3 ultra resolution tools: one ComfyUI node bundle for very large MiniMax H3 pictures.

Node files in this folder
  h3_tiled_detail_steps.py   H3 Tiled Detail Steps     runs the late sampling steps on tiles, for renders above 24 MP
                             Prompt (random choices)   a prompt box where {red|blue|green} works
  h3_x2_vae.py               Load H3 X2 VAE            loads the X2 Detail video VAE
                             H3 X2 VAE Decode          decodes an H3 video latent at twice the size
  region_edit.py             Crop Region For Edit      cuts a box out of a large picture for an edit model
                             Keep Unchanged Pixels     puts back every pixel the edit did not really change
                             Stitch Edited Region      pastes the edited box back
                             Compare Before / After    swipe view of two pictures, works in the classic node view

Browser scripts in web/ (loaded when the ComfyUI page loads)
  region_box.js              the picture preview in Crop Region For Edit, where the box is drawn
  compare_slider.js          the swipe view in Compare Before / After

Install
  1. Move the older separate copies out of ComfyUI/custom_nodes/ if they are there:
     the folder comfyui_region_edit and the files h3_tiled_detail_steps.py and h3_x2_vae.py.
  2. Copy the folder h3-ultraresolutiontools into ComfyUI/custom_nodes/.
  3. Restart ComfyUI, then reload the ComfyUI page in the browser.

Every node keeps the name it had as a separate file, so existing workflows load unchanged.

Each node file is loaded on its own: if one fails to load, the error is printed to the ComfyUI
console and the nodes from the other files still work.
"""

import importlib
import logging
import os

NODE_FILES = ["h3_tiled_detail_steps", "h3_x2_vae", "region_edit"]
OLDER_COPIES = ["comfyui_region_edit", "h3_tiled_detail_steps.py", "h3_x2_vae.py"]

WEB_DIRECTORY = "./web"
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for name in NODE_FILES:
    try:
        module = importlib.import_module("." + name, __name__)
    except Exception:
        logging.exception("h3-ultraresolutiontools: could not load %s.py, its nodes will be missing", name)
        continue
    NODE_CLASS_MAPPINGS.update(module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(module.NODE_DISPLAY_NAME_MAPPINGS)

# An older separate copy next to this folder would register the same nodes a second time.
custom_nodes_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for name in OLDER_COPIES:
    if os.path.exists(os.path.join(custom_nodes_folder, name)):
        logging.warning("h3-ultraresolutiontools: an older copy, %s, is still in custom_nodes. "
                        "Move it out of custom_nodes, this bundle replaces it.", name)
