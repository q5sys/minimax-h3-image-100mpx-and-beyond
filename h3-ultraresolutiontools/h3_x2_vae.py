"""
H3 X2 VAE nodes for ComfyUI (single file, no extra dependencies).

What this is for
    The community "MiniMax H3 X2 Detail" VAE (MiniMax-H3-X2-Detail-v1.safetensors) is the MiniMax H3
    video VAE with a different last layer: for every pixel of the normal decode it outputs 12 values
    instead of 3. Those 12 values are a 2 x 2 block of RGB pixels, so the decoded video comes out
    twice as wide and twice as tall. ComfyUI's stock "VAE Decode" node does not know about this
    packing and cannot decode with that file.

Nodes
    Load H3 X2 VAE      Loads the X2 VAE file from models/vae.
    H3 X2 VAE Decode    Decodes an H3 video latent with it and returns frames at 2x the latent's
                        normal width and height.

Install
    Copy this file into ComfyUI/custom_nodes/ and restart ComfyUI.

Use
    Load H3 X2 VAE -> vae input of H3 X2 VAE Decode
    sampler output -> samples input of H3 X2 VAE Decode
    Keep the ordinary H3 video VAE on the "MiniMax H3 Image to Video" node and on any stock
    VAE Decode node. The X2 VAE is only for this decode node.

How it works
    The decode runs through ComfyUI's own H3 VAE code, so its 256 px tiles, tile blending and
    temporal chunks are unchanged. Blending happens on the packed 12-channel frames. Each finished
    chunk is then unpacked (pixel shuffle) before the usual colour de-normalisation, and written
    into the output. This is the same order WanGP uses for its "MiniMax H3 VAE" upsampler.

Written against ComfyUI commit 74eb0c4b8 (v0.45.0 + 6 commits).
"""

import contextlib
import functools
import logging
import math
import threading

import torch
import torch.nn.functional as F

import comfy.ldm.minimax.vae as h3_vae
import comfy.memory_management
import comfy.model_management as model_management
import comfy.sd
import comfy.utils
import folder_paths

RGB_CHANNELS = 3
H3_PATCH = 16     # one latent cell covers 16 x 16 pixels in the normal decode
H3_PATCH_T = 4    # and 4 frames
HEAD_KEY = "decoder.proj_out.weight"

_build_lock = threading.Lock()


def packed_layout(rows, patch_volume):
    """(packed channels, upscale factor) for a decoder whose last layer has `rows` outputs per token."""
    if rows % patch_volume != 0:
        raise ValueError(f"The decoder's last layer has {rows} outputs, which is not a multiple of {patch_volume}.")
    packed = rows // patch_volume
    if packed % RGB_CHANNELS != 0:
        raise ValueError(f"The decoder outputs {packed} channels, which is not a multiple of {RGB_CHANNELS}.")
    scale = math.isqrt(packed // RGB_CHANNELS)
    if scale * scale * RGB_CHANNELS != packed:
        raise ValueError(f"The decoder outputs {packed} channels, which is not RGB packed in square blocks.")
    return packed, scale


def decoder_layout(decoder):
    """Read the packing from the weights actually loaded, not from the module's declared size."""
    weight = getattr(getattr(decoder, "proj_out", None), "weight", None)
    if weight is None:
        raise ValueError("This VAE has no loaded decoder output layer, so it cannot be decoded here.")
    patch_volume = int(decoder.patch_size_t) * int(decoder.patch_size) ** 2
    return packed_layout(int(weight.shape[0]), patch_volume)


def pause_malloc_graph():
    """ComfyUI wraps big allocations around its VAE decode in this context. Older versions do not have it."""
    prefetch = getattr(comfy, "model_prefetch", None)
    if prefetch is None:
        try:
            import comfy.model_prefetch as prefetch
        except ImportError:
            return contextlib.nullcontext()
    pause = getattr(prefetch, "pause_malloc_graph", None)
    if pause is None:
        return contextlib.nullcontext()
    return pause()


def device_context(device):
    context = getattr(model_management, "cuda_device_context", None)
    if context is None:
        return contextlib.nullcontext()
    return context(device)


def build_x2_vae(vae_path, metadata=None, device=None):
    """Load the X2 VAE file into a ComfyUI VAE object."""
    if metadata is None:
        sd, metadata = comfy.utils.load_torch_file(vae_path, return_metadata=True)
    else:
        sd = comfy.utils.load_torch_file(vae_path)

    if HEAD_KEY not in sd:
        raise ValueError("This file is not a MiniMax H3 video VAE with a decoder (no decoder.proj_out.weight in it).")
    packed, scale = packed_layout(int(sd[HEAD_KEY].shape[0]), H3_PATCH_T * H3_PATCH * H3_PATCH)

    if comfy.memory_management.aimdo_enabled:
        # Dynamic VRAM is on: ComfyUI takes each layer's size from the file, so the stock loading
        # path already accepts the wider last layer. This is exactly what the Load VAE node does.
        vae = comfy.sd.VAE(sd=sd, metadata=metadata, device=device)
    else:
        # Dynamic VRAM is off: layers are built at a fixed size first, and the stock size (3 channels)
        # would reject the file. Build the same VAE with the last layer at the size the file has.
        with _build_lock:
            original = h3_vae.MiniMaxH3VideoVAE
            h3_vae.MiniMaxH3VideoVAE = functools.partial(original, out_ch=packed)
            try:
                vae = comfy.sd.VAE(sd=sd, metadata=metadata, device=device)
            finally:
                h3_vae.MiniMaxH3VideoVAE = original

    vae.throw_exception_if_invalid()
    logging.info("H3 X2 VAE loaded: %d packed channels, %dx upscale in decode", packed, scale)
    return vae


def build_x2_vae_patcher(vae_path, metadata=None, device=None, disable_dynamic=False):
    """Reload hook with the same signature as comfy.sd.load_vae_patcher."""
    return build_x2_vae(vae_path, metadata, device).patcher


class H3X2VAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae_name": (folder_paths.get_filename_list("vae"), {
            "tooltip": "The X2 VAE file in models/vae, for example MiniMax-H3-X2-Detail-v1.safetensors."})}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load_vae"
    CATEGORY = "model/loaders"
    DESCRIPTION = ("Loads a MiniMax H3 X2 VAE (a video VAE whose decoder outputs frames at twice the width and height). "
                   "Connect it to H3 X2 VAE Decode. Works with dynamic VRAM on or off.")

    def load_vae(self, vae_name):
        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        vae = build_x2_vae(vae_path)
        vae.patcher.cached_patcher_init = (build_x2_vae_patcher, (vae_path, None, None))
        return (vae,)


class H3X2VAEDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT", {"tooltip": "The H3 latent from the sampler. A joint video+audio latent is fine; only the video is used."}),
            "vae": ("VAE", {"tooltip": "The X2 VAE, from Load H3 X2 VAE (or from Load VAE when dynamic VRAM is on)."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "model/latent/minimax"
    DESCRIPTION = ("Decodes a MiniMax H3 video latent with an X2 VAE. Frames come out at twice the width and height "
                   "of a normal decode. Tiling, tile blending and temporal chunks are ComfyUI's own H3 VAE code.")

    def decode(self, samples, vae):
        latent = samples["samples"]
        if getattr(latent, "is_nested", False):
            latent = latent.unbind()[0]
        if latent.ndim != 5:
            raise ValueError(f"H3 X2 VAE Decode needs an H3 video latent with 5 dimensions, got shape {tuple(latent.shape)}.")

        vae.throw_exception_if_invalid()
        inner = vae.first_stage_model
        decoder = getattr(inner, "decoder", None)
        if decoder is None or not hasattr(inner, "_finalize_pixels") or not hasattr(inner, "decode_output_shape"):
            raise ValueError("H3 X2 VAE Decode needs a MiniMax H3 video VAE. Connect the X2 video VAE, not the audio or image VAE.")

        packed, scale = decoder_layout(decoder)
        if scale == 1:
            raise ValueError("This is the ordinary H3 video VAE (3 output channels), not an X2 VAE. "
                             "Select MiniMax-H3-X2-Detail-v1.safetensors in the loader feeding this node, "
                             "or use the stock VAE Decode node for the ordinary VAE.")

        batch = latent.shape[0]
        declared_channels = decoder.out_channels
        stock_finalize = inner._finalize_pixels
        frames_done = 0
        progress = None

        def finalize_unpacked(part):
            # part: one finished, already blended chunk straight from the decoder,
            # [batch, packed, frames, height, width] -> [batch, 3, frames, height * scale, width * scale]
            nonlocal frames_done
            b, c, f, h, w = part.shape
            part = part.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)
            part = F.pixel_shuffle(part, scale)
            part = part.reshape(b, f, RGB_CHANNELS, h * scale, w * scale).permute(0, 2, 1, 3, 4)
            part = stock_finalize(part)
            frames_done += f
            if progress is not None:
                progress.update_absolute(min(frames_done, total_frames), total_frames)
            return part

        # The decoder object can declare 3 channels while holding the 12-channel layer (stock loading
        # with dynamic VRAM). Declare what the weights are for the duration of this decode.
        decoder.out_channels = packed
        inner._finalize_pixels = finalize_unpacked
        try:
            with device_context(vae.device):
                _, _, frames, height, width = inner.decode_output_shape(latent.shape)
                total_frames = frames * batch
                progress = comfy.utils.ProgressBar(total_frames)

                memory_required = vae.memory_used_decode(latent.shape, vae.vae_dtype) * scale * scale
                with pause_malloc_graph():
                    model_management.load_models_gpu([vae.patcher], memory_required=memory_required,
                                                     force_full_load=vae.disable_offload)
                with pause_malloc_graph():
                    pixels = torch.empty((batch, RGB_CHANNELS, frames, height * scale, width * scale),
                                         device=vae.output_device, dtype=vae.vae_output_dtype())

                for i in range(batch):
                    z = latent[i:i + 1].to(device=vae.device, dtype=vae.vae_dtype)
                    inner.decode(z, output_buffer=pixels[i:i + 1])
        finally:
            del inner._finalize_pixels          # back to the class's own method
            decoder.out_channels = declared_channels

        images = pixels.to(vae.output_device).movedim(1, -1)
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return (images,)


NODE_CLASS_MAPPINGS = {
    "H3X2VAELoader": H3X2VAELoader,
    "H3X2VAEDecode": H3X2VAEDecode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3X2VAELoader": "Load H3 X2 VAE",
    "H3X2VAEDecode": "H3 X2 VAE Decode",
}
