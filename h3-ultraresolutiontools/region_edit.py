"""Region edit nodes for ComfyUI: cut a box out of a large picture, edit it, paste it back.

Made for fixing small errors in very large pictures (100 megapixels and more) with an edit
model that only accepts normal-sized pictures, such as Ideogram 4.6 or MiniMax H3 Image.

Nodes
  Crop Region For Edit    The box you draw is the EDIT AREA: the only part of the picture that may
                          change. The node cuts out a larger piece around it for the model to look
                          at, at its original pixel size (no resizing): each side a multiple of
                          32 pixels and at least `min_side` pixels (256 for Ideogram 4.6, 2048 for
                          MiniMax H3 Image).
  Keep Unchanged Pixels   Compares the edited box with the original box and puts back every pixel
                          the edit did not really change. Does the job of ComfyUI's "Ideogram 4.6
                          Snapback" node, so the workflows also run on ComfyUI versions without it.
  Stitch Edited Region    Pastes the edit area back into the original picture. The edit fades
                          into the original just outside the edit area. Everything else the model
                          saw is put back exactly as it was.
  Compare Before / After  Shows two pictures on top of each other. Move the mouse across to swipe
                          between them. Works in the classic node view.

Functions
  snap_axis                    fit one side of the box to the grid, inside the picture
  fade_weights                 blend weights along one side: 1 across the edit area, fading to 0 outside it
  gaussian_blur                blur a one-channel picture
  rgb_to_lab, lab_to_rgb       colour conversion used to match the edit's tone to the original
  keep_unchanged               one picture: the original with only the really changed areas from the edit
  CropRegionForEdit.crop       the crop node
  KeepUnchangedPixels.keep     the keep-unchanged node
  StitchEditedRegion.stitch    the stitch node
  CompareBeforeAfter.compare   the compare node

Browser scripts (loaded when the ComfyUI page loads, so reload the page after installing)
  web/region_box.js       the picture preview in the crop node, where the box is drawn with the mouse.
                          The crop node also works without it: type x, y, width and height by hand.
  web/compare_slider.js   the swipe view in the compare node

Part of the h3-ultraresolutiontools bundle. The bundle's __init__.py registers these nodes and
tells ComfyUI where the browser scripts are.
"""

import logging
import math

import scipy.ndimage
import torch

MIN_SIDE = 256        # default smallest side of the crop: what Ideogram 4.6 accepts
MAX_COORDINATE = 100000
BORDER_SNAP = 32      # an edit area that ends within this many pixels of the picture's edge is extended to the edge

# Standard sRGB (D65) colour constants, for rgb_to_lab and lab_to_rgb.
RGB_TO_XYZ = [[0.412453, 0.357580, 0.180423],
              [0.212671, 0.715160, 0.072169],
              [0.019334, 0.119193, 0.950227]]
XYZ_TO_RGB = [[3.2404813432005266, -1.5371515162713185, -0.4985363261688878],
              [-0.9692549499965682, 1.8759900014898907, 0.0415559265582928],
              [0.0556466391351772, -0.2040413383665112, 1.0573110696453443]]
WHITE_POINT = [0.95047, 1.0, 1.08883]


def snap_axis(start, length, limit, multiple, min_side):
    """Return (start, length) for one side of the box, fitted to the grid.

    `limit` is the picture size along this side. The returned length is a multiple of `multiple`
    and at least `min_side`. The box grows evenly at both ends and is moved back inside the
    picture where it would stick out.
    """
    largest = limit // multiple * multiple
    smallest = -(-min_side // multiple) * multiple
    if largest < smallest:
        raise ValueError(f"The picture is only {limit} pixels along one side, the crop needs at least {smallest}.")

    start = min(max(start, 0), limit - 1)
    length = min(max(length, 1), limit - start)

    wanted = -(-length // multiple) * multiple
    wanted = min(max(wanted, smallest), largest)

    start = start - (wanted - length) // 2
    start = min(max(start, 0), limit - wanted)
    return start, wanted


def fade_weights(length, area_start, area_end, feather, fade_at_start, fade_at_end):
    """Blend weights along one side of the crop, which is `length` pixels long.

    The edit area runs from pixel `area_start` to `area_end`. The weight is 1 across the edit area
    and falls to 0 over `feather` pixels just outside it. Where the crop has less than `feather`
    pixels of room outside the edit area, the fade starts at the edge of the crop instead and
    runs into the edit area.

    An end of the edit area that lies on the border of the picture gets no fade (pass False for
    `fade_at_start` or `fade_at_end`), there is nothing to blend with.
    """
    weights = torch.ones(length)
    if feather <= 0:
        weights[:area_start] = 0.0
        weights[area_end:] = 0.0
        return weights

    feather = max(1, min(feather, length // 2))
    positions = torch.arange(length) + 0.5
    if fade_at_start:
        fade_begins = max(0, area_start - feather)
        weights = weights * ((positions - fade_begins) / feather).clamp(0.0, 1.0)
    if fade_at_end:
        fade_ends = min(length, area_end + feather)
        weights = weights * ((fade_ends - positions) / feather).clamp(0.0, 1.0)
    return weights


class CropRegionForEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The full picture. Connect Load Image here to draw the box on a preview."}),
                "x": ("INT", {"default": 0, "min": 0, "max": MAX_COORDINATE, "tooltip": "Left edge of the edit area, in pixels of the full picture."}),
                "y": ("INT", {"default": 0, "min": 0, "max": MAX_COORDINATE, "tooltip": "Top edge of the edit area, in pixels of the full picture."}),
                "width": ("INT", {"default": 1024, "min": 1, "max": MAX_COORDINATE, "tooltip": "Width of the edit area in pixels. Only this area may change."}),
                "height": ("INT", {"default": 1024, "min": 1, "max": MAX_COORDINATE, "tooltip": "Height of the edit area in pixels. Only this area may change."}),
                "multiple": ("INT", {"default": 32, "min": 1, "max": 256, "tooltip": "Each side of the crop becomes a multiple of this. 32 for Ideogram 4.6."}),
                "max_megapixels": ("FLOAT", {"default": 16.8, "min": 0.1, "max": 1000.0, "step": 0.1,
                                             "tooltip": "Largest crop allowed. 16.8 is the 4096 x 4096 limit of Ideogram 4.6. A bigger box stops with an error instead of being resized."}),
            },
            "optional": {
                "min_side": ("INT", {"default": MIN_SIDE, "min": 32, "max": 8192,
                                     "tooltip": "The piece the model looks at is at least this many pixels per side, centred on the edit area. 256 for Ideogram 4.6, 2048 for MiniMax H3 Image. Raise it to show the model more of the surroundings."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "BOUNDING_BOX")
    RETURN_NAMES = ("crop", "region")
    OUTPUT_TOOLTIPS = ("The piece of the picture the model looks at, at its original pixel size.",
                       "Where that piece and the edit area sit in the full picture. Connect to Stitch Edited Region.")
    FUNCTION = "crop"
    CATEGORY = "image/region edit"
    DESCRIPTION = "The box you set is the edit area, the only part that may change. The node cuts out a larger piece around it for the edit model: a multiple of 32 pixels per side and at least min_side pixels. Nothing is resized."

    def crop(self, image, x, y, width, height, multiple, max_megapixels, min_side=MIN_SIDE):
        image_height = image.shape[1]
        image_width = image.shape[2]

        # the edit area: the box as it was drawn, kept inside the picture
        edit_x = min(max(x, 0), image_width - 1)
        edit_y = min(max(y, 0), image_height - 1)
        edit_width = min(max(width, 1), image_width - edit_x)
        edit_height = min(max(height, 1), image_height - edit_y)

        # a box drawn up to the picture's edge usually stops a few pixels short of it: extend it to the edge,
        # otherwise a thin strip of the original picture would be left along the edge
        if edit_x < BORDER_SNAP:
            edit_width = edit_width + edit_x
            edit_x = 0
        if image_width - (edit_x + edit_width) < BORDER_SNAP:
            edit_width = image_width - edit_x
        if edit_y < BORDER_SNAP:
            edit_height = edit_height + edit_y
            edit_y = 0
        if image_height - (edit_y + edit_height) < BORDER_SNAP:
            edit_height = image_height - edit_y

        # the piece the model looks at: the edit area grown to a size the model accepts
        x, width = snap_axis(edit_x, edit_width, image_width, multiple, min_side)
        y, height = snap_axis(edit_y, edit_height, image_height, multiple, min_side)

        megapixels = width * height / 1000000
        if megapixels > max_megapixels:
            raise ValueError(f"The piece for the model would be {width} x {height} pixels ({megapixels:.1f} megapixels), larger than max_megapixels = {max_megapixels:g}. Draw a smaller edit area.")

        crop = image[:, y:y + height, x:x + width, :].clone()
        region = {"x": x, "y": y, "width": width, "height": height,
                  "edit_area": {"x": edit_x, "y": edit_y, "width": edit_width, "height": edit_height}}
        logging.info(f"Crop Region For Edit: edit area {edit_width} x {edit_height} at ({edit_x}, {edit_y}); "
                     f"the model sees {width} x {height} at ({x}, {y}) of a {image_width} x {image_height} picture")
        return (crop, region)


def gaussian_blur(picture, sigma):
    """Blur a one-channel picture, a tensor [height, width], with a Gaussian of `sigma` pixels."""
    radius = int(math.ceil(sigma * 4))
    radius = min(radius, picture.shape[0] - 1, picture.shape[1] - 1)
    if radius < 1:
        return picture
    offsets = torch.arange(-radius, radius + 1, device=picture.device, dtype=picture.dtype)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = kernel / kernel.sum()

    blurred = picture[None, None]
    blurred = torch.nn.functional.pad(blurred, (radius, radius, 0, 0), mode="reflect")
    blurred = torch.nn.functional.conv2d(blurred, kernel[None, None, None, :])
    blurred = torch.nn.functional.pad(blurred, (0, 0, radius, radius), mode="reflect")
    blurred = torch.nn.functional.conv2d(blurred, kernel[None, None, :, None])
    return blurred[0, 0]


def rgb_to_lab(picture):
    """sRGB picture [height, width, 3] with values 0..1 -> CIE Lab: lightness, green-red, blue-yellow."""
    matrix = torch.tensor(RGB_TO_XYZ, device=picture.device, dtype=picture.dtype)
    white = torch.tensor(WHITE_POINT, device=picture.device, dtype=picture.dtype)

    linear = torch.where(picture > 0.04045, ((picture + 0.055) / 1.055) ** 2.4, picture / 12.92)
    xyz = (linear @ matrix.T) / white
    curve = torch.where(xyz > 0.008856, xyz.clamp(min=0.008856) ** (1.0 / 3.0), 7.787 * xyz + 4.0 / 29.0)

    lightness = 116.0 * curve[:, :, 1] - 16.0
    green_red = 500.0 * (curve[:, :, 0] - curve[:, :, 1])
    blue_yellow = 200.0 * (curve[:, :, 1] - curve[:, :, 2])
    return torch.stack([lightness, green_red, blue_yellow], dim=2)


def lab_to_rgb(lab):
    """CIE Lab [height, width, 3] -> sRGB picture with values 0..1. The inverse of rgb_to_lab."""
    matrix = torch.tensor(XYZ_TO_RGB, device=lab.device, dtype=lab.dtype)
    white = torch.tensor(WHITE_POINT, device=lab.device, dtype=lab.dtype)

    curve_y = (lab[:, :, 0] + 16.0) / 116.0
    curve_x = lab[:, :, 1] / 500.0 + curve_y
    curve_z = (curve_y - lab[:, :, 2] / 200.0).clamp(min=0.0)
    curve = torch.stack([curve_x, curve_y, curve_z], dim=2)
    xyz = torch.where(curve > 0.2068966, curve ** 3, (curve - 4.0 / 29.0) / 7.787)

    linear = ((xyz * white) @ matrix.T).clamp(min=0.0)
    picture = torch.where(linear > 0.0031308, 1.055 * linear.clamp(min=0.0031308) ** (1.0 / 2.4) - 0.055, 12.92 * linear)
    return picture.clamp(0.0, 1.0)


def keep_unchanged(edited, original, change_threshold, blur, feather, match_shade):
    """Return the original picture with only the really changed areas taken from the edit.

    Both pictures are tensors [height, width, channels] with values 0..1.

    1. How much each pixel changed: the mean colour difference on the 0..255 scale, blurred so that
       fine texture the model merely redrew does not count as a change.
    2. Pixels at or above `change_threshold` are the changed areas.
    3. The edit is kept fully inside those areas and fades to the original across `feather` pixels
       around them. Everywhere else the original pixel is returned exactly.
    4. With `match_shade`, the edit is first shifted by the average colour difference found just
       around the changed areas, so a slight overall tone shift of the edit does not show as a halo.
       The shift is measured and applied in Lab colour, the way ComfyUI's Snapback node does it.
    """
    difference = (edited - original).abs().mean(dim=2) * 255.0
    if blur > 0:
        difference = gaussian_blur(difference, blur)

    changed = difference >= change_threshold
    if not bool(changed.any()):
        return original.clone()

    # distance in pixels from every pixel to the nearest changed pixel (0 inside the changed areas)
    distance = scipy.ndimage.distance_transform_edt((~changed).cpu().numpy())
    distance = torch.from_numpy(distance).to(device=edited.device, dtype=edited.dtype)

    if feather > 0:
        weight = (1.0 - distance / feather).clamp(0.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)     # smooth ramp from 1 down to 0
    else:
        weight = changed.to(edited.dtype)

    if match_shade and edited.shape[2] == 3:
        ring = (distance > 0) & (distance <= max(feather, 1))
        if int(ring.sum()) > 50:
            edited_lab = rgb_to_lab(edited)
            shift = (rgb_to_lab(original)[ring] - edited_lab[ring]).mean(dim=0)
            edited = lab_to_rgb(edited_lab + shift)

    # lerp is exact at both ends: weight 0 gives the original pixel, weight 1 gives the edit
    return torch.lerp(original, edited, weight[:, :, None])


class KeepUnchangedPixels:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "edited": ("IMAGE", {"tooltip": "The edited picture, straight from VAE Decode."}),
                "original": ("IMAGE", {"tooltip": "The picture that was edited, for example the crop output of Crop Region For Edit."}),
                "change_threshold": ("FLOAT", {"default": 15.0, "min": 0.0, "max": 255.0, "step": 0.5,
                                               "tooltip": "Colour difference (0-255, after blurring) from which a pixel counts as changed. Lower keeps more of the edit."}),
                "blur": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 64.0, "step": 0.5,
                                   "tooltip": "Blur of the difference before the threshold, in pixels. It stops redrawn fine texture from counting as a change."}),
                "feather": ("INT", {"default": 60, "min": 0, "max": 512,
                                    "tooltip": "Width in pixels of the fade from the changed areas to the original."}),
                "match_shade": ("BOOLEAN", {"default": True,
                                            "tooltip": "Shift the edit's colours to match the original just around the changed areas."}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "keep"
    CATEGORY = "image/region edit"
    DESCRIPTION = "Puts back every pixel an edit did not really change. Only the changed areas, with a soft edge, come from the edit."

    def keep(self, edited, original, change_threshold, blur, feather, match_shade):
        height = original.shape[1]
        width = original.shape[2]
        if edited.shape[3] != original.shape[3]:
            raise ValueError(f"The edited picture has {edited.shape[3]} colour channels, the original has {original.shape[3]}.")

        edited = edited.to(device=original.device, dtype=original.dtype)
        if edited.shape[1] != height or edited.shape[2] != width:
            logging.info(f"Keep Unchanged Pixels: resizing the edit from {edited.shape[2]} x {edited.shape[1]} to {width} x {height}")
            edited = torch.nn.functional.interpolate(edited.movedim(3, 1), size=(height, width), mode="bicubic", antialias=True)
            edited = edited.movedim(1, 3).clamp(0.0, 1.0)

        results = []
        for index in range(edited.shape[0]):
            source = original[min(index, original.shape[0] - 1)]
            results.append(keep_unchanged(edited[index], source, change_threshold, blur, feather, match_shade))
        return (torch.stack(results),)


class StitchEditedRegion:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The full original picture, the same one that went into Crop Region For Edit."}),
                "edited": ("IMAGE", {"tooltip": "The edited crop."}),
                "region": ("BOUNDING_BOX", {"forceInput": True, "tooltip": "The region output of Crop Region For Edit."}),
                "feather": ("INT", {"default": 32, "min": 0, "max": 1024, "tooltip": "Width in pixels of the fade from the edit to the original, just outside the edit area. 0 pastes with a hard edge."}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("IMAGE", "box_after")
    OUTPUT_TOOLTIPS = ("The full picture with the edit pasted in.",
                       "The piece the model looked at, as it is in the finished picture. For a before/after comparison.")
    FUNCTION = "stitch"
    CATEGORY = "image/region edit"
    DESCRIPTION = "Pastes the edit area of an edited crop back into the full picture. Everything outside the edit area and its fade is left exactly as it was."

    def stitch(self, image, edited, region, feather):
        x = region["x"]
        y = region["y"]
        width = region["width"]
        height = region["height"]
        image_height = image.shape[1]
        image_width = image.shape[2]

        if x < 0 or y < 0 or x + width > image_width or y + height > image_height:
            raise ValueError(f"The region {width} x {height} at ({x}, {y}) does not fit in the {image_width} x {image_height} picture. Connect the same picture that was cropped.")
        if edited.shape[3] != image.shape[3]:
            raise ValueError(f"The edited crop has {edited.shape[3]} colour channels, the picture has {image.shape[3]}.")

        edited = edited.to(device=image.device, dtype=image.dtype)
        if edited.shape[1] != height or edited.shape[2] != width:
            logging.info(f"Stitch Edited Region: resizing the edit from {edited.shape[2]} x {edited.shape[1]} to {width} x {height}")
            edited = torch.nn.functional.interpolate(edited.movedim(3, 1), size=(height, width), mode="bicubic", antialias=True)
            edited = edited.movedim(1, 3).clamp(0.0, 1.0)

        # the edit area inside the crop, in the crop's own pixels (a region without one is edited as a whole)
        area = region.get("edit_area", region)
        area_left = min(max(area["x"] - x, 0), width)
        area_right = min(max(area["x"] + area["width"] - x, 0), width)
        area_top = min(max(area["y"] - y, 0), height)
        area_bottom = min(max(area["y"] + area["height"] - y, 0), height)

        # No fade toward an edge of the picture that the fade could not finish before: there is nothing beyond
        # the picture to blend with, so the edit runs to the edge. This only applies where the piece reaches that edge.
        fade_left = not (x == 0 and area_left < max(feather, 1))
        fade_right = not (x + width == image_width and width - area_right < max(feather, 1))
        fade_top = not (y == 0 and area_top < max(feather, 1))
        fade_bottom = not (y + height == image_height and height - area_bottom < max(feather, 1))
        if not fade_left:
            area_left = 0
        if not fade_right:
            area_right = width
        if not fade_top:
            area_top = 0
        if not fade_bottom:
            area_bottom = height

        weights_y = fade_weights(height, area_top, area_bottom, feather, fade_top, fade_bottom)
        weights_x = fade_weights(width, area_left, area_right, feather, fade_left, fade_right)
        weight = weights_y[:, None] * weights_x[None, :]
        weight = weight[None, :, :, None].to(device=image.device, dtype=image.dtype)

        count = edited.shape[0]
        if image.shape[0] == 1:
            result = image.repeat(count, 1, 1, 1)
        elif image.shape[0] == count:
            result = image.clone()
        else:
            raise ValueError(f"Got {image.shape[0]} pictures and {count} edited crops. Use one picture, or one picture per crop.")

        # lerp is exact at both ends: weight 1 gives the edit, weight 0 gives the original,
        # and a pixel the edit did not change stays exactly as it was, also inside the fade.
        original = result[:, y:y + height, x:x + width, :]
        result[:, y:y + height, x:x + width, :] = torch.lerp(original, edited, weight)
        box_after = result[:, y:y + height, x:x + width, :].clone()
        return (result, box_after)


class CompareBeforeAfter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "before": ("IMAGE", {"tooltip": "The picture before the edit."}),
                "after": ("IMAGE", {"tooltip": "The picture after the edit."}),
            }
        }

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "compare"
    CATEGORY = "image/region edit"
    DESCRIPTION = "Shows the before and after pictures on top of each other. Move the mouse across the picture to swipe between them."

    def compare(self, before, after):
        # ComfyUI's own preview node writes the two pictures to the temp folder, where the browser can fetch them.
        import nodes

        preview = nodes.PreviewImage()
        before_files = preview.save_images(before[:1], "region_edit.before")["ui"]["images"]
        after_files = preview.save_images(after[:1], "region_edit.after")["ui"]["images"]
        return {"ui": {"before_images": before_files, "after_images": after_files}}


NODE_CLASS_MAPPINGS = {
    "CropRegionForEdit": CropRegionForEdit,
    "KeepUnchangedPixels": KeepUnchangedPixels,
    "StitchEditedRegion": StitchEditedRegion,
    "CompareBeforeAfter": CompareBeforeAfter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CropRegionForEdit": "Crop Region For Edit",
    "KeepUnchangedPixels": "Keep Unchanged Pixels",
    "StitchEditedRegion": "Stitch Edited Region",
    "CompareBeforeAfter": "Compare Before / After",
}
