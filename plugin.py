"""
Wan2GP - Masked Inpaint
=======================
Better image inpainting for WanGP, without touching WanGP's own files.

1. Masked Denoising for every image model that can inpaint. Some model families (Krea 2
   text-to-image) only offer LanPaint as their Inpainting Method. This plugin adds
   "Masked Denoising" as the first choice and makes it the default, and turns on the
   Denoising Strength slider for it. Masked Denoising conditions the fill on the image
   around the mask and runs only the steps the strength asks for.
   It is applied to the loaded model definitions when the plugin starts, and to any
   definition WanGP builds afterwards, so no handler file is patched.

2. Auto-composite: after an inpaint, the result is pasted back over the ORIGINAL image
   inside the mask, with a feathered edge. Outside the mask the picture keeps its exact
   pixels, so there is no whole-image VAE round trip to soften or colour-shift it.
   A checkbox and a feather slider sit under the mask editor, with Undo / Redo for it.

Author: saintorphan
"""

import json
import os
import sys

import gradio as gr

try:
    import numpy as np
    from PIL import Image, ImageFilter
    _IMG_OK = True
except Exception:  # pragma: no cover
    np = Image = ImageFilter = None
    _IMG_OK = False

from shared.utils.plugins import WAN2GPPlugin

PLUGIN_NAME = "Wan2GP - Masked Inpaint"
_LOG = "[MaskedInpaint]"
_DIR = os.path.dirname(os.path.abspath(__file__))
_SETTINGS_FILE = os.path.join(_DIR, "settings.json")
_DEFAULTS = {"composite": True, "feather": 4.0, "masked_denoising_default": True}

MASKED_DENOISING_CHOICE = ("Masked Denoising : Inpainted area may reuse some content that has been masked", 0)


def _load_settings():
    s = dict(_DEFAULTS)
    try:
        with open(_SETTINGS_FILE, "r", encoding="utf-8") as f:
            s.update({k: v for k, v in json.load(f).items() if k in _DEFAULTS})
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"{_LOG} settings unreadable, using defaults: {e}")
    return s


_S = _load_settings()


def _save_settings():
    try:
        with open(_SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(_S, f, indent=2)
    except Exception as e:
        print(f"{_LOG} could not save settings: {e}")


def _set(key, value):
    _S[key] = value
    _save_settings()


def _get_wgp_module():
    """The running wgp module (it is __main__ when launched as `python wgp.py`)."""
    for name in ("wgp", "__main__"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "record_file_metadata") and hasattr(mod, "models_def"):
            return mod
    return None


# ===========================================================================
# 1) Masked Denoising as an Inpainting Method
# ===========================================================================
def _needs_masked_denoising(model_def):
    """True for an inpainting image model whose Inpainting Method list lacks Masked Denoising (value 0)."""
    if not isinstance(model_def, dict) or not model_def.get("inpaint_support"):
        return False
    modes = model_def.get("model_modes")
    if not isinstance(modes, dict) or 2 not in (modes.get("image_modes") or []):
        return False
    choices = modes.get("choices") or []
    return not any(isinstance(c, (list, tuple)) and len(c) > 1 and c[1] == 0 for c in choices)


def _add_masked_denoising(model_def):
    """Adds Masked Denoising to the def in place. Returns True when it changed something."""
    if not _needs_masked_denoising(model_def):
        return False
    modes = dict(model_def["model_modes"])          # a new dict: defs of one family may share theirs
    modes["choices"] = [MASKED_DENOISING_CHOICE] + list(modes.get("choices") or [])
    if _S.get("masked_denoising_default", True):
        modes["default"] = 0
    model_def["model_modes"] = modes
    # G = masked-denoising guide: exposes Denoising Strength and conditions the fill on the surrounding image
    vpt = model_def.get("inpaint_video_prompt_type")
    if isinstance(vpt, str) and "G" not in vpt:
        model_def["inpaint_video_prompt_type"] = vpt + "G"
    return True


def _wrap_handler(handler):
    """Future defs built by this family handler get Masked Denoising too (e.g. a model refresh)."""
    if getattr(handler, "_masked_inpaint_wrapped", False):
        return
    orig = handler.query_model_def

    def query_model_def(base_model_type, model_def):
        result = orig(base_model_type, model_def)
        try:
            _add_masked_denoising(result)
        except Exception as e:
            print(f"{_LOG} could not extend {base_model_type}: {e}")
        return result

    handler.query_model_def = staticmethod(query_model_def)
    handler._masked_inpaint_wrapped = True


def install_masked_denoising(mod):
    changed = []
    handlers = getattr(mod, "model_types_handlers", {}) or {}
    for model_type, model_def in list(mod.models_def.items()):
        if not _needs_masked_denoising(model_def):
            continue
        _add_masked_denoising(model_def)
        changed.append(model_type)
        base = model_def.get("architecture") or mod.get_base_model_type(model_type)
        handler = handlers.get(base)
        if handler is not None:
            _wrap_handler(handler)
    return changed


# ===========================================================================
# 2) Auto-composite over the original
# ===========================================================================
def _to_pil(x):
    if x is None or not _IMG_OK:
        return None
    if isinstance(x, Image.Image):
        return x
    if isinstance(x, dict):  # gradio ImageEditor value {background, layers, composite}
        return _to_pil(x.get("background")) or _to_pil(x.get("composite"))
    if isinstance(x, (list, tuple)):
        return _to_pil(x[0]) if x else None
    if isinstance(x, str) and os.path.isfile(x):
        try:
            return Image.open(x)
        except Exception:
            return None
    if isinstance(x, np.ndarray):
        try:
            return Image.fromarray(x)
        except Exception:
            return None
    return None


def _mask_from(x):
    """L-mode mask, WHITE (255) = inpainted region (WanGP convention)."""
    if isinstance(x, dict):
        acc = None
        for layer in x.get("layers") or []:
            p = _to_pil(layer)
            if p is None:
                continue
            a = p.split()[-1] if p.mode == "RGBA" else p.convert("L")
            acc = a if acc is None else Image.fromarray(np.maximum(np.asarray(acc), np.asarray(a.resize(acc.size))))
        return acc
    return _to_pil(x)


def composite_file(path, source, mask, feather=4.0):
    """Re-saves `path` as source*(1-mask) + generated*mask with a feathered mask. False when there is nothing to do."""
    if not _IMG_OK:
        return False
    gen, src, msk = _to_pil(path), _to_pil(source), _mask_from(mask)
    if gen is None or src is None or msk is None:
        return False
    msk = msk.convert("L")
    if msk.getbbox() is None:          # empty mask: nothing was inpainted
        return False
    # Output at the ORIGINAL's size: the unmasked area is then byte-exact even when the
    # generation ran at another resolution; only the masked region gets resampled.
    src = src.convert("RGB")
    w, h = src.size
    gen = gen.convert("RGB")
    if gen.size != (w, h):
        gen = gen.resize((w, h), Image.LANCZOS)
    msk = msk.resize((w, h), Image.LANCZOS)
    if feather and feather > 0:
        msk = msk.filter(ImageFilter.GaussianBlur(float(feather)))
    m = (np.asarray(msk, dtype=np.float32) / 255.0)[..., None]
    out = np.asarray(src, np.float32) * (1.0 - m) + np.asarray(gen, np.float32) * m
    Image.fromarray(np.clip(out, 0, 255).round().astype("uint8")).save(path, quality=95)
    return True


_orig_record_file_metadata = None


def _wrapped_record_file_metadata(video_path, configs, is_image, audio_only, gen, *args, **kwargs):
    try:
        if _S.get("composite", True) and is_image and isinstance(gen, dict):
            queue = gen.get("queue") or []
            params = queue[0].get("params", {}) if queue else {}
            # only real inpaint jobs: image mode 2 (Inpainting), or a mask in the guide letters
            inpaint = params.get("image_mode") == 2 or "A" in str(params.get("video_prompt_type") or "")
            editor = params.get("image_mask_guide")
            source = params.get("image_guide") if params.get("image_guide") is not None else editor
            mask = params.get("image_mask") if params.get("image_mask") is not None else editor
            if inpaint and mask is not None:
                paths = video_path if isinstance(video_path, (list, tuple)) else [video_path]
                for p in paths:
                    if isinstance(p, str) and os.path.isfile(p):
                        try:
                            if composite_file(p, source, mask, float(_S.get("feather", 4.0))):
                                print(f"{_LOG} composited {os.path.basename(p)} (feather {_S.get('feather')})")
                        except Exception as e:
                            print(f"{_LOG} composite error on {p}: {e}")
    except Exception as e:
        print(f"{_LOG} composite skipped: {e}")
    return _orig_record_file_metadata(video_path, configs, is_image, audio_only, gen, *args, **kwargs)


# undo/redo history for the inpaint editor
_HIST_MAX = 20


def _push_hist(editor_value, hist):
    hist = hist or {"stack": [], "ptr": -1}
    stack = hist["stack"][: hist["ptr"] + 1] + [editor_value]
    stack = stack[-_HIST_MAX:]
    return {"stack": stack, "ptr": len(stack) - 1}


def _undo(hist):
    hist = hist or {"stack": [], "ptr": -1}
    if hist["ptr"] > 0:
        ptr = hist["ptr"] - 1
        return {"stack": hist["stack"], "ptr": ptr}, hist["stack"][ptr]
    return hist, gr.update()


def _redo(hist):
    hist = hist or {"stack": [], "ptr": -1}
    if hist["ptr"] < len(hist["stack"]) - 1:
        ptr = hist["ptr"] + 1
        return {"stack": hist["stack"], "ptr": ptr}, hist["stack"][ptr]
    return hist, gr.update()


class MaskedInpaint(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = PLUGIN_NAME
        self.version = "1.0.0"
        self.description = ("Masked Denoising as an Inpainting Method for every image model that can inpaint, and a "
                            "feathered auto-composite of the result over the original image.")
        self.type = ["extension"]

    def setup_ui(self):
        mod = _get_wgp_module()
        if mod is None:
            print(f"{_LOG} could not locate the running wgp module: Masked Denoising NOT added")
        else:
            try:
                changed = install_masked_denoising(mod)
                if changed:
                    print(f"{_LOG} Masked Denoising added to: {', '.join(changed)}")
            except Exception as e:
                print(f"{_LOG} FAILED to add Masked Denoising: {e}")
        self.request_component("image_mask_guide")
        self.insert_after("image_mask_guide", self._build_section)

    def _build_section(self):
        editor = getattr(self, "image_mask_guide", None)
        with gr.Column(elem_classes=["masked-inpaint"]) as col:
            with gr.Row():
                cb = gr.Checkbox(label="Keep the unmasked area (Auto-Composite)", value=bool(_S["composite"]), scale=3,
                                 info="Pastes only the masked region back over the original, so the parts you didn't "
                                      "mask keep their exact pixels.")
                feather = gr.Slider(0, 32, value=float(_S["feather"]), step=0.5, label="Feather (px)", scale=2,
                                    info="Softens the seam. 0 = hard edge.")
            history = gr.State({"stack": [], "ptr": -1})
            with gr.Row():
                undo_btn = gr.Button("↶ Undo mask", size="sm", min_width=1)
                redo_btn = gr.Button("↷ Redo mask", size="sm", min_width=1)
            cb.change(lambda v: _set("composite", bool(v)), inputs=[cb], outputs=[])
            feather.release(lambda v: _set("feather", float(v)), inputs=[feather], outputs=[])
            if editor is not None:
                editor.change(_push_hist, inputs=[editor, history], outputs=[history])
                undo_btn.click(_undo, inputs=[history], outputs=[history, editor])
                redo_btn.click(_redo, inputs=[history], outputs=[history, editor])
            else:
                print(f"{_LOG} image_mask_guide not available: undo/redo disabled")
        return col

    def post_ui_setup(self, components):
        global _orig_record_file_metadata
        mod = _get_wgp_module()
        if mod is None:
            print(f"{_LOG} could not locate the running wgp module: auto-composite NOT installed")
        elif _orig_record_file_metadata is None:
            _orig_record_file_metadata = mod.record_file_metadata
            mod.record_file_metadata = _wrapped_record_file_metadata
            print(f"{_LOG} auto-composite installed")
        return {}
