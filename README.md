# Wan2GP - Masked Inpaint

A WanGP plugin for image inpainting. It changes no WanGP file.

## Masked Denoising for every inpainting model

Some image models (Krea 2 text-to-image, for example) only offer LanPaint as their
**Inpainting Method**. The plugin adds **Masked Denoising** to the front of that list, makes
it the default, and turns on the **Denoising Strength** slider for it.

Masked Denoising starts from your image, noises it to the chosen strength and denoises only
the masked area, guided by the pixels around it. A strength of 0.3 runs about 30% of the
steps, so low strengths are fast.

Models that already have Masked Denoising are left alone.

## Keep the unmasked area (Auto-Composite)

A checkbox and a **Feather** slider under the mask editor. When it's on (the default), every
inpaint result is pasted back over the original image inside the mask, with a feathered edge.
Outside the mask the picture keeps its exact pixels: no softening or colour shift from the
VAE. The file on disk and the gallery both get the composite. The output is at the
original's size, even when the generation ran at another resolution.

**Undo mask / Redo mask** step through your last 20 mask edits.

Settings are kept in `settings.json` in the plugin folder.

## Install

Plugins tab → install from URL: `https://github.com/saintorphan/Wan2GP-Masked-Inpaint`,
or clone it into `Wan2GP/plugins/` and enable it.
