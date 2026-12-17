# Dbox

A box, in 3D. A diorama-style stage for rigged 3D models — one HTML file,
raw WebGL2, no libraries, no build step.

**Live:** GitHub Pages serves `index.html` from this repo as-is.

## What it does

- Presents a `.glb` model standing inside an open-front box with a visible frame
- **Editable backdrop** — the back wall takes a preset image, your own uploaded
  image, or a solid color; brightness and side-wall wrap included
- **Animation** — plays any clips baked into the GLB, with a time scrubber
- **Posing** — rotation sliders generated from the rig's actual bones, so it
  works with any skeleton (Mixamo, RigAnything, hand-made, …)
- **Drag & drop** — drop a `.glb` anywhere to load it; drop an image to make
  it the backdrop
- Orbit camera that stays in front of the box, gentle turntable sway,
  box width/height/depth sliders, PNG snapshot button
- **Toon shading** (default) — cel-shaded lighting with a cool shadow tone,
  a warm rim light and an inverted-hull ink outline; textures are decoded
  from sRGB and lit in linear space. Toggle it in the panel or with `?toon=0`
- Soft contact shadow under the model so it sits on the box floor
- **Mobile friendly** — the control panel becomes a collapsible bottom sheet,
  one finger orbits, pinch zooms, and the framing adapts to portrait screens

## Files

| Path | What |
| --- | --- |
| `index.html` | the whole app (~36 KB, zero dependencies) |
| `models/sample.glb` | wooden mannequin placeholder: 15 bones, `wave` + `bow` clips |
| `assets/` | backdrop presets (skull wall and source art from the exhibit's artwork, generated sunset) |
| `tools/make_sample_glb.py` | regenerates `models/sample.glb` |

## Bring your own model

Drop any `.glb` on the page, or point the URL at one:

```
index.html?model=models/sample.glb&clip=wave&t=1.0&backdrop=sunset
```

URL parameters: `model`, `clip` (clip name), `t` (start time, seconds,
paused), `backdrop` (`skullwall` | `sourceart` | `sunset` | `color`),
`title` (plaque text), `toon=0` (classic shading), `spin=0` (no turntable).

## The exhibit

Dbox was built to present a rigged 3D model of the "Samurai Girl — Waltz"
artwork (AI art by @ai.art_hana). She now stands in the box as a real rigged
model (`models/samurai-girl.glb`): her turnaround sheet was redrawn in a
T-pose, turned into a 49,532-face mesh by Hunyuan3D, and auto-rigged
(Mixamo skeleton, 55 joints) in Tripo Studio — a T-pose rigs cleanly,
where the original spin pose did not. Tripo's free-plan exports carry the
skin but drop the animation clips, so the `stand` (the original
artwork's wide stance with both arms raised in an overhead guard — the
default clip), `idle` and `slash` clips were
authored directly into the GLB by `tools/add_clips_tpose.py`, and the
embedded textures were shrunk for the web by `tools/shrink_textures.py`
(33 MB → 3.5 MB). Her katana is a separate model (`models/katana.glb`,
generated on its own from the models sheet, baked grip-at-origin by
`tools/bake_katana_prop.py`): the viewer pins it to her right-hand bone
during the `stand` and `slash` clips, so she actually holds the drawn
blade; the sheathed pair she originally wore was later removed from
her model shell-by-shell (scabbards, hilts and guards), so the drawn
prop is the only sword she carries now. Her hakama, sleeves and
hair have spring physics: each vertex carries a (cloth, hair, sleeve)
weight classified from the bind pose, and damped springs chase the
hips', head's and forearms' motion, so fabric and hair lag, overshoot
and settle when she moves (secondary motion — not a cloth solver). The
standalone cloth and hair parts (hakama, top, sleeves, hair) sway on
their own too: each vertex carries a hang weight — garments are pinned
at the top and swing at the hem under a soft spring chasing a breeze
(kicked when you orbit the camera), and the flat hair sheet ripples
along its length instead. The parts also exist assembled into one standing
figure (`models/stand-parts.glb`, built by `tools/build_stand_parts.py`):
hair, wrap top, sleeves, hakama, platform sandals and the katana, each
scaled and placed at its wearing position against her bind pose, worn
on her own body — her model with the fused clothing shells stripped
off and the idle pose baked in (`tools/build_body.py`) — viewable with
`?model=models/stand-parts.glb`. The parts are unskinned, so the stand
holds a neutral standing arrangement rather than her raised-guard pose.
Her earlier flat-cutout standee is still in the repo
(`models/samurai-cutout.glb`, built by `tools/make_cutout_glb.py` from
`assets/samurai-cutout.png`) — view it with `?model=models/samurai-cutout.glb`.
