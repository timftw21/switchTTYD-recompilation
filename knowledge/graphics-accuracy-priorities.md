# Graphics accuracy priorities

**Paper Mario: The Thousand-Year Door 1.0.1 · PC build `238a455` · Windows reference machine**

**Continue normal playtesting.** The known gaps are a low priority for everyday play and a moderate priority for matching the Switch picture exactly. The biggest uncertainty is whether later scenes use a graphics command that the renderer cannot execute. A single confirmed call that blocks progress would take priority over every visual difference below.

## What could interrupt play

The ratings reflect the evidence available for this build. **Conditional** means the command is unimplemented and its use during gameplay is unknown. **Very low** means the tested scenes gave little reason to expect the specific combination. A stop would still be serious.

| Limitation | Priority | When it matters |
| --- | --- | --- |
| Tiled downsampling | Conditional | The renderer can combine multiple samples into one pixel through the ordinary commands. The Switch SDK has separate tiled commands that use a different routine. A scene that calls either tiled command could stop. |
| Fixed-function `DrawTexture` | Conditional | This specific shortcut for drawing a textured rectangle is unimplemented. Ordinary textured draws work. A scene that uses the shortcut could stop. |
| Conservative rasterization with extra precision | Very low | The renderer stops if a draw requests extra precision on either axis while this edge-coverage mode is active. In the [docked audit sample (N3)](graphics-accuracy-audit-2026-12-25.md#n3--source--some-stored-state-never-reaches-a-draw), all 7,730 commands left the mode off and none requested extra precision. |
| Unusual shape combinations | Very low | Examples include wireframe quads and older shapes whose vertex count comes from the GPU. The renderer stops when it cannot preserve the shape or safely size the output. |

Neither tiled downsampling nor `DrawTexture` appeared in the tested openings. Other GPUs may have different limits on sample positions, blending and viewport controls. See the [SDK findings and device limits](graphics-rendering-paths.md#limits).

## What could change the picture

These are possible symptoms. The checks have yet to establish a visible difference in a specific scene.

| Limitation | Priority | What to look for |
| --- | --- | --- |
| Floating-point arithmetic | Moderate | A tiny number can become zero on one GPU and survive on another. That can change a shader's decision, potentially affecting lighting, shadows or particles. |
| Linear ASTC texture precision | Moderate | The renderer decodes 134 textures in this category to eight bits per channel. The Switch's internal precision is still unconfirmed. Look for differences in smooth gradients or where a mask makes a pixel appear or disappear. |
| Advanced blending | Low | When an effect combines colors in a floating-point image, the PC and Switch may limit bright values differently. Compare the same effect against the same background. |
| Alpha-to-coverage dithering | Very low | On partly transparent edges, the GPU chooses which parts of a pixel to cover. The pattern may differ from the Switch, especially in close-ups. |

See the [precision findings](graphics-rendering-paths.md#limits) and [blending and coverage evidence](graphics-rendering-paths.md#draw-commands-and-raster-state).

## Recommended order of work

1. **Expand game coverage.** Prioritize later chapters, bosses, partner abilities and unusual effects. For a stop, keep the save, steps to reproduce and first unsupported command from the log.
2. **Compare floating-point behavior** where the same scene differs consistently. Start here because arithmetic affects the widest range of shaders.
3. **Check linear ASTC on Switch hardware** using a texture whose possible decode modes produce distinguishable results.
4. **Revisit the remaining rare features** when a trace shows the game used one or a matched capture shows a repeatable difference.

## What the checks established

The [verification runs](graphics-rendering-paths.md#checks-on-the-windows-reference-machine) covered 1,102 frames each in docked and handheld mode and a separate 1,300-frame threaded run at 60 Hz. They recorded zero Vulkan errors or memory violations. All 70,578 texture comparisons passed. Of 7,502 shader control-flow tests, 6,226 compared two execution methods and found no differences. The other 1,276 ran in their only available form.

The runs were headless. They establish that these paths executed successfully. [Matched Switch and PC captures](graphics-accuracy-audit-2026-12-25.md#evidence-still-needed-for-visual-sign-off) are still needed to judge the picture.
