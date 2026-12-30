# NegPiP / Prompt Weighting for Forge Neo (MOSS-Image, Krea 2, Anima, SD1, SDXL)

[日本語版 README](README_ja.md)

An extension that makes prompt weights work in Forge Neo.

- `(word:-1.0)` removes something from the picture, even at CFG 1
- Weights such as `(word:1.5)` work on MOSS-Image and Krea 2 (Krea2) too, where they otherwise have little or no effect
- Negative weights also work on SD1, SDXL and Anima

> [!NOTE]
> This is a personal fork that continues [Haoming02's sd-forge-negpip](https://github.com/Haoming02/sd-forge-negpip) (archived on 2026-09-30), not an official implementation. It is developed largely with AI assistance.

## Installation

In Forge Neo, open **Extensions → Install from URL**, enter the following URL, install, and restart the web UI.

```text
https://github.com/flyfront/sd-forge-negpip
```

It cannot be used together with [sd-webui-negpip](https://github.com/hako-mikan/sd-webui-negpip), the original NegPiP by hako-mikan. If you have both, disable one of them.

<details>
<summary>If you installed it earlier from neo-krea2-emphasis or another branch</summary>

`neo-krea2-emphasis` still receives the same updates as `neo`, but will stop being updated at some point. `neo-moss` and `neo-krea2` are no longer updated. Run `git switch neo` inside `extensions/sd-forge-negpip` to switch to `neo`.

</details>

## Differences from hako-mikan's Original sd-webui-negpip

The original NegPiP by hako-mikan supports Forge Neo as well. Choose by the models you use (compared with the original as of 2026-12-30).

| Model | This extension | hako-mikan's original |
| --- | --- | --- |
| Krea 2 | Negative and positive weights, with adjustable strength through V-Scaling | Negative weights only, without control over the strength |
| MiniMax-H3-Image | Experimental | Not supported |
| MOSS-Image | Works with both Forge Neo's own support and the moss-image-forge-neo extension | Forge Neo's own support only |
| Z-Image | Not supported | Supported |
| Anima | Supported | Supported |
| SD1 / SDXL | Supported | Supported (same method) |

- Use this extension for Krea 2, MiniMax-H3-Image or the moss-image-forge-neo extension, and the original for Z-Image. If you only use SD1, SDXL or Anima, the original is enough
- On MOSS-Image and Anima the weights are calculated differently, so the same prompt does not give the same picture. In a comparison at `-1`, this extension tended to act more strongly on MOSS-Image, while the original stayed closer to the picture without the weight. On Anima the effect was about the same (one checkpoint per model, five subjects, four seeds)

The methods are explained in [Technical Details](docs/details.md#differences-from-hako-mikans-original-sd-webui-negpip).

## How to Use

- To **remove** something, write `(foo:-1.0)` in the positive prompt
- To make sure something **appears**, write `(bar:-1.0)` in the negative prompt. This has no effect at CFG 1, where the negative prompt is not used
- For stronger emphasis with weights such as `(word:1.5)` on MOSS-Image and Krea 2, enable **NegPiP V-Scaling**

## Negative Weights Work Better Now (2026-12)

On MOSS-Image and Krea 2, `(word:-1.0)` is more effective than before. Things you want to remove are less likely to stay in the picture, and the whole picture is less likely to come out tinted or washed out. You get this just by updating the extension. SD1, SDXL and Anima are unchanged.

Pictures made with negative weights on MOSS-Image and Krea 2 will not be identical to those from earlier versions. You can switch back to the previous behavior:

- To reproduce an older picture, paste its infotext, and the previous behavior is selected automatically
- To generate with the previous behavior, set **NegPiP Negative Target** to `Image + Text` on the txt2img / img2img tab
- To always use the previous behavior, do this on both the txt2img and img2img tabs, then save it with **Apply** in **Settings → Defaults**. Other values you have changed are saved as well; check them with **View changes** first

If the new behavior is too strong, use a smaller weight such as `(word:-0.5)`. For finer control, enable **NegPiP V-Scaling**.

What changed is explained on [a separate page](docs/negative-target.md), with a diagram and the comparison.

## Examples

### MOSS-Image

Generated with `moss_image_sft_int8_convrot` on Forge Neo 2.34 (Euler / Simple, 20 steps, CFG 3.0, Shift 5.0, 1024×1024, same seed).

<table>
    <tr>
        <th>Base</th>
        <th><code>(a red apple:-1.0)</code><br>in <b>Positive</b> Prompt</th>
    </tr>
    <tr>
        <td><img src="./img/moss-base.webp" width=256></td>
        <td><img src="./img/moss-negpip.webp" width=256></td>
    </tr>
</table>

```
a cute cat sitting on a sofa in a living room, a red apple on the table
```

The examples with a positive weight were generated on Forge Neo 2.30 (Euler, MOSS schedule, otherwise the same).

<table>
    <tr>
        <th>This extension <b>disabled</b></th>
        <th>V-Scaling <b>off</b></th>
        <th>V-Scaling <b>on</b> (Strength 1.0)</th>
    </tr>
    <tr>
        <td><img src="./img/moss-weights-ignored.webp" width=256></td>
        <td><img src="./img/moss-vscaling-off.webp" width=256></td>
        <td><img src="./img/moss-vscaling-on.webp" width=256></td>
    </tr>
</table>

```
a cute cat sitting on a sofa in a living room, red theme, (blue theme:2.0)
```

Without this extension, the weight in `(blue theme:2.0)` is ignored and the room comes out entirely red. With it, blue gets a visible push; with V-Scaling on, blue wins.

### Krea 2

Generated with `krea2_turbo_fp8_scaled` on Forge Neo 2.34 (Euler / Simple, 8 steps, CFG 1.0, Shift 1.15, 1024×1024, same seed).

<table>
    <tr>
        <th>Base</th>
        <th><code>(television:-1.0)</code><br>in <b>Positive</b> Prompt</th>
    </tr>
    <tr>
        <td><img src="./img/krea2-base.webp" width=256></td>
        <td><img src="./img/krea2-negpip.webp" width=256></td>
    </tr>
</table>

```
a cute cat sitting on a sofa in a living room
```

The examples with a positive weight were generated on Forge Neo 2.29 (Euler / Normal, otherwise the same).

<table>
    <tr>
        <th>V-Scaling <b>off</b></th>
        <th>V-Scaling <b>on</b> (Strength 1.0)</th>
    </tr>
    <tr>
        <td><img src="./img/krea2-vscaling-off.webp" width=256></td>
        <td><img src="./img/krea2-vscaling-on.webp" width=256></td>
    </tr>
</table>

```
a cute cat sitting on a sofa in a living room, red theme, (blue theme:2.0)
```

With V-Scaling off, red stays dominant and little changes. With V-Scaling on, blue wins, but the overall look of the picture changes as well.

### MiniMax-H3-Image (Experimental)

Generated with `minimax_h3_image_pruned_int8_convrot` and P-H3-Image's text encoder on Forge Neo 2.34 (H3-Image LCM / Simple, 6 steps, CFG 1.0, 2048×2048, same seed).

<table>
    <tr>
        <th>Base</th>
        <th><code>(red fruit:-1)</code><br>at the end of the <b>Positive</b> Prompt</th>
    </tr>
    <tr>
        <td><img src="./img/h3-base.webp" width=256></td>
        <td><img src="./img/h3-negpip.webp" width=256></td>
    </tr>
</table>

```
An apple on the table, daytime.
```

### SD1 / SDXL / Anima

These examples are inherited from the upstream extension.

<table>
    <tr>
        <th>Base</th>
        <th><code>(aqua hair:-1.0)</code><br>in <b>Positive</b> Prompt</th>
        <th><code>(aqua hair:1.5)</code><br>in <b>Negative</b> Prompt</th>
    </tr>
    <tr>
        <td><img src="./img/off.webp" width=256></td>
        <td><img src="./img/negpip.webp" width=256></td>
        <td><img src="./img/neg.webp" width=256></td>
    </tr>
</table>

- **Full Prompts**

```
masterpiece, best quality, high quality, 1girl, solo, hatsune miku, vocaloid, casual, looking at viewer, smile, simple background, white background,
anime screenshot, anime coloring, screencap, flat color, masterpiece, best quality, very aesthetic, absurdres, aesthetic, detailed, beautiful color, amazing quality, highres, safe
Negative prompt: (signature), worst quality, bad quality, low quality, text, name, watermark, (hdr, cinematic, high contrast), logo, username, bad anatomy, bad proportions, extra limbs, extra digit, extra legs, extra legs and arms, disfigured, missing arms, too many fingers, fused fingers, missing fingers, unclear eyes, censored
```

## MOSS-Image Prompt Weighting

- Works with Forge Neo's own MOSS-Image support and with the [moss-image-forge-neo](https://github.com/eduardoabreu81/moss-image-forge-neo) extension; which one is in use is detected automatically
- In a layout made with [Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo) or the JSON Builder, weights written inside a `caption` apply
- If the console prints `NegPiP Disabled (MOSS-Image: ...)`, your version may not be supported. NegPiP has no effect then, but generation keeps working

## Krea 2 Prompt Weighting

- Positive weights are subtle by default. Enable **NegPiP V-Scaling** to make them clearly visible; the picture can change considerably
- Do not use `BREAK`: it is treated like a word with a negative weight
- With a reference image (Krea 2 Reference), weights in the positive prompt have no effect

## MiniMax-H3-Image Prompt Weighting (Experimental)

Negative weights work on MiniMax-H3-Image when it runs through the [pruna-P-H3-Image-forge-neo](https://github.com/aoleg/pruna-P-H3-Image-forge-neo) extension.

- Put the negative words at the end of the prompt, as in `An apple on the table, daytime. (red fruit:-1)`. At the start, they can remove more than you want
- They act more strongly than on the other models. If the effect is too strong, lower the weight to `-0.5` or `-0.2`
- Positive weights, and negative weights stronger than `-1`, only work with **NegPiP V-Scaling** enabled
- The **NegPiP Negative Target** setting is not used; it always works as `Image only`
- While weights are in effect, Forge Neo's **Sparse Attention Integrated** has no effect, and generation runs at the normal speed
- When editing with a reference picture, they may not remove what the reference picture shows
- Only the INT8 checkpoint with P-H3-Image's text encoder has been tested. The [minimax-h3-forge-neo](https://github.com/eduardoabreu81/minimax-h3-forge-neo) extension is supported in the code, but has not been tested with real generations, video included

## More Information

- [What Negative Weights Act On](docs/negative-target.md): how the change of 2026-12 works, with the comparison
- [Technical Details](docs/details.md): how weights are applied on MOSS-Image, Krea 2 and MiniMax-H3-Image, and the differences from hako-mikan's original sd-webui-negpip
