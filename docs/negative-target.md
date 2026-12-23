# What Negative Weights Act On (MOSS-Image, Krea 2)

[日本語版](negative-target_ja.md) | [Back to the README](../README.md#negative-weights-work-better-now-2026-12)

In 2026-12, negative weights such as `(word:-1.0)` became more effective on MOSS-Image and Krea 2. They used to act on both the image and the text (the prompt), and now act on the image only. This page explains how that works. You do not need it to use the extension.

![Before: the reversed word also acts on the text. Now: only on the image](../img/negative-target.webp)

## Why it matters

These models put the prompt and the image in one sequence. Each sampling step runs through dozens of blocks, and in every block each part reads all the others. A negative weight reverses what the word passes on (its attention values), so whatever reads it subtracts the concept.

- `Image + Text` (before): the other words and the word itself read the reversed values too. The text drifts away from what you wrote, and what the image is supposed to subtract gets less clear from block to block
- `Image only` (now): the image reads the reversed values, the text reads the original ones. The text keeps its meaning, and the image keeps subtracting the same concept

The text starts from the same state again in every step, so this happens from block to block within each step, not from step to step. Which parts read the reversed values is simply how the code works. That the concept gets less clear is our interpretation of the results; we have not measured it inside the models.

SD1, SDXL and Anima read the prompt from the image side only, so they always worked like `Image only`.

## The option and the infotext

- In **NegPiP Negative Target**, `Image only` (default) is the current behavior and `Image + Text` the previous one
- `Image only` is recorded in the infotext as `NegPiP-Target: Image-Only`; `Image + Text` is not recorded
- Pasting an infotext selects `Image + Text` if the image used NegPiP without this record, and `Image only` if the record is there. An image without NegPiP leaves the option as it is
- With a negative weight in the prompt, each image takes 0.1 to 0.5 seconds longer (1024×1024 on an RTX 4090)

To use the previous behavior through the API, add this to the request. The `args` are V-Scaling on/off, Strength, and Negative Target.

```json
"alwayson_scripts": {
  "NegPiP": { "args": [false, 1.0, "Image + Text"] }
}
```

## Results

MOSS-Image with `-1.0` on `a red apple` (same seed):

| No negative weight | Before (`Image + Text`) | Now (`Image only`) |
| --- | --- | --- |
| <img src="../img/moss-base.webp" width=256> | <img src="../img/moss-negpip-before.webp" width=256> | <img src="../img/moss-negpip.webp" width=256> |

Before, the cat changed along with the apple. Now only the apple is gone.

About 200 images were compared at 1024×1024 with the same seeds (`krea2_turbo_fp8_scaled`, `moss_image_sft_int8_convrot`, V-Scaling off unless noted).

| Subject | Krea 2 | MOSS-Image |
| --- | --- | --- |
| Apple with `(red fruit:-1)` | before: red parts remain; now: almost entirely green or yellow | before: reddish in all 3, 2 of them washed out; now: green in all 3 |
| The same in the middle of the prompt | before: red parts remain in all 3; now: green or yellow, one with a red spot | before: mixed; now: green or yellow in all 3 |
| Girl with `(long hair:-1)` | effective before and now, but the hair now gets very short and boyish | effective before and now |
| Living room with `(television:-1)` | effective before and now | effective before and now |
| Three negative weights at once | effective before and now | before: an orange tint over all 3 pictures; now: natural colors, but the cat's face is deformed in one |
| Negative weight in the negative prompt | not used at CFG 1 | about the same |

- If it is too strong: on Krea 2, `-0.5` has only a slight effect, and `-0.5` with V-Scaling on is in between. On MOSS-Image, `-0.5` is close to `-1`, with V-Scaling on or off
- Two MOSS-Image pictures made with the new behavior had a deformed subject: the cat above, and a girl at `-0.5`. At `-0.5` the strokes of the whole picture could also turn rough; the way the magnitude was applied caused this, and it has been fixed ([details](details.md#moss-image-prompt-weighting)). The cause of the deformed cat is not known
