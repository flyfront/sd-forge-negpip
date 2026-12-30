# NegPiP / Prompt Weighting for Forge Neo (MOSS-Image, Krea 2, Anima, SD1, SDXL)

[English README](README.md)

Forge Neo で、プロンプトの重みを効かせるための拡張です。

- `(word:-1.0)` と書くと、その要素を絵から取り除けます。CFG 1 でも効きます
- `(word:1.5)` のような強調が効かない MOSS-Image と Krea 2(Krea2)でも、重みを使えるようにします
- SD1、SDXL、Anima でも負の重みを使えます

> [!NOTE]
> [Haoming02 の sd-forge-negpip](https://github.com/Haoming02/sd-forge-negpip)(2026-09-30 にアーカイブ)を引き継いだ個人の fork で、公式の実装ではありません。主に AI の支援で開発しています。

## インストール

Forge Neo の「Extensions → Install from URL」に次の URL を入力し、インストール後に Web UI を再起動してください。

```text
https://github.com/flyfront/sd-forge-negpip
```

NegPiP の原作である hako-mikan 版の [sd-webui-negpip](https://github.com/hako-mikan/sd-webui-negpip) と同時には使えません。入れている場合は、どちらかを無効にしてください。

<details>
<summary>以前に neo-krea2-emphasis などのブランチでインストールした場合</summary>

`neo-krea2-emphasis` は今のところ `neo` と同じ内容で更新されていますが、いずれ更新を止める予定です。`neo-moss` と `neo-krea2` はすでに更新を止めています。`extensions/sd-forge-negpip` の中で `git switch neo` を実行し、`neo` に切り替えてください。

</details>

## hako-mikan 版 sd-webui-negpip との違い

NegPiP の原作である hako-mikan 版も、Forge Neo に対応しています。使うモデルで選んでください(2026-12-30 時点の hako-mikan 版との比較)。

| モデル | この拡張 | hako-mikan 版 |
| --- | --- | --- |
| Krea 2 | 負の重みと正の重み。V-Scaling で強弱を調整できる | 負の重みのみ。強弱は付けられない |
| MiniMax-H3-Image | 試験対応 | 非対応 |
| MOSS-Image | Forge Neo 本体の対応と moss-image-forge-neo 拡張の両方で使える | Forge Neo 本体の対応のみ |
| Z-Image | 非対応 | 対応 |
| Anima | 対応 | 対応 |
| SD1 / SDXL | 対応 | 対応(方式は同じ) |

- Krea 2、MiniMax-H3-Image、moss-image-forge-neo 拡張を使うならこの拡張、Z-Image を使うなら hako-mikan 版が向いています。SD1、SDXL、Anima だけなら hako-mikan 版で足ります
- MOSS-Image と Anima では重みの計算方法が違うため、同じプロンプトでも同じ絵にはなりません。`-1` で比べたところ、MOSS-Image ではこの拡張の方が強く効き、hako-mikan 版の方が元の絵を保つ傾向がありました。Anima の効きはほぼ同じでした(各モデル 1 つ、題材 5 つ、seed 4 つ)

方式の違いは[技術的な詳細](docs/details_ja.md#hako-mikan-版-sd-webui-negpip-との違い)で説明しています。

## 使い方

- 取り除きたいものは、ポジティブプロンプトに `(foo:-1.0)` と書く
- 必ず出したいものは、ネガティブプロンプトに `(bar:-1.0)` と書く。CFG 1 ではネガティブプロンプトが使われないので効かない
- MOSS-Image と Krea 2 で `(word:1.5)` のような強調をもっと効かせたいときは、「NegPiP V-Scaling」を有効にする

## 負の重みが効きやすくなりました(2026-12)

MOSS-Image と Krea 2 で、`(word:-1.0)` がこれまでより効きやすくなりました。「消したいものが残る」「画面全体に色がかぶる、白っぽくなる」といったことが起きにくくなっています。拡張を更新するだけで、この効き方になります。SD1、SDXL、Anima はこれまでと同じです。

MOSS-Image と Krea 2 で負の重みを使った絵は、以前のバージョンとは同じになりません。以前の効き方に戻すこともできます。

- 以前の画像を再現したいときは、その画像の infotext を貼り付ければ、自動で以前の効き方に切り替わります
- 以前の効き方で生成したいときは、txt2img / img2img タブの「NegPiP Negative Target」を `Image + Text` に変えてください
- いつも以前の効き方で使いたいときは、txt2img と img2img の両方で上のように変えてから、「Settings → Defaults」の「Apply」で保存してください。ほかに変えていた値も一緒に保存されるので、先に「View changes」で確認してください

新しい効き方が強すぎるときは、`(word:-0.5)` のように重みを弱めてください。細かく調整したいときは「NegPiP V-Scaling」を有効にしてください。

何を変えたのかは、図と比較結果つきで[別のページ](docs/negative-target_ja.md)にまとめています。

## 作例

### MOSS-Image

`moss_image_sft_int8_convrot`、Forge Neo 2.34 で生成(Euler / Simple、20 steps、CFG 3.0、Shift 5.0、1024×1024、同一シード)。

<table>
    <tr>
        <th>ベース</th>
        <th><code>(a red apple:-1.0)</code><br>をポジティブプロンプトに</th>
    </tr>
    <tr>
        <td><img src="./img/moss-base.webp" width=256></td>
        <td><img src="./img/moss-negpip.webp" width=256></td>
    </tr>
</table>

```
a cute cat sitting on a sofa in a living room, a red apple on the table
```

正の重みの例は、Forge Neo 2.30 で生成(Euler、MOSS スケジュール、ほかは同じ)。

<table>
    <tr>
        <th>この拡張を無効</th>
        <th>V-Scaling オフ</th>
        <th>V-Scaling オン(Strength 1.0)</th>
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

この拡張がないと `(blue theme:2.0)` の重みは無視され、部屋は真っ赤になります。拡張を有効にすると青が目に見えて出てきて、V-Scaling オンでは青が勝ちます。

### Krea 2

`krea2_turbo_fp8_scaled`、Forge Neo 2.34 で生成(Euler / Simple、8 steps、CFG 1.0、Shift 1.15、1024×1024、同一シード)。

<table>
    <tr>
        <th>ベース</th>
        <th><code>(television:-1.0)</code><br>をポジティブプロンプトに</th>
    </tr>
    <tr>
        <td><img src="./img/krea2-base.webp" width=256></td>
        <td><img src="./img/krea2-negpip.webp" width=256></td>
    </tr>
</table>

```
a cute cat sitting on a sofa in a living room
```

正の重みの例は、Forge Neo 2.29 で生成(Euler / Normal、ほかは同じ)。

<table>
    <tr>
        <th>V-Scaling オフ</th>
        <th>V-Scaling オン(Strength 1.0)</th>
    </tr>
    <tr>
        <td><img src="./img/krea2-vscaling-off.webp" width=256></td>
        <td><img src="./img/krea2-vscaling-on.webp" width=256></td>
    </tr>
</table>

```
a cute cat sitting on a sofa in a living room, red theme, (blue theme:2.0)
```

V-Scaling オフでは、赤が強いままほとんど変わりません。V-Scaling オンでは青が勝ちますが、絵全体の雰囲気も変わります。

### MiniMax-H3-Image(試験対応)

`minimax_h3_image_pruned_int8_convrot` と P-H3-Image のテキストエンコーダ、Forge Neo 2.34 で生成(H3-Image LCM / Simple、6 steps、CFG 1.0、2048×2048、同一シード)。

<table>
    <tr>
        <th>ベース</th>
        <th><code>(red fruit:-1)</code><br>をポジティブプロンプトの末尾に</th>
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

元の拡張から引き継いだ作例です。

<table>
    <tr>
        <th>ベース</th>
        <th><code>(aqua hair:-1.0)</code><br>をポジティブプロンプトに</th>
        <th><code>(aqua hair:1.5)</code><br>をネガティブプロンプトに</th>
    </tr>
    <tr>
        <td><img src="./img/off.webp" width=256></td>
        <td><img src="./img/negpip.webp" width=256></td>
        <td><img src="./img/neg.webp" width=256></td>
    </tr>
</table>

- プロンプト全文

```
masterpiece, best quality, high quality, 1girl, solo, hatsune miku, vocaloid, casual, looking at viewer, smile, simple background, white background,
anime screenshot, anime coloring, screencap, flat color, masterpiece, best quality, very aesthetic, absurdres, aesthetic, detailed, beautiful color, amazing quality, highres, safe
Negative prompt: (signature), worst quality, bad quality, low quality, text, name, watermark, (hdr, cinematic, high contrast), logo, username, bad anatomy, bad proportions, extra limbs, extra digit, extra legs, extra legs and arms, disfigured, missing arms, too many fingers, fused fingers, missing fingers, unclear eyes, censored
```

## MOSS-Image のプロンプト重み付け

- Forge Neo 本体の MOSS-Image でも、[moss-image-forge-neo](https://github.com/eduardoabreu81/moss-image-forge-neo) 拡張でも使えます。どちらかは自動で判別します
- [Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo) や JSON Builder で作ったレイアウトでは、`caption` の中に書いた重みが効きます
- コンソールに `NegPiP Disabled (MOSS-Image: ...)` と出たときは、対応していないバージョンの可能性があります。NegPiP は効きませんが、生成はそのままできます

## Krea 2 のプロンプト重み付け

- 正の重みは、そのままではあまり目立ちません。はっきり効かせたいときは「NegPiP V-Scaling」を有効にしてください。絵がかなり変わることがあります
- `BREAK` は負の重みを付けた語として扱われるので、使わないでください
- Krea 2 Reference で参照画像を使うときは、ポジティブプロンプトの重みは効きません

## MiniMax-H3-Image のプロンプト重み付け(試験対応)

[pruna-P-H3-Image-forge-neo](https://github.com/aoleg/pruna-P-H3-Image-forge-neo) 拡張で動かす MiniMax-H3-Image で、負の重みを使えます。

- 負の語はプロンプトの末尾に書いてください(例: `An apple on the table, daytime. (red fruit:-1)`)。先頭に書くと、消したいもの以外まで消えることがあります
- ほかのモデルより強く効きます。効きすぎるときは `-0.5` や `-0.2` に弱めてください
- 正の重みと、`-1` より強い負の重みは、「NegPiP V-Scaling」を有効にしたときだけ使えます
- 「NegPiP Negative Target」の設定は使われず、常に `Image only` として動きます
- 重みが効いている間は、Forge Neo の「Sparse Attention Integrated」による高速化は効かず、通常の速度になります
- 参照画像を使う編集では、参照画像に写っているものは消せないことがあります
- 確認したのは、INT8 のチェックポイントと P-H3-Image のテキストエンコーダの組み合わせだけです。[minimax-h3-forge-neo](https://github.com/eduardoabreu81/minimax-h3-forge-neo) 拡張にも対応させていますが、動画も含めて実際の生成では未確認です

## 詳しい情報

- [負の重みが効く対象](docs/negative-target_ja.md): 2026-12 の変更の仕組みと比較結果
- [技術的な詳細](docs/details_ja.md): MOSS-Image、Krea 2、MiniMax-H3-Image での重みの適用方法、hako-mikan 版の sd-webui-negpip との違い
