# mimicplay-models

On-device speech-recognition **model packs** for the MimicPlay speech-practice app.

This repo only hosts the packs as GitHub Release assets; the app downloads the one it needs at first use, per language. The tooling that builds the packs is maintained privately.

## What's hosted here

Models are **AI4Bharat IndicConformer** (NeMo CTC) exported to [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)-compatible ONNX and int8-quantized, plus an **English NeMo Conformer-CTC** pack for code-mixed speech.

Each pack is a flat `.tar.gz` containing exactly two files:

```
model.int8.onnx     # int8-quantized ONNX with sherpa-onnx metadata
tokens.txt          # vocabulary in sherpa-onnx format
```

## Release layout

All packs are assets on a single release tagged **`model`**:

```
https://github.com/josephzloty/mimicplay-models/releases/download/model/<asset>
```

| Asset | Contents |
|-------|----------|
| `indicconformer-<key>-int8.tar.gz` | IndicConformer pack; `<key>` is the language code, plus `-v<N>` for revised packs (e.g. `te-v2`) |
| `english-conformer-ctc-int8.tar.gz` | English Conformer-CTC |

Asset names are referenced by the app; do not rename or delete them while app builds that use them are installed.

## Attribution & licensing

Indic models are derived from **AI4Bharat IndicConformer**; the English model from an **NVIDIA NeMo** Conformer-CTC checkpoint. These derived packs are subject to the upstream model licenses and terms — review and comply with the original AI4Bharat / NVIDIA NeMo licenses before redistribution.
