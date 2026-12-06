#!/usr/bin/env python3
"""
Restrict an exported IndicConformer CTC pack to ONE language's tokens.

Why: the per-language AI4Bharat checkpoints share a 22-language aggregate
vocabulary (22 x 256 tokens + blank = 5633 CTC classes). Our June export kept
all 5633 outputs, and sherpa-onnx greedy search then picks the best token
across ALL languages. AI4Bharat's own decoder masks logits to the target
language's slice. Slicing the final CTC Conv to that slice (+ blank) is the
exact equivalent: LogSoftmax then renormalises over the language only.

Input : a pack dir with the fp32 model.onnx (+ tokens.txt) from
        export_indicconformer.py.
Output: <out>/model.onnx (sliced fp32), <out>/tokens.txt (renumbered), and one
        or more int8 variants:
          model.int8.onnx        MatMul-only dynamic int8 (sherpa-onnx's own
                                 NeMo recipe; Conv layers stay fp32)
          model.int8-all.onnx    all-ops int8, per-channel (smaller; A/B only)

Usage:
    python tools/slice_language_head.py --src dist/indicconformer-te \
        --out dist/indicconformer-te-v2 --lang te
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

# Token-id slice of each language in the aggregate vocab. Only verified
# languages are listed; add others after checking tokens.txt / device output.
LANG_SLICES = {
    "te": (5120, 5376),  # ids 5120..5375 ('<unk>' .. '౥'), verified 2026-12-06
}

CTC_WEIGHT = "ctc_decoder.decoder_layers.0.weight"
CTC_BIAS = "ctc_decoder.decoder_layers.0.bias"


def read_tokens(path: Path) -> list[str]:
    toks = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        sym, idx = line.rsplit(" ", 1)
        assert int(idx) == i, f"tokens.txt not contiguous at line {i}"
        toks.append(sym)
    return toks


def slice_model(src: Path, out: Path, lang: str) -> int:
    lo, hi = LANG_SLICES[lang]
    tokens = read_tokens(src / "tokens.txt")
    blank = len(tokens) - 1
    assert tokens[blank] in ("<blk>", "<blank>"), tokens[blank]
    keep = list(range(lo, hi)) + [blank]

    model = onnx.load(str(src / "model.onnx"))
    inits = {i.name: i for i in model.graph.initializer}
    for name in (CTC_WEIGHT, CTC_BIAS):
        arr = numpy_helper.to_array(inits[name])
        assert arr.shape[0] == len(tokens), (name, arr.shape)
        inits[name].CopyFrom(numpy_helper.from_array(arr[keep], name))

    out_dim = model.graph.output[0].type.tensor_type.shape.dim[-1]
    out_dim.ClearField("dim_param")
    out_dim.dim_value = len(keep)

    meta = {p.key: p for p in model.metadata_props}
    meta["vocab_size"].value = str(len(keep))
    note = f" | CTC head sliced to '{lang}' ids {lo}-{hi - 1} + blank"
    if "comment" in meta:
        meta["comment"].value += note
    else:
        onnx.helper.set_model_props(model, {"comment": note.strip(" |")})

    onnx.checker.check_model(model)
    out.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out / "model.onnx"))

    with open(out / "tokens.txt", "w", encoding="utf-8", newline="\n") as f:
        for new_id, old_id in enumerate(keep):
            f.write(f"{tokens[old_id]} {new_id}\n")
    print(f"  sliced: {len(tokens)} -> {len(keep)} classes")
    return len(keep)


def copy_metadata(src: Path, dst: Path) -> None:
    """quantize_dynamic drops metadata_props; sherpa-onnx needs them."""
    s = onnx.load(str(src), load_external_data=False)
    d = onnx.load(str(dst))
    del d.metadata_props[:]
    d.metadata_props.extend(s.metadata_props)
    onnx.save(d, str(dst))


def quantize(out: Path, variants: list[str]) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    fp32 = out / "model.onnx"
    if "matmul" in variants:
        dst = out / "model.int8.onnx"
        quantize_dynamic(str(fp32), str(dst), op_types_to_quantize=["MatMul"],
                         weight_type=QuantType.QInt8)
        copy_metadata(fp32, dst)
        print(f"  {dst.name}: {dst.stat().st_size / 1e6:.1f} MB (MatMul-only)")
    if "all" in variants:
        dst = out / "model.int8-all.onnx"
        quantize_dynamic(str(fp32), str(dst), per_channel=True,
                         weight_type=QuantType.QInt8)
        copy_metadata(fp32, dst)
        print(f"  {dst.name}: {dst.stat().st_size / 1e6:.1f} MB (all ops, per-channel)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lang", required=True, choices=sorted(LANG_SLICES))
    ap.add_argument("--variants", default="matmul,all",
                    help="comma list of int8 variants: matmul, all")
    a = ap.parse_args()
    if a.src.resolve() == a.out.resolve():
        raise SystemExit("--out must differ from --src")
    print(f"[slice] {a.src} -> {a.out} ({a.lang})")
    slice_model(a.src, a.out, a.lang)
    quantize(a.out, [v.strip() for v in a.variants.split(",") if v.strip()])
    for extra in ("README.md", "LICENSE"):
        if (a.src / extra).exists():
            shutil.copy2(a.src / extra, a.out / extra)


if __name__ == "__main__":
    main()
