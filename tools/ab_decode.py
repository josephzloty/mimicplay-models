#!/usr/bin/env python3
"""
A/B-decode real recordings with several IndicConformer packs, the way the
MimicPlay app does on device: Silero VAD segmentation (same parameters as
VadEngine.kt) then sherpa-onnx offline NeMo CTC greedy_search.

Use the sherpa-onnx version the app ships (build.gradle.kts) so results match
the phone:  pip install sherpa-onnx==1.13.2 numpy

Usage:
    python tools/ab_decode.py --vad ../mimicplay/android/app/src/main/assets/models/silero_vad.onnx \
        --model old=dist/indicconformer-te/model.int8.onnx \
        --model v2=dist/indicconformer-te-v2/model.int8.onnx \
        --out results.tsv  recordings/*.m4a

Each --model is NAME=path/to/model.onnx; tokens.txt is taken from the same
directory. Non-WAV audio is converted with ffmpeg (must be on PATH).
Output TSV columns: file, segment, start_s, dur_s, model, text
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

SR = 16000


def load_audio(path: Path) -> np.ndarray:
    if path.suffix.lower() != ".wav":
        tmp = Path(tempfile.mkdtemp()) / (path.stem + ".wav")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path),
                        "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", str(tmp)],
                       check=True)
        path = tmp
    with wave.open(str(path)) as w:
        if w.getframerate() != SR or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit(f"{path}: need 16 kHz mono PCM16 (or pass non-wav for ffmpeg)")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def segments(samples: np.ndarray, vad_model: str):
    # Mirrors VadEngine.kt (threshold 0.5, 250 ms silence, 100 ms speech, 4 s max).
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = vad_model
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.25
    cfg.silero_vad.min_speech_duration = 0.10
    cfg.silero_vad.max_speech_duration = 4.0
    cfg.silero_vad.window_size = 512
    cfg.sample_rate = SR
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
    out = []
    win = cfg.silero_vad.window_size
    padded = np.concatenate([samples, np.zeros(SR, dtype=np.float32)])
    for i in range(0, len(padded) - win + 1, win):
        vad.accept_waveform(padded[i:i + win])
        while not vad.empty():
            seg = vad.front
            out.append((seg.start / SR, np.array(seg.samples, dtype=np.float32)))
            vad.pop()
    vad.flush()
    while not vad.empty():
        seg = vad.front
        out.append((seg.start / SR, np.array(seg.samples, dtype=np.float32)))
        vad.pop()
    return out


def recognizer(model_path: Path, threads: int):
    return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(model_path), tokens=str(model_path.parent / "tokens.txt"),
        num_threads=threads, decoding_method="greedy_search", debug=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vad", required=True)
    ap.add_argument("--model", action="append", required=True, help="NAME=model.onnx")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("ab_results.tsv"))
    ap.add_argument("audio", nargs="+", type=Path)
    a = ap.parse_args()

    recs = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        recs[name] = recognizer(Path(path), a.threads)

    rows = []
    for f in a.audio:
        segs = segments(load_audio(f), a.vad)
        print(f"\n== {f.name}: {len(segs)} segments", file=sys.stderr)
        for k, (start, seg) in enumerate(segs):
            line = [f"  #{k:02d} {start:6.2f}s {len(seg) / SR:4.2f}s"]
            for name, rec in recs.items():
                s = rec.create_stream()
                s.accept_waveform(SR, seg)
                rec.decode_stream(s)
                text = s.result.text.strip()
                rows.append((f.name, k, f"{start:.2f}", f"{len(seg) / SR:.2f}", name, text))
                line.append(f"{name}='{text}'")
            print("  ".join(line), file=sys.stderr)

    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("file\tsegment\tstart_s\tdur_s\tmodel\ttext\n")
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")
    print(f"\nwrote {a.out} ({len(rows)} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
