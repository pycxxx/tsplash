#!/usr/bin/env python3
"""Writes tests/data/ from the official Transformers code, which the tests do not need.

    pip install transformers torch soundfile librosa
    python tests/make_reference.py functions MODEL_DIR
    python tests/make_reference.py long MODEL_DIR...    # minutes on a CPU, in FP32
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as processing

DATA = Path(__file__).parent / "data"
CLIPS = {
    "en": ["en_us-1852__row_000300", "en_us-1671__row_000110", "en_us-1852__row_000300"],
    "zh": ["cmn_hans_cn-1759__row_000709", "cmn_hans_cn-1972__row_000562", "cmn_hans_cn-1759__row_000709"],
}


def noise(count: int) -> np.ndarray:
    """The signal of unit_tests.mm: noise whose loudness changes every 0.05 s."""
    state, level, out = 1, 0, np.empty(count, np.float32)
    for i in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        if i % 800 == 0:
            level = (state >> 20) + 1
        out[i] = ((((state >> 16) - 32768) * level) >> 12) / 32768
    return out


def functions(model: str):
    extractor = AutoProcessor.from_pretrained(model).feature_extractor
    result = {"normal": {}, "splits": {}, "joins": []}
    for count in (16, 100, 1603):
        torch.manual_seed(count)
        result["normal"][str(count)] = torch.randn(count)[-20:].tolist()
    audio = noise(12345)
    mel = extractor(audio, sampling_rate=16000, return_tensors="pt")["input_features"][0]
    frames = len(audio) // 160
    mel = (mel if mel.shape[-1] == 128 else mel.T)[:frames].contiguous().numpy().astype("<f4")
    result["mel"] = {"samples": len(audio), "values": base64.b64encode(mel.tobytes()).decode()}
    for count in (560000, 560001, 1700000):
        chunks = extractor._split_audio_chunks_energy(torch.tensor(noise(count)))
        result["splits"][str(count)] = [len(chunk) for chunk in chunks]
    for texts in (["a b", "", "c"], ["你好，", "世界。"], ["カタカナ", "abc"], ["abcd", "漢字"], ["한국어", "문장"], ["é́é", "漢字漢"]):
        spaced = processing.CohereAsrV2Processor._reassemble_chunk_texts(texts, [(0, i) for i in range(len(texts))], " ")[0]
        joined = processing.CohereAsrV2Processor._reassemble_chunk_texts(texts, [(0, i) for i in range(len(texts))], "")[0]
        result["joins"].append({
            "texts": texts, "en": spaced, "zh": joined,
            "": joined if processing._is_chinese_or_japanese_script(joined) else spaced,
        })
    (DATA / "functions.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")


def long(models: list[str]):
    path = DATA / "long.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    for name in models:
        processor = AutoProcessor.from_pretrained(name)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(name, dtype=torch.float32).eval()
        cases = []
        for language, clips in CLIPS.items():
            audio = np.concatenate([sf.read(f"{name}/tests/audio/{c}.wav", dtype="float32")[0] for c in clips])
            for request in (language, None):
                inputs = processor.apply_transcription_request(audio, language=request, return_tensors="pt")
                index = inputs.pop("audio_chunk_index")
                with torch.inference_mode():
                    ids = model.generate(**inputs)
                text = processor.decode(ids, skip_special_tokens=True, audio_chunk_index=index)[0]
                cases.append({"clips": clips, "language": request or "", "chunks": len(index), "text": text})
                print(cases[-1], flush=True)
        result[str(json.loads((Path(name) / "config.json").read_text())["decoder_config"]["num_hidden_layers"])] = cases
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["functions"] and len(sys.argv) == 3:
        functions(sys.argv[2])
    elif sys.argv[1:2] == ["long"] and len(sys.argv) > 2:
        long(sys.argv[2:])
    else:
        sys.exit(__doc__)
