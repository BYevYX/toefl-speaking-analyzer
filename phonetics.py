"""Offline OpenPronounce entry point. Never synthesize a remote reference."""
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = str(Path(__file__).resolve().parent / "runtime/huggingface")
from openpronounce import assess, load_audio

def main():
    audio = load_audio(sys.argv[1])
    if len(sys.argv) == 4:
        text = sys.argv[2].strip()
        if not text:
            raise ValueError("Empty reference")
        result = assess(audio, text, reference_audio=load_audio(sys.argv[3]))
    elif len(sys.argv) == 2:
        result = assess(audio)
    else:
        raise ValueError("Expected audio and optional text plus reference audio")
    print(json.dumps(result, default=lambda x: x.tolist()))

if __name__ == "__main__":
    main()
