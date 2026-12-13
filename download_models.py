"""Fetch missing English model files. Analysis runs with the network disabled for HF."""
import hashlib
import os
import shutil
from pathlib import Path

R = Path(__file__).resolve().parent / "runtime"
os.environ["HF_HOME"] = str(R / "huggingface")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
from huggingface_hub import hf_hub_download

WHISPER = "c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d"
SILERO = "2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987"
COMMON = ["config.json", "preprocessor_config.json", "vocab.json", "pytorch_model.bin"]
MODELS = {
    "facebook/wav2vec2-large-960h": COMMON + ["tokenizer_config.json", "special_tokens_map.json"],
    "facebook/wav2vec2-lv-60-espeak-cv-ft": COMMON,
}

def verified(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest

def fetch(repo, filename):
    try:
        return hf_hub_download(repo, filename, local_files_only=True)
    except FileNotFoundError:
        return hf_hub_download(repo, filename)

def install_binary(path, digest, source):
    if verified(path, digest):
        return
    tmp = path.with_suffix(".part")
    shutil.copyfile(source(), tmp)
    if not verified(tmp, digest):
        tmp.unlink()
        raise ValueError(f"SHA256 mismatch for {path.name}")
    tmp.replace(path)

def main():
    R.mkdir(exist_ok=True)
    install_binary(R / "silero.bin", SILERO,
                   lambda: Path(os.getenv("WHISPER_SOURCE", R / "whisper.cpp")) / "models/for-tests-silero-v6.2.0-ggml.bin")
    install_binary(R / "ggml-small.en.bin", WHISPER,
                   lambda: fetch("ggerganov/whisper.cpp", "ggml-small.en.bin"))
    for repo, files in MODELS.items():
        for filename in files:
            fetch(repo, filename)
        print(f"Cached {repo}")

if __name__ == "__main__":
    main()
