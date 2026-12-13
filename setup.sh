#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
mkdir -p runtime reports
export HF_HOME="$PWD/runtime/huggingface" HF_HUB_DISABLE_TELEMETRY=1
unset HF_HUB_OFFLINE
if [[ ! -x runtime/pron/bin/python ]]; then
    "${PYTHON:-python3.12}" -m venv runtime/pron
fi
py=runtime/pron/bin/python
if ! "$py" -c 'import numpy, huggingface_hub, openpronounce as op; assert op.__version__ == "1.1.0"' 2>/dev/null; then
    "$py" -m pip install 'openpronounce==1.1.0' numpy huggingface_hub
fi
"$py" -m pip check
if [[ ! -x runtime/ffmpeg ]]; then
    command -v ffmpeg >/dev/null || { echo "Install ffmpeg first" >&2; exit 1; }
    ln -sf "$(command -v ffmpeg)" runtime/ffmpeg
fi
src="${WHISPER_SOURCE:-$PWD/runtime/whisper.cpp}"
build="$PWD/runtime/build"
if [[ ! -d "$src" ]]; then
    git clone --depth 1 --branch v1.8.7 https://github.com/ggml-org/whisper.cpp.git "$src"
fi
if [[ ! -x runtime/whisper-cli || ! -x runtime/vad ]]; then
    cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
        -DGGML_METAL=OFF -DGGML_OPENMP=OFF -DWHISPER_BUILD_TESTS=OFF \
        -DWHISPER_BUILD_EXAMPLES=ON -DWHISPER_BUILD_SERVER=OFF
    cmake --build "$build" --config Release --target whisper-cli --parallel 4
    ln -sf "$build/bin/whisper-cli" runtime/whisper-cli
    clang -Wall -Wextra -I "$src/include" -I "$src/ggml/include" vad.c \
        -L "$build/src" -lwhisper -Wl,-rpath,"$build/src" -o runtime/vad
fi
"$py" download_models.py
"$py" -B test_analyze.py
export HF_HUB_OFFLINE=1 PATH="$PWD/runtime:$PATH"
tmp="$(mktemp -d)"
trap 'rm -f "$tmp/sample.wav" "$tmp/check.json"; rmdir "$tmp"' EXIT
phrase="And so my fellow Americans ask not what your country can do for you ask what you can do for your country"
ffmpeg -v error -i "$src/samples/jfk.wav" -ar 16000 -ac 1 "$tmp/sample.wav"
runtime/whisper-cli -ng -m runtime/ggml-small.en.bin -f "$tmp/sample.wav" >/dev/null
for mode in repeat free; do
    args=("$tmp/sample.wav")
    if [[ $mode == repeat ]]; then args+=("$phrase" "$tmp/sample.wav"); fi
    "$py" phonetics.py "${args[@]}" > "$tmp/check.json"
    "$py" -c 'import json,sys; assert json.load(open(sys.argv[1]))["scores"]' "$tmp/check.json"
done
touch runtime/pron/ready
echo "Ready. Try ./run --help"
