"""한국어와 영어가 섞인 말 받아쓰기 비교.

    uv pip install --python .venv/bin/python pyarrow soundfile rapidfuzz
    .venv/bin/python bench/run_mixed.py 0          # 0~3 번 녹음 하나씩(100~120초짜리)

자료는 사람이 섞어 말한 HiKE(Apache-2.0, 235MB)다. 아래 주소에서 받아 ~/.cache/voicescribe-bench/data/hike.parquet 에 둔다.
https://huggingface.co/datasets/thetaone-ai/HiKE

60문장(문장마다 섞임 20, 구절 20, 낱말 20)을 골라 15문장씩 쉼을 두고 이어 붙인다. 한글은 글자로, 영어는 낱말로 센다.
'benchmark' 를 '벤치마크' 로 적은 것처럼 자료에 외래어로 표시된 말은 맞힌 것으로 본다.
"""

from __future__ import annotations

import io
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voicescribe.audio import AudioBuffer  # noqa: E402
from voicescribe.engines.base import TranscribeOptions  # noqa: E402

DATA = Path.home() / ".cache/voicescribe-bench/data/hike.parquet"
RATE = 16000
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[가-힣]|[^\W\d_a-z가-힣]")


def tokens(text: str, loanwords: list[dict[str, str]]) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    for pair in sorted(loanwords, key=lambda pair: -len(pair["Korean"])):
        text = text.replace(pair["Korean"].lower(), f" {pair['English'].lower()} ")
    return _TOKEN.findall(re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text))


def is_english(token: str) -> bool:
    return token.isascii() and token[0].isalpha()


def recordings() -> list[tuple[np.ndarray, list[dict]]]:
    import pyarrow.parquet as pq
    import soundfile as sf

    rows = pq.read_table(DATA).to_pylist()
    random.seed(7)

    def pick(level: str, categories: tuple[str, ...]) -> list[dict]:
        pool = [row for row in rows if row["cs_level"] == level and row["category"] in categories]
        random.shuffle(pool)
        return pool[:20]

    wide = ("business", "everyday conversation", "software development", "travel and culture")
    chosen = pick("sentence", wide) + pick("phrase", ("business",)) + pick("word", ("business",))
    random.shuffle(chosen)
    made = []
    for number in range(4):
        part = chosen[number * 15 : number * 15 + 15]
        audio: list[np.ndarray] = []
        for row in part:
            samples, _ = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            samples = samples * (0.08 / max(1e-4, float(np.sqrt((samples**2).mean()))))
            audio += [samples, np.zeros(int(RATE * random.choice([0.2, 0.4, 0.7, 1.2])), "float32")]
        whole = np.clip(np.concatenate(audio), -1, 1)
        whole += np.random.default_rng(number).normal(0, 0.002, len(whole)).astype("float32")
        made.append((whole, part))
    return made


def main() -> None:
    from rapidfuzz.distance import Levenshtein

    from voicescribe.engines.faster_whisper_engine import FasterWhisperEngine

    samples, rows = recordings()[int(sys.argv[1]) if len(sys.argv) > 1 else 0]
    options = TranscribeOptions(model="large-v3-turbo", extra={"languages": ["ko", "en"]})
    started = time.time()
    result = FasterWhisperEngine().transcribe(AudioBuffer(samples=samples, sample_rate=RATE, source="hike"), options)
    used = time.time() - started

    loanwords = [pair for row in rows for pair in json.loads(row["loanwords"] or "[]")]
    right = tokens(" ".join(row["text"] for row in rows), loanwords)
    heard = tokens(" ".join(segment.text for segment in result.segments), loanwords)
    edits = Levenshtein.editops(right, heard)
    wrong = [right[edit.src_pos] for edit in edits if edit.tag != "insert"]
    english = sum(map(is_english, right))
    print("\n".join(f"{segment.start:6.1f}  {segment.text}" for segment in result.segments))
    print(
        f"영어 {english}낱말 중 틀림 {sum(map(is_english, wrong))} | "
        f"한글 {len(right) - english}자 중 틀림 {sum(not is_english(token) for token in wrong)} | "
        f"덧붙음 {sum(edit.tag == 'insert' for edit in edits)} | {used:.0f}초 걸림(녹음 {len(samples) / RATE:.0f}초)"
    )


if __name__ == "__main__":
    main()
