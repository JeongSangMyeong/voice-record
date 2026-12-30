"""faster-whisper(CTranslate2) 기반 엔진 — 기본값이자 권장 엔진.

무료, 로컬 실행, 100개 언어 지원, GPU 없이 CPU 만으로도 동작한다.
모델은 처음 실행할 때 Hugging Face 에서 자동으로 내려받아 캐시에 저장된다.
"""

from __future__ import annotations

import os
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import replace
from itertools import groupby
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from ..types import Segment, TranscriptionResult, Word
from .base import (
    EngineNotAvailableError,
    ProgressCallback,
    TranscribeOptions,
    TranscriptionEngine,
    report,
)

if TYPE_CHECKING:
    from ..audio import AudioBuffer

#: 크기/속도/정확도 균형. 용량은 Hugging Face Hub 에서 직접 확인한 model.bin 실제 크기다.
#: 괄호 안은 실제 저장소 이름 — 사내망에서 미리 받아야 할 때 필요하다.
MODEL_CATALOG: dict[str, str] = {
    "tiny": "가장 빠름 / 정확도 낮음 (75MB)",
    "base": "빠름 / 무난 (145MB)",
    "small": "보통 / 쓸 만함 (484MB)",
    "medium": "느림 / 좋음 (1.53GB)",
    "large-v3": "가장 느림 / 가장 정확 (3.09GB)",
    "large-v3-turbo": "large-v3 보다 훨씬 빠르고 정확도는 비슷 (1.62GB, 추천)",
    "distil-large-v3": "영어 전용 고속 모델 (1.51GB)",
}

#: 모델 이름 -> Hugging Face 저장소. faster-whisper 가 내부적으로 쓰는 매핑과 같다.
#: 방화벽 안내 메시지에 쓰기 위해 들고 있는다(모두 MIT 라이선스임을 확인했다).
MODEL_REPOS: dict[str, str] = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
}

#: 내려받는 크기(MB). 받는 동안 얼마나 남았는지 알려 줄 때 쓴다.
MODEL_MEGABYTES: dict[str, int] = {
    "tiny": 75,
    "base": 145,
    "small": 484,
    "medium": 1530,
    "large-v3": 3090,
    "large-v3-turbo": 1620,
}

#: 여러 언어가 섞인 녹음에서 토막마다 언어를 가리는 모델. tiny 는 영어 낱말이 섞인 한국어 문장
#: ("신규 service의 ROI 분석을 위해…")을 영어로 봐서 문장이 통째로 사라졌다(2026-12-30, HiKE 60문장).
LANGUAGE_MODEL = "small"
#: 이보다 짧은 소리("네", "음")는 언어를 믿을 수 없어 앞뒤 말을 따른다(초).
_MIN_LANGUAGE_SECONDS = 1.0
#: 후보 언어의 확률이 이보다 낮아도 앞뒤 말을 따른다. 한국어 전화 녹음의 1초짜리 맞장구는 어느 나라 말도 아닌 것처럼
#: 나오고(0.02~0.21), 그대로 영어로 들으면 하지 않은 말을 지어낸다. 진짜 영어는 2초가 넘으면 0.23 이상이었다.
_SURE_CHANCE = 0.15
_SURE_CHANCE_SHORT = 0.4  # 2초보다 짧은 토막
#: Whisper 는 30초씩 듣고, 짧게 넣어도 30초어치 시간이 든다. 같은 언어 토막을 이 길이까지 모아 한 번에 듣는다(초).
_PACK_SECONDS = 28.0
#: 모은 토막 사이에 두는 쉼(초). 없으면 앞뒤 문장이 한 문장으로 붙는다.
_PACK_GAP_SECONDS = 0.4
#: 사람이 낼 수 없는 빠르기(1초에 글자 수). 말이 끝난 자리에 지어낸 "감사합니다." 는 0.1초 안에 나온 것으로 적힌다.
_IMPOSSIBLE_CHARS_PER_SECOND = 30.0
#: 같은 말을 되풀이하는 글은 압축하면 많이 줄어든다. 이 배수를 넘으면 지어낸 것으로 본다(Whisper 기본값과 같다).
_LOOP_COMPRESSION = 2.4
#: 섞어 말하는 본보기. 없으면 영어 낱말을 한글로 옮겨 적는다("stakeholder들과" → "스테이콜더들과").
#: 소리가 작고 흐린 녹음에서는 본보기 탓에 영어를 되풀이해 지어내기도 해서, 그때는 빼고 다시 듣는다.
_MIXED_EXAMPLES = {
    frozenset({"ko", "en"}): "이번 shipment는 다음 주에 나갑니다. Could you confirm the price by Friday?",
}

#: CPU 에서 안전하게 쓸 수 있는 연산 타입 우선순위.
_CPU_COMPUTE_FALLBACKS = ("int8", "float32")


class FasterWhisperEngine(TranscriptionEngine):
    """faster-whisper 래퍼."""

    name = "faster-whisper"
    description = "무료·로컬 Whisper (CTranslate2 최적화). CPU 에서도 쓸 만한 속도."
    needs_download = True

    def __init__(self) -> None:
        # (모델명, device, compute_type) 조합별로 모델을 재사용한다.
        self._cache: dict[tuple[str, str, str, int], Any] = {}

    def is_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return False
        return True

    def install_hint(self) -> str:
        return (
            "설치 방법:\n"
            "  pip install \"voicescribe[stt]\"\n"
            "  (또는 직접: pip install faster-whisper)\n"
            "GPU 없이 CPU 만으로도 동작합니다."
        )

    def available_models(self) -> list[str]:
        return list(MODEL_CATALOG)

    # ------------------------------------------------------------------ #

    def _resolve_device(self, options: TranscribeOptions) -> tuple[str, str]:
        """device/compute_type 을 실제 값으로 확정한다."""
        device = options.device
        if device == "auto":
            device = "cuda" if _cuda_available() else "cpu"

        compute_type = options.compute_type
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"
        return device, compute_type

    def _load_model(self, options: TranscribeOptions) -> Any:
        """모델을 불러온다(같은 설정이면 캐시 재사용). 실패 시 안전한 조합으로 폴백."""
        from faster_whisper import WhisperModel

        device, compute_type = self._resolve_device(options)
        threads = options.cpu_threads or min(8, os.cpu_count() or 4)
        key = (options.model, device, compute_type, threads)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        candidates = [compute_type]
        if device == "cpu":
            candidates += [c for c in _CPU_COMPUTE_FALLBACKS if c != compute_type]

        last_error: Exception | None = None
        for candidate in candidates:
            try:
                model = WhisperModel(
                    options.model,
                    device=device,
                    compute_type=candidate,
                    cpu_threads=threads,
                    download_root=options.download_root,
                )
            except Exception as exc:  # 연산타입 미지원, 다운로드 실패 등
                last_error = exc
                continue
            self._cache[(options.model, device, candidate, threads)] = model
            return model

        repo = MODEL_REPOS.get(options.model)
        manual = (
            f"\n  * 직접 받으려면: https://huggingface.co/{repo}\n"
            "    폴더째 받아서 그 경로를 -m 옵션에 넘기면 됩니다."
            if repo
            else ""
        )
        raise EngineNotAvailableError(
            f"모델 '{options.model}' 을(를) 불러오지 못했습니다: {last_error}\n"
            "확인할 것:\n"
            "  1) 인터넷 연결 (첫 실행 때 모델을 내려받습니다)\n"
            "  2) 디스크 여유 공간\n"
            f"  3) 모델 이름 (사용 가능: {', '.join(MODEL_CATALOG)})\n"
            "  * 사내망이라면 HF_ENDPOINT 환경변수나 --download-root 옵션을 확인하세요."
            f"{manual}"
        )

    # ------------------------------------------------------------------ #

    def _transcribe_mixed(
        self,
        model: Any,
        audio: AudioBuffer,
        options: TranscribeOptions,
        languages: list[str],
        progress: ProgressCallback | None,
    ) -> TranscriptionResult:
        """여러 언어가 섞인 녹음. 말 토막마다 언어를 가리고, 같은 언어끼리 모아 들은 뒤 제자리에 돌려놓는다.

        Whisper 는 30초를 한 언어로만 듣는다. 한국어와 영어가 번갈아 나오면 한쪽 문장을 통째로
        빠뜨린다(2026-12-30: 영어 네 문장 가운데 세 문장이 사라짐, multilingual 옵션도 같았음).
        """
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        rate = audio.sample_rate
        found = get_speech_timestamps(
            audio.samples,
            VadOptions(min_silence_duration_ms=300, speech_pad_ms=200, max_speech_duration_s=20),
        )
        chunks = [(int(c["start"]), int(c["end"])) for c in found]
        report(progress, 0.03, f"모델 준비 중… ({LANGUAGE_MODEL})")
        listener = self._load_model(replace(options, model=LANGUAGE_MODEL)) if chunks else None
        shortest = int(_MIN_LANGUAGE_SECONDS * rate)
        guesses: list[str | None] = []  # 확실한 것만
        leanings: list[str | None] = []  # 확실하지 않아도 더 그럴듯한 쪽
        for number, (start, end) in enumerate(chunks):
            report(progress, 0.04 + 0.05 * number / len(chunks), "어느 나라 말인지 가리는 중")
            guess = likely = None
            if end - start >= shortest:
                likely, chance = _guess_language(listener, audio.samples[start:end], languages)
                if chance >= (_SURE_CHANCE_SHORT if end - start < 2 * rate else _SURE_CHANCE):
                    guess = likely
            guesses.append(guess)
            leanings.append(likely)
        packs = pack_by_language(
            chunks, _settle(guesses, leanings), languages[0], int(_PACK_SECONDS * rate), int(_PACK_GAP_SECONDS * rate)
        )

        report(progress, 0.10, "음성 분석 시작")
        example = _MIXED_EXAMPLES.get(frozenset(languages))
        prompts = [options.initial_prompt]
        if example:
            prompts.insert(0, " ".join(filter(None, [example, options.initial_prompt])))
        speech = sum(end - start for start, end in chunks) or 1
        done = 0
        heard: dict[str, int] = {}
        segments: list[Segment] = []
        for language, pieces in packs:
            samples, starts = _join(audio.samples, pieces, int(_PACK_GAP_SECONDS * rate))
            for prompt in prompts:
                found_iter, _ = model.transcribe(
                    samples,
                    language=language,
                    task=options.task,
                    beam_size=options.beam_size,
                    vad_filter=False,
                    word_timestamps=True,  # 모은 토막을 제자리로 돌려놓는 데 쓴다.
                    initial_prompt=prompt,
                    temperature=options.temperature,
                    condition_on_previous_text=False,
                )
                raws = list(found_iter)
                if not any((getattr(raw, "compression_ratio", None) or 0) > _LOOP_COMPRESSION for raw in raws):
                    break
            for raw in raws:
                if not _is_made_up(raw):
                    segments.extend(_put_back(raw, pieces, starts, rate, options.word_timestamps))
            length = sum(end - start for start, end in pieces)
            heard[language] = heard.get(language, 0) + length
            done += length
            report(
                progress,
                0.10 + 0.85 * done / speech,
                f"말소리 {_mmss(speech / rate)} 가운데 {_mmss(done / rate)} 처리함",
            )

        segments.sort(key=lambda segment: segment.start)
        for index, segment in enumerate(segments):
            segment.index = index
        report(progress, 0.97, "정리 중")
        return TranscriptionResult(
            segments=segments,
            language=max(heard, key=heard.__getitem__) if heard else languages[0],
            duration=audio.duration,
            engine=self.name,
            model=options.model,
            source=audio.source,
        )

    def transcribe(
        self,
        audio: AudioBuffer,
        options: TranscribeOptions,
        progress: ProgressCallback | None = None,
    ) -> TranscriptionResult:
        self.ensure_available()
        report(progress, 0.02, f"모델 준비 중… ({options.model})")
        model = self._load_model(options)

        languages = [str(code) for code in options.extra.get("languages") or ()]  # type: ignore[attr-defined]
        if len(languages) > 1:
            return self._transcribe_mixed(model, audio, options, languages, progress)

        report(progress, 0.10, "음성 분석 시작")
        vad_parameters = {"min_silence_duration_ms": 500}
        vad_parameters.update(options.extra.get("vad_parameters", {}) or {})  # type: ignore[arg-type]

        # faster-whisper 는 numpy float32 배열을 그대로 받는다(파일 재디코딩 불필요).
        segments_iter, info = model.transcribe(
            audio.samples,
            language=options.language,
            task=options.task,
            beam_size=options.beam_size,
            vad_filter=options.vad_filter,
            vad_parameters=vad_parameters,
            word_timestamps=options.word_timestamps,
            initial_prompt=options.initial_prompt,
            temperature=options.temperature,
            condition_on_previous_text=options.condition_on_previous_text,
        )

        # 중요: segments_iter 는 제너레이터다. 소비해야 실제 인식이 진행된다.
        total = float(getattr(info, "duration", 0.0)) or audio.duration or 1.0
        segments: list[Segment] = []
        for raw in segments_iter:
            words = [
                Word(
                    start=float(w.start),
                    end=float(w.end),
                    word=str(w.word),
                    probability=float(getattr(w, "probability", 0.0) or 0.0),
                )
                for w in (getattr(raw, "words", None) or [])
            ]
            segments.append(
                Segment(
                    index=len(segments),
                    start=float(raw.start),
                    end=float(raw.end),
                    text=str(raw.text).strip(),
                    words=words,
                    avg_logprob=_maybe_float(getattr(raw, "avg_logprob", None)),
                    no_speech_prob=_maybe_float(getattr(raw, "no_speech_prob", None)),
                )
            )
            # 진행률은 10%~95% 구간에 매핑한다.
            report(
                progress,
                0.10 + 0.85 * min(1.0, float(raw.end) / total),
                f"{_mmss(raw.end)} / {_mmss(total)} 처리 중",
            )

        report(progress, 0.97, "정리 중")
        return TranscriptionResult(
            segments=segments,
            language=str(getattr(info, "language", options.language or "unknown")),
            language_probability=_maybe_float(getattr(info, "language_probability", None)),
            duration=float(getattr(info, "duration", audio.duration)),
            engine=self.name,
            model=options.model,
            source=audio.source,
        )

def _settle(guesses: Sequence[str | None], leanings: Sequence[str | None]) -> list[str | None]:
    """언어가 바뀌는 자리에 낀 불확실한 토막은 더 그럴듯한 쪽으로 정한다.

    앞뒤가 같은 언어면 None 으로 두어 그 언어를 따르게 한다. 한 언어로만 말한 녹음에서 다른 언어를 지어내지 않게 하려는 것이다.
    """
    settled = list(guesses)
    for number, leaning in enumerate(leanings):
        if guesses[number] is None and leaning:
            before = next((guess for guess in reversed(guesses[:number]) if guess), None)
            after = next((guess for guess in guesses[number + 1:] if guess), None)
            if before and after and before != after:
                settled[number] = leaning
    return settled


def pack_by_language(
    chunks: Sequence[tuple[int, int]], guesses: Sequence[str | None], fallback: str, longest: int, gap: int
) -> list[tuple[str, list[tuple[int, int]]]]:
    """말 토막들을 같은 언어끼리 longest 길이까지 모아 (언어, 토막들) 로 묶는다.

    사이에 다른 언어가 끼어도 같은 묶음에 넣는다. 말이 자주 바뀌는 회의에서 듣는 횟수가 늘지 않게 하려는 것이다.
    언어를 모르는 토막(None)은 쉼이 더 짧은 쪽, 곧 가장 가까운 토막의 언어를 따른다. 아는 토막이 없으면 fallback.
    """
    known = [(start, end, guess) for (start, end), guess in zip(chunks, guesses, strict=True) if guess]
    packs: list[tuple[str, list[tuple[int, int]]]] = []
    open_packs: dict[str, tuple[list[tuple[int, int]], int]] = {}
    for (start, end), guess in zip(chunks, guesses, strict=True):
        length = end - start
        nearest = min(known, key=lambda near: max(near[0] - end, start - near[1]), default=(0, 0, fallback))
        language = guess or nearest[2]
        pieces, filled = open_packs.get(language, ([], 0))
        if not pieces or filled + gap + length > longest:
            pieces, filled = [], -gap
            packs.append((language, pieces))
        pieces.append((start, end))
        open_packs[language] = (pieces, filled + gap + length)
    return packs


def _guess_language(model: Any, samples: Any, languages: Sequence[str]) -> tuple[str, float]:
    """후보 언어 가운데 어느 쪽인지와 그 확률. 토막 길이만큼만 들어서 30초를 채워 듣는 것보다 몇 배 빠르다."""
    import numpy as np

    features = model.feature_extractor(samples)[..., :3000]
    # 너무 짧은 창은 판정이 흔들린다. 뒤에 1초를 비우고 적어도 5초는 되게 한다(1초가 100칸).
    width = min(3000, max(500, features.shape[-1] + 100))
    features = np.pad(features, ((0, 0), (0, max(0, width - features.shape[-1]))))[..., :width]
    chances = {token[2:-2]: chance for token, chance in model.model.detect_language(model.encode(features))[0]}
    likely = max(languages, key=lambda code: chances.get(code, 0.0))
    return likely, chances.get(likely, 0.0)


def _join(samples: Any, pieces: Sequence[tuple[int, int]], gap: int) -> tuple[Any, list[int]]:
    """토막들을 쉼을 두고 이어 붙인다. 이어 붙인 소리와 토막마다의 시작 자리를 돌려준다."""
    import numpy as np

    silence = np.zeros(gap, dtype=np.float32)
    parts: list[Any] = []
    starts: list[int] = []
    at = 0
    for start, end in pieces:
        starts.append(at)
        parts += [samples[start:end], silence]
        at += end - start + gap
    return np.concatenate(parts[:-1]), starts


def _is_made_up(raw: Any) -> bool:
    letters = sum(char.isalnum() for char in str(raw.text))
    return letters > _IMPOSSIBLE_CHARS_PER_SECOND * max(0.0, float(raw.end) - float(raw.start))


def _put_back(
    raw: Any, pieces: Sequence[tuple[int, int]], starts: Sequence[int], rate: int, keep_words: bool
) -> list[Segment]:
    """이어 붙인 소리에서 나온 문장을 녹음 속 제자리로 돌려놓는다. 두 토막에 걸친 문장은 나눈다."""

    def place(start: float, end: float) -> tuple[int, float, float]:
        # 문장 첫 낱말은 앞의 쉼까지 늘어나 시작 시각이 틀리기 쉽다. 끝 시각으로 자리를 정한다.
        number = max(0, bisect_right(starts, end * rate) - 1)
        first, last = pieces[number]
        shift = (first - starts[number]) / rate
        low, high = first / rate, last / rate
        return number, min(max(start + shift, low), high), min(max(end + shift, low), high)

    words = list(getattr(raw, "words", None) or [])
    if not words:
        words = [SimpleNamespace(start=raw.start, end=raw.end, word=str(raw.text), probability=0.0)]
    placed = [(place(float(word.start), float(word.end)), word) for word in words]
    segments: list[Segment] = []
    for _, group in groupby(placed, key=lambda item: item[0][0]):
        items = list(group)
        text = "".join(str(word.word) for _, word in items).strip()
        if not text:
            continue
        segments.append(
            Segment(
                index=0,  # 모두 모은 뒤 시간 순서로 다시 매긴다.
                start=items[0][0][1],
                end=items[-1][0][2],
                text=text,
                words=[
                    Word(start=start, end=end, word=str(word.word), probability=float(word.probability or 0.0))
                    for (_, start, end), word in items
                ]
                if keep_words
                else [],
                avg_logprob=_maybe_float(getattr(raw, "avg_logprob", None)),
                no_speech_prob=_maybe_float(getattr(raw, "no_speech_prob", None)),
            )
        )
    return segments


def _maybe_float(value: object) -> float | None:
    try:
        return None if value is None else float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _mmss(seconds: float) -> str:
    minutes, secs = divmod(int(max(0.0, seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def _cuda_available() -> bool:
    """CUDA 사용 가능 여부를 가볍게 확인한다(torch 가 없어도 안전)."""
    try:
        import ctranslate2  # type: ignore[import-not-found]

        return int(ctranslate2.get_cuda_device_count()) > 0
    except Exception:
        return False
