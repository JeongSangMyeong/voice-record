"""엔진 레지스트리 · 화자 분리 · 전체 파이프라인 테스트.

무거운 모델 없이 demo 엔진으로 흐름 전체를 검증한다.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from voicescribe.audio import load_audio
from voicescribe.diarize import apply_diarization, diarize_simple
from voicescribe.engines import (
    TranscribeOptions,
    UnknownEngineError,
    available_engines,
    get_engine,
    list_engines,
    resolve_engine,
)
from voicescribe.transcriber import TranscribeRequest, transcribe_file
from voicescribe.types import Segment, TranscriptionResult


class TestRegistry:
    def test_builtin_engines_registered(self):
        names = {e.name for e in list_engines()}
        assert {"faster-whisper", "openai-whisper", "demo"} <= names

    def test_demo_engine_always_available(self):
        assert get_engine("demo").is_available()
        assert get_engine("demo") in available_engines()

    def test_aliases(self):
        assert get_engine("whisper").name == "faster-whisper"
        assert get_engine("fw").name == "faster-whisper"

    def test_unknown_engine_lists_options(self):
        with pytest.raises(UnknownEngineError, match="사용 가능"):
            get_engine("존재하지않는엔진")

    def test_resolve_falls_back_to_available(self):
        assert resolve_engine().is_available()
        assert resolve_engine("auto").is_available()

    def test_unavailable_engine_gives_install_hint(self):
        engine = get_engine("faster-whisper")
        if not engine.is_available():
            assert "pip install" in engine.install_hint()

    def test_sensevoice_is_gone(self):
        """실제 회의 녹음에서 단어 경계가 무너지고 화자 구분이 안 돼 2026-10-20 에 뺐다."""
        assert "sensevoice" not in {e.name for e in list_engines()}
        for old_name in ("sensevoice", "fast", "sherpa", "sense-voice"):
            with pytest.raises(UnknownEngineError):
                get_engine(old_name)


class TestWhisperModelCatalog:
    """Hugging Face Hub 에서 확인한 저장소 정보와 코드가 일치하는지 검사한다."""

    def test_every_model_has_a_repo(self):
        from voicescribe.engines.faster_whisper_engine import MODEL_CATALOG, MODEL_REPOS

        assert set(MODEL_CATALOG) == set(MODEL_REPOS)

    def test_repo_ids_look_valid(self):
        from voicescribe.engines.faster_whisper_engine import MODEL_REPOS

        for name, repo in MODEL_REPOS.items():
            owner, _, model = repo.partition("/")
            assert owner and model, f"{name} 의 저장소 형식이 잘못됨: {repo}"

    def test_turbo_points_at_the_ct2_conversion(self):
        """`large-v3-turbo` 는 CTranslate2 로 변환된 저장소여야 한다(원본 openai/ 저장소가 아님)."""
        from voicescribe.engines.faster_whisper_engine import MODEL_REPOS

        assert MODEL_REPOS["large-v3-turbo"] == "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
        assert not MODEL_REPOS["large-v3-turbo"].startswith("openai/")


class TestOptions:
    def test_rejects_bad_task(self):
        with pytest.raises(ValueError, match="transcribe"):
            TranscribeOptions(task="summarize")

    def test_rejects_bad_beam_size(self):
        with pytest.raises(ValueError, match="beam_size"):
            TranscribeOptions(beam_size=0)

    def test_defaults_are_cpu_friendly(self):
        options = TranscribeOptions()
        assert options.device == "auto"
        assert options.vad_filter is True


class TestDemoEngine:
    def test_finds_speech_spans(self, two_speaker_wav):
        result = transcribe_file(two_speaker_wav, engine="demo")
        assert result.engine == "demo"
        assert len(result.segments) == 5
        assert abs(result.segments[0].start - 0.5) < 0.2
        assert abs(result.duration - 12.0) < 0.1

    def test_silence_produces_no_segments(self, silence_wav):
        result = transcribe_file(silence_wav, engine="demo")
        assert result.segments == []
        assert result.text == ""

    def test_progress_callback_is_monotonic_and_bounded(self, two_speaker_wav):
        seen: list[float] = []
        transcribe_file(two_speaker_wav, engine="demo", progress=lambda f, _m: seen.append(f))
        assert seen
        assert all(0.0 <= f <= 1.0 for f in seen)
        assert seen[-1] == pytest.approx(1.0)

    def test_broken_progress_callback_does_not_break_run(self, two_speaker_wav):
        def explode(_fraction, _message):
            raise RuntimeError("콜백이 터짐")

        result = transcribe_file(two_speaker_wav, engine="demo", progress=explode)
        assert len(result.segments) == 5


class TestDiarization:
    @pytest.mark.parametrize(
        ("spans", "duration", "expected_speakers"),
        [
            ([(0.5, 2.0, "A"), (3.0, 4.5, "A"), (5.5, 7.0, "A")], 8.0, 1),
            ([(0.5, 2.0, "A"), (3.0, 4.5, "B"), (5.5, 7.0, "A"), (8.0, 9.5, "B")], 10.5, 2),
        ],
    )
    def test_speaker_count(self, tmp_path, spans, duration, expected_speakers):
        from voicescribe.audio import write_wav

        from .conftest import synth_speech

        path = write_wav(synth_speech(spans, duration), tmp_path / "d.wav")
        audio = load_audio(path)
        segments = [Segment(i, a, b, f"문장{i}") for i, (a, b, _) in enumerate(spans)]
        result = TranscriptionResult(segments, "ko", duration)
        labels = diarize_simple(audio, result)
        assert len(set(labels)) == expected_speakers

    def test_grouping_matches_truth(self, tmp_path):
        from voicescribe.audio import write_wav

        from .conftest import synth_speech

        spans = [(0.5, 2.0, "A"), (3.0, 4.5, "B"), (5.5, 7.0, "A"), (8.0, 9.5, "B")]
        path = write_wav(synth_speech(spans, 10.5), tmp_path / "d.wav")
        audio = load_audio(path)
        segments = [Segment(i, a, b, f"문장{i}") for i, (a, b, _) in enumerate(spans)]
        result = TranscriptionResult(segments, "ko", 10.5)
        labels = diarize_simple(audio, result)

        def shape(items):
            mapping: dict = {}
            return tuple(mapping.setdefault(x, len(mapping)) for x in items)

        assert shape(labels) == shape([w for _, _, w in spans])

    def test_apply_sets_labels_and_speaker_list(self, two_speaker_wav):
        audio = load_audio(two_speaker_wav)
        segments = [Segment(i, i * 2.0, i * 2.0 + 1.5, f"문장{i}") for i in range(5)]
        result = TranscriptionResult(segments, "ko", 12.0)
        apply_diarization(audio, result, method="simple")
        assert all(s.speaker for s in result.segments)
        assert result.speakers == sorted(set(result.speakers), key=lambda s: (len(s), s))

    def test_single_segment_is_one_speaker(self, two_speaker_wav):
        audio = load_audio(two_speaker_wav)
        result = TranscriptionResult([Segment(0, 0.0, 2.0, "혼잣말")], "ko", 12.0)
        assert diarize_simple(audio, result) == ["화자1"]

    def test_pipeline_with_diarize_flag(self, two_speaker_wav):
        from voicescribe.transcriber import transcribe_buffer

        audio = load_audio(two_speaker_wav)
        request = TranscribeRequest(path=two_speaker_wav, engine="demo", diarize=True)
        result = transcribe_buffer(audio, request)
        assert result.speakers
        assert all(s.speaker for s in result.segments)


class TestSpeakerModel:
    """PC 화자 구분은 ERes2Net 을 쓴다(2026-10-07 비교).

    실제 한국어 2인 대화(MagicHub 3편, 사람 수를 2로 정함)에서 맞힌 비율이
    CAM++ 75.3%/70.7%(원음/전화음질), ERes2Net 81.5%/78.9% 였다. call-agent 도 같은 이유로 ERes2Net 을 쓴다.
    """

    def test_uses_eres2net(self):
        from voicescribe import diarize

        assert "eres2net" in diarize._EMBEDDING_URL
        assert "campplus" not in diarize._EMBEDDING_URL

    def test_threshold_fits_eres2net(self):
        """ERes2Net 은 CAM++ 보다 거리가 크게 나온다. CAM++ 의 0.8 을 그대로 쓰면 2인 대화가 3~5명이 된다.

        1.1 에서 2인 대화는 2~3명, 3~4인 회의(AMI)는 3~5명으로 가장 실제에 가까웠다.
        """
        from voicescribe import diarize

        assert diarize._CLUSTER_THRESHOLD == 1.1

    def test_cached_model_file_matches_the_download(self, tmp_path, monkeypatch):
        """받은 파일 이름과 찾는 파일 이름이 어긋나면 매번 다시 받는다."""
        from voicescribe import diarize

        monkeypatch.setenv("VOICESCRIBE_MODEL_DIR", str(tmp_path))
        (tmp_path / "sherpa-onnx-pyannote-segmentation-3-0").mkdir()
        (tmp_path / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx").write_bytes(b"x")
        (tmp_path / diarize._EMBEDDING_URL.rsplit("/", 1)[-1]).write_bytes(b"x")

        def no_download(*_args, **_kwargs):
            raise AssertionError("이미 받은 모델을 다시 받으면 안 된다")

        monkeypatch.setattr("urllib.request.urlretrieve", no_download)
        _, embedding = diarize._ensure_sherpa_models()
        assert embedding.endswith(diarize._EMBEDDING_URL.rsplit("/", 1)[-1])


class TestSaveOutputs:
    def test_transcribe_and_save(self, two_speaker_wav, tmp_path):
        from voicescribe.transcriber import transcribe_and_save

        result, written = transcribe_and_save(
            two_speaker_wav, tmp_path, ["txt", "srt"], engine="demo", timestamps=True
        )
        assert len(written) == 2
        assert {p.suffix for p in written} == {".txt", ".srt"}
        assert result.segments
        assert "[00:00.500]" in (tmp_path / "회의녹음.txt").read_text(encoding="utf-8")


CALL_NAME_CASES = [
    ("통화녹음_홍길동.m4a", 2),
    ("통화 녹음 김철수_241007_101500.m4a", 2),
    ("Call recording John_241007.m4a", 2),
    ("Call with Mom.m4a", 2),
    ("전화_엄마.m4a", 2),
    # 아이폰 통화 녹음의 실제 이름(D:\\calls, 2026-10-09): '통화 상대_날짜_시각'
    ("통화 누나_261006_214102.m4a", 2),
    ("통화 (아이티스마트) 김종경부장님_261005_161451.m4a", 2),
    ("통화 01029827301_260623_105351.m4a", 2),
    ("통화_어머니.m4a", 2),
    ("통화정책 보고서.m4a", None),    # '통화' 뒤에 바로 글자가 이어지면 통화 녹음이 아니다
    ("통화정책 회의.m4a", None),      # '통화' 가 돈(통화정책)일 때
    ("전화회의_팀.m4a", None),        # 여럿이 하는 전화 회의
    ("conference call.m4a", None),
    ("주간회의.m4a", None),
    ("recall.m4a", None),
    ("녹음-2026-10-07.m4a", None),
]


class TestCallRecordingHint:
    """'통화녹음_이름' 같은 파일은 두 사람의 통화다. 인원을 정해 주면 화자 구분이 훨씬 덜 틀린다.

    화자 구분이 틀리는 가장 큰 원인이 인원 추측이다(2026-10-07 사용자 제안).
    """

    @pytest.mark.parametrize(("name", "expected"), CALL_NAME_CASES)
    def test_guesses_two_people_only_for_phone_calls(self, name, expected):
        from voicescribe.diarize import speakers_hint_from_name

        assert speakers_hint_from_name(name) == expected

    def _captured(self, monkeypatch, path, **request_kwargs):
        import voicescribe.diarize as diarize_module
        from voicescribe.transcriber import transcribe_buffer

        captured = {}

        def fake_apply(audio, result, **kwargs):
            captured.update(kwargs)
            return result

        monkeypatch.setattr(diarize_module, "apply_diarization", fake_apply)
        audio = load_audio(path)
        transcribe_buffer(audio, TranscribeRequest(path=path, engine="demo", diarize=True, **request_kwargs))
        return captured

    def test_call_recordings_are_split_into_exactly_two(self, two_speaker_wav, monkeypatch):
        call = two_speaker_wav.with_name("통화녹음_홍길동.wav")
        call.write_bytes(two_speaker_wav.read_bytes())
        assert self._captured(monkeypatch, call) == {"min_speakers": 2, "max_speakers": 2}

    def test_a_count_the_user_gave_always_wins(self, two_speaker_wav, monkeypatch):
        call = two_speaker_wav.with_name("통화녹음_홍길동.wav")
        call.write_bytes(two_speaker_wav.read_bytes())
        assert self._captured(monkeypatch, call, max_speakers=3) == {"min_speakers": None, "max_speakers": 3}

    def test_other_recordings_are_left_to_guess(self, two_speaker_wav, monkeypatch):
        assert self._captured(monkeypatch, two_speaker_wav) == {"min_speakers": None, "max_speakers": None}


#: 웹판(engine.js squashRepeats)도 같은 사례로 검사한다(test_deploy.py).
SQUASH_CASES = [
    ("아 " * 116 + "근데 그건", "아 아 근데 그건"),
    ("네 네 네 알겠습니다", "네 네 네 알겠습니다"),       # 5번 이하는 실제 말일 수 있다
    ("", ""),
    ("하나 둘 셋", "하나 둘 셋"),
    # 여러 낱말이 통째로 되풀이되는 경우(사용자 제보 2026-10-09). 마지막 한 번만 남긴다.
    ("I'm going to put the door I'm going to put the door", "I'm going to put the door"),
    ("It's a stormy wind. It's a stormy wind.", "It's a stormy wind."),
    ("그래서 내가 말했잖아 그래서 내가 말했잖아 진짜로", "그래서 내가 말했잖아 진짜로"),
    ("그 뭐냐 그 뭐냐 그 뭐냐 그거", "그 뭐냐 그거"),           # 두 낱말은 세 번부터
    ("그 뭐냐 그 뭐냐 그거", "그 뭐냐 그 뭐냐 그거"),           # 두 번은 실제 말일 수 있다
    ("호박, 호박 조그만 거를", "호박, 호박 조그만 거를"),
    ("교수야, 교수야.", "교수야, 교수야."),
]


class TestRunawayRepeats:
    """잡음에 빠진 Whisper 가 같은 낱말을 끝없이 되풀이한다(실제 회의 녹음: '아' 116번).

    call-agent(squash_repeats)와 같은 기준: 6번 이상 연달아 나오면 2번만 남긴다.
    """

    @pytest.mark.parametrize(("text", "expected"), SQUASH_CASES)
    def test_squash(self, text, expected):
        from voicescribe.transcriber import squash_repeats

        assert squash_repeats(text) == expected

    def test_pipeline_cleans_every_segment(self):
        import inspect

        from voicescribe import transcriber

        body = inspect.getsource(transcriber.transcribe_buffer)
        assert "squash_repeats(" in body


class TestMixedLanguages:
    """한국어와 영어가 번갈아 나오는 회의. Whisper 에 통째로 넣으면 한쪽 문장이 사라진다."""

    def test_same_language_is_gathered_even_when_the_other_comes_between(self):
        from voicescribe.engines.faster_whisper_engine import pack_by_language

        chunks = [(0, 20), (30, 50), (60, 90), (100, 130)]
        assert pack_by_language(chunks, ["ko", "ko", "en", "ko"], "ko", 1000, 5) == [
            ("ko", [(0, 20), (30, 50), (100, 130)]), ("en", [(60, 90)]),
        ]

    def test_a_pack_never_grows_past_the_limit(self):
        from voicescribe.engines.faster_whisper_engine import pack_by_language

        chunks = [(0, 40), (50, 90), (100, 140)]
        # 40 + 쉼 5 + 40 = 85 까지는 들어가고, 세 번째는 새 묶음으로 간다.
        assert pack_by_language(chunks, ["ko"] * 3, "ko", 85, 5) == [
            ("ko", [(0, 40), (50, 90)]), ("ko", [(100, 140)]),
        ]
        assert len(pack_by_language(chunks, ["ko"] * 3, "ko", 84, 5)) == 3

    def test_unsure_sounds_follow_what_was_said_around_them(self):
        from voicescribe.engines.faster_whisper_engine import pack_by_language

        # 언어를 모르는 (50, 55) 는 10 떨어진 앞 토막보다 2 떨어진 뒤 토막에 붙는 말이다.
        chunks = [(0, 5), (10, 40), (50, 55), (57, 90)]
        assert pack_by_language(chunks, [None, "ko", None, "en"], "ko", 1000, 5) == [
            ("ko", [(0, 5), (10, 40)]), ("en", [(50, 55), (57, 90)]),
        ]
        assert pack_by_language([(0, 5)], [None], "ko", 1000, 5) == [("ko", [(0, 5)])]
        assert pack_by_language([], [], "ko", 1000, 5) == []

    def test_an_unsure_sound_keeps_its_own_leaning_only_where_the_language_changes(self):
        from voicescribe.engines.faster_whisper_engine import _settle

        assert _settle(["en", None, "ko"], ["en", "en", "ko"]) == ["en", "en", "ko"]
        assert _settle(["ko", None, "ko"], ["ko", "en", "ko"]) == ["ko", None, "ko"]
        assert _settle([None, "ko", None], ["en", "ko", "en"]) == [None, "ko", None]
        assert _settle(["en", None, "ko"], ["en", None, "ko"]) == ["en", None, "ko"]

    def _raw(self, *words, text=""):
        import types

        made = [types.SimpleNamespace(start=a, end=b, word=f" {w}", probability=0.9) for a, b, w in words]
        return types.SimpleNamespace(
            start=words[0][0], end=words[-1][1], text=text or " ".join(w for *_, w in words), words=made
        )

    def test_first_word_goes_with_its_own_sentence(self):
        """문장 첫 낱말의 시작은 앞의 쉼까지 늘어난다. 그래도 앞 토막 끝에 붙으면 안 된다."""
        from voicescribe.engines.faster_whisper_engine import _put_back

        pieces, starts = [(0, 60), (200, 260)], [0, 64]  # 1초가 10칸
        raw = self._raw((5.0, 5.8, "어때?"), (6.0, 6.8, "I"), (6.8, 7.2, "love"))
        back = _put_back(raw, pieces, starts, 10, False)
        assert [(s.text, s.start) for s in back] == [("어때?", 5.0), ("I love", 20.0)]
        assert back[1].end == pytest.approx(20.8)

    def test_words_nobody_could_say_that_fast_are_dropped(self):
        from voicescribe.engines.faster_whisper_engine import _is_made_up

        assert _is_made_up(self._raw((27.04, 27.16, "감사합니다.")))
        assert _is_made_up(self._raw((25.12, 25.16, "아멘")))
        assert not _is_made_up(self._raw((1.0, 1.1, "네.")))
        assert not _is_made_up(self._raw((1.0, 1.3, "Great.")))

    @pytest.fixture
    def whisper(self, monkeypatch):
        """faster_whisper 흉내. 소리 크기로 언어를 정하고, 부른 내용을 적어 둔다.

        받아쓰기는 넣은 소리를 1초마다 한 낱말로 적는다. 낱말은 그 자리의 소리 크기다.
        """
        import types

        calls = []

        class Model:
            def __init__(self, name, **_):
                self.name = name
                self.model = self

            def feature_extractor(self, samples):
                return np.full((128, len(samples) // 160), float(samples.max()), dtype=np.float32)

            def encode(self, features):
                assert 500 <= features.shape[-1] <= 3000
                return features

            def detect_language(self, features):
                loud = float(features.max())
                if loud > 0.95:  # 알아들을 수 없는 소리
                    return [[("<|fr|>", 0.9), ("<|en|>", 0.06), ("<|ko|>", 0.02)]]
                english = loud > 0.5
                return [[("<|en|>", 0.8 if english else 0.1), ("<|ko|>", 0.1 if english else 0.8)]]

            def transcribe(self, samples, language=None, initial_prompt=None, **_):
                calls.append((self.name, language, len(samples), initial_prompt))
                words = [
                    types.SimpleNamespace(
                        start=float(at), end=at + 1.0, word=f" {samples[at * 16000 + 8000]:.1f}", probability=0.9
                    )
                    for at in range(len(samples) // 16000)
                ]
                length = len(samples) / 16000
                # 아주 작은 소리(0.01)에 본보기를 들려주면 같은 말을 되풀이한다.
                loops = bool(initial_prompt) and "shipment" in initial_prompt and samples.max() < 0.02
                piece = types.SimpleNamespace(
                    start=0.0, end=length, text=f" {language} ", words=words, compression_ratio=9.0 if loops else 1.0
                )
                info = types.SimpleNamespace(language=language or "ko", language_probability=0.9)
                return iter([piece]), info

        module = types.ModuleType("faster_whisper")
        module.WhisperModel = Model
        vad = types.ModuleType("faster_whisper.vad")
        vad.VadOptions = dict
        vad.get_speech_timestamps = lambda samples, options: (
            [{"start": n * 48000, "end": n * 48000 + 32000} for n in range(len(samples) // 48000 + 1)]
            if samples.any()
            else []
        )
        monkeypatch.setitem(sys.modules, "faster_whisper", module)
        monkeypatch.setitem(sys.modules, "faster_whisper.vad", vad)
        return calls

    def _run(self, samples, **options):
        from voicescribe.audio import AudioBuffer
        from voicescribe.engines.base import TranscribeOptions
        from voicescribe.engines.faster_whisper_engine import FasterWhisperEngine

        audio = AudioBuffer(samples=samples, sample_rate=16000, source="회의.wav")
        return FasterWhisperEngine().transcribe(audio, TranscribeOptions(model="small", **options))

    def test_each_part_is_heard_in_its_own_language_and_put_back_in_place(self, whisper):
        # 3초마다 2초씩 말한다: 한국어, 영어, 한국어
        samples = np.full(128000, 0.1, dtype=np.float32)
        samples[48000:96000] = 0.9
        samples[96000:] = 0.2
        result = self._run(samples, extra={"languages": ["ko", "en"]})
        # 한국어 두 토막은 쉼 0.4초를 두고 한 번에 듣는다(4.4초). 영어는 따로 듣는다.
        assert [call[:3] for call in whisper] == [("small", "ko", 70400), ("small", "en", 32000)]
        assert [(s.text, s.start, s.end) for s in result.segments] == [
            ("0.1 0.1", 0.0, 2.0), ("0.9 0.9", 3.0, 5.0), ("0.2 0.2", 6.0, pytest.approx(7.6)),
        ]
        assert [s.index for s in result.segments] == [0, 1, 2]
        assert result.language == "ko"

    def test_names_are_told_together_with_the_example(self, whisper):
        samples = np.full(32000, 0.1, dtype=np.float32)
        self._run(samples, extra={"languages": ["ko", "en"]}, initial_prompt="김하늘, FOB")
        assert whisper[0][3].endswith("김하늘, FOB")
        assert "shipment" in whisper[0][3]
        self._run(samples, extra={"languages": ["ko", "ja"]})
        assert whisper[1][3] is None

    def test_a_part_that_loops_is_heard_again_without_the_example(self, whisper):
        samples = np.full(32000, 0.01, dtype=np.float32)
        result = self._run(samples, extra={"languages": ["ko", "en"]}, initial_prompt="김하늘")
        assert ["shipment" in call[3] for call in whisper] == [True, False]
        assert whisper[1][3] == "김하늘"
        assert len(result.segments) == 1

    def test_a_sound_of_no_clear_language_is_not_taken_for_english(self, whisper):
        samples = np.full(80000, 0.1, dtype=np.float32)
        samples[48000:] = 0.97
        self._run(samples, extra={"languages": ["ko", "en"]})
        assert [call[1] for call in whisper] == ["ko"]

    def test_silence_gives_an_empty_result(self, whisper):
        result = self._run(np.zeros(16000, dtype=np.float32), extra={"languages": ["ko", "en"]})
        assert result.segments == []
        assert whisper == []

    def test_one_language_still_goes_in_whole(self, whisper):
        result = self._run(np.full(80000, 0.1, dtype=np.float32), language="ko")
        assert [call[:3] for call in whisper] == [("small", "ko", 80000)]
        assert result.language == "ko"
