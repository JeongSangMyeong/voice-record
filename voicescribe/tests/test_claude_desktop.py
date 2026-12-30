"""Claude 데스크톱 앱에 추가하는 받아쓰기 도구 검사.

앱이 하는 것과 똑같이 server/index.js 를 띄워 한 줄씩 JSON 을 주고받는다.
모델 없이 demo 엔진으로 돌린다.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import pytest

from voicescribe import job_runner
from voicescribe.audio import write_wav

from .conftest import SAMPLE_RATE, synth_speech

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXTENSION = PROJECT_ROOT / "deploy" / "claude-desktop"
INDEX = EXTENSION / "server" / "index.js"
MANIFEST = json.loads((EXTENSION / "manifest.json").read_text(encoding="utf-8"))
NODE = shutil.which("node")

needs_node = pytest.mark.skipif(NODE is None, reason="node 가 없습니다")


def make_recording(path: Path, seconds: float = 4.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(synth_speech([(0.5, 1.5, "A"), (2.5, 3.5, "B")], seconds), path, SAMPLE_RATE)
    return path


def make_job(home: Path, name: str, **request: object) -> Path:
    folder = home / "jobs" / name
    folder.mkdir(parents=True)
    job_runner.write_json(folder / "request.json", {"engine": "demo", "asked": 1, **request})
    return folder


def status_of(folder: Path) -> dict:
    return job_runner.read_json(folder / "status.json") or {}


# --------------------------------------------------------------------------- #
# 뒤에서 받아쓰는 일꾼


class TestJobRunner:
    def test_writes_text_next_to_the_recording(self, tmp_path):
        audio = make_recording(tmp_path / "바탕 화면" / "회의.wav")
        folder = make_job(tmp_path / "home", "a", path=str(audio), subtitles=True)
        assert job_runner.run_all(tmp_path / "home") == 1

        status = status_of(folder)
        assert status["state"] == "done"
        assert [Path(f).name for f in status["files"]] == ["회의_받아쓰기.txt", "회의_자막.srt"]
        saved = (audio.parent / "회의_받아쓰기.txt").read_text(encoding="utf-8-sig")
        assert saved == (folder / "text.txt").read_text(encoding="utf-8")
        assert saved.strip()

    def test_never_overwrites_an_earlier_result(self, tmp_path):
        audio = make_recording(tmp_path / "회의.wav")
        (tmp_path / "회의_받아쓰기.txt").write_text("내가 손으로 고친 글", encoding="utf-8")
        folder = make_job(tmp_path / "home", "a", path=str(audio))
        job_runner.run_all(tmp_path / "home")
        assert Path(status_of(folder)["files"][0]).name == "회의_받아쓰기 (2).txt"
        assert (tmp_path / "회의_받아쓰기.txt").read_text(encoding="utf-8") == "내가 손으로 고친 글"

    def test_a_broken_file_does_not_stop_the_next_one(self, tmp_path):
        broken = tmp_path / "깨짐.m4a"
        broken.write_bytes(b"not audio")
        good = make_recording(tmp_path / "정상.wav")
        first = make_job(tmp_path / "home", "a", path=str(broken))
        second = make_job(tmp_path / "home", "b", path=str(good), asked=2)
        assert job_runner.run_all(tmp_path / "home") == 2
        assert status_of(first)["state"] == "failed"
        assert status_of(first)["error"]
        assert status_of(second)["state"] == "done"

    def test_missing_recording_says_so(self, tmp_path):
        folder = make_job(tmp_path / "home", "a", path=str(tmp_path / "지운파일.wav"))
        job_runner.run_all(tmp_path / "home")
        assert "찾을 수 없습니다" in status_of(folder)["error"]

    def test_work_cut_off_by_a_shutdown_is_done_again(self, tmp_path):
        audio = make_recording(tmp_path / "회의.wav")
        folder = make_job(tmp_path / "home", "a", path=str(audio))
        job_runner.write_json(folder / "status.json", {"state": "running", "updated": 1})
        assert job_runner.run_all(tmp_path / "home") == 1
        assert status_of(folder)["state"] == "done"

    def test_cancel_stops_without_a_result(self, tmp_path):
        audio = make_recording(tmp_path / "회의.wav")
        folder = make_job(tmp_path / "home", "a", path=str(audio))
        (folder / "cancel").touch()
        job_runner.run_all(tmp_path / "home")
        assert status_of(folder)["state"] == "cancelled"
        assert not (tmp_path / "회의_받아쓰기.txt").exists()

    def test_only_one_runner_works_at_a_time(self, tmp_path):
        audio = make_recording(tmp_path / "회의.wav")
        folder = make_job(tmp_path / "home", "a", path=str(audio))
        first = job_runner.RunnerLock(tmp_path / "home" / "runner.lock")
        assert first.acquire()
        assert job_runner.run_all(tmp_path / "home") == 0
        assert status_of(folder) == {}

    def test_time_left_is_told_while_working(self, tmp_path):
        folder = tmp_path / "job"
        folder.mkdir()
        status = job_runner.JobStatus(folder, "small", tmp_path)
        status.progress(0.10, "음성 분석 시작")
        time.sleep(0.05)
        status.progress(0.525, "처리 중")
        assert status_of(folder)["seconds_left"] >= 0


# --------------------------------------------------------------------------- #
# Claude 앱과 이야기하는 부분


class App:
    """Claude 앱 흉내. index.js 를 띄우고 도구를 부른다."""

    def __init__(self, home: Path, search: Path, **env: str) -> None:
        self.count = 0
        self.process = subprocess.Popen(
            [NODE, str(INDEX)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            env={
                **os.environ,
                "VOICESCRIBE_HOME": str(home),
                "VOICESCRIBE_SEARCH": str(search),
                "VOICESCRIBE_PYTHON": sys.executable,
                "VOICESCRIBE_LIBRARY": str(PROJECT_ROOT / "src"),
                "VOICESCRIBE_ENGINE": "demo",
                "VOICESCRIBE_WAIT_MS": "20000",
                **env,
            },
        )

    def ask(self, method: str, **params: object) -> dict:
        self.count += 1
        line = json.dumps({"jsonrpc": "2.0", "id": self.count, "method": method, "params": params})
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()
        reply = json.loads(self.process.stdout.readline())
        assert reply["id"] == self.count
        return reply

    def use(self, tool: str, **arguments: object) -> str:
        return self.ask("tools/call", name=tool, arguments=arguments)["result"]["content"][0]["text"]

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait(timeout=10)
        self.process.stdout.close()


@pytest.fixture
def desk(tmp_path):
    folder = tmp_path / "바탕 화면"
    folder.mkdir()
    return folder


@pytest.fixture
def app(tmp_path, desk):
    running = App(tmp_path / "home", desk)
    yield running
    running.close()


@needs_node
class TestConversation:
    def test_introduces_itself_with_the_correction_rules(self, app):
        hello = app.ask("initialize", protocolVersion="2025-06-18")["result"]
        assert hello["protocolVersion"] == "2025-06-18"
        assert "고친글" in hello["instructions"]
        assert "묻지 않고 항상" in hello["instructions"]

    def test_tools_match_the_manifest(self, app):
        tools = app.ask("tools/list")["result"]["tools"]
        assert [t["name"] for t in tools] == [t["name"] for t in MANIFEST["tools"]]
        assert all(t["description"] and t["inputSchema"]["type"] == "object" for t in tools)

    def test_unknown_requests_get_an_error_not_silence(self, app):
        assert app.ask("없는것")["error"]["code"] == -32601
        assert app.ask("tools/call", name="없는도구")["error"]["code"] == -32602
        assert app.ask("tools/call", name="constructor")["error"]["code"] == -32602

    def test_from_finding_the_file_to_saving_the_corrected_text(self, app, desk):
        audio = make_recording(desk / "녹음" / "오늘 회의.wav")
        assert str(audio) in app.use("find_recordings", query="회의")
        assert "맡겼습니다" in app.use("start_transcription", path=str(audio))
        assert "다 됐습니다" in app.use("check_transcription")

        original = app.use("read_transcript").split("\n", 1)[1]
        assert "모두 저장했습니다" in app.use("save_text", kind="고친글", part=1, text=original + "!")
        corrected = audio.parent / "오늘 회의_고친글.txt"
        assert corrected.read_text(encoding="utf-8-sig").strip() == original + "!"
        kept = (audio.parent / "오늘 회의_받아쓰기.txt").read_text(encoding="utf-8-sig")
        assert kept.strip() == original

        app.use("save_text", kind="요약", text="짧은 요약")
        summary = audio.parent / "오늘 회의_요약.txt"
        assert summary.read_text(encoding="utf-8-sig").strip() == "짧은 요약"

    def test_finds_names_made_on_an_iphone(self, app, desk):
        make_recording(desk / unicodedata.normalize("NFD", "새로운 녹음.wav"))
        assert "1." in app.use("find_recordings", query="새로운녹음")

    def test_newest_recording_comes_first(self, app, desk):
        old, new = make_recording(desk / "옛날.wav"), make_recording(desk / "방금.wav")
        os.utime(old, (1_000_000_000, 1_000_000_000))
        assert app.use("find_recordings", limit=1).startswith(f"1. {new.name}")

    def test_asking_twice_does_not_start_twice(self, app, desk, tmp_path):
        audio = make_recording(desk / "회의.wav")
        app.use("start_transcription", path=str(audio))
        assert "이미 맡겼습니다" in app.use("start_transcription", path=str(audio))
        app.use("check_transcription")
        assert "이미 맡겼습니다" in app.use("start_transcription", path=str(audio))
        assert "맡겼습니다. 번호" in app.use("start_transcription", path=str(audio), again=True)
        app.use("check_transcription")
        assert len(list((tmp_path / "home" / "jobs").iterdir())) == 2

    @pytest.mark.parametrize(
        ("name", "content", "expected"),
        [("없음.wav", None, "찾을 수 없습니다"), ("글.txt", b"x", "아닙니다"), ("빈것.m4a", b"", "비어 있습니다")],
    )
    def test_wrong_files_are_explained(self, app, desk, name, content, expected):
        if content is not None:
            (desk / name).write_bytes(content)
        assert expected in app.use("start_transcription", path=str(desk / name))

    def test_failure_reason_reaches_the_user(self, app, desk):
        (desk / "깨짐.m4a").write_bytes(b"not audio")
        app.use("start_transcription", path=str(desk / "깨짐.m4a"))
        assert "받아쓰지 못했습니다" in app.use("check_transcription")

    def test_nothing_asked_yet(self, app):
        assert "아직 맡긴 받아쓰기가 없습니다" in app.use("check_transcription")


@needs_node
class TestLongText:
    """1시간 녹음은 2만 자쯤이라 나눠서 읽고 나눠서 저장한다."""

    @pytest.fixture
    def job(self, tmp_path, desk):
        folder = make_job(tmp_path / "home", "long", path=str(desk / "긴 회의.wav"))
        lines = [f"[화자{i % 2 + 1}] {i}번째로 한 말입니다. " + "가나다라 " * 20 for i in range(150)]
        (folder / "text.txt").write_text("\n".join(line.strip() for line in lines), encoding="utf-8")
        saved = str(desk / "긴 회의_받아쓰기.txt")
        job_runner.write_json(
            folder / "status.json",
            {"state": "done", "characters": 1, "audio_seconds": 3600, "files": [saved]},
        )
        return folder

    def test_parts_put_back_together_are_the_whole_text(self, app, desk, job):
        first = app.use("read_transcript", part=1)
        total = int(re.match(r"\[1/(\d+) 부분", first).group(1))
        assert total > 2
        parts = [app.use("read_transcript", part=n).split("\n", 1)[1] for n in range(1, total + 1)]
        assert "\n".join(parts) == (job / "text.txt").read_text(encoding="utf-8")

        for number, part in enumerate(parts[:-1], start=1):
            assert "남은 부분" in app.use("save_text", kind="고친글", part=number, text=part)
        assert "모두 저장했습니다" in app.use("save_text", kind="고친글", part=total, text=parts[-1])
        saved = (desk / "긴 회의_고친글.txt").read_text(encoding="utf-8-sig")
        assert saved.strip() == (job / "text.txt").read_text(encoding="utf-8")

        # 한 부분만 다시 고치면 같은 파일이 바뀐다(파일이 늘어나지 않는다).
        app.use("save_text", kind="고친글", part=1, text=parts[0].replace("0번째", "영번째"))
        assert "영번째" in (desk / "긴 회의_고친글.txt").read_text(encoding="utf-8-sig")
        assert not (desk / "긴 회의_고친글 (2).txt").exists()

    def test_shortened_text_is_refused(self, app, desk, job):
        assert "줄이거나 덧붙이지 말고" in app.use("save_text", kind="고친글", part=1, text="줄인 글")
        assert not (desk / "긴 회의_고친글.txt").exists()

    def test_part_out_of_range(self, app, job):
        assert "번 부분까지만" in app.use("read_transcript", part=99)


@needs_node
def test_setup_failure_is_told_and_can_be_retried(tmp_path, desk):
    """처음 준비(설치)가 안 되면 까닭을 말해야 한다. 여기에는 uv 가 없으므로 반드시 실패한다."""
    audio = make_recording(desk / "회의.wav")
    app = App(tmp_path / "home", desk, VOICESCRIBE_PYTHON="", VOICESCRIBE_WAIT_MS="4000")
    try:
        assert "처음이라" in app.use("start_transcription", path=str(audio))
        assert "설치하지 못했습니다" in app.use("check_transcription")
        assert not (tmp_path / "home" / "setup.lock").exists()
        assert "설치하지 못했습니다" in app.use("check_transcription")
    finally:
        app.close()


# --------------------------------------------------------------------------- #
# 묶음


class TestBundle:
    @pytest.fixture(scope="class")
    def files(self):
        spec = importlib.util.spec_from_file_location("bundle", EXTENSION / "묶기.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.contents()

    def test_has_everything_the_server_needs(self, files):
        assert {
            "manifest.json", MANIFEST["icon"], MANIFEST["server"]["entry_point"],
            "server/requirements.txt", "server/python/voicescribe/job_runner.py",
            "server/python/voicescribe/output/formatters.py",
        } <= set(files)

    def test_runner_works_with_only_the_bundled_files(self, files, tmp_path):
        """묶음에서 뺀 파일을 일꾼이 몰래 쓰고 있으면 여기서 걸린다."""
        for name, data in files.items():
            target = tmp_path / "ext" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        audio = make_recording(tmp_path / "회의.wav")
        folder = make_job(tmp_path / "home", "a", path=str(audio))
        subprocess.run(
            [sys.executable, "-m", "voicescribe.job_runner", "--home", str(tmp_path / "home")],
            env={**os.environ, "PYTHONPATH": str(tmp_path / "ext" / "server" / "python")},
            cwd=tmp_path, check=True, timeout=60,
        )
        assert status_of(folder)["state"] == "done"

    def test_every_library_is_pinned_with_a_checksum(self, files):
        text = files["server/requirements.txt"].decode()
        pinned = re.findall(r"^[a-z0-9._-]+==\S+", text, re.M)
        blocks = re.split(r"^(?=[a-z0-9._-]+==)", text, flags=re.M)[1:]
        assert len(pinned) == len(blocks) > 5
        assert all("--hash=sha256:" in block for block in blocks)

    def test_server_needs_no_npm_package(self):
        """앱에 들어 있는 Node 만으로 돌아야 한다."""
        builtin = {"fs", "os", "path", "crypto", "readline", "child_process", "../manifest.json"}
        assert set(re.findall(r'require\("([^"]+)"\)', INDEX.read_text(encoding="utf-8"))) <= builtin
