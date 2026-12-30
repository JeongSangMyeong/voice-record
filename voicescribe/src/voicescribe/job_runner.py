"""맡긴 받아쓰기를 뒤에서 차례로 처리하는 일꾼.

Claude 데스크톱 앱은 도구 하나가 몇 분 넘게 걸리면 끊는다. 그래서 받아쓰기를 이 일꾼에게 맡기고,
앱 쪽(``deploy/claude-desktop/server/index.js``)은 상태 파일만 읽는다. 일꾼은 앱과 따로 돌아서
앱을 닫아도 계속한다.

    python -m voicescribe.job_runner --home <폴더>

폴더 약속:
    jobs/<번호>/request.json   앱이 쓴다(무엇을 받아쓸지)
    jobs/<번호>/status.json    일꾼이 쓴다(어디까지 했는지)
    jobs/<번호>/cancel         있으면 그만둔다
    jobs/<번호>/text.txt       받아쓴 글(앱이 나눠 읽는다)
    runner.lock                일꾼은 하나만 돈다
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

#: 상태 파일을 이만큼마다 다시 쓴다. 앱은 오래 안 바뀌면 멈춘 것으로 본다.
HEARTBEAT_SECONDS = 5.0
#: 음성 분석이 전체 진행률에서 차지하는 구간(faster_whisper_engine 의 0.10~0.95 와 같다).
_WORK_START, _WORK_END = 0.10, 0.95


#: 받아쓰다 말없이 꺼진 일을 이만큼까지만 다시 한다. 메모리가 모자라 꺼지는 녹음을 끝없이 되풀이하지 않는다.
MAX_ATTEMPTS = 5


class CancelledError(BaseException):
    """사용자가 그만두라고 했다.

    engines.base.report 는 콜백에서 난 Exception 을 삼키므로, 받아쓰기를 멈추려면 그보다 위여야 한다.
    """


# --------------------------------------------------------------------------- #
# 파일


def write_json(path: Path, data: dict[str, Any]) -> None:
    """읽는 쪽이 반쯤 쓴 파일을 보지 않게 통째로 바꿔치기한다."""
    temp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(temp, path)
            return
        except PermissionError:  # 윈도우: 앱이 마침 읽는 중이면 바꿀 수 없다.
            time.sleep(0.05 * (attempt + 1))
    temp.unlink(missing_ok=True)


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def free_path(folder: Path, stem: str, suffix: str) -> Path:
    """이미 있는 파일을 덮어쓰지 않는 이름을 고른다."""
    candidate = folder / f"{stem}{suffix}"
    number = 2
    while candidate.exists():
        candidate = folder / f"{stem} ({number}){suffix}"
        number += 1
    return candidate


def output_folder(audio: Path, fallback: Path) -> Path:
    """결과는 녹음 옆에 둔다. 쓸 수 없는 곳(읽기 전용 USB 등)이면 fallback 을 쓴다."""
    probe = audio.parent / f".voicescribe-{os.getpid()}.tmp"
    try:
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return audio.parent
    except OSError:
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _folder_megabytes(folder: Path) -> float:
    total = 0
    for root, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                continue
    return total / 1_000_000


# --------------------------------------------------------------------------- #
# 한 대에 일꾼 하나


class RunnerLock:
    """운영체제 잠금. 일꾼이 죽으면 저절로 풀린다."""

    def __init__(self, path: Path) -> None:
        self._file = open(path, "a+b")  # noqa: SIM115 - 끝날 때까지 쥐고 있어야 한다.

    def acquire(self) -> bool:
        try:
            if os.name == "nt":
                import msvcrt

                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._file.close()
            return False
        return True


def _be_a_good_neighbour() -> None:
    """윈도우: 받아쓰는 동안 잠들지 않게 하고, 다른 프로그램이 느려지지 않게 순서를 양보한다."""
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel.SetThreadExecutionState(0x80000000 | 0x00000001)  # 계속 유지 | 잠들지 않음
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x00004000)
    except Exception as exc:  # 이게 안 돼도 받아쓰기는 할 수 있다.
        print(f"절전 막기를 건너뜁니다: {exc}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# 일 하나


class JobStatus:
    """상태 파일을 맡는다. 진행 소식이 없어도 주기마다 다시 써서 살아 있음을 알린다."""

    def __init__(self, folder: Path, model: str, models_dir: Path, attempts: int = 1) -> None:
        self._folder = folder
        self._model = model
        self._models_dir = models_dir
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._work_started: float | None = None
        self._data: dict[str, Any] = {
            "state": "running",
            "message": "녹음을 여는 중",
            "fraction": 0.0,
            "started": time.time(),
            "attempts": attempts,
        }
        self._thread = threading.Thread(target=self._beat, daemon=True)

    def __enter__(self) -> JobStatus:
        self.update()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def _beat(self) -> None:
        while not self._stop.wait(HEARTBEAT_SECONDS):
            self.update(**self._download_note())

    def _download_note(self) -> dict[str, Any]:
        """모델을 받는 동안에는 엔진이 소식을 주지 않으므로 폴더 크기로 알려 준다."""
        if self._data.get("stage") != "model":
            return {}
        from .engines.faster_whisper_engine import MODEL_MEGABYTES

        # 섞인 말은 언어를 가리는 모델을 하나 더 받는다. 지금 받는 모델 이름은 소식의 괄호 안에 있다.
        total = MODEL_MEGABYTES.get(self._model)
        if not total:
            return {}
        done = _folder_megabytes(self._models_dir / "hub" / _repo_folder(self._model))
        if done >= total * 0.98:
            return {"message": "받아쓰기 모델을 켜는 중"}
        return {"message": f"받아쓰기 모델을 내려받는 중 {done:,.0f}MB / {total:,}MB (처음 한 번만)"}

    def update(self, **changes: Any) -> None:
        with self._lock:
            self._data.update(changes)
            self._data["updated"] = time.time()
            write_json(self._folder / "status.json", self._data)

    def progress(self, fraction: float, message: str) -> None:
        """엔진이 부르는 콜백. 그만두라는 표시도 여기서 본다."""
        if (self._folder / "cancel").exists():
            raise CancelledError
        changes: dict[str, Any] = {"fraction": round(fraction, 4), "message": message, "stage": ""}
        if fraction < _WORK_START and message.startswith("모델 준비"):
            changes["stage"] = "model"
            self._model = message.partition("(")[2].rstrip(")") or self._model
        elif _WORK_START <= fraction <= _WORK_END:
            now = time.monotonic()
            if self._work_started is None:
                self._work_started = now
            done = (fraction - _WORK_START) / (_WORK_END - _WORK_START)
            if done > 0.02:
                changes["seconds_left"] = round((now - self._work_started) * (1 - done) / done)
        else:
            changes["seconds_left"] = None
        self.update(**changes)


def _repo_folder(model: str) -> str:
    from .engines.faster_whisper_engine import MODEL_REPOS

    return "models--" + MODEL_REPOS.get(model, "").replace("/", "--")


def run_job(folder: Path, home: Path) -> str:
    """일 하나를 끝까지 하고 마지막 상태(done/failed/cancelled)를 돌려준다."""
    request = read_json(folder / "request.json") or {}
    model = str(request.get("model") or "large-v3-turbo")
    attempts = int((read_json(folder / "status.json") or {}).get("attempts") or 0) + 1
    models_dir = Path(os.environ.get("HF_HOME") or home / "models")
    with JobStatus(folder, model, models_dir, attempts) as status:
        try:
            if attempts > MAX_ATTEMPTS:
                raise RuntimeError(
                    f"받아쓰다가 {MAX_ATTEMPTS}번 멈췄습니다. 다른 프로그램을 닫고 다시 하거나 '빠르게' 로 해 보세요."
                )
            status.update(**_transcribe(request, folder, home, model, status))
            final = "done"
        except CancelledError:
            final = "cancelled"
            status.update(state=final, message="그만두었습니다", seconds_left=None)
        except MemoryError:
            final = "failed"
            status.update(
                state=final,
                error="메모리가 모자랍니다. 다른 프로그램을 닫거나 '빠르게' 로 다시 해 보세요.",
            )
        except Exception as exc:
            final = "failed"
            print(f"[{folder.name}] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            status.update(state=final, error=str(exc) or type(exc).__name__)
    return final


def _transcribe(
    request: dict[str, Any], folder: Path, home: Path, model: str, status: JobStatus
) -> dict[str, Any]:
    from .output import render
    from .transcriber import transcribe_file

    audio = Path(str(request.get("path") or ""))
    if not audio.is_file():
        raise FileNotFoundError(f"녹음 파일을 찾을 수 없습니다: {audio}")

    speakers = int(request.get("speakers") or 0)
    # "ko+en" 처럼 적으면 말 구간마다 언어를 가린다.
    language = str(request.get("language") or "")
    languages = language.split("+") if "+" in language else []
    result = transcribe_file(
        audio,
        language=None if languages else language or None,
        engine=request.get("engine") or None,
        model=model,
        progress=status.progress,
        initial_prompt=request.get("words") or None,
        extra={"languages": languages},
        diarize=speakers >= 2,
        min_speakers=speakers if speakers >= 2 else None,
        max_speakers=speakers if speakers >= 2 else None,
    )

    text = render(result, "txt", speakers=True)
    (folder / "text.txt").write_text(text, encoding="utf-8")

    files: list[str] = []
    if text.strip():
        target = output_folder(audio, home / "결과")
        saved = free_path(target, f"{audio.stem}_받아쓰기", ".txt")
        # 메모장 옛 판도 한글을 알아보게 앞에 표시(BOM)를 붙인다.
        saved.write_text(text, encoding="utf-8-sig")
        files.append(str(saved))
        if request.get("subtitles"):
            srt = free_path(target, f"{audio.stem}_자막", ".srt")
            srt.write_text(render(result, "srt", speakers=True), encoding="utf-8-sig")
            files.append(str(srt))
    return {
        "state": "done",
        "message": "완료",
        "fraction": 1.0,
        "seconds_left": None,
        "finished": time.time(),
        "audio_seconds": round(result.duration, 1),
        "language": result.language,
        "characters": len(text.strip()),
        "files": files,
    }


# --------------------------------------------------------------------------- #
# 차례로 처리


def waiting_jobs(home: Path) -> list[Path]:
    """아직 끝나지 않은 일을 맡긴 차례대로 돌려준다.

    일꾼은 하나뿐이라, 내가 시작할 때 '하는 중' 으로 남아 있는 것은 컴퓨터가 꺼져 끊긴 일이다. 다시 한다.
    """
    found: list[tuple[float, str, Path]] = []
    for request in (home / "jobs").glob("*/request.json"):
        folder = request.parent
        state = (read_json(folder / "status.json") or {}).get("state", "queued")
        if state in ("queued", "running"):
            asked = (read_json(request) or {}).get("asked")
            found.append((float(asked or 0), folder.name, folder))
    return [folder for _, _, folder in sorted(found)]


def run_all(home: Path) -> int:
    (home / "jobs").mkdir(parents=True, exist_ok=True)
    lock = RunnerLock(home / "runner.lock")
    if not lock.acquire():
        return 0  # 이미 다른 일꾼이 차례로 하고 있다.
    _be_a_good_neighbour()
    finished = 0
    while jobs := waiting_jobs(home):
        run_job(jobs[0], home)
        finished += 1
    return finished


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voicescribe.job_runner", description=__doc__)
    parser.add_argument("--home", required=True, type=Path, help="일감과 모델을 두는 폴더")
    args = parser.parse_args(argv)
    run_all(args.home)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
