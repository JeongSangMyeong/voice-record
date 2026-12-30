---
name: voicescribe-dev
description: voicescribe/ 프로젝트의 코드를 고치거나 기능을 추가할 때 따르는 규칙. 새 음성인식 엔진·번역기·출력 포맷 추가, 테스트 실행, 웹 UI 수정 방법을 담고 있다.
paths: ["voicescribe/**"]
allowed-tools: Bash, Read, Edit, Write, Glob, Grep
---

# VoiceScribe 개발 규칙

## 절대 규칙

1. **무거운 라이브러리는 최상위에서 import 하지 않는다.** `faster_whisper`, `torch`,
   `transformers`, `fastapi`, `mcp` 는 반드시 함수 안에서 지연 import 한다.
   설치되지 않은 환경에서도 `import voicescribe` 와 테스트가 성공해야 한다.
2. **테스트는 인터넷과 AI 모델 없이 통과해야 한다.** 새 테스트에서 모델을 내려받지 않는다.
   합성 오디오(`tests/conftest.py` 의 `synth_speech`)와 `demo` 엔진을 쓴다.
3. **사용자에게 보이는 문자열은 한국어로 쓴다.** 에러 메시지에는 해결 방법을 함께 넣는다.
4. **유료 서비스를 기본값으로 두지 않는다.** 무료·로컬이 기본, 유료 API 는 선택 사항이다.

## 테스트

```bash
cd voicescribe && .venv/bin/python -m pytest tests/ -q
cd voicescribe && .venv/bin/python -m ruff check src tests
```

코드를 고쳤으면 **반드시** 위 두 가지를 돌려 통과를 확인한 뒤 보고한다.

## 새 음성인식 엔진 추가

1. `src/voicescribe/engines/<이름>_engine.py` 에 `TranscriptionEngine` 을 구현한다.
   - `is_available()` — 패키지 설치 여부만 확인(모델 다운로드는 확인하지 않는다).
   - `install_hint()` — `pip install` 명령을 포함한 안내.
   - `transcribe(audio, options, progress)` — `TranscriptionResult` 반환.
2. `engines/registry.py` 의 `_ensure_builtins()` 에 등록하고, 필요하면 `DEFAULT_PRIORITY` 를 조정한다.
3. `pyproject.toml` 에 optional-dependencies 항목을 추가한다.
4. `tests/test_engines_and_pipeline.py` 에 레지스트리 테스트를 추가한다.

## 새 출력 포맷 추가

1. `src/voicescribe/output/formatters.py` 에 `to_<포맷>(result, *, ...)` 함수를 만든다.
2. `FORMATTERS` 와 `FORMAT_DESCRIPTIONS` 에 등록한다.
3. 포맷터가 모르는 옵션은 `render()` 가 알아서 걸러 주므로, 필요한 인자만 선언하면 된다.
4. `test_every_format_accepts_shared_options` 가 자동으로 새 포맷을 검사한다.

## 웹 UI 수정

- `src/voicescribe/web/server.py` 에는 **`from __future__ import annotations` 를 넣지 않는다.**
  FastAPI 가 지연 import 한 타입을 해석하지 못해 500 에러가 난다.
- SSE 스트림 종료는 **방금 내보낸 이벤트의 status** 로 판단한다. 살아 있는 `job.status` 로
  판단하면 마지막 완료 이벤트가 유실된다(이미 한 번 발생했던 버그).
- 화면 문구를 바꿨으면 `tests/test_cli_web_mcp.py::TestWebApi` 를 돌려 확인한다.

## 검증된 함정 (건드리기 전에 읽을 것)

아래는 전부 이 저장소에서 직접 재현해 확인한 것이다. 되돌리지 말 것.

1. **SenseVoice 는 2026-10-20 에 뺐다** — 실제 회의 녹음에서 단어 경계가 무너지고 화자 구분이
   안 됐다. 다시 넣지 말 것. `TestRegistry::test_sensevoice_is_gone` 이 막는다.
2. **sherpa 모델에 긴 오디오를 넣을 때(bench)** — 통째로 넣으면 메모리가 제곱으로 늘어
   (15분 → 13GB) VAD 로 잘라야 한다. 잘린 구간을 그대로 쓰면 한국어 띄어쓰기가 깨지니 원본에서
   앞뒤 0.8초 여유를 두고 다시 자른다. sherpa VAD 프레임은 512 샘플 고정이고 시간 단위는 **초**다.
   구현은 `bench/run_bench.py` 의 `_vad_split`.
3. **화자 분리는 ERes2Net + 임계값 1.1** — 임계값은 임베딩 모델마다 다르다. CAM++ 는 0.8 이 맞았지만
   ERes2Net 에 0.8 을 쓰면 2인 대화가 3~5명이 된다. 모델을 바꾸면 임계값도 실제 대화로 다시 재야 한다
   (2026-10-07: 사람 수를 2로 정한 한국어 2인 대화에서 ERes2Net 81.5%, CAM++ 75.3%, WeSpeaker 61.7%).
4. **모델 URL 의 `speaker-recongition-models` 오타는 업스트림 그대로**다. 고치면 404.
5. **argostranslate 는 가볍게 설치할 수 없다** — `argostranslate.translate` 가 최상위에서
   `stanza` 를 import 하고, stanza 가 PyTorch·CUDA 를 끌어온다. `--no-deps` 우회는 실패한다.
6. **libsndfile 은 m4a/webm 을 못 읽는다** — 브라우저 녹음이 바로 그 형식이다. PyAV 가 먼저다.
7. **pydub 은 쓰지 않는다** — `ffprobe` 실행파일까지 요구한다.
8. **`.mcp.json` 에 중첩 변수 확장을 쓰지 않는다** — `${VAR:-${OTHER}/경로}` 는 확장되지
    않고 문자 그대로 남아 서버가 ENOENT 로 죽는다. 대신 `scripts/mcp_launcher.py` 를
    거치게 한다. `tests/test_mcp_launcher.py` 가 이 회귀를 막는다.

### 브라우저판 (아이폰에서 '로딩하다가 새로고침' 되던 문제, 2026-10-07)

9. **웹킷(아이폰의 모든 브라우저·맥 사파리)에는 onnxruntime 일반 판을 쓴다.**
    라이브러리는 `navigator.vendor` 로 사파리를 가려내는데, vendor 는 작업자 안에 없다.
    그래서 작업자에서는 asyncify 판을 고르고, 이 판이 iOS 26.2 이후 웹킷 JIT 메모리
    폭주(onnxruntime#26827)를 일으켜 사파리가 탭을 끄고 다시 연다. `useWebKitSafeBuild`
    를 지우지 말 것. 일반 판에는 그래픽 가속이 없어 웹킷은 CPU 로 돈다.
10. **q8 디코더에는 `graphOptimizationLevel: "basic"` 이 필요하다**(onnxruntime-web 1.26).
    없으면 "TransposeDQWeightsForMatMulNBits Missing required scale" 로 세션을 못 만든다.
    인코더는 q4 로 둔다. q8 인코더는 tiny 에서 "베베베…" 만 낸다. CPU 에서 디코더를 q4 로
    돌리면 세 배 느리고 메모리도 더 쓴다.
11. **transformers.js 는 세션 생성·실행을 하나의 Promise 줄로 묶는다.** 한 번 실패하면 그
    작업자에서는 이후 호출이 모두 같은 오류로 끝난다. 다시 하려면 새 작업자를 띄운다
    (그래픽 가속이 끊기면 `resume` 으로 이어서 하는 이유).
12. **아이폰 탭 메모리 한도는 약 1.5GB** — 크롬 실측 '큼' +4GB, '보통' +1.1GB. 아이폰에는
    '큼' 을 내놓지 않는다. 사파리는 COEP `credentialless` 를 몰라 격리가 안 된다(CPU 1개).
13. **웹 화자 구분은 언어별로 모델이 둘이다** — 한국어는 `speaker-model/eres2net-base/`(저장소에 직접 넣음),
    그 밖은 Hugging Face 의 WeSpeaker. ERes2Net 은 영어 회의에서 더 나빠서 나눴다.
    - 같은 사이트의 모델은 transformers.js 에 **경로**(`/voice-record/speaker-model/...`)로 준다. 전체 URL 을
      주면 "invalid model ID" 로 거부된다. 받는 동안만 `env.allowLocalModels` 를 켜고 꼭 되돌린다.
    - 최상위 `/models/` 는 `.gitignore` 에 걸려 있어 그 아래에 두면 커밋되지 않는다.
    - 모델 파일은 Git LFS 로 바꾸면 안 된다(GitHub Pages 가 LFS 를 내주지 않는다). 100MB 를 넘기지 않는다.
    - 기준값은 모델마다 다르다. ERes2Net 을 WeSpeaker 기준(0.35)으로 쓰면 안 된다.
    - 인원 '자동' 이면 말한 시간 10% 미만 무리를 가장 닮은 사람에게 합친다(`mergeQuietSpeakers`).
      영어는 목소리 모델이 원래 약해서(정답 구간으로도 2인 73%) 기준값만으로는 못 고쳤다.
      인원을 정했으면 합치지 않는다. 측정 스크립트: `~/.cache/voicescribe-bench/web-spk*/`
14. **transformers.js 에 `language: null` 을 넘기면 언어를 알아내지 않고 영어로 정한다**(경고 한 줄뿐).
    '자동 감지' 로 한국어 통화가 영어 번역으로 나오고 같은 문장을 되풀이했다(2026-10-09).
    `detectLanguage` 로 직접 고른 뒤 넘긴다. 시험은 사용자 실제 파일(`D:\calls`)로도 돌려 볼 것 —
    공개 평가셋만으로는 이 문제가 안 보였다.

## MCP 서버 수정

- `src/voicescribe/mcp_server.py` 는 mcp 1.x(`FastMCP`)와 2.x(`MCPServer`)를 모두 지원한다.
  둘 중 하나만 가정하고 고치지 않는다.
- 도구를 추가·삭제했으면 `TestMcpServer::test_server_builds_with_expected_tools` 의
  기대 목록도 함께 고친다.

## Claude 데스크톱 확장 수정 (`deploy/claude-desktop/`)

- 앱은 도구 하나가 몇 분 넘게 걸리면 끊는다. 받아쓰기는 `job_runner.py` 가 따로 돌며 하고,
  `server/index.js` 는 상태 파일만 읽는다. 도구 안에서 받아쓰기가 끝나길 기다리게 고치지 않는다.
- `server/index.js` 는 앱에 들어 있는 Node 로 돈다. npm 라이브러리를 쓰지 않는다.
- stdout 은 앱과 주고받는 통로다. `console.log` 를 쓰면 연결이 깨진다(`console.error` 는 괜찮다).
- `engines.base.report` 는 콜백에서 난 `Exception` 을 삼킨다. 그래서 그만두기(`CancelledError`)는
  `BaseException` 이다. 되돌리면 그만두기가 안 먹는다.
- 언어 기본값은 `ko+en` 이다. Whisper 는 30초를 한 언어로만 들어서, 섞인 회의를 통째로 넣으면 한쪽 문장이
  사라진다(영어 네 문장 중 셋). `multilingual` 옵션은 소용없었다. 엔진의 `_transcribe_mixed` 가 하는 일(되돌리지 말 것):
  1. 말 토막마다 `small` 로 언어를 가린다. `tiny`·`base` 는 영어 낱말이 섞인 한국어 문장이나 한국어 낱말이 섞인
     영어 문장을 틀리게 봐서 문장이 통째로 사라졌다. 언어를 가릴 때는 토막 길이만큼만 들어도 된다(5배쯤 빠르다).
  2. 같은 언어 토막을 28초까지 모아 한 번에 받아쓴다. 5초를 넣어도 30초어치 시간이 들기 때문이다. 받아쓸 때 창을
     토막 길이로 줄이면 같은 말을 끝없이 되풀이한다.
  3. 낱말의 끝 시각으로 제자리에 돌려놓는다. 시작 시각은 앞의 쉼까지 늘어나 첫 낱말이 앞 문장에 붙는다.
  4. 섞어 말하는 본보기 문장을 미리 들려준다. 없으면 "stakeholder들과" 를 "스테이콜더들과" 로 적는다. 소리가 작은 한국어
     녹음에서는 본보기 탓에 영어를 되풀이해 지어내서, 되풀이가 보이면 본보기 없이 다시 듣는다.
  5. 어느 말인지 확실하지 않은 토막은 가까운 말의 언어를 따른다. 1초짜리 맞장구를 영어로 들으면 하지 않은 말을 지어낸다.
  견줄 때는 `bench/run_mixed.py`(사람이 섞어 말한 HiKE 자료)를 쓰고, 한국어로만 말한 녹음에서 영어가 새로 생기지 않는지도 본다.
- `auto_transcribe`(폴더 지켜보기)는 앱이 켜져 있는 동안 `index.js` 가 폴더를 본다. 앱이 이 도구를 두 번 띄울 수 있어서
  일감 번호를 파일 이름과 크기로 정해 한 번만 맡긴다. 못 받아쓴 녹음은 되풀이하지 않고 옆에 까닭을 적어 둔다.
- 도구를 더하거나 빼면 `manifest.json` 의 `tools` 도 고친다. 라이브러리를 바꾸면 `묶기.py --lock`.
- 시험: `tests/test_claude_desktop.py` (node 가 있어야 다 돈다).
