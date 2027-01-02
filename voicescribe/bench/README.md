# 음성인식 후보 비교

지금 쓰는 Whisper(large-v3-turbo)보다 한국어를 잘 받아쓰는 로컬 모델이 있는지 같은 조건으로 잰다.
모델·데이터·결과는 전부 `~/.cache/voicescribe-bench` 에 두고 저장소에는 넣지 않는다
(MagicHub 는 재배포 금지, 회의 녹음은 개인 자료).

## 실행

```bash
cd voicescribe
.venv/bin/python bench/download.py          # 처음 한 번: 모델 5종 + 데이터 (약 10GB)
bench/run_queue.sh                          # 백그라운드로 7개 모델 비교. 끊겼으면 다시 실행하면 이어서 한다
tail -f ~/.cache/voicescribe-bench/run_all.log
.venv/bin/python bench/report.py            # 결과 표 (모든 모델이 끝낸 항목만 비교)
.venv/bin/python -m pytest bench/test_score.py -q   # 채점기 검사
```

`rapidfuzz` 가 필요하다(`uv pip install --python .venv/bin/python rapidfuzz`).

## 후보 (모두 sherpa-onnx 로 CPU 에서 돈다 — 이미 쓰는 의존성)

| 이름 | 모델 | 비고 |
| --- | --- | --- |
| whisper-turbo | 지금 제품 그대로(faster-whisper, 빔 5, VAD) | 기준선 |
| whisper-large-v3 | 제품의 `-m large-v3` | |
| qwen3-1.7b / qwen3-0.6b | Qwen3-ASR (Apache-2.0) | 1.7B 는 커뮤니티 int8 변환본 |
| cohere | Cohere Transcribe 14개 언어 | |
| funasr-mlt | Fun-ASR-MLT-Nano (Apache-2.0) | 커뮤니티 int8 변환본 |
| nemotron | Nemotron 3.5 스트리밍 0.6B (OpenMDW) | sherpa 가 한글 띄어쓰기를 지워서 토큰을 직접 잇는다 |

VibeVoice-ASR(8.7B)는 노트북 CPU·메모리로 무리라 뺐다.

## 데이터

- `kspon-clean`, `kspon-other` — KsponSpeech 평가셋 앞 100문장씩. 사람이 받아 적은 자연 발화.
  `(철자)/(발음)` 이중 전사는 어느 쪽으로 적어도 맞힌 것으로 본다.
- `magichub` — 2인 대화 3편의 앞 8분. 두 사람 휴대폰 녹음(다른 방)을 섞었다. 긴 녹음을 자르는 과정까지 잰다.
- `meeting=경로:시작초:길이초` — 실제 회의 녹음. 정답이 없어 결과만 남긴다(클로바 결과를 정답으로 쓸 예정).

## 채점

글자 오류(띄어쓰기 무시)와 어절 단위 빠뜨림·틀림·덧붙임을 함께 본다. 군말(어, 음…)과 잡음 표시는 뺀다.
빠뜨림 1 + 덧붙임 1 은 틀림 2 와 비용이 같아서, 종류별 비율은 정렬 방식에 따라 조금 달라질 수 있다.

## 영어 (한국어와 함께 가장 많이 쓰는 언어)

`run_english.py` — AMI 회의 코퍼스(CC-BY-4.0)의 탁자 위 마이크 하나(sdm) 녹음에서 4인 회의 3편,
2초 이상 발화 200개(`data/ami/utts.tsv`). 휴대폰을 탁자에 두고 녹음하는 상황과 가깝다.
정답은 숫자를 글로 적고 군말(um, uh…)까지 적혀 있어 정답·결과를 같은 규칙으로 맞춘 뒤 채점한다.

```bash
.venv/bin/python bench/run_english.py --model whisper-turbo    # qwen3-1.7b 도 같은 식
cd bench && ../.venv/bin/python report.py ami-sdm
```

`~/.cache/voicescribe-bench/english.sh` 가 한국어 비교가 끝나기를 기다렸다가 결승 후보 둘(whisper-turbo,
qwen3-1.7b)을 돌리고 `results/REPORT_EN.md` 를 만든다.

## 한국어와 영어가 섞인 말

`run_mixed.py` — 사람이 섞어 말한 HiKE(Apache-2.0) 자료에서 업무 말 위주로 60문장을 골라 네 녹음으로 이어 붙인다.
예: "이건 혼자 판단하기 어려운 건이라서요. I'll loop in the legal team for a review."

2026-12-30, large-v3-turbo, 60문장(영어 476낱말, 한글 702자). 시간은 두 녹음을 함께 돌린 값이다.

| 방법 | 영어 틀림 | 한글 틀림 | 덧붙음 | 녹음 223초(2·3번)에 걸린 시간 |
| --- | --- | --- | --- | --- |
| `tiny` 로 언어를 가리고 바뀔 때마다 끊어 듣기(1.1.0) | 52 | 97 | 50 | 324초 |
| `small` 로 가리고 같은 언어끼리 모아 듣기(1.2.0) | 41 | 43 | 29 | 211초 |

혼자 돌리면 115초 녹음에 59초가 걸린다(i7-12700H, 8스레드).

앞의 방법은 "내부 benchmark 결과 보고서, 이번 주 금요일까지 deliver 부탁해." 를 통째로 빠뜨렸다. 뒤의 방법은 60문장이 모두 나왔다.
뜻이 뒤집힌 곳이 하나 있다: "The problem isn't lack of…" → "The problem is the lack of…". 받아쓴 글에서 not 은 믿지 말 것.

2026-12-31, 같은 60문장으로 더 큰 모델을 견줬다. 시간은 다른 일과 함께 돌린 값이라 서로의 비율만 본다.

| 모델 | 영어 틀림 | 한글 틀림 | 덧붙음 | 녹음 443초(네 개)에 걸린 시간 |
| --- | --- | --- | --- | --- |
| `large-v3-turbo` (지금 제품) | 45 | 39 | 39 | 339초 |
| `large-v3` | 35 | 50 | 42 | 1366초 |
| `large-v3-turbo`, 빔 1 | 49 | 43 | 59 | 331초 |

`large-v3` 는 틀린 수를 더하면 127로 지금 제품(123)과 비슷한데 시간은 4배다. 빔 1 은 151로 더 틀린다. 그래서 `large-v3-turbo` 와 빔 5 를 그대로 쓴다.
같은 녹음을 다시 돌리면 글이 똑같이 나온다. 그런데 12-30 에는 같은 60문장에서 41 / 43 / 29 가 나왔다. 그때는 녹음을 WAV 로 저장했다가 읽어서 달라진 것으로 보이지만 확인하지는 않았다.
이만큼은 저절로 흔들리므로, 합쳐서 10개쯤 차이로는 어느 쪽이 낫다고 하지 않는다.

2027-01-02, 같은 60문장으로 텔레그램이 공개한 TinyASR(Apache-2.0, 언어마다 30~38MB)을 견줬다.

| 방법 | 영어 틀림 | 한글 틀림 | 덧붙음 |
| --- | --- | --- | --- |
| `large-v3-turbo` (지금 제품, 12-31 값) | 45 | 39 | 39 |
| TinyASR, 쉬는 자리에서 잘라 조각마다 언어를 고름 | 96 | 119 | 75 |
| TinyASR, 통째로 한국어 | 387 | 195 | 35 |
| TinyASR, 통째로 영어 | 86 | 702 | 7 |

TinyASR은 한 번에 언어 하나만 받는다. 한국어 파일과 영어 파일이 따로라 한 문장 안에서 말이 바뀌면 못 따라간다.
"We should add some 떡 samples…" → "…some top samples…", "즉시 rollback 진행하고" → "즉시 500 진행하고".
대신 빠르다: 녹음 115초에 17초(브라우저용 WebAssembly 판, 스레드 하나). 정확도가 먼저라 `large-v3-turbo` 를 그대로 쓴다.
0.3초 넘게 쉬는 자리에서 자르고 `tinylid` 로 ko·en 중 하나를 고르게 했다. 자르는 방법은 시험용으로 만든 것이라 다듬으면 조금 나아질 수 있다.

같은 날 한 언어만 있는 녹음도 쟀다. 지금 제품은 한국어·영어 섞임 설정 그대로, TinyASR은 언어를 미리 알려 줬다.

| 녹음 | `large-v3-turbo` (지금 제품) | TinyASR |
| --- | --- | --- |
| 한국어 낭독(FLEURS 40문장, 519초), 글자 틀림 | 2.6% | 3.5% |
| 한국어 두 사람 대화(MagicHub 3편, 437초), 글자 틀림 | 15.7% | 11.5% |
| 영어 낭독(FLEURS 40문장, 429초), 낱말 틀림 | 8.0% | 11.4% |

한국어만 있는 대화는 TinyASR이 덜 틀렸다. 차이의 절반 넘게는 지금 제품이 "그", "뭐", 되풀이한 말을 덜 적어서 빠진 글자다(188자와 144자). 다르게 적은 글자도 70자와 50자로 TinyASR이 적다.
영어와 섞인 말은 지금 제품이 낫다. 60문장을 하나씩 잘라 조각마다 덜 틀린 언어를 정답을 보고 골라 줘도 TinyASR은 197곳이 틀린다(지금 제품 123). 영어가 든 다른 파일(`en-es-it-pt`)로 바꿔도 199곳이다.
TinyASR은 크기별이 아니라 언어별로 나뉘고 한국어 파일은 하나다. 만든 쪽 표(FLEURS, 한국어 382문장)도 5.5 와 5.1(turbo)로 비슷하다.
