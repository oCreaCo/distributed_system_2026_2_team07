# 2026-12-05 06:00 시뮬레이터 v3 3차: 코드에서 유도한 이벤트 모델, λ ∝ S의 원인 후보, A100 계획

worktree `simulator-v3`에서 했다. LLM API와 A100은 쓰지 않았고, CPU는 `taskset -c 9-11`(3코어)만 썼다.
**`sim/stepsim.py`와 `sim/theta.json`은 바꾸지 않았다.**
- 새 이벤트 모델은 정확하지만 1회 계산이 v2보다 약 10⁴배 느리다. 그래서 cost_fn에 쓰지 않고 오프라인 기준 모델로 둔다.
- 이 모델은 v3의 닫힌 식이 쓰는 λ ∝ S에 원인 후보를 준다.

후보별 수치는 `sim/v3_log.md` "Round 3"(#49–#56), 스크립트는 `sim/scratch/r3_*.py`와 `cands4.py`, 계획은 `k8s/calib3/`에 있다.
holdout(17 run)은 이벤트 모델로 한 번만 봤다 (버퍼 크기를 먼저 고정한 뒤).

## 1. 코드와 로그에서 새로 확인한 것

- **DT-FM (`pipeline_parallel/dist_gpipe_pipeline_async.py`)**
  - recv와 send는 서로 다른 CUDA stream에서, 계산은 default stream에서 돈다. NCCL communicator는 파이프라인마다 하나다.
  - host는 micro-batch마다 recv(i) → 계산(i) → send(i) 순서로 launch한다.
- **pod의 NCCL은 2.20.5다** (11-14 로그의 torch watchdog 메시지).
  - 한 communicator의 커널은 host launch 순서대로 직렬화된다. 따라서 recv(i+1)은 send(i)가 끝나야 시작한다.
  - socket transport에는 CTS가 없고, 흐름 제어는 TCP뿐이다.
  - 네트워크 peer당 p2p channel 수는 2에서 시작한다. `2·nRanks > 4·p2pnChannels`인 동안 반으로 줄인다 (`paths.cc`).
    p2pnChannels = 2로 가정하면 PP2·PP4는 2개, PP8은 1개다. pod에서 확인하지는 않았다.
- **`k8s/test.py`의 tc 설정**
  - pod마다 (지연, 대역폭) 쌍 하나에 netem 큐 하나를 둔다. 같은 쌍의 목적지는 이 큐를 공유하고, limit이 커서 손실이 없다.
  - 그래서 들어오는 hop의 TCP ACK가 같은 큐에서 나가는 activation 뒤에 줄을 설 수 있다.
- **`dist_runner.py`의 기본값이 `--profiling tidy_profiling`이다.** 모든 보정 run이 이 설정으로 돌았다.
  - 각 phase 끝에 `torch.cuda.synchronize()`가 있다. 그래서 rank별 fwd/bwd 시간은 GPU 작업(send 포함)이 끝난 시각이다.
  - micro-batch별 CUDA event trace가 pod의 `/workspace/DT-FM/trace_json/*_<tag>.json`에 남아 있을 수 있다. 수집하지 않았다.
- **NCCL pair bench (c2s305)**
  - 작은 메시지의 왕복 지연은 정확히 d다. handshake가 없다.
  - 64 MiB 전송 효율은 대역폭이 아니라 지연에 따라 달라진다: 0.87 (1.5 ms) → 0.55 (54–62 ms).
    전송마다 RTT 4–8개가 더 걸리는 셈이고, TCP slow start와 맞는다.
- **λ ∝ S는 hop 하나의 국소 현상이 아니다.**
  - T1에서 모든 hop이 지역 경계(11 ms)를 넘는 경우를 비교했다. PP4 T1_rnd0의 forward 주기는 x + 2·11 ms, PP8 p8d1_T1_rev는 x + 6·11 ms다.
  - 각 stage가 보는 국소 조건은 같은데, hop마다 더해지는 양이 PP8에서 더 크다.

## 2. 이벤트 모델 (`sim/scratch/r3_net.py`)

chunk(128 KiB) 단위로 hop마다 다음을 시뮬레이션한다. 측정이나 코드에서 온 규칙만 넣었다.
- GPU send 커널 → 송신 버퍼 → netem 큐(공유, 위의 netem rate 식) → 수신 소켓 버퍼 → NCCL FIFO → recv 커널
- TCP: ACK, window update, slow start (IW 10 MSS), idle restart (RTO = srtt + 200 ms)
- NCCL 커널 직렬화
- p2p channel 수 c(S): 연결 하나가 채널 하나다.

자유 파라미터는 연결당 소켓 버퍼 b 하나다.

단계별 결과 (phase 수준: replica별 forward 주기 251개, MAPE 전체/PP4/PP8):

| 모델 | 전체 | PP4 | PP8 (bias) |
|---|---|---|---|
| v3 닫힌 식 (in-sample 적합) | 9.9 | 8.5 | 7.8 |
| 직렬화 + 버퍼 + window (λ 없음) | 9.4 | 7.6 | 37 (−37) |
| + 수신 버퍼 제한 + slow start | 9.9 | 7.8 | 35 (−35) |
| + 무작위 전송 지연 (긴밀 결합 라인) | | | PP8/PP4 비율 1.00 → 1.06 (실측 1.51) |
| **+ NCCL channel 규칙 (PP8은 연결 1개), b = 4 MiB** | **8.7** | **7.8** | **5.3 (+2.5)** |

- channel 규칙 없이 모든 S에서 2개면 PP8 −35%, 모든 S에서 1개면 PP4 +50%다.
- **해석:**
  - 연결당 버퍼(약 4.5 MiB)가 activation 한 개(8 MiB)보다 작다. 그래서 PP8의 hop은 micro-batch마다 window update를 기다린다.
  - PP4는 연결이 2개라 버퍼 합이 9 MiB여서 이 대기가 거의 없다.
  - 결과적으로 PP8에서 hop마다 지연이 드러나는 양이 약 2배가 된다.
- **rank별 시간(과제 2):**
  - 수신 버퍼가 무제한이면 병목 상류 stage들이 몇 초 일찍 끝난다 (T4 3.7 s).
  - 실측은 stage마다 약 한 주기씩 늦게 끝난다 (T4 258/259/150 ms). 제한 버퍼 모델은 234/233/92 ms다.
  - hop당 버퍼링은 메시지 한 개 이하라는 증거다.

## 3. 같은 절차의 비교 (120 run LOTO + 엄격한 검증)

iteration = G·(이벤트 모델 forward + backward) + v3 DP·optimizer.
- 계산 파라미터는 `theta.json`으로 고정했다. no-tc run으로만 맞춘 값이라 fold마다 같다.
- fold마다 다시 맞춘 것은 beta, W(DP), dp_eff, opt뿐이다. 파이프라인 파라미터는 없다.

| | v3 | **이벤트 (b 4.5 MiB)** | 이벤트 (b 4, 비-PP8 기준 선택) |
|---|---|---|---|
| LOTO MAPE (PP8 / PP4 / PP2) | 5.0 (8.4 / 4.7 / 3.6) | **3.7 (6.5 / 3.4 / 3.9)** | 4.1 (10.9 / 3.4 / 3.4) |
| 순서 쌍 | 417–418 | 420 | 414 |
| Spearman | 0.934–0.943 | 0.941 | 0.948 |
| top-1 손해 평균 / 최대 | 0.22 / 1.99% | 0.14 / 1.99% | 0.14 / 1.99% |
| PP8 빼고 보정 → PP8 | 19.9% (−19.9) | **6.4% (+6.2)** | 10.8% (+10.8) |
| 11-03만 보정 → 11-15 | 8.05% (PP8 17.1), 96/101, 0.924 | **3.44% (5.3), 99/101, 0.941** | 4.23% (9.7), 99/101, 0.963 |
| holdout 17 run (한 번만) | 5.2%, 비율 오차 3.9%, 10/10 | **3.2%, 1.7%, 10/10** | – |

- **버퍼 b 선택**
  - b는 절벽 파라미터다. 3.5 MiB면 MAPE 10.4%, 6 MiB면 5.4% (T2 손해 29.5%), 8 MiB면 8.6%다. 4–5 MiB에서만 좋다.
  - PP8을 보지 않고 비-PP8 LOTO MAPE로만 고르면 b = 4다.
  - 4.5는 비-PP8에서 좋은 구간(4–5)의 가운데여서 holdout 전에 후보로 고정했다.
  - Linux 기본값(tcp_wmem 최대 4 MiB, tcp_rmem 최대 6 MiB)과 맞는 크기다. DP에 맞춘 W ≈ 7.5 MiB ≈ 연결 2개 × b와도 맞는다.
- **ablation:** 다섯 가지 중 하나라도 빼면 MAPE나 순위가 나빠진다.
  - 빼 본 것: channel 규칙, 직렬화, 수신 버퍼 제한, slow start, netem 큐 공유
  - 예: 직렬화가 없으면 PP8 23%, 수신 버퍼가 무제한이면 PP8 21%, slow start가 없으면 T2 손해 29.5%다.
- **열린 문제 (b)–(c)**
  - **(c) 긴 hop 하나:** 평균 오차 −2.7% → −0.2%로 사라진다. T4는 −5% → +1%다.
  - **(b) 방향:** p4d2_c2s305 rev/best는 실측 0.969, v3 0.989, 이벤트 0.971로 설명된다. c2s323과 PP8은 설명하지 못한다.
- **약점:** p8d1_T1_identity(느린 hop 하나 + 1 ms hop 여섯)를 +16% 과대 예측한다. c2s323 PP8은 +6~10%다.

## 4. cost_fn으로 쓸 수 있나, 닫힌 식은 무엇인가

- **속도:** N8 run 하나에 약 0.4 s, N32·N64 배치 하나에 약 1.7 s CPU가 든다. v2(0.12 ms)의 약 10⁴배이고, chunk를 키워도 8배 이상 빨라지지 않는다.
  **2000회 cost_fn에는 쓸 수 없다. 오프라인 기준 모델로 둔다.**
- **닫힌 식 근사는 v3 그대로다.**
  - 이벤트 모델에서 S 의존성은 channel 수에서 나온다. 식으로는 λ_S = hop_lat·2/c(S)이고, c는 S ≤ 4에서 2, S ≥ 5에서 1이다.
  - 채점에 쓰는 S ∈ {4, 8}에서는 v3의 S/4와 같다. PP2는 병목 외 hop이 없다.
  - 즉 v3의 맞춘 형태에 물리적 원인 후보가 생겼다. 코드는 바꿀 필요가 없다.
- **큰 N 일치도** (round 2와 같은 배치 218개, N32·N64 topology 12개)
  - Kendall τ 평균 0.666 (최소 0.284), top-1 일치 4/12다.
  - v3가 고른 배치가 이벤트 모델에서 입는 손해는 평균 1.42%, 최대 3.87%다.
  - 이벤트 모델의 절대 시간은 paper_ga 기준 v3보다 6–45% 길다.
  - 이벤트 모델에서의 프로그램 점수(N32 / N64): agent_cc 1.180 / 1.060, EvoX 1.143 / 1.048, adaevolve 1.316 / 1.223.
    v3에서는 1.234 / 1.127, 1.181 / 1.117, 1.327 / 1.318이다. **순서는 같다.**
- **닫힌 식으로 다르게 시도한 것** (`cands4.py`: 파이프라인 x를 공칭 대역폭으로)
  - λ에 S/4를 곱하면 PP8 외삽은 좋다 (PP8 제외 5.8%). 하지만 LOTO가 6.1%로 나빠지고 T2 손해가 29.5%다. 기각했다.

## 5. A100 계획 (`k8s/calib3/`, 실행하지 않음)

- **0단계 (run 없음):** pod에 남아 있을 tidy trace를 수집한다. 120 run 전부 micro-batch별 recv/계산/send 시간이 있을 수 있다.
- **사전 작업:** `k8s/calib3/test_py.patch`를 적용한다 (`git apply --check` 통과). run별 `env`·`sysctl`과 trace 복사를 추가한다.
- **`mech.json` (6 run, T1):** p8 rev / p4 rnd0 반복, `NCCL_NCHANNELS_PER_NET_PEER=2`(PP8)·`=1`(PP4), TCP 버퍼 32 MiB, M = 16.
  - 예측은 아래와 같다 (초/iteration).

    | run | channel 가설 (이벤트 모델) | λ(S)가 단순한 적합값일 때 (v3) |
    |---|---|---|
    | PP8 ch2 | 27.6 | 35.4 |
    | PP4 ch1 | 44.9 | 27.3 |
    | PP8 big buffer | 23.9 | 35.4 |

  - 두 run(ch2와 ch1)이면 (a)를 판정할 수 있다.
- **`dp.json` (4 run, c2s305):**
  - PP2×DP4 배치 두 개: chain 모델은 62 vs 84 s, star 모델은 91 vs 67 s로 순서가 반대이고 차이는 26–35%다.
  - p4d2 best / bestrev 반복으로 방향 효과의 trace를 얻는다.
  - 모든 run에서 `NCCL_DEBUG=INFO`로 channel 수와 DP ring 순서를 기록한다.
  - DP8은 GPU 8장으로 돌릴 수 없다 (DT-FM은 PP ≥ 2). DP4에서 chain 구조와 ring 순서를 확인하는 것이 가능한 최선이다.
- 총 10 run, 약 1.5시간이다.

## 추가한 가정

- 모델 코드에는 추가한 가정이 없다.
- 이벤트 모델은 다음을 가정한다.
  - NCCL p2p channel 규칙에서 p2pnChannels = 2
  - 연결당 버퍼 4.5 MiB
  - Linux TCP 기본 동작: IW 10, slow start after idle, RTO 하한 200 ms
  - netem 큐 공유 방식은 `k8s/test.py` 코드 그대로다.
- 모두 pod에서 확인하지 않았다.

## 남은 것

- (a) channel 가설은 A100 run 2개(ch2/ch1)로 판정할 수 있다. 맞으면 v3의 `S/4`를 `2/c(S)`로 바꾼다. 채점 결과는 같고 설명만 바뀐다.
- (b) c2s323과 PP8의 방향 효과, p8d1_T1_identity의 +16%는 설명하지 못했다.
- (d) DP8 chain은 여전히 측정이 없다 (DP4 대리 실험만 가능).
- 이벤트 모델이 맞다면 N32·N64 절대 시간이 v3보다 길다. 배치 순위 차이(τ 0.67)는 프로그램 순서를 바꾸지 않는다.

## 부록: 추가 확인

- **rank별 phase 시간 (960개)**
  - 이벤트 모델 MAPE는 fwd 8.7%, bwd 9.9%다 (PP8 3.8 / 6.0).
  - v3(rank 구분 없는 (M+S−1)·P)는 21.0%, 14.7%다.
- **큰 N 불일치는 구조적이다.**
  - 이벤트 모델끼리 비교하면 순위가 안정적이다: b 4.5와 5 사이 τ 0.967, netem 공유 유무 사이 τ 0.998.
  - v3를 이벤트 시간에 다시 맞춰도 MAPE만 20% → 7.8%로 줄고, τ는 0.66 그대로다.
  - 불일치는 주로 파이프라인 항에 있다. v3 닫힌 식에 무엇이 빠졌는지는 찾지 못했다.
  - 다만 v3가 고른 배치의 손해는 최대 3.9%로 작다.
