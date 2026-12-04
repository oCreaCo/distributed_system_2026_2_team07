# 2026-12-05 06:25 시뮬레이터 v3 4차: 이벤트 모델에서 유도한 빠른 닫힌 식 v3.1 채택

worktree `simulator-v3`에서 했다. LLM API와 A100은 쓰지 않았고, CPU는 `taskset -c 9-11`(3코어)만 썼다.
holdout은 선택에 쓰지 않았다 (`compare_versions.py`가 채택 결정 뒤 v3.1 값을 출력했고, 이 데이터를 본 세 번째다).
후보별 수치는 `sim/v3_log.md` "Round 4"(#57–#62), 스크립트는 `sim/scratch/r4_*.py`에 있다.

## 1. 큰 N에서 v3와 이벤트 모델이 다른 이유

N32·N64 배치 218개(PP8, layer 3)의 replica·phase 2640개를 이벤트 모델(round 3, b 4.5 MiB)로 다시 돌려 나눠 봤다.
- phase 시간 = fill + (M − 1)·주기이고, fill은 중앙값 12%다. 차이는 주기에서 나온다. DP·optimizer 항은 두 모델이 같다.
- 주기를 설명하는 식 (적합 없음, 이벤트 주기 대비 MAPE):

  | 식 | MAPE | bias |
  |---|---|---|
  | v3 구조: max(계산, 전송) + 0.83·(병목 외 hop 지연 합) | 21.3% | −18.5% |
  | max 계산 + max 전송 | 29.1% | −25.9% |
  | **stage별 합: c_s + recv 대기(들어오는 hop) + send 대기(나가는 hop)** | **2.6%** | −1.5% |
  | + 양 끝 stage 겹침 + 공유 netem 큐 대기열 | 1.4% | −0.9% |

- **빠진 조각.** PP8에서는 activation(8 MiB)이 peer당 소켓 버퍼(4.5 MiB)보다 크다.
  - send 커널은 A − w 바이트가 ACK될 때까지, recv 커널은 window update까지 기다린다. 둘 다 **인접 hop**의 round trip(2d)이다.
  - 한 communicator의 NCCL 커널은 launch 순서로 직렬화된다 (recv(i+1)은 send(i) 뒤, send(i)는 계산(i) 뒤).
    그래서 중간 stage의 주기는 계산 + recv 대기 + send 대기의 **합**이고, 가장 느린 stage가 주기를 정한다.
  - v3는 max(계산, 전송)에 **모든** 비병목 hop 지연의 합을 더한다. 긴 hop이 파이프라인 전체에 흩어진 배치는 과하게,
    긴 hop 두 개 사이에 낀 stage는 덜 벌한다. λ를 다시 맞춰도 이 구조는 고쳐지지 않는다 (round 3: τ 0.666 → 0.658).
- **fill.** 모든 구간에서 fill ≈ Σ 계산 + 14·Σ hop 지연이다. 첫 micro-batch가 매 phase 차가운 TCP window(slow start)로
  hop을 건너는 비용이다 (hop당 약 7 RTT).
- **PP4 구간 (A ≤ w = 9 MiB).** 균일한 4-stage 라인을 지연별로 돌려 봤다 (`r4_sweep.py`).
  - 공유 큐가 없으면 주기 ≈ (4d + c + 13.2 MiB/B)/3, 있으면 (2d + c + 14 MiB/B)/2다 (지연 1 ms당 기울기 4/3과 1).
  - 이질적인 배치에서는 (2d_out + c + (2A − w)/B_out)/2가 더 있다 (무거운 stage 뒤의 느린 hop 하나).
  - 모두 메시지 2–3개가 도는 max-plus cycle 평균이다. send 커널이 직전 메시지의 버퍼 초과분 ACK을 기다리고,
    공유 큐가 들어오는 hop의 ACK을 늦춘다.

## 2. v3.1 식

replica·phase마다 주기 P를 아래 cycle 평균의 최댓값으로 계산하고, T_phase = (M − 1)·P + Σ c_s + 14·Σ d_h로 둔다.
식 전체는 [simulator.md](../simulator.md#v31-현재-θ-13개)와 `stepsim._pipe_v31`에 있다.
- 항상: 계산 c_s, hop의 대역폭·window 한계 A·max(1/B, 2d/w)
- A > w (PP8): 중간 stage c_s + [2d_in + (A − w − NF)/B_in] + [2d_out + (A − w)/B_out] (+ 공유 큐 대기열), 양 끝 stage는 한쪽만
- A ≤ w (PP4·PP2): 중간 stage의 2-token·3-token cycle (위 1절)
- **적합하는 파이프라인 파라미터가 없다.** 소켓 버퍼 4.5 MiB(round 3에서 비-PP8 LOTO가 좋은 구간 4–5 MiB의 가운데로 고른 값, 비-PP8 최적은 4)와 fill 계수 14(이벤트 fill 회귀)는
  θ에 고정값으로 넣었다. θ는 13개이고 `alpha`, `hop_lat`는 쓰지 않는다. 10개(v2)·11개(v3) θ는 이전과 비트 단위로 같은 값을 낸다.
- 이벤트 모델과의 차이 (replica·phase 시간 MAPE): 실측 run 구성 PP2 0.4, PP4 1.3, PP8 1.5%; 생성 topology N8–N64 1.2–1.8%.
  식을 정한 뒤 만든 topology(seed 2000–2009)에서 1.3–1.5%.
- 속도: N64 1회 0.154 ms (v3 0.164, v2 0.117). replica와 phase를 numpy로 한꺼번에 계산한다.

## 3. 같은 절차의 비교 (120 run LOTO + 엄격한 검증 + 이벤트 모델 순위)

| | v3 | 이벤트 모델 (오프라인) | **v3.1** |
|---|---|---|---|
| LOTO MAPE (PP8 / PP4 / PP2) | 5.0 (8.4 / 4.7 / 3.6) | 3.7 (6.5 / 3.4 / 3.9) | **4.2 (6.7 / 3.9 / 3.9)** |
| 11-03 / 11-15 | 4.6 / 5.5 | | 4.5 / 3.6 |
| 순서 쌍 (시작점 잡음 폭) | 418 (417–418) | 420 | 417 (416–420) |
| Spearman | 0.943 (0.934–0.943) | 0.941 | 0.947 (0.937–0.955) |
| top-1 손해 평균 / 최대 | 0.22 / 1.99% | 0.14 / 1.99% | 0.22 / 1.99% |
| PP8 빼고 보정 → PP8 | 19.9% (−19.9) | 6.4% | **6.1% (+6.0)** |
| 11-03만 보정 → 11-15 | 8.05% (PP8 17.1), 96/101 | 3.44%, 99/101 | **3.64% (PP8 5.8), 99/101, ρ 0.938** |
| 큰 N 배치 218개, 이벤트 모델 대비 τ / top-1 / 손해 평균·최대 | 0.666 / 4/12 / 1.42·3.87% | 1 | **0.897 / 9/12 / 0.08·0.46%** |
| 새 topology N32·N64 (seed 2000–2009) τ / top-1 | 0.798 / 15/20 | 1 | **0.930 / 18/20** |
| 새 topology N8·N16 (seed 2000–2009) τ / top-1 | 0.858 / 15/20 | 1 | **0.990 / 19/20** |
| 1회 계산 (N64) | 0.164 ms | ~1.7 s | **0.154 ms** |
| holdout 17 run (채택 뒤 출력, 선택에 안 씀) | 5.2%, 비율 오차 3.9% | 3.2%, 1.7% | 3.6%, 1.8% |

- 순서 쌍·Spearman·top-1 손해는 v3와 잡음 안에서 같다. MAPE, PP8 외삽, 날짜 분할, 큰 N의 이벤트 모델 일치는 v3.1이 분명히 좋다.
- 그룹별로 좋아진 곳: T4 5.0 → 1.1%, c2s305 PP4 8.9 → 2.9%, s102 7.2 → 3.5%, c2s305 PP8 7.4 → 3.4%.
  나빠진 곳: T1 PP8 3.9 → 9.4% (p8d1_T1_identity +14.7%, 이벤트 모델 +16.1%), T2 3.2 → 4.7%, PP2 0.5–1.0%p. 이벤트 모델과 같은 실패다.
- 시도하고 버린 것 (#58): PP4는 v3, PP8만 새 식으로 섞은 모델. PP8 데이터가 빠진 `hop_lat`가 0.25로 내려가 PP4가 나빠졌다
  (순서 쌍 413, Spearman 0.920). PP4 구간도 이벤트 모델의 cycle로 바꾼 뒤에야 둘 다 좋아졌다.
- 민감도 (#61): 소켓 버퍼 4.0 MiB면 PP8 LOTO 11.1%·PP8 제외 10.5%, 5.0 MiB면 3.3%·2.9%(순서 쌍 411). fill 계수 0이면 T2 top-1 손해 29.5%.
- 대리 모델(접근 3)은 필요 없었다. 유도한 식이 이미 이벤트 모델과 1–2% 이내다.

## 4. 채택과 재채점

- `sim/stepsim.py`: `_pipe_v31`, θ 13개면 v3.1. `PARAM_NAMES`에 `sock_buf_mb`, `fill_k` 추가, `NET_IDX_V31 = [5, 7, 8, 9]`.
- `sim/theta.json` = `compare_versions.py`의 v3.1 fit-on-all (시작점: v1 θ + `dp_bw_eff` 0.9 + `hop_lat` 0, `sock_buf_mb` 4.5, `fill_k` 14).
  v3 θ는 `sim/theta_v3.json`으로 남겼다. round 3·4 scratch와 `k8s/make_calib3_configs.py`는 이 파일을 읽게 바꿨다.
- v3 캐시는 `adrs/dtfm_placement/output/sim_v3/`에 백업하고 `reference.py`·`baselines.py`를 v3.1로 다시 돌렸다.
- 재채점 (`sim/scratch/score_ver.py`, 3 worker, `r4_score_all.sh`):

  | 프로그램 | v3 train / held-out (vs_ga_sim) | **v3.1 train / held-out (vs_ga_sim)** | v3.1 N8 / N16 / N32 / N64 (held-out) |
  |---|---|---|---|
  | agent_cc | 1.172 / 1.200 (0.962 / 0.958) | 1.191 / 1.188 (0.975 / 0.939) | 1.186 / 1.224 / 1.389 / 0.987 |
  | EvoX | 1.157 / 1.195 (0.949 / 0.953) | 1.192 / 1.176 (0.976 / 0.929) | 1.186 / 1.224 / 1.339 / 0.983 |
  | adaevolve | 1.229 / 1.294 (1.008 / 1.033) | **1.230 / 1.304 (1.007 / 1.031)** | 1.186 / 1.233 / 1.597 / 1.237 |

  - 순서는 v3와 같다: adaevolve가 가장 높고 ga_sim을 넘는 유일한 프로그램이다. agent_cc와 EvoX는 train에서 동률이다
    (차이 0.001, agent_cc 시간 상한 잡음 ±0.003 이내).
  - N32 train이 오르고 (agent_cc 1.094 → 1.165, EvoX 1.044 → 1.140), held-out N64가 내린다 (agent_cc 1.017 → 0.987,
    EvoX 1.033 → 0.983, adaevolve 1.299 → 1.237). v3.1에서 agent_cc·EvoX는 held-out N64에서 DT-FM GA보다 약간 느리다.
- 보정 재현: `sim/fit.py --init`(v1 θ + 위 시작값)이 `sim/theta.json`과, v3 시작값이 `sim/theta_v3.json`과 차이 0이다.
- 점검: 링크 하나를 느리게 했을 때 예측이 준 경우는 800회 중 2회이고, 둘 다 그 링크가 공유 netem 큐에서 빠진 경우다 (`r4_mono.py`).

## 추가한 가정

모두 이벤트 모델에서 온 것이고 pod에서 확인하지 않았다.
- NCCL p2p channel은 peer당 S ≤ 4에서 2개, S = 8에서 1개 (p2pnChannels = 2 가정)
- 연결당 소켓 버퍼 4.5 MiB (절벽 파라미터), NCCL 미리 읽기 1 MiB
- netem 큐 공유는 지연·대역폭 행렬 값이 정확히 같을 때다 (`k8s/test.py` 규칙). 생성 topology에서는 같은 지역 쌍이면 공유다.
- 매 phase 시작에 TCP window가 차갑다 (fill 계수 14는 실측이 아니라 이벤트 모델 회귀값)
- cycle 상수 2A − w, 3A − w − NF, 4A − 2w − NF는 sweep 적합값(13.2, 14.0 MiB)을 내가 해석한 것이다 (유도값 13, 14).
- c(S)·b와 A를 비교해 구간을 고르므로 b에 대해, 이 모델 크기에서는 S에 대해 불연속이다 (PP ≤ 4 vs PP8).

## 남은 것

- A100 `k8s/calib3/` 계획의 예측은 v3·이벤트 모델 열만 있다. v3.1은 channel 수를 S로 정하므로 `NCCL_NCHANNELS_PER_NET_PEER`
  run을 표현하지 못한다. 판정 run 두 개(PP8 ch2, PP4 ch1)는 그대로 v3.1의 핵심 가정(channel 수)을 검증한다.
- p8d1_T1_identity(+15%), c2s323 PP8(+9%), T2_dplocal(−10%)은 이벤트 모델과 함께 틀린다.
- DP8 chain 가정은 그대로다 (v3와 같은 DP 식).
