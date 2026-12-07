# 시뮬레이터 현재 상태 (v3.1)

최종 갱신: 2026-12-05 (round 10: v3.2 추가; 12-05 저녁 기본값을 v3.2로 전환). 시뮬레이터의 기준 문서다.
순서: 용어(0) → 예측 대상과 현재 모델 v3.1, 새 버전 v3.2, 이전 모델 v3·v2(1) → 파라미터(2) → 보정 데이터(3) → 검증(4) → 알려진 오차(5)
→ 채점·탐색에 주는 영향(6) → 버전(7) → 버전 전환(8).
코드는 `sim/stepsim.py`(모델; docstring에 같은 식), `sim/fit.py`(보정), `sim/compare_versions.py`(버전 비교), 기본 θ는 `sim/theta.json`.
변경 이력: round 1–8 요약은 [v3 요약 worklog](worklog/2026-12-05_1025_simulator-v3-summary.md)(round별 worklog 링크 포함),
round 10은 [worklog](worklog/2026-12-05_1100_simulator-v3-round10.md), 후보별 기록은 `sim/v3_log.md`, v2는 [1500 worklog](worklog/2026-11-15_1500_simulator-v2.md),
v1 분석은 [0941](worklog/2026-11-15_0941_calib2-analysis-and-optimization-status.md).

## 0. 용어

이 문서에서 쓰는 말을 먼저 정의한다.

- **학습 구성.** DT-FM은 모델을 S개의 **stage**로 나눠 GPU마다 하나씩 둔다 (pipeline parallel, PP = S). 같은 stage 묶음
  전체(파이프라인 한 줄)가 **replica**이고, replica가 D개다 (data parallel, DP = D). "PP4×DP2"는 S = 4, D = 2, GPU 8장이다.
  배치(`rank_map`)는 pod(GPU)마다 rank를 정하고, rank r은 stage r mod S, replica r div S다.
- **iteration**은 학습 한 step이다. G번의 **GA step**(gradient accumulation)마다 **forward phase**와 **backward phase**가 있고,
  마지막에 DP gradient 동기화와 **optimizer step**이 한 번 온다. phase 하나에서 **micro-batch** M = 64개가 stage를 차례로 지난다.
- **hop** h는 한 replica 안에서 stage h → h+1로 activation(forward)이나 gradient(backward)를 보내는 pod 쌍이다.
  d_h는 단방향 지연, B_h는 tc로 건 대역폭, RTT = 2 d다. A = 8 MiB는 micro-batch 하나의 activation 크기다.
- **주기(period) P**는 정상 상태에서 micro-batch 하나가 지나가는 간격이고, **fill**은 첫 micro-batch가 파이프라인을 채우는 데
  드는 시간이다. phase 시간 ≈ (M − 1)·P + fill이다.
- **cycle 평균 (max-plus).** 각 stage의 계산·전송 사건 사이의 "앞 사건이 끝나야 다음이 시작한다"는 관계를 그래프로 그리면,
  주기는 그 그래프의 닫힌 경로(cycle)마다 (경로 시간 합 / 경로 위의 메시지 수)의 최댓값이다. 메시지 수를 **token**이라 부른다.
- **NCCL**은 GPU 간 통신 라이브러리다. **communicator**는 함께 통신하는 rank 묶음(여기서는 파이프라인 한 줄, DP 묶음)이고,
  **p2p channel**은 peer 하나와의 연결 수다. 네트워크 너머에서는 channel마다 TCP 연결이 하나다.
  **NF** = 1 MiB는 recv 커널이 돌기 전에 NCCL proxy가 미리 받아 둘 수 있는 양이다.
- **소켓 버퍼 / window.** TCP 연결마다 커널 버퍼가 있고, 송신자는 ACK을 받지 않은 데이터를 window(≈ 버퍼) 이상 보낼 수 없다.
  w = (channel 수) × (연결당 버퍼 `sock_buf_mb`)가 peer당 버퍼다. **in-flight**는 보냈지만 ACK을 받지 못한 바이트다.
  Linux는 그것을 송신 소켓 버퍼(`tcp_wmem` 최대 4 MiB)에 들고 있어야 하므로 연결당 in-flight는 4 MiB를 넘지 못한다 (v3.2).
  **slow start**는 새로 시작하거나 쉬었던 연결이 window를
  RTT마다 두 배로 키우는 TCP 동작이다.
- **tc / netem.** testbed(A100 8장, 한 클러스터)는 pod마다 `tc`의 netem qdisc로 지연·대역폭을 건다. `k8s/test.py`는 서로 다른
  (지연, 대역폭) 쌍마다 qdisc를 하나 만들어, 값이 같은 목적지들이 큐 하나를 **공유**한다 (netem class).
  netem의 rate는 헤더를 포함한 **wire 바이트**로 센다. 1448 B payload segment 하나가 1514 B이므로 payload는 tc 대역폭의
  1448/1514 = 0.956배로 흐른다 (v3.2의 `wire_eff`).
- **regime.** 메시지가 peer당 버퍼보다 큰 경우(A > w, 지금 규칙으로는 PP8)와 들어가는 경우(A ≤ w, PP ≤ 4). v3.1은 둘에서 다른 cycle을 쓴다.
- **검증 지표.** **LOTO**(leave-one-topology-out)는 topology 하나를 빼고 보정한 모델로 그 topology의 run을 예측하는 검증이다.
  **MAPE**는 평균 절대 백분율 오차다. **순서 쌍**은 같은 topology·같은 병렬 구성 안에서 두 배치의 빠르고 느림을 맞힌 쌍의 수
  (측정 차이 1% 미만인 쌍 제외), **Spearman**은 그 그룹 안 순위 상관의 평균, **top-1 손해**는 모델이 고른 배치의 실측 시간이
  그룹 최솟값보다 긴 비율이다. **Kendall τ**는 두 모델의 순위 일치도(1이면 같은 순서)다.
  **잡음 폭**은 최적화 시작점만 바꿨을 때 지표가 움직이는 범위다.
- **holdout**은 보정에 넣지 않은 agent_cc vs DT-FM 실측 17 run이다. 이미 네 번 봤으므로 (round 6이 네 번째) 선택에 쓰지 않는다.
- **이벤트 모델**은 round 3에 만든 chunk 단위 네트워크 시뮬레이션(5절 끝)이다. 느려서 오프라인 기준으로만 쓴다.
- **θ**(theta)는 보정한 파라미터 벡터이고, 길이로 모델 버전이 정해진다: 10개 v2, 11개 v3, 13개 v3.1, 15개 v3.2 (8절).
- **배포 변형**(round 8)은 θ에서 `opt_per_gparam`만 pod 하나가 호스트를 혼자 쓸 때의 optimizer 속도로 바꾼 예측 전용 θ다
  (`sim/theta_v31_deploy.json`). 기본 θ의 값은 testbed에서 8개 pod가 한 호스트의 CPU를 나눠 쓴 **경합 상태** 값이다.
  **DP가 가려진다**는 것은 T_dp < optimizer 시간이라 DP 동기화가 optimizer 뒤에 숨어 iteration 시간에 거의 안 보이는 경우다.
- **보정 목표(breakdown 목표).** 보정은 iteration 시간 외에 GA step당 forward·backward phase와 optimizer step도 맞춘다.
  **rank0 목표**(지금까지의 모든 θ)는 rank 0이 찍은 fwd·bwd이고, **phase 목표**(round 6, `fit.py --targets phase`)는
  rank별 로그를 누적한 절대 시각으로 다시 뽑은 phase 시간이다 (4절 끝).

## 1. 무엇을 예측하나

DT-FM 학습 설정 하나(GPipe + central_ps DP, GPT-3 XL 24 layer, QQP, CPU offload optimizer)에서, 배치(`rank_map`)와
네트워크 행렬(`delay_ms`, `bandwidth_gbps`)을 받아 **iteration당 시간(초)**을 예측한다.

모든 버전이 같은 틀을 쓴다. T_fwd·T_bwd는 GA step 하나의 forward·backward phase 시간(가장 느린 replica)이고,
T_dp는 DP gradient 동기화 시간이다.

```
T_iter = G·(T_fwd + T_bwd) + T_opt
T_opt  = overlap(opt_per_gparam · params_max, T_dp, β)      overlap(x, y, k) = max(x, y) + k·min(x, y)
```

- params_max는 가장 큰 stage의 파라미터 수(10억 단위)다. CPU optimizer와 DP 동기화는 동시에 돌아서, 긴 쪽에 짧은 쪽의 β배만 더해진다.
- stage별 파라미터 수는 로그에서 잰 값이다 (v2부터). 모든 stage에 layer당 50.36M, stage 0에만 embedding 63.58M,
  마지막 stage에만 분류 head 4.20M이 더해진다.
- 버전 사이의 차이는 파이프라인(T_fwd·T_bwd)과 DP(T_dp) 식뿐이다. 아래에 현재 모델 v3.1을 먼저, 이전 모델 v3·v2를 뒤에 둔다.
- T_dp는 v3·v3.1에서 DT-FM central_ps의 NCCL reduce + broadcast를 DP rank 순서의 chain으로 본 값이고 (v3 절의 "DP" 항목),
  v2에서는 replica 0 중심의 star다.

### v3.1 (현재, θ 13개)

replica·phase(forward / backward)마다, stage를 데이터가 흐르는 순서로 놓고 계산한다.
hop h = stage h → h+1 (단방향 지연 d_h, 대역폭 B_h), c_s = stage s의 micro-batch당 계산, A = activation 8 MiB.

```
w      = c(S) · sock_buf          peer당 소켓 버퍼. c(S) = NCCL p2p channel 수 (S ≤ 4: 2, S = 8: 1), sock_buf = 4.5 MiB
xw_h   = A · max(1/B_h, 2 d_h / w)                          hop의 대역폭·window 한계
P      = 아래 cycle 평균들의 최댓값 (max-plus 주기)
  항상     c_s,  xw_h
  A > w   (PP8: 메시지가 버퍼보다 크다. send·recv 커널이 매번 window round trip을 기다린다)
           첫 stage 2 d_0 + (A − w)/B_0,   마지막 stage 2 d + (A − w − NF)/B
           중간 stage s: c_s + [2 d_in + (A − w − NF)/B_in] + [2 d_out + (A − w)/B_out] + q_s
  A ≤ w   (PP4·PP2: 메시지가 버퍼에 들어간다. 직전 메시지의 ACK을 거치는 2·3-token cycle)
           중간 stage s: (2 d_out + c_s + (2A − w)/B_out)/2,  (2 d_in + 2 d_out + c_s + (4A − 2w − NF)/B_out)/3,
                        공유면 (2 d_out + c_s + (3A − w − NF)/B_out)/2
T_phase = (M − 1)·P + Σ_s c_s + fill_k · Σ_h d_h            fill_k = 14 (첫 micro-batch가 TCP slow start로 hop을 건넌다)
T_iter  = G·(max_replica T_fwd + max_replica T_bwd) + overlap(opt_per_gparam · params_max, T_dp, β)   (T_dp는 v3와 같다)
```

- "공유": stage s의 pod에서 들어오는 hop의 ACK·window update가 나가는 activation과 같은 netem 큐(같은 (지연, 대역폭) 쌍,
  `k8s/test.py`)로 나간다. q_s = max(0, w − 2 d_out B_out)/B_out은 그 큐에 쌓인 대기열이다. NF = 1 MiB는 recv 커널 전에
  NCCL proxy가 미리 읽는 양이다.
- **왜 바꿨나 (round 4).** round 3 이벤트 모델과 v3는 N32·N64 배치 218개에서 순위가 달랐다 (Kendall τ 0.67).
  분해해 보니 PP8에서는 NCCL 커널 직렬화(recv(i+1)은 send(i) 뒤, send(i)는 계산(i) 뒤) 때문에 중간 stage의 주기가
  계산 + recv 대기 + send 대기의 **합**이고, 지연은 **인접한 두 hop**의 round trip으로만 드러난다.
  v3는 max(계산, 전송)에 **모든** 비병목 hop 지연의 합을 더해서, 긴 hop이 파이프라인 전체에 흩어진 배치를 과하게,
  긴 hop 두 개 사이에 낀 stage를 덜 벌했다. λ를 다시 맞춰도 고쳐지지 않는다.
- 파이프라인에 적합하는 파라미터가 없다. `sock_buf_mb`(4.5)는 round 3에서 비-PP8 run의 LOTO가 좋은 구간(4–5 MiB)의 가운데로 고른 값이고 (비-PP8만으로 고르면 4),
  `fill_k`(14)는 이벤트 모델 fill의 회귀값이다. 둘 다 θ에 고정값으로 들어 있다. `alpha`, `hop_lat`는 쓰지 않는다.
- 이벤트 모델과의 차이는 replica·phase 시간 MAPE 1.2–1.8%다 (실측 run 구성, 생성 topology N8–N64).
- 예측 전용으로 channel 수를 직접 줄 수 있다: `RunSpec(..., p2p_channels=1 또는 2)` (round 5). 기본값 None은 위 c(S) 규칙이고,
  v2·v3는 이 값을 쓰지 않는다. A100 계획에서 `NCCL_NCHANNELS_PER_NET_PEER`를 바꾼 run을 예측할 때 쓴다 (5절).

### v3.2 (round 10, θ 15개, `sim/theta_v32.json`; 12-05 저녁부터 기본값)

v3.1의 cycle 식에 testbed의 Linux·netem 기본 동작 두 가지를 넣었다. 둘 다 고정 상수이고 적합하지 않는다.

```
B_h    → wire_eff · B_h           tc hop의 payload 대역폭. wire_eff = 1448/1514 (netem이 헤더 바이트까지 rate로 센다)
wf     = c(S) · inflight_mb       peer당 in-flight 상한. inflight_mb = 4 (tcp_wmem 최대 4 MiB: ACK 전 바이트는 송신 버퍼에 있다)
sb     = c(S) · (inflight_mb + 1 MiB)   송신 쪽 용량 = 송신 소켓 버퍼 + NCCL send FIFO (8 × 128 KiB)
xw_h   = A · max(1/B_h, 2 d_h / wf)       window 한계는 in-flight로 (v3.1은 w)
q_s    = max(0, wf − 2 d_out B_out)/B_out 공유 큐 대기열도 in-flight로
A > w  첫 stage 2 d_0 + (A − sb)/B_0,  중간 stage의 send 대기 2 d_out + (A − sb)/B_out
그 밖의 항(수신 쪽, A ≤ w의 2·3-token cycle, fill)은 v3.1과 같다 (w = c(S) · sock_buf_mb = 수신 쪽 용량)
```

- **왜 (round 10).** 긴 RTT hop(T2 67 ms, homo 100 ms, c2s305 PP2 39 ms)에서 window가 묶는 phase의 실측 주기가 v3.1의 A·2d/w보다
  16–21% 길었다. 연결당 in-flight로 환산하면 3.7–3.9 MiB이고, DP의 적합 window(7.55 MB = 연결 2개 × 3.6 MiB)도 같은 값을 말한다.
  반면 짧은 RTT의 PP8은 메시지를 담는 **용량**이 4.5 MiB 이상이어야 맞는다. v3.1·이벤트 모델은 in-flight 상한과 용량을 같은 값 하나로
  썼다. Linux에서는 in-flight가 송신 버퍼(최대 4 MiB)에 묶이고, 용량은 거기에 NCCL FIFO가 더해진다. 이벤트 모델에서 먼저 확인했다:
  replica 0 forward phase MAPE 6.2 → 5.7%, window가 묶는 7 run 편향 −9.7 → −3.3%.
- 대역폭이 묶는 phase(주로 0.3–0.5 Gbit hop의 PP4)는 RTT와 무관하게 실측이 4–8% 길었다. netem은 `qdisc_pkt_len`(GSO 패킷은
  segment마다 헤더 포함)으로 rate를 계산하므로 payload는 0.956배로 흐른다. 이벤트 모델 MAPE 6.2 → 4.6%, 둘 다 넣으면 3.9%.
- 함께 시험하고 기각한 후보: 수신 window 자동 조정(phase마다 다시 시작해야만 효과가 있는데 Linux는 rcvbuf를 줄이지 않는다), 수신
  window 3 MiB(6.6 이전 기본값; +26%로 크게 틀림), 지연 ACK(상한으로도 과대), RFC 2861 cwnd 검증(효과 없음), 공유 큐의 ACK 바이트
  (효과 없음). `sim/v3_log.md` round 10 #73–#82.
- 이벤트 모델과의 차이는 replica·phase 시간 MAPE 1.3–1.8%다 (round 10 설정 `h16`의 이벤트 모델 대비).
- 정확도는 4절 끝, 채점 영향은 6절 끝.

### v3 (θ 11개, `sim/theta_v3.json`)

```
x_h    = 8 MB / bw_eff(h)                                   파이프라인 hop h(stage h → h+1)의 activation 전송 시간
l_h    = hop h의 단방향 지연
c_s    = max(x_{s−1}, x_s)                                  stage s의 앞뒤 hop 중 느린 전송 (지연은 넣지 않는다)
H_d    = λ·(Σ_h l_h − l_b),  λ = hop_lat·S/4,  b = argmax_h (x_h − λ·l_h)   병목 hop b를 뺀 나머지 hop 지연 (replica d)
P_fwd  = max_d [ max_s overlap(f_s, c_s, α) + H_d ]         (P_bwd는 b_s로 같은 식)
T_pipe = G·(M+S−1)·(P_fwd + P_bwd)
T_dp   = max_s [ reduce_s + broadcast_s ]                   NCCL ring chain (아래)
T_iter = T_pipe + overlap(opt_per_gparam · params_max, T_dp, β)
bw_eff = min(bw, tcp_window / RTT),   overlap(x, y, k) = max(x, y) + k·min(x, y)
```

- **파이프라인 (v3에서 바뀜).** 병목 hop은 micro-batch를 연달아 흘려 보내므로 자기 지연이 가려진다. 나머지 hop은
  micro-batch마다 자기 단방향 지연의 λ배를 더한다. 느린 hop이 하나 늘 때마다 micro-batch당 그 지연만큼
  느려지는 실측 현상([1633](worklog/2026-11-15_1633_a100-measured-score-agent-cc.md))을 반영한 현상론적 항이다.
  - λ는 파이프라인 크기 S에 비례한다: PP4 0.41, PP8 0.83. 같은 topology에서 PP8의 λ가 PP4의 약 2배로 측정됐다.
  - 원인 후보 (round 3, pod에서는 미확인)
    - pod의 NCCL 2.20.5는 네트워크 peer당 p2p channel을 2개로 시작한다. communicator가 4 rank를 넘으면 1개로 줄인다
      (`paths.cc` ncclTopoGetNchannels, p2pnChannels = 2 가정).
    - channel 하나가 TCP 연결 하나이고, 연결마다 소켓 버퍼(약 4–5 MiB)가 따로 있다.
    - PP8에서는 hop당 버퍼가 activation 한 개(8 MiB)보다 작아진다. 그래서 micro-batch마다 window update를 기다리고,
      hop 지연이 약 2배 드러난다.
    - 이 규칙을 넣은 이벤트 모델(아래 5절)은 λ 없이 PP8을 재현한다.
    - 식으로 쓰면 λ_S = hop_lat·2/c(S)다. 채점에 쓰는 S ∈ {4, 8}에서 v3의 S/4와 같다.
- **DP (v3에서 바뀜).** DT-FM의 `CentralPSDP`(`DT-FM/data_parallel/dist_dp_central_ps.py`)는 gradient 하나(flatten)를
  `reduce(dst=0)` 한 뒤 `broadcast(src=0)` 한다. NCCL은 이를 ring을 따라 chunk 단위로 흘리는 chain으로 실행한다.
  ring 순서는 DP rank 순서로 가정했다.
  - reduce: replica 1 → 2 → … → D−1 → 0, broadcast: 0 → 1 → … → D−1.
  - 각각 `grad_bytes / (chain에서 가장 느린 링크의 bw_eff·dp_bw_eff) + chain 지연 합`이다.
  - DP = 2에서는 v2의 star 모델(`2·(lat + grad_bytes/bw)`)과 같다. DP ≥ 3에서만 달라진다.

### v2 (θ 10개, git `dae7feb`의 `sim/theta.json`)

- 파이프라인: stage s의 통신 c_s = 앞뒤 링크 중 느린 쪽의 `lat + 8 MB / bw_eff` (모든 replica 중 최악), hop 항 없음.
  P_fwd = max_s overlap(f_s, c_s, α), T_pipe = G·(M+S−1)·(P_fwd + P_bwd).
- DP: star. replica d마다 replica 0과 `2·(lat + grad_bytes / bw)`, 최댓값.

## 2. 파라미터

v3.1 `sim/theta.json`의 값이다. 괄호는 v3 `sim/theta_v3.json`의 값이다.

| 이름 | 값 | 뜻 |
|---|---|---|
| `f_layer`, `b_layer` | 0.00409, 0.01107 s (0.00424, 0.01122) | layer당 micro-batch forward / backward 계산 |
| `f_emb`, `b_emb` | 0.01243, 0.02111 s (0.01095, 0.01942) | 첫·마지막 stage의 추가 계산 |
| `alpha` | v3.1에서 안 씀 (v3 ≈ 0) | 파이프라인 전송과 계산의 비중첩 비율 |
| `beta` | 0.047 (0.113) | DP 전송과 optimizer의 비중첩 비율 |
| `opt_per_gparam` | 13.49 s (13.48) | 파라미터 10억 개당 CPU optimizer 시간. 8개 pod가 한 호스트를 나눠 쓴 경합 상태 값이다 (round 7). 혼자 쓰면 2.10 (배포 변형, 6절 끝) |
| `lat_fixed_ms` | ≈ 0 (≈ 0) | 링크당 고정 지연 |
| `tcp_window_mb` | 7.55 MB (8.17) | DP 링크의 실효 대역폭 상한 `window / RTT` (v3.1에서는 DP에만 쓴다) |
| `dp_bw_eff` | 0.904 (0.908) | DP gradient 전송에만 곱하는 대역폭 효율 |
| `hop_lat` | v3.1에서 안 씀 (v3 0.413) | v3: PP4에서 병목이 아닌 hop의 지연이 micro-batch마다 더해지는 비율, PP S에서 ×S/4 |
| `sock_buf_mb` | 4.5 고정 | v3.1: NCCL 연결(channel)당 소켓 버퍼 |
| `fill_k` | 14 고정 | v3.1: phase 시작 fill의 hop 지연 계수 (slow start) |
| `inflight_mb` | 4 고정 (v3.2만) | 연결당 in-flight 상한 = Linux `tcp_wmem` 최대 (1절 v3.2) |
| `wire_eff` | 1448/1514 고정 (v3.2만) | tc hop의 payload / wire 바이트 비 (netem rate가 헤더를 센다) |

- v3.2 `sim/theta_v32.json`은 계산 파라미터가 v3.1과 같고(1단계 no-tc 적합에 tc hop이 없다) `beta` 0.049, `tcp_window_mb` 7.69,
  `dp_bw_eff` 0.917만 다르다.
- v3.1 compute 값이 v3와 다른 것은 no-tc run(1단계 적합)에서 v3.1은 계산과 전송을 겹치지 않는 식이기 때문이다.

- `sim/theta.json`은 레포에 커밋한다. 최소제곱 적합이 시작점에 따라 조금 달라지기 때문이다.
  - v3.1 재현: v1 theta(`adrs/dtfm_placement/output/sim_v1/theta.json`)에 `dp_bw_eff: 0.9`, `hop_lat: 0`,
    `sock_buf_mb: 4.5`, `fill_k: 14`를 더한 파일을 `--init`으로 준다. `compare_versions.py`의 v3.1 fit-on-all과 같다.
  - v3 재현: v1 theta에 `dp_bw_eff: 0.9`, `hop_lat: 0.5`를 더한 파일을 `--init`으로 주면 `sim/theta_v3.json`과 차이 0이다.
    기본 시작점(`--init` 없음)은 v3 θ(11개)를 맞춘다.
  - 절차는 [reproduce.md](reproduce.md#1-시뮬레이터-보정).
- phase 목표로 같은 시작점에서 보정한 θ: `sim/theta_v31_phase.json`, `sim/theta_v3_phase.json`, `sim/theta_v2_phase.json`
  (round 6, 기본값 아님). 계산 파라미터가 모든 버전에서 같은 방향으로 움직인다: v3.1 `f_layer` 0.00409 → 0.00450,
  `b_layer` 0.01107 → 0.01040, `f_emb` 0.01243 → 0.01422, `b_emb` 0.02111 → 0.02020, `beta` 0.047 → 0.063,
  `tcp_window_mb` 7.55 → 7.51, `dp_bw_eff` 0.904 → 0.904.

## 3. 보정 데이터

- 11-03 A100 74 run: topology T1–T6, notc, homo. 대부분 PP4×DP2이고, PP8·PP2도 일부 있다.
- 11-15 A100 46 run (`sim/fit.py`의 `INLINE_CONFIGS`):
  - N8 held-out topology s100–s102, PP4×DP2 22 run (검증·순위 확인용으로 잰 것)
  - calib2 24 run: 새 topology c2s305, c2s323 × PP8×DP1 / PP4×DP2 / PP2×DP4 × 배치 4종
- 11-15 agent_cc 실측 17 run은 보정에 넣지 않았다. v3 최종 확인에 한 번만 썼다 (튜닝에 쓰지 않음).

## 4. 정확도 (120 run, leave-one-topology-out)

`sim/compare_versions.py` → `sim/loto_versions.json`.

LOTO(leave-one-topology-out)는 topology 하나를 빼고 나머지 run으로 보정한 모델로, 뺀 topology의 run을 예측하는 검증이다.
topology마다 반복한다. 보정 데이터에 들어간 topology를 맞히는 것은 쉬우므로, 처음 보는 네트워크에서의 정확도를 보려고 이렇게 잰다.
순위 지표는 같은 topology·같은 병렬 구성 안에서 계산했고, 측정 차이가 1% 미만인 쌍은 뺐다. 모든 버전이 같은 절차다.

| 지표 | v1 | v2 | v3 | **v3.1** |
|---|---|---|---|---|
| MAPE 전체 | 10.9% | 10.8% | 5.0% | **4.2%** |
| MAPE 11-03 / 11-15 | 8.4% / 14.5% | 8.3% / 14.5% | 4.6% / 5.5% | 4.5% / **3.6%** |
| MAPE PP8 / PP4 / PP2 | 26.0 / – / – | 26.0 / 9.3 / 10.0% | 8.4 / 4.7 / 3.6% | **6.7 / 3.9** / 3.9% |
| 순서 맞춘 쌍 | 388/438 | 391/438 | 418/438 (417–418) | 417/438 (416–420) |
| 그룹 평균 Spearman | 0.839 | 0.854 | 0.943 (0.934–0.943) | 0.947 (0.937–0.955) |
| top-1 손해 평균 / 최대 | 1.19% / 6.66% | 1.19% / 6.66% | 0.22% / 1.99% | 0.22% / 1.99% |
| top-1 손해 > 2% 그룹 | s100, c2s305 PP4·PP2 | s100, c2s305 PP4·PP2 | 없음 | 없음 |
| PP8 빼고 보정 → PP8 | – | 26.0% | 19.9% (−19.9) | **6.1% (+6.0)** |
| 11-03만 보정 → 11-15 | – | 14.5% (PP8 26.6), 87/101 | 8.05% (PP8 17.1), 96/101 | **3.64% (PP8 5.8), 99/101** |

- 괄호 안 범위는 최적화 시작점만 바꿨을 때의 잡음 폭이다. 순서 쌍·Spearman은 v3와 v3.1이 잡음 안에서 같고,
  MAPE와 두 엄격한 검증은 v3.1이 분명히 좋다. 파이프라인 파라미터를 적합하지 않는데도 그렇다.
- v3.1 민감도: `sock_buf_mb` 4.0이면 LOTO PP8 11.1%, PP8 제외 10.5% (4 MiB는 PP8을 보지 않고 고르면 나오는 값), 5.0이면
  3.3% / 2.9%이지만 순서 쌍 411. `fill_k`를 0으로 하면 T2에서 top-1 손해 29.5%, 10–18이면 MAPE 4.2–4.5%.

- 변경별 기여 (순서 쌍 / Spearman / PP8 MAPE): hop 항(S 비례 없이) + star DP 408 / 0.888 / 21.2%,
  hop 항(S 비례) + star DP 414 / 0.884 / 8.4%, v2 파이프라인 + DP chain 394 / 0.895 / 26.0%,
  hop 항(S 비례 없이) + DP chain 411 / 0.928 / 21.1%, **v3 (전부) 418 / 0.943 / 8.4%**.
- 더 엄격한 검증:
  - 11-03 74 run으로만 보정 → 11-15 46 run 예측: v2 MAPE 14.5% (PP8 26.6%), 쌍 87/101, Spearman 0.817, top-1 손해
    2.12% / 6.66% → v3 8.1% (PP8 17.1%), 96/101, 0.907, 0.41% / 1.99%.
  - PP8 run을 하나도 넣지 않고 보정 → PP8 10 run 예측: v2 MAPE 26.0%, v3 19.9% (둘 다 과소 추정).
    S 비례는 PP8 데이터로 맞춘 것이 아니라 PP4 데이터만으로도 PP8 쪽으로 옳게 움직인다.
  - LOTO 재적합을 고정 시작점에서: v3 5.0%, 417쌍, 0.934.

**보정 목표: rank0 vs phase (round 6).** 모델 구조는 같고 phase 목표(0절)로만 다시 보정했다. 같은 절차, 괄호는 시작점 잡음 폭
(`sim/scratch/r6_cand.py`, `r6_rank.py`, `r6_rankband.py`; 큰 N은 이벤트 모델 대비 배치 218개).

| 지표 | v2 rank0 → phase | v3 rank0 → phase | v3.1 rank0 → phase |
|---|---|---|---|
| LOTO MAPE 전체 | 10.8 → 10.4% | 5.0 → 4.4% | **4.2 → 3.8%** (잡음 폭 밖) |
| MAPE 11-03 / 11-15 | 8.3 / 14.5 → 7.8 / 14.2 | 4.6 / 5.5 → 4.1 / 4.9 | 4.5 / 3.6 → 4.0 / 3.4 |
| MAPE PP8 / PP4 / PP2 | 26.0 / 9.3 / 10.0 → 26.0 / 8.9 / 9.3 | 8.4 / 4.7 / 3.6 → 6.7 / 4.3 / 2.9 | 6.7 / 3.9 / 3.9 → 6.5 / 3.5 / 3.2 |
| 순서 쌍 | 391 (389–391) → 391 (389–392) | 418 (417–418) → 415 (415–416) | 417 (416–420) → 420 (419–420) |
| Spearman | 0.854 → 0.854 | 0.943 (0.924–0.943) → 0.921 (0.921–0.940) | 0.947 (0.937–0.955) → 0.951 (0.945–0.958) |
| top-1 손해 평균 / 최대 | 1.19 / 6.66% (같음) | 0.22 / 1.99 → 0.23 / 1.99% | 0.22 / 1.99% (같음) |
| PP8 빼고 보정 → PP8 | 26.0% (같음) | 19.9 → **14.9%** | 6.1 (5.7–6.2) → 6.0% (5.6–6.1) |
| 11-03만 보정 → 11-15 | 14.47 → 14.18%, 87/101 | 8.05 → 6.81%, 96/101 | 3.64 (3.60–3.85) → 3.48% (3.44–3.70), 99 → 101/101 (99–101) |
| 큰 N 이벤트 대비 τ / top-1 | 0.19 / 1/12 (같음) | 0.666 → 0.669, 4 → 5/12 | 0.897 (0.897–0.899) → 0.900 (0.890–0.900), 9/12 |
| rank0 v3.1과의 τ (218 배치) | | | 0.996 (최소 0.989) |

- **기본값으로 채택하지 않았다.** 기준은 "모든 검증에서 잡음 폭을 넘어 이긴다"였다. v3.1에서 잡음 폭을 넘는 개선은 LOTO MAPE
  뿐이고, 순위·엄격한 검증·큰 N은 잡음 폭이 겹친다. 생성 topology N8·N16(seed 2000–2009)에서는 이벤트 모델 대비 τ 0.990 →
  0.984–0.987, top-1 19–20 → 18/20으로 모든 시작점에서 조금 나쁘다. 다만 이벤트 모델의 계산 파라미터 자체가 rank0 목표로
  보정된 것이라 이 비교는 rank0 쪽에 유리하다.
- phase 목표가 정의상 맞는 목표다 (모델의 phase와 같은 구간). 새 데이터로 다시 보정할 때는 이 목표를 쓰기를 권한다.
- 시작점 잡음은 생각보다 크다. 목표 값이 1e-14 s만 달라도 near-tie 쌍 하나와 Spearman 0.02가 움직인다
  (`r5_cand.py` vs `r6_cand.py`, v3 phase 416 / 0.940 vs 415 / 0.921).
- holdout(채택 결정 뒤 `compare_versions.py`가 한 번 출력, 선택에 쓰지 않음): v3.1 phase MAPE 3.5%, 비율 오차 1.7%, 10/10
  (rank0 3.6%, 1.8%), v3 phase 4.8%, 3.9%, 10/10 (5.2%, 3.9%).

**v3.2 (round 10).** 같은 절차, 괄호는 시작점 잡음 폭 (`sim/scratch/r10_cand.py`, `r10_strictband.py`, `r10_rank.py`).

| 지표 | v3.1 rank0 | **v3.2 rank0** | v3.1 phase | v3.2 phase |
|---|---|---|---|---|
| LOTO MAPE 전체 | 4.2% | **3.6%** (모든 시작점) | 3.8% | 3.1% |
| MAPE 11-03 / 11-15 | 4.5 / 3.6 | 4.2 / 2.7 | 4.0 / 3.4 | 3.5 / 2.5 |
| MAPE PP8 / PP4 / PP2 | 6.7 / 3.9 / 3.9 | 5.4 / 3.4 / 3.8 | 6.5 / 3.5 / 3.2 | 5.2 / 2.8 / 3.1 |
| 순서 쌍 | 417 (416–420) | **422 (422–423)** | 420 | 423 |
| Spearman | 0.947 (0.937–0.955) | 0.952 (0.952–0.961) | 0.951 | 0.961 |
| top-1 손해 평균 / 최대 | 0.22 / 1.99% | 0.22 / 1.99% | 0.22 / 1.99% | 0.22 / 1.99% |
| PP8 빼고 보정 → PP8 | 6.1% (5.7–6.2) | **4.9% (4.7–5.0)** | 6.0% | 4.8% |
| 11-03만 보정 → 11-15 | 3.64% (3.60–3.85), 99/101 | **2.67% (2.66–2.82), 100/101** | 3.48%, 100 | 2.50%, 101 |
| 큰 N 이벤트 대비 τ / top-1 (218 배치) | 0.893 / 9/12 (round 3 이벤트) | 0.891 / 8/12 (round 10 이벤트) | | |

- 순서 쌍, LOTO MAPE, 두 엄격한 검증은 잡음 폭을 넘어 좋아지고, Spearman·top-1 손해는 잡음 안에서 같다. 쌍은 T2 +1, T3 +1,
  T5 +3, homo +1, c2s323 PP8 −1. 남은 오차: T2_dplocal −9.9 → −4.3%, homo_d100 −7.9 → −5.1%, p8d1_T1_identity +14.7 → +11.7%.
- 순위 이득은 in-flight 상한(혼자서 쌍 422, Spearman 0.961), MAPE 이득은 주로 wire 바이트(혼자서 4.0%, PP8은 8.1%로 나빠짐)에서 온다.
  `inflight_mb` 3.5–4.0이면 쌍 422–423, 4.25 418, 4.5 416이다. 4.0은 유도한 값(송신 버퍼 최대)이고 그 이상은 물리적으로 안 된다.
- 이벤트 모델도 같은 두 메커니즘으로 좋아진다 (iteration LOTO 3.7 → 3.1%, PP8 제외 6.4 → 5.4%, 날짜 분할 3.44 → 2.43%).
- 큰 N에서는 두 메커니즘이 순위를 바꾼다: v3.1이 고른 배치가 round 10 이벤트 모델에서 입는 손해는 최대 3.5%다 (218 배치).
  v3.2는 N32·N64에서 round 10 이벤트 모델을 v3.1이 round 3 이벤트 모델을 따라가던 만큼 따라간다 (생성 topology seed 2000–2009:
  τ 0.936, 18/20). N8·N16에서는 일치가 조금 낮다 (τ 0.95–0.96, v3.1과 round 3 모델은 0.98–0.99; 손해 ≤ 0.06%).
- holdout(결정 뒤 `compare_versions.py`가 출력, 선택에 쓰지 않음): v3.2 MAPE 2.1%, 비율 오차 1.6%, 10/10, 기하평균 1.141.

참고로 v1을 처음 보정했을 때(11-03, 74 run) DT-FM 논문의 통신 비용 모델과 LOTO로 비교한 결과는 다음과 같다.

| | 시뮬레이터 v1 | 논문 비용 모델 |
|---|---|---|
| MAPE | 3.2–14.6% | 13.7–40% |
| top-1 손해 | 모든 topology에서 0 s | 최대 13 s |

보정에 쓰지 않은 실측(agent_cc vs DT-FM, N8 10 topology; 보정에 없는 17 run의 MAPE, 비율은 topology 10개)과 비교한 결과.
각 버전을 120 run 전체로 보정한 θ로 예측했다. v3 후보를 고른 뒤 한 번 확인했고, round 3 이벤트 모델에 한 번,
v3.1은 채택을 정한 뒤 `compare_versions.py`가 출력한 값이다 (선택에 쓰지 않음, 이 데이터를 본 세 번째).

| | v1 | v2 | v3 | **v3.1** |
|---|---|---|---|---|
| 시간 MAPE (17 run) | 12.0% | 11.6% | 5.2% | **3.6%** |
| DT-FM 대비 비율 오차 (절대값 평균) | 8.3% | 7.1% | 3.9% | **1.8%** |
| 이득 방향 일치 | 8/10 | 8/10 | 10/10 | 10/10 |
| 기하평균 비율 (실측 1.139) | 1.213 | 1.175 | 1.143 | 1.146 |

- v3는 v2가 틀린 두 topology(N8_s1 실측 0.822, s5000 0.976)의 방향을 맞힌다 (예측 0.92, 0.96). s1의 손해 크기(−18%)는
  아직 −8%로 작게 본다.
- (이전 문서의 v1 12.5%, v2 11.9%는 보정 run 3개를 포함한 20 run 기준이다.)

## 5. 알려진 오차와 원인

| 문제 | 크기 | 상태 |
|---|---|---|
| 느린 파이프라인 hop의 누적 | 느린 hop이 하나 늘 때마다 micro-batch당 약 그 링크의 단방향 지연만큼 느려진다 | v3에서 `hop_lat`·S/4로 반영, **v3.1에서 cycle 식으로 대체** (PP8은 인접 hop의 round trip이 stage마다 직렬로 더해지고, PP4는 2·3-token cycle과 slow-start fill) |
| PP8 오차 | LOTO MAPE 6.7% (v3 8.4, v2 26%) | v3.1은 PP8 데이터 없이도 PP8을 6.1%로 맞힌다 (v3 19.9%). 근거는 NCCL p2p channel 수 가정(위, pod 미확인)과 연결당 버퍼 4.5 MiB(절벽 파라미터)다. 가장 큰 오차는 p8d1_T1_identity +14.7%, c2s323 PP8 +8.6%(과대 추정)로 이벤트 모델과 같다. channel 가정은 A100 run 2개로 판정할 수 있다 (`k8s/calib3/`) |
| PP8 과대 추정의 내역 (round 5–6) | PP8 tc 10 run 평균: forward +1.3, backward +2.8, optimizer +2.2% (iteration 대비) | **주기:** PP8 phase 20개 중 15개에서 v3.1 주기가 길다 (평균 +4.7%, 최대 +20%). hop 순서가 똑같고 forward·backward 계산만 다른 phase 6쌍(T1_identity, T1_rev, c2s305·c2s323 best/bestrev)에서 주기 차이 / 중간 stage 계산 차이(17.7 ms)는 0.41–0.61, 평균 0.50이다 (round 6, 통신 모델 없이 잰 값). v3.1과 이벤트 모델은 1.00이다. 계산에 κ ≈ 0.53을 곱하면 맞지만(후보 #64, T1_identity −1.9%) 메커니즘이 없어 채택하지 않았다. NCCL 2.20.5 코드상 한 communicator의 커널은 GPU에서 직렬이라 recv(i+1) 커널이 계산(i)과 겹칠 수는 없다. 주기 수준은 1-token cycle과 맞고(2·3-token 식은 23–39% 짧다) 계산만 절반 보인다. round 7: proxy(CPU) 쪽도 원인이 아니다. NCCL 2.20.5에서 같은 연결의 op은 순서대로 돌고(send op i+1의 GPU credit은 op i가 전부 sndbuf에 들어간 뒤, recv op i+1의 irecv 8 × 128 KiB는 메시지 i 소비 뒤), 계산 중 proxy가 옮길 수 있는 양은 hop마다 고정된 용량(NF + 수신 window, FIFO + sndbuf)이다. 그래서 묶는 cycle의 계산 민감도는 0 또는 1이고, 이벤트 모델 버퍼 설정 156개와 무작위 지연으로도 쌍별 0.5를 맞는 주기 수준으로 내지 못한다. κ는 PP8에만 있다 (PP4 forward는 계산 가중 1 이상을 원함). 남은 후보는 tc phase의 PP8 중간 stage 계산 자체와 이벤트 모델에 없는 Linux TCP 동작이고, 판정할 trace 필드는 `k8s/calib3/README.md`에 있다. **optimizer:** 아래 방향 효과 행 |
| 파이프라인 방향 효과 | 같은 배치의 역순이 최대 7.6% 다르다 | PP2×DP4의 6–8%는 v3 DP chain이 설명한다 (방향을 바꾸면 큰 stage-0 gradient가 다른 chain을 탄다). c2s305 PP4(실측 0.969)는 이벤트 모델·v3.1이 설명한다. **PP8(c2s323 best / bestrev 2%)은 파이프라인이 아니라 rank 0 optimizer 시간 차이다** (2.07 / 0.91 s, 파이프라인 phase는 0.4% 안에서 같다). DP = 1인데도 optimizer 시간이 0.63–2.78 s로 변하고 backward 종료 시차와 단조 관계다 (Spearman −0.945, 11 run). 8개 pod의 CPU optimizer가 한 호스트를 나눠 쓰는 경합이다 (round 7: pod 로그 118개가 모두 10.42.0.x로 한 노드, CPU limit 없음. processor sharing 모델이 rank 0 시간을 run 하나 빼고 rms 0.28 s로 맞히고 경합 없는 모델은 0.74 s. 혼자 2.9 s/Gparam, 8개 동시 12.9 s/Gparam이고 θ의 13.5는 경합 상태 값). testbed 성질이라 모델에 넣지 않았다. pod마다 호스트가 따로인 배치에서는 optimizer 항이 약 6배(2.1–3.8 s/Gparam이면 3.5–6.4배) 과대다. 채점 결론에 주는 영향은 6절 끝(round 8): 순위·점수 모두 잡음 수준 |
| 긴 RTT hop의 window 한계 (round 5, 10) | v3.1 T2_dplocal −9.9%, homo_d100 −7.9% (v3.2 −4.3, −5.1%) | 67–100 ms hop(그리고 c2s305 PP2의 39 ms hop)의 측정 주기가 A·2d/w보다 16–21% 길다 (연결당 in-flight 3.7–3.9 MiB). RTT 의존 버퍼가 아니라 in-flight 상한(송신 버퍼 4 MiB)과 메시지 용량(송신 버퍼 + NCCL FIFO, 수신 버퍼)이 다른 양이다. **v3.2에서 반영** (1절). homo_d100은 아직 −5% |
| PP2가 v3보다 0.3–2%p 나쁨 (round 10) | LOTO PP2 v3 3.6%, v3.1 3.9%, v3.2 3.8% | 2-stage cycle 식은 맞다 (이벤트 모델과 phase마다 0.4% 안). 차이는 phase마다 14·d의 slow-start fill이다 (v3에는 없다). 실측 PP2 phase에는 그것이 안 보인다: tc run의 backward가 no-tc run보다 오히려 빠르고, forward 주기가 모델의 12-layer 계산보다 짧다. 12-layer stage 계산과 첫·마지막 stage 계산 배분이 틀려서 받는 stage에 여유가 있으면 fill이 숨는다는 해석이 가능하지만 확인하지 못했다. PP2만 fill을 빼면 PP2 3.0%(v3.2)지만 메커니즘이 없어 넣지 않았다. 판정 데이터: PP2 no-tc run의 stage별 계산 시간(tidy trace)과 PP2 tc run에서 micro-batch 0의 recv 끝 vs stage 1 계산 시작 |
| 링크 대역폭 과대 가정 | NCCL 실측은 tc 설정의 50–88% (지연이 클수록 낮음, 대역폭과는 무관) | DP 링크에만 `dp_bw_eff`로 반영 (v3.1 0.904, v3 0.908, v2 0.940). 모든 링크에 적용하면 PP4×DP2를 과대 추정한다 (v2 worklog). 효율이 지연에만 의존하는 것은 전송마다 RTT 4–8개가 더 드는 TCP slow start와 맞는다 (round 3) |
| 외삽 | 보정은 N = 8뿐인데 N = 64(PP8×DP8)까지 채점한다 | DP chain은 DP8에서 v2 star와 크게 다를 수 있다. DP4(PP2) 8 run으로만 확인했다. hop 항은 PP8 3 topology로만 확인했다 |

- 이 오차들은 N32·N64 채점(PP8)에 직접 영향을 준다. 실측 확인은 GPU 8장 제약 때문에 N8에서만 가능하다.
- **큰 N 민감도** (round 2, N32·N64 topology 12개 × 배치 약 21개, 변형마다 120 run으로 재보정):
  - λ–S 형태(S, S−1, S²)와 LOTO fold θ는 순위를 거의 바꾸지 않는다 (Kendall τ ≥ 0.976, v3 top-1 손해 최대 7.7%, 대부분 0).
  - DP8에서 chain 대신 star면 τ 0.85, top-1 일치 6/12, 손해 최대 12%다.
  - hop 지연을 부하로 가중하면 τ 0.77, 손해 최대 20%다 (PP8 데이터와 모순되는 변형).
  - v2와 v3는 N32·N64에서 순위가 거의 무관하다 (τ 0.07).
  - 따라서 N64 점수에서 가장 중요한 미검증 가정은 DP8 chain이다.
- LOTO 순위 지표의 최적화 잡음: 시작값만 바꿔도 순서 쌍 417–418, Spearman 0.934–0.943이다. 1쌍 차이는 잡음이다.
- 수치를 인용할 때는 LOTO 값을 쓴다. `fit.py`의 "fit on all"은 검증용 topology까지 보정에 넣은 값이다.
- 기본 보정(`fit.py --targets rank0`)의 phase 잔차는 rank 0의 fwd/bwd를 쓴다. 모델의 `fwd`·`bwd`는 phase 전체(stage 0 시작 →
  마지막 stage 끝)인데, rank 0의 fwd는 그보다 일찍 끝나고 rank 0의 bwd에는 마지막 stage forward를 기다린 시간이 들어간다.
  - 예전에 시도한 "rank 최댓값" 목표도 phase 시간이 아니다. 마지막 rank의 두 번째 GA step forward에는 rank 0의 backward를
    기다린 시간(0.3–3.5 s)이 들어간다.
  - `fit.py --targets phase`(`fit.phase_targets`, round 5 `r5_steps.py`와 같은 계산)는 모든 rank가 iteration 시작 barrier를 함께
    나온다는 점을 이용해 로그를 누적한 절대 시각으로 phase를 뽑는다: forward = replica 0 rank들의 마지막 forward 끝 − rank 0의
    forward 시작, backward = rank 0의 backward 끝 − 그 시각. G·(forward + backward) + optimizer가 rank 0 iteration과 0.03% 안에서 같다.
    결과와 채택하지 않은 이유는 4절 끝.
- 시도했지만 채택하지 않은 수정: v2 이전 것은 [1500 worklog](worklog/2026-11-15_1500_simulator-v2.md), v3 탐색 후보는
  `sim/v3_log.md` (round 2의 #29–#48: λ ∝ S−1·S², 위치·부하 가중, DP head start 등. round 3의 #49–#56: 이벤트 모델과 ablation,
  공칭 대역폭 닫힌 식).

### 오프라인 기준 모델: 이벤트 시뮬레이션 (round 3, [worklog](worklog/2026-12-05_0600_simulator-v3-round3.md))

`sim/scratch/r3_net.py`(phase 하나), `sim/scratch/r3_iter.py`(iteration, LOTO).
- hop마다 128 KiB chunk 단위로 다음을 시뮬레이션한다.
  - NCCL 커널 직렬화: 한 communicator 안에서 host launch 순서(recv i, send i)대로 돈다.
  - 송신 버퍼
  - pod별 netem 큐: (지연, 대역폭) 쌍마다 하나를 공유하고, `time_to_send = max(직전, now + delay) + len/rate`다.
  - TCP: ACK, 수신 window update, slow start, idle restart
  - 제한된 수신 소켓 버퍼와 NCCL FIFO
  - p2p channel 수 c(S)
- 자유 파라미터는 연결당 소켓 버퍼 하나(4.5 MiB)다. round 10 설정(`h16`, `sim/scratch/r10_data.py`·`r10_iter.py`)은 in-flight
  상한 4 MiB, 송신 용량 5 MiB, 수신 4.5 MiB, netem wire 효율 0.956을 쓴다 (LOTO 3.1%; v3.2가 이것의 닫힌 식이다). 계산 파라미터는 `theta.json`, DP·optimizer는 v3 식을 쓴다.
- 120 run LOTO는 3.7%다 (PP8 6.5, PP4 3.4, PP2 3.9). 순서 쌍 420, Spearman 0.941, top-1 손해 0.14 / 1.99%다.
- 엄격한 검증
  - PP8 제외 보정 → PP8: 6.4%
  - 11-03만 보정 → 11-15: 3.4% (99/101)
  - holdout 17 run: 3.2%, 이득 방향 10/10
  - v3는 각각 5.0%, 19.9%, 8.1%, 5.2%다.
- 버퍼 크기에는 절벽이 있다. 3.5 MiB나 6 MiB 이상에서는 크게 나빠진다.
  PP8을 보지 않고 고르면 4 MiB가 되고, 이때 PP8 제외 검증은 10.8%다.
- 1회 계산이 N8 약 0.4 s, N64 약 1.7 s다 (v2의 약 10⁴배). cost_fn으로는 쓸 수 없다.
- N32·N64 배치 218개에서 v3와의 Kendall τ는 0.67이다. v3가 고른 배치가 이벤트 모델에서 입는 손해는 최대 3.9%다.
  세 프로그램의 순서는 같다.
- **v3.1은 이 모델의 닫힌 식 근사다** (round 4). 배치 218개에서 τ 0.897, top-1 일치 9/12, 손해 평균 0.08% / 최대 0.46%,
  MAPE 1.0%. 식을 정한 뒤 새로 만든 topology(seed 2000–2009, 배치 24개씩)에서 N32·N64 τ 0.930 (v3 0.798),
  N8·N16 τ 0.990 (v3 0.858). 남은 차이는 대부분 0.3% 이내의 동률 배치다.

## 6. MILP와 탐색에 주는 영향

- **[MILP](milp-exact-optimum.md)는 v2 전용이다. (C, D) 구조가 v3·v3.1에서 성립하지 않는다.**
  - v2에서는 시간이 가장 느린 파이프라인 링크 C와 가장 느린 gradient 링크 D 두 값으로만 정해졌다.
  - v3의 파이프라인 시간은 replica마다 hop 지연의 합을 포함한다. 배치 경로 전체에 의존하므로 임계값 하나로 쓸 수 없다.
  - DP 시간도 hub와의 링크가 아니라 DP rank 순서로 이웃한 replica 사이 링크(chain)와 그 지연 합에 의존한다.
  - 정식화하려면 인접 stage 쌍마다 링크 변수(y[d,s,a,b] = x[d,s,a]·x[d,s+1,b]를 선형화)를 두고, 각 replica의 지연 합과
    max 항을 epigraph 변수로 써야 한다. 다시 쓰지 않았다.
  - `adrs/dtfm_placement/exact_milp.py`는 `sim/theta.json`의 앞 10개만 읽고 v2 식을 쓴다. 지금 `sim/theta.json`은 v3.1이라
    그대로 실행하면 v2 식에 v3.1 계산 파라미터를 넣은 혼합 목적함수를 풀고, 출력의 `model`(MILP 목적값)과 `opt`(현재 시뮬레이터
    예측)가 다르다. v2 결과를 재현하려면 v2 θ(`git show dae7feb:sim/theta.json`)를 `sim/theta.json` 자리에 두고 실행한 뒤
    `git restore sim/theta.json`으로 되돌린다.
- v3.1도 (C, D) 구조가 없다. 파이프라인 시간은 replica마다 stage별 인접 hop 쌍의 cycle 최댓값과 hop 지연 합(fill)에 의존한다.
- `reference.json`·`baselines.json` 캐시(gitignore)는 현재 시뮬레이터로 만든다. 12-05에 v3로, 같은 날 round 4에서 v3.1로
  다시 만들었다 (`reference.py` 16–18분, `baselines.py` 7–8분, 3코어). 백업: v2 `adrs/dtfm_placement/output/sim_v2/`,
  v3 `adrs/dtfm_placement/output/sim_v3/`. 정책들은 v1(일부 v2) 목적함수에서 만들어졌다.
- **v3 재채점** ([round2 worklog](worklog/2026-12-05_0530_simulator-v3-round2.md)):

  | 프로그램 | v2 train / held-out | v3 train / held-out | v3 vs_ga_sim | **v3.1 train / held-out** | v3.1 vs_ga_sim |
  |---|---|---|---|---|---|
  | agent_cc | 1.269 / 1.304 | 1.172 / 1.200 | 0.962 / 0.958 | 1.191 / 1.188 | 0.975 / 0.939 |
  | EvoX | 1.259 / 1.300 | 1.157 / 1.195 | 0.949 / 0.953 | 1.192 / 1.176 | 0.976 / 0.929 |
  | adaevolve | 1.251 / 1.278 | **1.229 / 1.294** | **1.008 / 1.033** | **1.230 / 1.304** | **1.007 / 1.031** |

  v3에서는 순위가 뒤집히고, ga_sim을 넘는 것은 adaevolve뿐이다. v3.1에서도 같다 (round 4,
  `sim/scratch/r4_scores/`). agent_cc와 EvoX는 train에서 차이 0.001이지만, agent_cc 값은 실행 시간 상한 때문에 기계 부하에 민감해서
  둘의 순서는 정해지지 않는다: 12-05 정리 때 3코어에서 다시 재면 agent_cc train 1.180–1.210, held-out 1.188–1.240이었다
  (vs_ga_sim은 여전히 1 미만). EvoX·adaevolve는 같은 값이 다시 나왔다 ([reproduce.md](reproduce.md) 0절).
  v2 열의 agent_cc held-out 1.304는 round 2 재측정 값이다 ([policies.md](policies.md#2-점수)의 11-25 값은 1.306).
  N별로는 v3 대비 N32 train이 오르고(agent_cc 1.094 → 1.165, EvoX 1.044 → 1.140), held-out N64가 내린다
  (agent_cc 1.017 → 0.987, EvoX 1.033 → 0.983; adaevolve 1.299 → 1.237).
- `adrs/dtfm_placement/a100_score.py`의 "v2" 열은 현재 `sim/theta.json`을 읽으므로 이제 v3.1 값이다.
- 계산 비용: `predict` 1회 N64 PP8×DP8 v3.1 0.154 ms, v3 0.164 ms, v2 0.117 ms (같은 기계, round 4). v3는 N8에서 v2의 약 1.5배였다.
- v3.1은 링크 하나를 느리게 하면 예측이 줄 수 있는 경우가 하나 있다: 그 링크가 공유 netem 큐에서 빠질 때다 (무작위 800회 중 2회,
  `sim/scratch/r4_mono.py`). tc 규칙 자체의 성질이다.
- **매끄러움** (round 5, `sim/scratch/r5_smooth.py`; 생성 topology seed 1000–4999, 링크 하나의 지연·대역폭 ±5%, 24,000회).
  대역폭이 병목이면 5% 변화에 5.26%까지 움직이므로 6% 초과를 과민으로 본다.
  - 6% 초과: v2 0, v3 0, **v3.1 1.0%** (N8 2.8%, N16 1.2%, N32·N64 0), 최대 16.6%.
  - 전부 netem 공유 규칙에서 온다. 공유 여부를 원래 행렬로 고정하면 0이고 최대 4.2%다.
  - 공유 규칙은 testbed의 tc 규칙이고 실측이 지지한다 (공유를 빼면 LOTO 순서 쌍 409, Spearman 0.917). 부드럽게 만든 변형은
    순위가 나빠지거나(ε 0.3: 쌍 407) 튐이 남는다(ε 0.1: 0.34%). 그래서 그대로 둔다.
  - optimizer는 링크 값을 바꿀 수 없다. 채점 topology에서 같은 값은 같은 지역 쌍에서 나오므로, 배치 공간에서는
    "들어오는 hop과 나가는 hop이 같은 지역 쌍인 stage"라는 이산 성질로 작용한다.
  - PP ≤ 4 / PP8 구간 전환은 N마다 PP가 고정이라(`topologies.PARALLELISM`) optimizer가 넘을 수 없다.
  - `sock_buf_mb` ±5%는 예측을 평균 1.2–1.3%(최대 4.2%) 움직인다. PP ≤ 4의 절벽은 4.0 MiB(2b = A)이고 넘으면 N8·N16 예측이
    평균 15%, 최대 47% 변한다. 현재 값 4.5는 절벽보다 12.5% 위다.

- **v3.2로 재채점** (round 10, 별도 캐시 `adrs/dtfm_placement/output/sim_v32/`, `sim/scratch/r10_scores/`; 기본 캐시는 그대로):
  agent_cc 1.207 / 1.212 (vs_ga_sim 0.985 / 0.940), EvoX 1.207 / 1.209 (0.985 / 0.938), adaevolve 1.244 / 1.308 (1.016 / 1.014).
  순서는 v3.1과 같다. 12-05 저녁 이 θ와 캐시를 기본 자리로 옮겼다 (8절).

### 채점 가정: optimizer 경합과 배포 변형 (round 8, [worklog](worklog/2026-12-05_0930_simulator-v3-round8.md))

- **배포 변형.** v3.1 θ에서 `opt_per_gparam` 13.49만 2.10 s/Gparam으로 바꾼다 (`sim/theta_v31_deploy.json`, 코드 변경 없음,
  나머지 θ와 β 겹침 규칙은 같다). 값은 round 7 processor sharing 적합(PP8×DP1 11 run)에서 pod 하나가 혼자일 때의 속도
  w / min(1, k)다 (`sim/scratch/r8_opt_rate.py`).
  - 불확실성: run bootstrap 90% 구간 1.98–2.27. 다만 k ≤ 1이면 w/k만 정해지므로 구조적으로는 k를 고정한 적합이 더 넓다:
    k = 1.5 → 2.98, k = 2 → 3.81 (run 하나 빼기 rms 0.278 → 0.314 s), k = 3 → 5.16 (0.380 s).
  - PP8 stage(0.15–0.21 Gparam)에서 정한 값을 N8·N16 stage(0.37 Gparam)에 선형으로 쓴다 (미확인).
  - 채점 캐시: `adrs/dtfm_placement/output/sim_v31_deploy/` (`sim/scratch/r8_build_dep.py`, 기본 캐시는 그대로),
    채점은 `sim/scratch/score_ver.py <prog> <split> v31_deploy`.
- **효과가 작은 이유.** T_opt = max(opt0, T_dp) + β·min(opt0, T_dp)이고 opt0 = 속도 × 가장 큰 stage의 파라미터 수다.
  기본 4.93 s(PP4) / 2.90 s(PP8), 변형 0.77 / 0.45 s다. 지역이 흩어진 채점 topology에서는 T_dp가 거의 항상 더 크다
  (생성 topology 중앙값 12–34 s, 최소 1.5–2.6 s). 그때 T_opt = T_dp + β·opt0이라 변형은 모든 배치에서 같은 상수
  0.196 s(PP4) / 0.115 s(PP8)만 뺀다. 순위가 바뀔 수 있는 것은 기본 모델에서 DP가 가려진 배치(각 stage의 DP 묶음이 모두
  한 지역 안의 빠른 링크)뿐이다. 그 비율은 N32·N64 배치 218개 중 0, 생성 topology(seed 1000–4999, 배치 24개씩)에서 N8 6.1%,
  N16 0.9%, N32 0.9%, N64 0.5%, N128 0.2%다.
- **순위** (기본 vs 변형):

  | 집합 | Kendall τ 평균 / 최소 | top-1 일치 | 기본 모델이 고른 배치의 변형 기준 손해 평균 / 최대 |
  |---|---|---|---|
  | N32·N64 배치 218개 (topology 12개) | 1.000 / 1.000 | 12/12 | 0 / 0 |
  | 생성 N16 (topology 4000개) | 0.999 / 0.70 | 3993/4000 | 0.00 / 2.9% |
  | 생성 N32, N64 | 1.000 / 1.000 | 4000/4000 | 0 / 0 |
  | 생성 N128 | 1.000 / 0.71 | 3999/4000 | 0.00 / 4.6% |
  | 생성 N8 | 0.996 / 0.58 | 3954/4000 | 0.02 / 5.4% |
  | N8 전수 최적 (seed 1000–1099) | | 95/100 | 0.05 / 2.5% |
  | swap 국소 탐색 최적 (N16–N128, 각 100개, 2000회) | | 같은 배치 400/400 | 0 |

  속도 2.9, 3.81, 5.16에서도 소수 둘째 자리까지 같다.
- **바뀌는 배치의 성격.** 순서가 뒤집힌 쌍은 모두 "DP-local 배치(stage의 replica들이 한 지역) vs pipeline-local 배치(replica 하나가
  한 지역)"이고, 뒤집혀 올라가는 쪽은 항상 기본 모델에서 DP가 가려진 DP-local 배치다. 기본 모델은 DP 동기화 4 s짜리와 1.5 s짜리를
  같은 4.93 s로 치지만 변형은 T_dp를 그대로 친다. 먼 지역에 걸친 DP는 두 모델에서 이미 T_dp만큼 비싸므로 더 비싸지지 않는다.
  상대적으로만 "DP를 모으는 것"이 조금 더 유리해진다. N8 최적이 바뀐 5개 중 2개는 이 전환이다 (기본: 지역 안 파이프라인 +
  지역 간 DP, T_pipe 17 s + T_dp 26–31 s; 변형: 지역 안 DP + 지역 간 파이프라인, T_dp 3.5 s + T_pipe 40–44 s; 기본에서 0.5% 차이).
- **프로그램 점수** (`sim/scratch/r8_scores/`, train / held-out, 괄호는 vs ga_sim):

  | 프로그램 | v3.1 | 배포 변형 (다시 탐색) | v3.1 배치를 변형으로 다시 잼 |
  |---|---|---|---|
  | agent_cc | 1.191 / 1.188 (0.975 / 0.939) | 1.195 / 1.200 (0.977 / 0.948) | 1.193 / 1.188 |
  | EvoX | 1.192 / 1.176 (0.976 / 0.929) | 1.194 / 1.176 (0.976 / 0.929) | 1.194 / 1.176 |
  | adaevolve | **1.230 / 1.304** (1.007 / 1.031) | **1.230 / 1.304** (1.005 / 1.031) | 1.232 / 1.304 |
  | policy agent opt_v2 | 1.188 / 1.200 (0.973 / 0.949) | 1.187 / 1.190 (0.970 / 0.940) | |

  - 같은 배치에서의 모델 효과는 +0.000–0.002다 (N8_s0 하나만 DP가 가려진 배치라 1.418 → 1.444).
  - 다시 탐색한 값의 차이는 시간 상한이 있는 프로그램의 실행 잡음이다: 같은 모델로 held-out을 다시 돌리면 agent_cc 1.188 → 1.196,
    opt_v2 1.200 → 1.186이다 (N32_s102가 61.2 s와 66.6–67.8 s 사이를 오간다).
  - 순서는 같다: adaevolve가 1위이고 ga_sim을 넘는 유일한 프로그램이다. agent_cc, EvoX, opt_v2는 두 모델 모두에서 잡음 안이다.
    opt_v2(v2 기준 최적화, v2에서 train 1.270 / held-out 1.314)의 v2 이득은 v3.1로 넘어오지 않는다.
  - 변형 캐시의 paper_ga, random 최선, ga_sim, greedy 배치와 N8 최적 6개는 v3.1 캐시와 모두 같은 배치다 (시간만 다르다).
- **권고: 기본값(경합 속도 13.49)을 유지한다.**
  - 효과가 잡음 수준이다. 순위는 N8의 거의 동률인 경우에만 바뀌고, 점수와 프로그램 순서는 그대로다.
  - 13.49는 보정 데이터가 실제로 잰 값이다. 2.10은 PP8 11 run의 경합 모델 적합에서 외삽한 값이고 구조적 범위가 2.1–3.8이다.
  - 독자에게 알릴 채점 가정: 점수는 "testbed처럼 한 호스트의 CPU를 여러 pod가 나눠 쓰는" optimizer 시간을 쓴다. 그래서
    optimizer가 하한(PP4 4.9 s, PP8 2.9 s)이 되고, 그보다 짧은 DP 동기화는 공짜로 친다. pod마다 호스트가 따로인 실제 배포에서는
    iteration이 0.1–0.2 s(지역 안 DP 배치는 최대 약 2.4 s) 짧고, N8에서 DP-local 배치가 조금 더 유리하다. 이 차이는 결론을
    바꾸지 않는다. 배포 예측이 필요하면 `sim/theta_v31_deploy.json`을 쓴다.
  - 호스트 배치를 아는 run(노드 CPU 수, pod 배치, rank별 optimizer 창)이 생기면 경합 모델을 θ 밖에서 다시 정한다
    (handoff 3절).

## 7. 버전

| 버전 | 위치 | 차이 |
|---|---|---|
| v1 (11-03 보정) | git `095eef5`·`e07b345`의 `sim/stepsim.py` + `adrs/dtfm_placement/output/sim_v1/theta.json` (θ 9개) | 첫 stage와 마지막 stage 모두에 embedding 파라미터를 더한다. `dp_bw_eff` 없음 |
| v2 (11-15) | 10개짜리 θ로 `sim/stepsim.py` 실행 (git `dae7feb`의 `sim/theta.json`) | 위 오류 수정 + `dp_bw_eff`, 120 run으로 재보정 |
| v3 (12-05) | 11개짜리 θ로 `sim/stepsim.py` 실행 (`sim/theta_v3.json` = git `a74a5cf`의 `sim/theta.json`) | 파이프라인 링크 시간에서 지연 제거 + 병목이 아닌 hop의 지연 합 항(`hop_lat`·S/4), DP를 NCCL ring chain으로. 같은 120 run으로 재보정 |
| **v3.1 (12-05, 현재)** | `sim/stepsim.py`, `sim/theta.json` (13개) | 파이프라인을 이벤트 모델의 cycle 평균 식(`_pipe_v31`)으로 교체. 파이프라인 적합 파라미터 없음 (`sock_buf_mb` 4.5, `fill_k` 14 고정). DP·optimizer는 v3와 같다 |
| v3.2 (12-05 round 10) | `sim/stepsim.py`, `sim/theta_v32.json` (15개) | v3.1 + in-flight 상한 `inflight_mb` 4와 netem wire 효율 `wire_eff` 1448/1514 (둘 다 고정). 기본값 아님 (6절 끝) |

- **모든 진화·에이전트 탐색(adaevolve, EvoX, CEGAS, agent_cc)은 v1에서 이뤄졌다.**
- 재채점 값: v2는 [policies.md](policies.md#2-점수), v3·v3.1은 6절 표 (v3는 [round2 worklog](worklog/2026-12-05_0530_simulator-v3-round2.md)).
- v1 환경을 다시 만드는 방법은 [reproduce.md](reproduce.md#3-v1-환경-진화-당시-재현)에 있다.

## 8. 버전 전환

- `stepsim.predict(theta, spec)`은 θ 길이로 모델을 고른다: 10개 v2, 11개 v3, 13개 v3.1, 15개 v3.2. 기본값은 v3.2다 (12-05 저녁 전환, 이전 기본 v3.1). 코드 하나가 네 모델을 모두 계산하고,
  v1은 다른 코드가 필요하다 (7절 표).

  | θ 파일 | 모델 | 보정 목표 | 용도 |
  |---|---|---|---|
  | `sim/theta.json` | v3.2 | rank0 | **기본값** (= `sim/theta_v32.json`). 채점 도구가 읽는다 |
  | `sim/theta_v31.json` | v3.1 | rank0 | 12-05 저녁까지의 기본값 |
  | `sim/theta_v31_phase.json` | v3.1 | phase | 다음 재보정 때 권장하는 목표 (4절 끝), 기본값 아님 |
  | `sim/theta_v31_deploy.json` | v3.1 | rank0 | 배포 변형: `opt_per_gparam`만 2.10 (6절 끝), 예측 전용 |
  | `sim/theta_v32.json`, `sim/theta_v32_phase.json` | v3.2 | rank0 / phase | round 10 (1절, 4절 끝); rank0 θ가 기본값과 같다 |
  | `sim/theta_v3.json`, `sim/theta_v3_phase.json` | v3 | rank0 / phase | 비교용 |
  | `sim/theta_v2_phase.json`, v2 θ (`git show dae7feb:sim/theta.json`) | v2 | phase / rank0 | 비교용, MILP |
  | `adrs/dtfm_placement/output/sim_v1/theta.json` | v1 | rank0 | v1 코드와 함께 (reproduce.md 3절) |

  - 모든 θ의 재현 명령은 [reproduce.md](reproduce.md#1-시뮬레이터-보정) 1절에 있다 (2026-12-05 정리 때 전부 차이 0으로 재현).
  - `sim/*.json`은 gitignore라 θ 파일을 커밋하려면 `git add -f`가 필요하다. `sim/loto_versions.json`은 커밋하지 않는다.
  - 로컬 백업(gitignore): v2 `adrs/dtfm_placement/output/sim_v2/`(θ = dae7feb와 같음, 캐시), v3 `output/sim_v3/`(캐시),
    배포 변형 `output/sim_v31_deploy/`(θ, 캐시), v3.2 `output/sim_v32/`(θ, 캐시; `sim/scratch/r10_build_v32.py`; 기본 캐시와 같음), v3.1 `output/sim_v31/`(θ, 캐시; 전환 전 기본 캐시).
- **채점 버전을 바꾸려면** 채점 도구(`evaluator.py`, `reference.py`, `baselines.py`, `a100_score.py`, `exact_milp.py`)가 모두
  `sim/theta.json`을 읽으므로 그 파일을 바꾸고 `reference.json`·`baselines.json` 캐시도 같은 버전으로 다시 만든다
  ([reproduce.md](reproduce.md#2-기준선-캐시) 2절). 캐시와 θ를 섞으면 점수가 틀린다. 파일을 바꾸지 않고 다른 버전으로 채점하려면
  `sim/scratch/score_ver.py <prog> <train|heldout> <v2|v3|v31|v31_deploy|v32>`(v32는 기본 캐시, 나머지는 위 백업 캐시를 쓴다)를 쓴다.
- `RunSpec(..., p2p_channels=1 또는 2)`는 v3.1에서만 쓰는 예측 전용 설정이다 (1절).
- `sim/compare_versions.py`는 v1·P only·v2·v3·v3.1·v3.2와 v2·v3·v3.1·v3.2의 phase 목표 행을 같은 절차로 다시 보정해 비교한다 (4절).
