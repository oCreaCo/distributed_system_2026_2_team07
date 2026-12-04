# 2026-12-05 08:30 시뮬레이터 v3 7차: κ의 proxy 쪽 모델, PP8 optimizer의 CPU 경합 (모델 변경 없음)

worktree `simulator-v3`에서 했다. LLM API와 A100은 쓰지 않았고, CPU는 `taskset -c 9-11`(3코어)만 썼다. holdout은 보지 않았다.
후보별 수치는 `sim/v3_log.md` "Round 7"(#66–#68), 스크립트는 `sim/scratch/r7_*.py`에 있다.
이번에 읽은 NCCL 2.20.5 소스는 `src/transport/net.cc`, `net_socket.cc`, `src/proxy.cc`, `src/init.cc`, `src/misc/profiler.cc`다.

## 1. κ: proxy(CPU) 쪽 비동기로는 설명되지 않는다 (#66)

**코드에서 확인한 사실.**
- 전송 방식: socket transport이고, pod마다 노드가 달라 nNodes = 8이다. 그래서 p2p chunk는 128 KiB다.
- 연결 수: veth에서는 `NCCL_SOCKET_NTHREADS`/`NSOCKS_PERTHREAD` 자동값이 0/1이라, 데이터가 요청의 제어 소켓으로 간다.
  즉 channel 하나, 방향 하나에 TCP 연결 하나다.
- 버퍼: NCCL은 TCP_NODELAY만 설정한다. 소켓 버퍼는 Linux autotuning에 맡긴다.
- 같은 연결의 proxy op은 순서대로 하나씩 돈다 (`ProxyAppend`의 `nextPeer`).
  - send op i+1은 op i의 isend가 모두 끝난 뒤에야(= 메시지 i가 전부 sndbuf에 들어간 뒤) GPU에 FIFO credit을 준다.
    credit은 최대 8 × 128 KiB다.
  - recv op i+1은 GPU가 메시지 i를 다 읽은 뒤(recv 커널 i 종료)에야 irecv를 건다. 최대 8 × 128 KiB = 1 MiB = NF다.
    이를 넘는 바이트는 커널 수신 버퍼(TCP window)에 머문다.

**유도.**
- stage s가 계산(i)를 하는 동안 proxy가 옮길 수 있는 양은 정해져 있다.
  - 들어오는 hop: 메시지 i+1을 NF + 수신 window(+ 상류의 FIFO·sndbuf)까지 미리 받는다.
  - 나가는 hop: 이전 send의 잔여분(FIFO + sndbuf)만큼 내보낸다.
- 이 상한들은 hop마다 고정된 용량이다. 계산 시간은 그 용량을 채우느냐만 정한다. round 3 이벤트 모델이 바로 이것을
  128 KiB 단위로 시뮬레이션한다.
- 중간 stage의 GPU 사슬은 매 micro-batch마다 recv → 계산 → send → 다음 recv로 직렬이다. 그래서 묶는(binding) stage에서
  P = c + R + S다.
  - 대기(R 또는 S)가 계산 끝까지 아직 채우거나 비우는 중이면(속도 제한), 계산이 늘어난 만큼 그대로 줄어든다. 이때 주기는
    hop 한계가 된다.
  - 대기가 용량에 막혀 있으면 줄지 않는다.
  - 따라서 cycle 하나의 계산 민감도는 0 또는 1이다.
  - 모든 쌍에서 1/2이 나오려면 "2 token에 계산 1번"인 cycle이 있어야 한다. 이는 hop당 버퍼가 activation 이상일 때(A ≤ w 식)만
    생기는데, 그때 주기 수준은 23–39% 짧다 (round 6).
- **결론: proxy 모델로는 "1-token 통신 + 계산 절반"이 나오지 않는다.**

**이벤트 모델로 검증** (`r7_grid*.py`). 버퍼 설정 156개(SB 3.5–9, RB 2.5–8, W 4.5–16, NF 1–2 MiB)를 돌렸다.
실측은 쌍별 0.41–0.61이고 표준편차는 0.07이다.
- 기본값(b 4.5)은 6쌍 모두 1.00이고, 주기 MAPE 6.3%(편향 +4.7)다.
- 평균 민감도가 0.3–0.7인 설정은 31개다. 쌍별 표준편차가 0.26 이상이라 0과 1이 섞인 것이다
  (예: SB 6.5 / RB 6에서 0.26 0.89 0.96 0.96 0.61 0.50). SB < 7.5 MiB면 주기 편향 크기가 23–32%다.
- 주기 편향이 10% 안인 설정은 76개다. 평균 민감도가 0.33 이상이지만 역시 0/1 혼합이다
  (예: SB 9 / RB 3에서 1, 1, 0.06, 0, 0, −0.04).
  SB 7.5 / RB 3.5(평균 0.63, MAPE 6.1)는 1 MiB FIFO 뒤에 sndbuf 6.5 MiB가 필요하다. 이는 netns 기본 tcp_wmem 최대 4 MiB를 넘는다.
- 메시지마다 무작위 지연 Exp(j·RTT)를 넣으면(seed 3개) j 0.1 / 0.3 / 0.6에서 민감도 0.99 / 0.98 / 0.90,
  주기 편향 +8 / +15 / +27%다. 잡음도 원인이 아니다.
- hop 한계 근처의 쌍은 T1_identity 하나다 (hop 한계 59.9 ms, cycle F 68.0 / B 85.6 ms). 나머지 PP8 phase는 hop 한계보다
  56–156 ms 위에 있어 max 전환으로도 설명되지 않는다.

## 2. κ는 PP8에만 있다 (#67)

replica 0의 forward phase만 쓴다 (DP 2에서도 깨끗한 목표). cycle 항의 계산에 λ를 곱했다 (fill은 그대로). 값은 MAPE / 편향 %.

| | λ 0.5 | 0.75 | 1.0 | 1.25 |
|---|---|---|---|---|
| PP4 (93 run) | 11.5 / −11.5 | 8.3 / −8.2 | **5.8 / −4.2** | 8.2 / +0.1 |
| PP8 (10 run) | **4.5 / −0.6** | **4.3 / +1.1** | 5.0 / +2.8 | 5.8 / +4.5 |

- PP4는 계산 가중 1 이상을 원한다. 그래서 "tc run에서는 계산이 no-tc 보정값보다 빠르다"는 일반 설명은 맞지 않는다.
  κ는 PP8 조건(peer당 channel 1개, A > w)에 묶여 있다.
- 다만 계산 분할 자체가 잘 정해져 있지 않다. no-tc phase 잔차는 forward 기준 PP8 +16%, PP4(6 layer) −24%, PP2 +31%다.
  그래서 κ의 분모(중간 stage 17.7 ms)는 양쪽으로 불확실하다.
- **κ는 메커니즘 미확인으로 그대로 미채택이다** (#64는 "준비됨, 미채택" 유지). 남은 후보:
  - tc phase에서 PP8 중간 stage의 계산 자체.
  - 이벤트 모델에 없는 Linux TCP 동작 (window update 문턱, cwnd를 따르는 sndbuf autotuning).

## 3. PP8 optimizer 시간: 한 노드의 CPU 경합 (#68)

**배치.** 17개 job의 pod 로그 118개가 모두 `ip=10.42.0.x`다. k3s/flannel 기본값(노드마다 /24, 가정)이면 모든 pod가 한 노드에서
돌았다. `experiment.yaml`에는 CPU request·limit이 없다. 노드의 CPU 수는 어느 로그에도 없다.

**절대 시각 분석** (`r7_opt.py`, PP8×DP1 11 run, iteration 55개).
- "optimizer step"은 offload Adam + cuda sync + 마지막 barrier다. 그래서 모든 rank가 함께 끝난다 (차이 ≤ 0.13 s).
- rank 0은 항상 backward를 마지막에 끝내므로, rank 0이 찍는 값은 공통 종료 시각 − 자기 backward 종료다.

| 모델 | 적합 | run 하나 빼고 run 평균 오차 rms |
|---|---|---|
| 경합 없음 (각 rank가 혼자 w·P_r 초) | rms 0.68 s, 상관 0.70 | 0.74 s (최대 1.31) |
| processor sharing (활성 n개면 속도 min(1, k/n)) | w 1.77 s/Gparam, k 0.84 | **0.28 s** (최대 0.54) |

- 경합이 없으면 rank 0 시간이 일정해야 한다 (rank 0이 파라미터가 가장 많고 마지막에 끝나므로). 0.63–2.78 s 변동을 만들 수 없다.
- processor sharing은 방향 쌍을 재현한다: c2s305 best / bestrev 실측 0.80 / 1.30 s, k = 2일 때 예측 1.19 / 1.69 s.
- rank 0이 시작할 때 아직 optimizer를 돌고 있는 다른 rank 수(적합된 모델 기준)와 rank 0 시간의 Spearman은 0.86이다.
  c2s323_worst는 1개에 0.63 s, no-tc는 7개에 2.78 s다.
- 속도 비교:
  - 혼자 돌 때 2.9 s/Gparam, 8개가 함께 돌 때 12.9 s/Gparam이다. θ의 `opt_per_gparam` 13.5는 경합 상태의 값이다.
  - PP4×DP2 no-tc의 optimizer step은 offload 5.9 s, no-offload 1.15 s다.
  - 호스트가 offload optimizer를 제 속도로 1–2개만 돌릴 수 있는 것처럼 보인다.

**결정: 기록만 하고 모델에 넣지 않는다.**
- 이 효과는 한 호스트를 나눠 쓰는 pod 수와 stage별 종료 시각에 달려 있다. 채점하는 N16–N64 설정에는 호스트 배치가 없다.
- 영향: pod마다 호스트가 따로인 배치라면, 보정된 optimizer 항은 혼자 돌 때보다 약 4.6배 크다. 그러면 β 겹침으로
  가려지는 DP 시간도 과대다. DP > 1 배치 순위가 이 겹침 항을 통해 바뀔 수 있다 (정량화 안 함).

## 4. calib3 추가 (`k8s/calib3/README.md` "What to read in the traces (round 7)")

- **tidy trace 해석.**
  - recv 시작 이벤트는 NCCL이 device stream을 기다리게 하기 전에 기록된다. 그래서 `recv.dur`는 이전 recv 끝부터 잰 값이고,
    중간 stage에서는 계산(i−1)과 send(i−1)이 들어 있다.
  - 실제 대기는 R(i+1) = recv(i+1) 끝 − send(i) 끝, S(i) = send 끝 − comp 끝으로 계산한다.
  - 판정 순서:
    - 먼저 중간 stage `comp.dur`의 backward − forward가 17.7 ms인지 약 9 ms인지 본다. 약 9 ms면 κ는 계산 효과다.
    - 17.7 ms면 S와 R 중 어느 쪽이 절반씩 줄어드는지 본다.
    - recv(i+1) 끝 ≥ send(i) 끝(직렬)이 깨지면 v3.1의 cycle 구조가 틀린 것이다.
- **optimizer.** `7. optimizer-step`의 rank별 (ts, dur)로 창이 겹치는 수와 dur의 관계를 본다.
- **새 run에서 모을 것.** release NCCL에는 proxy profiler가 없다 (`PROFILE_PROXY` 컴파일 플래그 필요). 그래서 다음을 모은다.
  - `NCCL_DEBUG=INFO`로 chunk size, nNodes, channel 줄.
  - `uname -r`, tcp_rmem/wmem 등 sysctl, `nproc`, cgroup `cpu.max`, 노드와 `lscpu`.
  - PP8 phase 중 중간 pod에서 10–20 ms마다 `ss -tinm`: `skmem` r/rb/t/tb, `cwnd`, `snd_wnd`, `rcv_space`, `unacked`,
    `notsent`, `app_limited`.
  - send(i) 끝의 `notsent + unacked` ≈ FIFO + sndbuf이고, recv(i+1) 시작 때 `r` ≈ NF + window면 proxy 모델이 맞다.

## 코드와 문서

- 모델 코드, θ, 캐시, 점수는 바꾸지 않았다 (`sim/` 아래 기존 파일 변경 없음). `compare_versions.py`도 그대로다.
- 새 scratch: `r7_ev_sens.py`, `r7_grid.py`, `r7_grid2.py` (+ `.log`), `r7_jit.py`, `r7_net.py`(r3_net + 커널별 시각),
  `r7_trace.py`, `r7_bounds.py`, `r7_lam.py`, `r7_lamF.py`, `r7_opt.py`.
- 문서: `sim/v3_log.md` Round 7, `docs/simulator.md` 5절 두 행과 머리말, `docs/handoff.md`, `docs/overview.md`, `docs/README.md`,
  `k8s/calib3/README.md`.

## 추가한 가정

- 모든 pod가 한 노드에 있다는 판단은 pod IP가 모두 10.42.0.0/24라는 것과, k3s/flannel이 노드마다 /24를 준다는 기본값에 기댄다.
  노드 이름은 로그에 없다.
- PS 모델의 rank별 일(w·P_r)은 파라미터 수에 비례한다고 가정했다. rank 1–7의 혼자 걸리는 시간은 관측되지 않는다
  (로그 값에 barrier가 들어 있다).

## 남은 것

- κ: 기존 tidy trace 수집 (위 판정 순서). 없으면 calib3 run에서 `ss` 샘플링을 추가한다.
- optimizer 경합: 노드 CPU 수와 trace의 rank별 optimizer 창.
- 채점 배치(한 pod당 한 호스트 가정)에서 optimizer 항이 과대일 가능성이 DP > 1 순위에 주는 영향은 정량화하지 않았다.
