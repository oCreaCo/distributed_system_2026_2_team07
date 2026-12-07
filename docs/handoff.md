# Handoff

최종 갱신: 2026-12-05 (시뮬레이터 부분: v3.1, round 1–8 정리). 정책·탐색 부분은 2026-11-25 상태다. 이 작업을 이어받는 사람이 처음 읽을 문서다.

## 1. 한눈에 보는 현재 상태

- **목표:** DT-FM GPU 배치 알고리즘보다 나은 알고리즘을 ADRS(LLM 프로그램 진화)로 찾고, A100 실측으로 확인한다.
- **최고 policy (v1·v2 시뮬레이터 기준, A100 실측으로 확인):** `adrs/dtfm_placement/output/agent_cc/best_program.py`.
  - A100 실측에서 DT-FM보다 평균 **1.139배** 빠르다 (N8, 10개 topology).
  - 처음 보는 topology에서는 1.089배이고, 10개 중 2개에서는 졌다.
- **시뮬레이터는 v3.1이다** (12-05, 4절). 현재 시뮬레이터로 다시 채점하면 agent_cc train 1.191 / held-out 1.188로, 같은 예산의
  DT-FM 탐색(ga_sim)보다 낮다 (0.975 / 0.939). ga_sim을 넘는 것은 adaevolve뿐이다 (1.230 / 1.304, vs ga_sim 1.007 / 1.031).
  v2 기준으로는 agent_cc 1.269 / 1.306이었다. 세 프로그램 모두 v1 시뮬레이터에서 진화했다.
- **탐색은 v2 시뮬레이터 기준으로 거의 최적이었다.** MILP 정확 최적값 대비 N16–N128에서 0.1–2.6% 차이다. v3 이후에는 MILP 정식화가 성립하지 않는다.
- **남은 이득은 시뮬레이터 정확도와, 현재 시뮬레이터로 다시 하는 탐색에 있다.**

## 2. 문서 지도

| 문서 | 내용 |
|---|---|
| [overview.md](overview.md) | 목표별 상태와 주요 수치 요약 |
| [simulator.md](simulator.md) | 시뮬레이터 v3.1 모델, 용어, 파라미터, 정확도, 알려진 오차, 매끄러움, 버전 (상세 기준 문서) |
| [milp-exact-optimum.md](milp-exact-optimum.md) | 정확한 최적값(MILP)의 정식화, 결과, 가능한 이유, 한계 |
| [policies.md](policies.md) | adaevolve, EvoX, agent_cc 최고 프로그램의 점수, 구조, 한계 |
| [reproduce.md](reproduce.md) | 보정, 채점, 탐색, 분석, A100 실측 재현 절차 |
| [worklog/](worklog/) | 작업 단위 기록 (시간순, 색인은 [README](README.md)) |
| [progress_page.html](progress_page.html) | 진행 현황 웹페이지 원본 |

## 3. 다음 단계 (우선순위 순)

1. **A100 calib3 실행** (`k8s/calib3/`, 10 run 약 1.5시간 + 기존 trace 수집). 시뮬레이터의 미확인 가정을 가장 적은 run으로 판정한다.
   예측값은 4절 표와 `k8s/calib3/predictions.json`.
2. **결과에 따라 시뮬레이터 재보정.** 이때 `sim/fit.py --targets phase`(phase 시간 목표)를 쓴다. round 6에서 모든 버전에 적용해
   봤고 (v3.1 LOTO 4.2 → 3.8%, v3 5.0 → 4.4%, 순위는 잡음 안에서 같음) 기존 데이터로는 기본값을 바꾸지 않았다
   (θ: `sim/theta_v31_phase.json` 등, [simulator.md](simulator.md) 4절 끝).
3. **현재 시뮬레이터(v3.1)로 policy 다시 최적화.** 지금 프로그램은 v1 구조(끝 stage gradient가 큼, C·D 두 병목만 봄)를 가정한다.
   v3.1은 파이프라인 시간이 stage별 인접 hop 쌍의 cycle로 정해지고 DP가 chain이라 (C, D) 구조가 없다
   ([MILP 문서 5a절](milp-exact-optimum.md#5a-정확해가-가능한-이유와-범위)).
4. 그 밖에 남은 것: DP8 chain 가정(미측정, N64 결정을 최대 12% 움직일 수 있음), 긴 RTT hop의 과소 추정(T2),
   PP8 주기에서 계산이 절반만 드러나는 이유 (round 6: hop이 같은 phase 쌍에서 직접 잰 민감도 0.50; round 7: NCCL proxy 쪽 버퍼로는
   0/1만 나와 기각, PP8에만 있음, 메커니즘 미확인). PP8 optimizer 시간 변동은 한 노드의 CPU 경합으로 확인했고 모델에는 넣지 않았다
   (채점 배치에는 호스트 개념이 없다; pod마다 호스트가 따로라면 optimizer 항이 약 6배 과대). round 8에서 그 영향을 쟀다:
   경합 없는 속도의 배포 변형(`sim/theta_v31_deploy.json`)으로 바꿔도 순위·점수·프로그램 순서가 잡음 안이라 기본값을 유지한다
   ([simulator.md](simulator.md) 6절 끝). 호스트 배치를 아는 A100 run(노드 CPU 수, pod 배치, rank별 optimizer 창)이 생기면 다시 본다.

## 4. 시뮬레이터 상태 (v3.1)

상세는 [simulator.md](simulator.md)가 기준이다. 여기에는 이어받을 때 필요한 것만 둔다.

- **현재 모델.** 파이프라인은 replica·phase마다 stage별 cycle 평균의 최댓값(주기 P)과 fill로 계산한다:
  T_phase = (M − 1)·P + Σ계산 + 14·Σhop 지연. round 3 이벤트 모델(NCCL 커널 직렬화, p2p channel, TCP window·slow start,
  공유 netem 큐)의 닫힌 식 근사이고 파이프라인 적합 파라미터는 없다 (소켓 버퍼 4.5 MiB, fill 14 고정). DP는 NCCL ring chain
  (reduce + broadcast), optimizer는 DP 전송과 겹친다. N64 1회 약 0.15 ms.
- **버전 전환.** `stepsim.predict(theta, spec)`은 θ 길이로 고른다: 10개 v2, 11개 v3, 13개 v3.1, 15개 v3.2.
  파일은 `sim/theta.json`(v3.2, 12-05 저녁부터 기본), `sim/theta_v31.json`(이전 기본, 캐시 `output/sim_v31/`), `sim/theta_v3.json`, v2 θ `git show dae7feb:sim/theta.json`(로컬 사본
  `adrs/dtfm_placement/output/sim_v2/theta.json`). phase 목표로 보정한 같은 모델은 `sim/theta_v31_phase.json`,
  `sim/theta_v3_phase.json`, `sim/theta_v2_phase.json`(기본값 아님). 전체 표는 [simulator.md 8절](simulator.md#8-버전-전환).
  보정 목표는 `fit.py --targets rank0`(기본, 기존 θ를 차이 0으로 재현) / `phase`.
  채점 도구는 모두 `sim/theta.json`을 읽으므로, 버전을 바꾸면 `reference.py`·`baselines.py` 캐시를 다시 만든다 (3코어 약 26분).
  v3 캐시 백업은 `adrs/dtfm_placement/output/sim_v3/`.
- **정확도** (120 run LOTO): MAPE 4.2% (PP8 6.7%), 순서 쌍 417/438, Spearman 0.947, top-1 손해 최대 1.99%.
  PP8 없이 보정해도 PP8 6.1%, 11-03만 보정 → 11-15 3.6%. 이벤트 모델과 큰 N 순위 τ 0.90.
- **실측으로 확인된 것.**
  - N8 PP4×DP2의 순위와 시간 (120 run, LOTO), 보정 밖 17 run (MAPE 3.6%, 이득 방향 10/10; 이미 네 번 봐서 선택에 쓰지 않는다).
  - PP8에서 hop 지연이 PP4의 약 2배로 드러나는 현상 (3개 topology, 10 run).
  - DP4 chain (PP2×DP4 8 run).
- **가정 (pod에서 미확인).**
  - NCCL p2p channel이 peer당 PP ≤ 4에서 2개, PP8에서 1개다. calib3의 ch2·ch1 run이 판정한다.
  - 연결당 소켓 버퍼 4.5 MiB. 절벽 파라미터다: 4.0 MiB 아래로 가면 PP ≤ 4 예측이 평균 15% 변한다.
  - netem 큐는 (지연, 대역폭) 값이 정확히 같을 때 공유된다 (`k8s/test.py` 규칙). v3.1에서 링크를 5% 바꿨을 때 예측이 6% 넘게
    튀는 경우(1.0%)는 전부 이 규칙에서 온다. 실측이 이 규칙을 지지한다.
  - 매 phase 시작에 TCP window가 차갑다 (fill 계수 14는 이벤트 모델 회귀값).
  - DP8의 chain 구조와 ring 순서 (실측 없음). N64 점수에 가장 큰 영향을 주는 미확인 가정이다.
  - 한 호스트 testbed의 CPU optimizer 경합은 넣지 않았다. PP8×DP1에서 rank 0 optimizer 시간이 0.6–2.8 s로 변하고,
    c2s323 PP8의 방향 효과가 여기서 온다 (round 5).
  - **채점 가정 (round 8).** `opt_per_gparam` 13.49는 8개 pod가 한 호스트 CPU를 나눠 쓴 경합 속도다. 그래서 optimizer가 하한
    (PP4 4.9 s, PP8 2.9 s)이 되고 그보다 짧은 DP 동기화는 공짜다. pod마다 호스트가 따로면 혼자 속도 2.10 s/Gparam
    (bootstrap 1.98–2.27, k 가정에 따라 3.8까지)이 맞다. 이 배포 변형에서 N32·N64 배치 218개 τ 1.000, 생성 N16–N128
    top-1 ≥ 3993/4000, N8 전수 최적 95/100 같음(손해 최대 2.5%), 점수 변화 ≤ 0.002(같은 배치), 순서 동일.
    배포 예측은 `sim/theta_v31_deploy.json`, 채점은 `score_ver.py ... v31_deploy`(캐시 `output/sim_v31_deploy/`).
- **A100 계획** (`k8s/calib3/README.md`, configs `mech.json`·`dp.json`, `k8s/calib3/test_py.patch` 필요). 초 단위 iteration 예측:

  | run | 이전 실측 | v3 | 이벤트 | 이벤트 (run 설정 반영) | v3.1 | v3.1 (run 설정 반영) | 판정 |
  |---|---|---|---|---|---|---|---|
  | c3_p8_T1rev_ch2 | (37.8, 기본 설정) | 35.4 | 39.8 | 27.6 | 39.2 | 26.9 | channel 가설이면 약 −30% |
  | c3_p4_T1rnd0_ch1 | (28.4, 기본 설정) | 27.3 | 29.8 | 44.9 | 29.5 | 44.6 | channel 가설이면 약 +50%. κ 후보는 39.1 |
  | c3_p8_T1rev_bigbuf | | 35.4 | 39.8 | 23.9 | 39.2 | 23.2 | 버퍼가 원인이면 약 −40% |
  | c3_p8_T1rev_b16 | | 13.4 | 16.2 | | 15.5 | | 정상 상태 vs fill |
  | c3_p2d4_c2s305_chainA / B | | 62.1 / 83.8 | 63.4 / 86.3 | | 63.4 / 86.1 | | DP chain vs star (star 90.9 / 66.6) |

  - ch2 ≈ 27–30 s이고 ch1 ≈ 40–45 s면 v3.1의 channel 가정이 맞다. 둘 다 그대로면(±3%) 가정이 틀렸고 v3.1의 PP8 근거가 사라진다.
  - 기존 tidy trace에서 볼 것 (판정 순서와 필드는 `k8s/calib3/README.md` "What to read in the traces (round 7)"): `recv.dur`는
    이전 recv 끝부터 재므로 실제 대기는 R(i+1) = recv(i+1) 끝 − send(i) 끝이다. 먼저 PP8 중간 stage `comp.dur`의 backward − forward가
    17.7 ms인지(그러면 대기가 줄어드는 것) 약 9 ms인지(계산 효과)를 본다. rank별 `7. optimizer-step` 창의 겹침과 길이도 본다.
- **탐색 기록.** 모든 후보와 기각 이유는 `sim/v3_log.md` (#1–#72, Round 8, 맨 위에 현재 상태), round 1–8 요약표는
  [v3 요약 worklog](worklog/2026-12-05_1025_simulator-v3-summary.md), 단계별 상세는 worklog 12-05 04:40–09:30.

## 5. 주의사항

- **비밀값**
  - `team07.kubeconfig`(루트 심볼릭 링크)에는 private key가 들어 있다. gitignore(`*.kubeconfig`) 대상이고, 내용을 출력하거나 공유하지 않는다.
  - OpenRouter 키는 환경변수 `OPENROUTER_COURSE_PROJECT_KEY`로만 쓴다. 스크립트는 키를 출력하지 않는다.
- **LLM 예산:** 과목 키 한도는 $50이고, 11-15 기준 약 $9.4를 썼다. flash급 모델만 쓴다. 주력은 `deepseek/deepseek-v4.1-flash`다.
- **점수 측정**
  - 평가기는 한 번에 하나만 돌린다. 동시에 10개를 돌렸을 때 EvoX가 0.65, agent_cc가 1.247까지 떨어졌다.
  - agent_cc는 실행 시간 상한을 써서 결과가 흔들린다 (v2 ±0.003, v3.1에서 부하가 큰 3코어 기계는 ±0.03; reproduce.md 0절).
- **`sim/fit.py`의 기본 출력은 `sim/theta.json`이다.** 실험할 때는 `--out`을 준다. 덮어썼다면 `git restore sim/theta.json`으로 되돌린다.
- **held-out N8 topology(s100–s102)는 v2 이후 모든 θ의 보정 데이터에 들어갔다.** 이 3개에 대한 예측은 실측에 맞춰져 있다.
  공정한 일반화 지표는 seed 5000번대 topology다.
- **A100**
  - 팀 할당 시간에만 쓸 수 있다. GPU는 8장, Job은 최대 2시간이다.
  - `k8s/sync.sh`가 커밋된 `A100_results/` 로그를 덮어쓴다. 실행 후 `git status`로 확인하고 `git restore`로 되돌린다.
- **TCResearch**(CEGAS 원본)는 읽기 전용이다. `PYTHONPATH`로만 쓴다.
- **레포에 없는 것:** `adrs/dtfm_placement/output/`의 대부분(약 600 MB)은 로컬에만 있다.
  - checkpoint, SkyDiscover 로그, CEGAS 결과, agent_cc2, 분석 JSON 등이다.
  - 레포에 있는 것: A100 배치 구성(`a100_N8_*.json`), v1 θ와 캐시(`sim_v1/`), adaevolve·EvoX·agent_cc의 최고 프로그램과 기록.

## 6. 레포 지도 (작업 관련 부분)

| 경로 | 내용 |
|---|---|
| `sim/stepsim.py`, `sim/theta*.json`, `sim/fit.py` | 시뮬레이터 (v2·v3·v3.1, θ 길이로 선택)와 보정 |
| `sim/compare_versions.py`, `sim/variants_eval.py` | 버전 비교 (LOTO), 수정 후보 평가 |
| `sim/v3_log.md`, `sim/scratch/` | v3 이후 후보 기록과 실험 스크립트 (이벤트 모델 `r3_net.py`·`r3_iter.py`, round별 `r4_*`·`r5_*`) |
| `k8s/calib3/`, `k8s/make_calib3_configs.py` | 다음 A100 실측 계획과 예측 |
| `adrs/dtfm_placement/evaluator.py`, `config.yaml`, `initial_program.py` | SkyDiscover 과제 (채점, 설정, seed) |
| `adrs/dtfm_placement/reference.py`, `baselines.py`, `topologies.py` | 기준선(DT-FM GA, ga_sim, greedy)과 topology 생성 |
| `adrs/dtfm_placement/exact_milp.py`, `exact_gap.py` | MILP 정확 최적값 |
| `adrs/dtfm_placement/generalization.py`, `headroom.py`, `dev_eval.py`, `model_sensitivity.py` | 분석 도구 |
| `adrs/dtfm_placement/make_a100_config.py`, `a100_score.py` | A100 실측 구성 생성과 채점 |
| `adrs/dtfm_placement/repro/` | 재현 스크립트와 프롬프트 |
| `adrs/dtfm_placement/output/{agent_cc, main_evox_100/best, main_adaevolve_100/best}` | 최고 프로그램 |
| `adrs/dtfm_placement/cegas/` | CEGAS 이식 코드 (TCResearch 사용) |
| `k8s/`, `A100_results/` | A100 실험 도구와 측정 결과 (11-03 74 run, 11-15 63 run + bench 2) |
