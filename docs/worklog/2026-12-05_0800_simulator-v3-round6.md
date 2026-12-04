# 2026-12-05 08:00 시뮬레이터 v3 6차: phase 목표 보정을 모든 버전에 (기본값은 그대로), κ 메커니즘 탐색

worktree `simulator-v3`에서 했다. LLM API와 A100은 쓰지 않았고, CPU는 `taskset -c 9-11`(3코어)만 썼다.
holdout은 채택 결정 뒤 `compare_versions.py`가 한 번 출력했다 (선택에 쓰지 않음, 네 번째). 후보별 수치는 `sim/v3_log.md`
"Round 6", 스크립트는 `sim/scratch/r6_*.py`.

## 1. 코드

- `sim/fit.py`: `load(targets="rank0" | "phase")`와 `--targets`(기본 `rank0`). `phase_targets(tag, pp)`는 round 5
  `r5_steps.py`와 같은 계산이다 (rank별 로그를 누적한 절대 시각: forward = replica 0 rank들의 마지막 forward 끝 − rank 0의
  forward 시작, backward = rank 0의 backward 끝 − 그 시각). optimizer 목표는 그대로 rank 0 값이다.
  - `r5_phases.json`과 7e-15 s 안에서 같고, G·(forward + backward) + optimizer = rank 0 iteration이 0.03% 안에서 맞는다.
  - `--targets rank0`로 기존 θ 세 개(`sim/theta.json`, `sim/theta_v3.json`, `output/sim_v2/theta.json`)가 차이 0으로 재현된다.
  - `stepsim.fit_two_stage`는 바꾸지 않았다 (목표는 데이터일 뿐이다).
- 새 θ (같은 문서화된 시작점 + `--targets phase`): `sim/theta_v31_phase.json`, `sim/theta_v3_phase.json`, `sim/theta_v2_phase.json`.
- `sim/compare_versions.py`: "v2 phase", "v3 phase", "v3.1 phase" 행과 PP4·PP2 MAPE 출력. 기존 행 결과는 그대로다.

## 2. 결과 (괄호는 시작점 잡음 폭)

| | v2 rank0 → phase | v3 rank0 → phase | v3.1 rank0 → phase |
|---|---|---|---|
| LOTO MAPE 전체 (PP8 / PP4 / PP2) | 10.8 → 10.4 (26.0 / 8.9 / 9.3) | 5.0 → 4.4 (6.7 / 4.3 / 2.9) | **4.2 → 3.8** (6.5 / 3.5 / 3.2) |
| 순서 쌍 | 391 → 391 (389–392) | 418 → 415 (415–416) | 417 (416–420) → 420 (419–420) |
| Spearman | 0.854 → 0.854 | 0.943 → 0.921 (0.921–0.940) | 0.947 (0.937–0.955) → 0.951 (0.945–0.958) |
| top-1 손해 평균 / 최대 | 1.19 / 6.66 같음 | 0.22 → 0.23 / 1.99 | 0.22 / 1.99 같음 |
| PP8 빼고 보정 → PP8 | 26.0 같음 | 19.9 → 14.9 | 6.1 (5.7–6.2) → 6.0 (5.6–6.1) |
| 11-03만 → 11-15 | 14.47 → 14.18 | 8.05 → 6.81 | 3.64 (3.60–3.85) → 3.48 (3.44–3.70), 99 → 101/101 (99–101) |
| 큰 N 이벤트 대비 τ / top-1 | 0.19 / 1/12 같음 | 0.666 → 0.669, 4 → 5/12 | 0.897 → 0.900 (0.890–0.900), 9/12 |
| rank0 v3.1과의 τ (218 배치) | | | 0.996 (최소 0.989) |
| holdout MAPE / 비율 오차 (결정 뒤 1회) | 11.6 → 11.3 / 7.1 → 7.3 | 5.2 → 4.8 / 3.9 → 3.9 | 3.6 → 3.5 / 1.8 → 1.7 |

- 남은 오차 사례(v3.1, T1_identity / T1_rev / c2s323 PP8 / T2): +14.7 / +4.0 / +8.6 / 4.7 → +14.2 / +3.7 / +8.4 / 4.2.
- 생성 topology N8·N16 seed 2000–2009에서 이벤트 모델 대비 v3.1 τ 0.990 → 0.984–0.987, top-1 19–20 → 18/20 (모든 시작점에서).
  이벤트 모델의 계산 파라미터는 rank0 목표로 보정된 것이라 이 비교는 rank0 쪽에 유리하다.
- 잡음: 목표 값이 1e-14 s만 달라도(`r5_cand.py` vs `r6_cand.py`) v3 phase 순서 쌍 416 ↔ 415, Spearman 0.940 ↔ 0.921이다.

## 3. 결정: 기본값으로 채택하지 않음

이번 기준은 "corrected v3.1이 모든 검증에서 잡음 폭을 넘어 이길 때만 `sim/theta.json`을 바꾼다"였다.
잡음 폭을 넘는 개선은 LOTO MAPE(4.2 → 3.8%)뿐이고, 순서 쌍·Spearman·top-1·두 엄격한 검증·큰 N τ는 잡음 폭이 겹친다.
N8·N16 생성 topology에서는 조금 나쁘다. 그래서 `sim/theta.json`, 캐시, 점수는 그대로다 (캐시 재생성·재채점 없음).
phase 목표는 모델의 phase와 같은 구간이라 정의상 맞는 목표이고, 새 데이터(calib3)로 다시 보정할 때는 `--targets phase`를 권한다.

## 4. κ (PP8 주기에서 계산이 덜 드러남) 메커니즘 탐색

- **코드 확인.** NCCL 2.20.5 `src/enqueue.cc`(ncclLaunchPrepare): 한 communicator의 모든 커널은 deviceStream을 기다리고
  deviceStream이 다시 그 커널을 기다린다. DT-FM은 파이프라인 한 줄에 cupy NCCL communicator 하나를 양방향으로 쓴다.
  따라서 round 5에서 후보로 든 "recv(i+1) 커널과 계산(i)의 겹침"은 코드상 불가능하다. 겹친다면 proxy(CPU) 쪽 데이터 이동이다.
- **통신 모델 없이 잰 계산 민감도** (`r6_kappa.py`). hop 순서·방향·netem 공유가 똑같고 forward·backward 계산만 다른 PP8
  phase 6쌍에서 주기 차이 / 중간 stage 계산 차이 = 0.41, 0.57, 0.43, 0.61, 0.47, 0.52, 평균 **0.50** (rank0 계산 θ로는 0.42).
  v3.1·이벤트 모델은 1.00, κ 0.53 후보는 0.53이다. κ 효과는 모델 가정 없이도 있다.
  (round 5의 "계산 차이 19.3 ms"는 8 stage 평균이었다. 중간 stage 차이는 17.7 ms, rank0 θ로 20.9 ms.)
- **수준은 1-token cycle이다.** v3.1의 A ≤ w 식(2·3-token, 계산 민감도 0.22–0.50)을 PP8에 쓰면 주기가 23%(w 4.5 MiB),
  39%(w 9 MiB = 송신 + 수신 버퍼) 짧다. v3.1 1-token은 PP8 주기 MAPE 6.3%(+4.7), κ 0.53은 4.4%(−1.0).
  즉 데이터는 "통신은 1-token cycle 만큼, 계산은 절반"을 원한다. 지금 프로토콜 모델의 cycle에는 이런 것이 없다.
- **rank별 drain 시차** (`r6_lags.py`). no-tc PP8 forward 중간 stage 15–21 ms = 계산 13.5 + 전송 꼬리 약 6 ms로 forward 계산은 맞다.
  backward와 tc run의 시차는 버퍼에 쌓인 backlog가 지배해(음수도 있음) κ 판정에 쓸 수 없다.
- **결론: 메커니즘을 찾지 못했고 κ는 채택하지 않는다.** tidy trace(PP8 run 하나의 micro-batch별 recv·comp·send)로
  계산(i)이 길 때 send(i)가 짧아지는지(계산 중 proxy가 버퍼를 비움) recv(i+1)이 짧아지는지(모델이 허용하는 w + NF보다 많이 도착)를
  보면 판정된다. calib3의 `c3_p4_T1rnd0_ch1`(v3.1 44.6 s, κ 39.1 s)도 판별한다.

## 문서

- `docs/simulator.md`: 용어에 보정 목표, 2절 phase θ, 4절 끝 rank0 vs phase 표와 결정, 5절 κ 행·목표 설명, 7절 파일.
- `docs/handoff.md` 시뮬레이터 부분, `docs/reproduce.md` 보정 명령(`--targets phase`), `sim/v3_log.md` Round 6.

## 추가한 가정

- 없음 (기본 모델·θ 변경 없음). phase 목표는 "모든 rank가 iteration 시작 barrier를 함께 나온다"를 전제한다 (round 5와 같음,
  tc run에서 두 GA step의 forward가 같다는 것으로 확인).

## 남은 것

- calib3 데이터로 재보정할 때 `--targets phase`로 모든 버전을 다시 보정하고 같은 검증을 반복한다.
- κ 메커니즘: tidy trace 수집.
- `sim/theta_*_phase.json`은 `sim/*.json` gitignore 대상이라 커밋하려면 `git add -f`가 필요하다.
