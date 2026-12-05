# 2026-12-05 10:25 시뮬레이터 v3 정리: round 1–8 요약, 코드 정리, 재현 확인

worktree `simulator-v3`에서 했다. 모델과 θ는 바꾸지 않았다. LLM API와 A100은 쓰지 않았고, CPU는 `taskset -c 9-11`(3코어)만 썼다.
holdout은 보지 않았다 (`compare_versions.py`가 출력하는 값은 기존과 같은지 비교만 했다).

## round 1–8 요약

| round | 질문 | 결과 | 채택 | commit |
|---|---|---|---|---|
| 1 ([0440](2026-12-05_0440_simulator-v3.md)) | v2가 느린 hop의 누적과 PP8을 왜 놓치나 | 파이프라인 링크 시간에서 지연을 빼고 병목이 아닌 hop의 지연 합 × `hop_lat`·S/4, DP를 NCCL ring chain으로. LOTO MAPE 10.8 → 5.0% (PP8 26 → 8.4), 순서 쌍 391 → 418/438, holdout 11.6 → 5.2% | **v3 채택** | `cd3c693` |
| 2 ([0530](2026-12-05_0530_simulator-v3-round2.md)) | v3는 얼마나 견고하고 점수를 어떻게 바꾸나 | 캐시 재생성, 재채점: adaevolve만 ga_sim 초과 (순위 역전). λ–S 형태는 순위에 무관(τ ≥ 0.976), DP8 chain vs star는 N64를 최대 12% 움직임. PP8·방향 효과 후보 20개 기각 | 모델 그대로 | `8ee3aed` |
| 3 ([0600](2026-12-05_0600_simulator-v3-round3.md)) | λ ∝ S의 메커니즘은 무엇인가 | NCCL 2.20.5·tc에서 유도한 이벤트 모델 (PP8에서 peer당 p2p channel 2 → 1). LOTO 3.7%, PP8 제외 → PP8 6.4%. 1회 0.4–1.7 s라 cost_fn 불가. A100 계획 `k8s/calib3/` | 오프라인 기준 모델로만 | `a74a5cf` |
| 4 ([0625](2026-12-05_0625_simulator-v3-round4.md)) | 큰 N에서 v3와 이벤트 모델이 왜 다르고, 빠른 닫힌 식이 되나 | stage별 cycle 평균의 닫힌 식, 파이프라인 적합 파라미터 없음. LOTO 4.2%, PP8 제외 6.1% (v3 19.9), 날짜 분할 3.6% (v3 8.1), 이벤트 모델 대비 큰 N τ 0.90 (v3 0.67). 재채점 순서는 v3와 같음 | **v3.1 채택 (현재 기본)** | `42a4f1d` |
| 5 ([0740](2026-12-05_0740_simulator-v3-round5.md)) | 남은 오차의 원인, 매끄러움, A100 예측 | 보정 목표(rank 0 fwd/bwd)가 phase 시간과 다름. PP8 방향 효과는 CPU optimizer 경합. κ ≈ 0.53 후보는 메커니즘 없음. 링크 ±5% 튐 1.0%는 netem 공유 규칙. `RunSpec.p2p_channels` 추가 | 모델 그대로 | `013c11d` |
| 6 ([0800](2026-12-05_0800_simulator-v3-round6.md)) | phase 목표로 다시 보정하면 나아지나 | `fit.py --targets phase`. v3.1 LOTO 4.2 → 3.8%, 순위·엄격한 검증·큰 N은 잡음 폭 안. κ: 커널 직렬화 확인, 민감도 0.50 (모델 1.00) | 미채택 (`theta_*_phase.json`만) | `dd30571` |
| 7 ([0830](2026-12-05_0830_simulator-v3-round7.md)) | NCCL proxy 버퍼가 κ를 설명하나, PP8 optimizer 변동의 원인 | proxy 모델은 cycle마다 민감도 0/1이라 기각. optimizer 변동은 한 노드의 CPU 경합 (PS 적합 rms 0.28 vs 0.74 s) | 모델 그대로 | `e7707f5` |
| 8 ([0930](2026-12-05_0930_simulator-v3-round8.md)) | 경합 속도의 optimizer가 채점 결론을 바꾸나 | 혼자 속도 2.10 s/Gparam의 배포 변형: 218 배치 τ 1.000, 점수 변화 ≤ 0.002, 프로그램 순서 같음 | 미채택 (`theta_v31_deploy.json`, 예측 전용) | `c8d9a3f` |

남은 문제와 그것을 판정할 데이터는 `sim/v3_log.md` 맨 위 "Status"에 정리했다.

## 1. 코드 정리 (동작 불변)

- `sim/stepsim.py`
  - 모듈 docstring을 다시 썼다: 용어 → 모든 버전 공통 틀 → θ 길이별 모델 표 (13개 v3.1, 11개 v3, 10개 v2) → v3.1·v3·v2 파이프라인
    → DP → 링크 모델 → 보정 순서. `_pipe_v31` docstring에 cycle 평균 식을 모두 적고 변수 이름을 식과 맞췄다 (`d`, `B`, `d_in`,
    `d_out`, `shared`).
  - 쓰이지 않던 `fit()`과 `fit_two_stage` 안의 죽은 `residuals`, 1회용 `_run_residuals`, 쓰지 않는 `json`·`os` import를 지웠다.
    `fit_two_stage`는 잔차 함수 하나와 부분 적합 함수 하나로 정리했다.
  - 외부(`sim/scratch/`, `adrs/`)가 쓰는 이름(`RunSpec`, `predict*`, `_pipe_v2/v3/v31`, `_dp_v2/v3`, `NET_IDX`, `COMPUTE_IDX`,
    `LINK_SUM`, 상수)은 그대로 두었다.
- `sim/fit.py`: docstring에 사용법, `--init` 길이가 모델을 고른다는 것, 기본 시작점, 출력 설명을 넣었다. `load` 등에 docstring.
- `sim/compare_versions.py`: docstring을 변형 표로 다시 쓰고 `VARIANTS`를 한 줄에 하나씩.
- `k8s/make_calib3_configs.py`: 자체 `arg`·`spec_of`를 `stepsim.spec_from_summary`로 대체, 쓰지 않는 import 제거, `event_pred` docstring.

**동작 불변 확인.** 정리 전 `stepsim.py` 사본과 정리 후를 같은 입력으로 비교했다. θ 파일 8개(v2 = `output/sim_v2/theta.json`과
`dae7feb`, `theta_v2_phase`, `theta_v3`, `theta_v3_phase`, `theta.json`(v3.1), `theta_v31_phase`, `theta_v31_deploy`) × 3,625개 spec
(실측 120 run, 배치 구성 파일의 run 130개, N8–N64 train·held-out·seed 1000–1005 topology의 캐시 배치와 무작위 배치, v3.1에는
`p2p_channels` 1·2·3 변형 포함; v2·v3 θ에는 `p2p_channels` 변형을 뺀 2,539개)에서 `predict_breakdown`의 dict 4개 값이
모두 비트 단위로 같았다. `compare_versions.py` 표준 출력과 `sim/loto_versions.json`, 1절 `fit.py` 명령 7개의 θ와 출력,
`make_calib3_configs.py`의 세 파일과 출력도 정리 전과 같다.

## 2. 재현 확인 (문서 명령을 그대로 실행)

정리 전 트리의 복사본에서 실행했고, 정리 후 코드로 1절 명령을 다시 돌려 같은 결과를 확인했다.

| 명령 (문서) | 비교 대상 | 결과 |
|---|---|---|
| `fit.py --init init_v31` (reproduce 1절) | `sim/theta.json` | 차이 0 |
| `fit.py --init init_v3` | `sim/theta_v3.json` | 차이 0 |
| `fit.py --init init_v31 --targets phase` | `sim/theta_v31_phase.json` | 차이 0 |
| `fit.py --init init_v3 --targets phase` | `sim/theta_v3_phase.json` | 차이 0 |
| `fit.py --init init_v2 --targets phase` | `sim/theta_v2_phase.json` | 차이 0 |
| `fit.py --init init_v2` | `output/sim_v2/theta.json`, `git show dae7feb:sim/theta.json` | 둘 다 차이 0 |
| `fit.py` (`--init` 없음) | 문서: "`beta`가 9.1% 다르다" | `theta_v3.json` 대비 beta −9.06% (재현) |
| `compare_versions.py` | `sim/loto_versions.json`(round 6), simulator.md 4절 표 | 차이 0, 표 수치 같음 |
| `sim/scratch/r8_build_dep.py 2.10` (트리 복사본에서) | `sim/theta_v31_deploy.json`, `output/sim_v31_deploy/{theta,reference,baselines}.json` | 넷 다 차이 0 (3코어 23분), v3.1 캐시는 그대로 |
| `sim/scratch/r8_opt_rate.py` | simulator.md 6절 (2.10, bootstrap 1.98–2.27, k 1.5/2/3 → 2.98/3.81/5.16) | 같음 |
| `k8s/make_calib3_configs.py` | `k8s/calib3/{mech,dp,predictions}.json` | 차이 0 |
| `a100_score.py` | simulator.md 4절 holdout 기하평균 1.146 | 같음 ("sim v2" 열이 v3.1 값) |
| `reference.py` (reproduce 2절) | 기존 `adrs/dtfm_placement/reference.json` | sha256 같음 (3코어 18분, 문서의 "약 7분, 24 프로세스"는 다른 기계 값이라 고침) |
| `baselines.py` | 기존 `baselines.json` | sha256 같음 (8분) |
| `evaluator.py` EvoX train / held-out (reproduce 4절) | simulator.md 6절 v3.1 1.192 / 1.176 | 1.1915 / 1.1755, 같음 |
| `evaluator.py` adaevolve train / held-out | 1.230 / 1.304 | 1.2296 / 1.3037, 같음 |
| `evaluator.py` agent_cc train / held-out | 1.191 / 1.188 | **1.210 / 1.240, 재현 안 됨.** `score_ver.py`(기록에 쓴 도구)로도 1.180 / 1.218. 실행 시간 상한을 쓰는 프로그램이라 N32·N64 한두 topology의 결과가 부하에 따라 크게 바뀐다 (N64_s101 82.7 → 62.6 s). vs_ga_sim은 모두 1 미만이라 "ga_sim을 넘는 것은 adaevolve뿐"은 유지되지만, agent_cc와 EvoX의 순서는 정해지지 않는다 |

## 3. 문서 수정

- `simulator.md`: 머리말을 짧게 하고 읽는 순서를 적었다. 1절 앞에 모든 버전 공통 틀(T_iter, T_opt, 파라미터 수, T_dp)을 두고 v2를
  별도 절로 적었다. 2절 제목을 짧게 해 링크가 깨지지 않게 했다. "DP 링크에만 0.917"을 실제 `dp_bw_eff`(0.904 / 0.908 / 0.940)로
  고쳤다. 지운 죽은 코드 언급을 뺐다. MILP를 "v2 전용"으로 명시하고 v3.1 θ로 돌리면 무엇이 나오는지 적었다. 7절(버전)과 새 8절(버전
  전환: θ 파일 표, 백업 캐시, `score_ver.py`)로 나눴다. agent_cc v3.1 점수의 부하 민감도를 적었다.
- `reproduce.md`: 1절에 v2 rank0, 배포 변형(`r8_opt_rate.py`, `r8_build_dep.py`), calib3 생성 명령 추가. v2 θ의 출처를 커밋된
  `dae7feb`로, `--init` 없음 설명을 실측(beta −9.1%)으로. 2절 시간과 결정성. 4·5절의 "현재(v2)"를 v3.1로, 기대값을 simulator.md
  6절로. 7절 결과 파일이 v2 θ 시절 것임을 명시. 0절 agent_cc 흔들림 폭.
- `overview.md`: G2 행을 정리하고 요약 worklog로 연결, G3·점수 표 머리·해석 3·4번의 "현재 v2"·"agent_cc 최고"를 버전별로 구분.
- `handoff.md`: 최고 policy가 v1·v2 기준임을 표시, v2 θ 출처, held-out 보정 포함은 v2 이후 모든 θ, 캐시 시간, agent_cc 흔들림.
- `milp-exact-optimum.md`: v2 전용 주의를 v3.1 기준으로 다시 쓰고 v2 θ로 실행하는 방법을 적었다.
- `policies.md`: 2절에 v3.1 점수 메모(simulator.md 링크), 깨진 링크(`#6-버전`) 수정, "현재 최고"를 "v1·v2 기준 최고"로.
- `sim/v3_log.md`: 맨 위에 Status (현재 기본값, 남은 문제 6개와 판정할 데이터).
- `.gitignore` 주석: `sim/theta.json`이 v2라는 오래된 설명 수정.
- 문서에 있지만 돌리지 않은 것: `generalization.py`, `exact_gap.py`, `exact_milp.py`, `model_sensitivity.py`, `headroom.py`
  (분석 명령, 결과 파일이 v2 θ 시절 것), LLM 탐색, A100.
