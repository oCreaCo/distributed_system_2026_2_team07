# 2026-12-05 09:30 시뮬레이터 v3 8차: optimizer 경합을 뺀 배포 변형과 채점 결론 (기본값 유지)

worktree `simulator-v3`에서 했다. LLM API와 A100은 쓰지 않았고, CPU는 `taskset -c 9-11`(3코어)만 썼다. holdout은 보지 않았다.
후보별 수치는 `sim/v3_log.md` "Round 8"(#69–#72), 스크립트는 `sim/scratch/r8_*.py`에 있다.

## 질문

round 7에서 보정 pod 8개가 한 노드에서 돌았고 CPU offload optimizer가 서로 경합했다는 것을 찾았다 (#68).
θ의 `opt_per_gparam` 13.49 s/Gparam은 경합 상태 값이다. 채점 설정(N8–N64, 지역 분산)은 pod마다 호스트가 따로라고 봐야 자연스럽다.
그러면 optimizer 항이 몇 배 작아진다. 이것이 순위, 점수, 결론을 얼마나 바꾸는지 쟀다.

## 1. 배포 변형의 정의 (#69)

- v3.1 θ에서 `opt_per_gparam`만 pod 하나가 혼자일 때의 속도로 바꾼다. 나머지 θ와 β 겹침 규칙은 같다.
  - 파일은 `sim/theta_v31_deploy.json`이다. `stepsim.py`는 바꾸지 않았고, 기존 θ 파일의 예측도 그대로다.
- 값은 round 7 processor sharing(PS) 적합에서 나온다 (`r8_opt_rate.py`, PP8×DP1 11 run, iteration 55개).
  - rank r의 혼자 일은 w·P_r이고, n개가 동시에 돌면 각각 속도 min(1, k/n)이다. 혼자 속도는 w / min(1, k)다.
  - 자유 적합: w 1.95, k 0.93 → **2.10 s/Gparam**.
  - run bootstrap 200회: 90% 구간 1.98–2.27.
  - k ≤ 1이면 w/k만 정해진다. k를 고정한 적합은 다음과 같다.

    | k | ≤ 1 | 1.5 | 2 | 3 |
    |---|---|---|---|---|
    | 혼자 속도 (s/Gparam) | 2.10 | 2.98 | 3.81 | 5.16 |
    | run 하나 빼기 rms (s) | 0.278 | 0.302 | 0.314 | 0.380 |

  - 그래서 구조적 범위는 2.1–3.8로 본다. 기본값은 이 값의 3.5–6.4배다.
  - round 7의 "혼자 2.9"(c2s323_worst)는 다른 optimizer 하나와 겹쳐 있었다.
- 변형 캐시는 `adrs/dtfm_placement/output/sim_v31_deploy/`에 만들었다 (`r8_build_dep.py 2.10`).
  - `reference.py`·`baselines.py` 코드를 그대로 쓰고 θ와 캐시 경로만 바꿨다.
  - 기본 캐시와 `sim/theta.json`은 해시로 확인했고 바뀌지 않았다.
  - 채점은 `score_ver.py <prog> <split> v31_deploy`로 한다.

## 2. 효과가 작은 이유

- T_opt = max(opt0, T_dp) + β·min(opt0, T_dp)이고, opt0 = 속도 × 가장 큰 stage의 파라미터 수다.
  - opt0는 기본 4.93 s(PP4) / 2.90 s(PP8)이고, 변형 0.77 / 0.45 s다.
- 지역 분산 topology에서는 T_dp가 거의 항상 더 크다 (생성 topology 중앙값 12–34 s, 최소 1.5–2.6 s).
  - 그러면 T_opt = T_dp + β·opt0다. 변형은 모든 배치에서 같은 상수 0.196 s(PP4) / 0.115 s(PP8)만 뺀다.
  - 즉 optimizer가 DP를 가리는 것이 아니라 DP가 optimizer를 가리고 있다.
- 순위가 바뀔 수 있는 배치는 기본 모델에서 DP가 가려진 배치뿐이다 (T_dp < opt0, stage마다 DP 묶음이 한 지역의 빠른 링크).
  - N32·N64 배치 218개: 0개.
  - 생성 topology(seed 1000–4999, 배치 24개씩): N8 6.1%, N16 0.9%, N32 0.9%, N64 0.5%, N128 0.2%.

## 3. 순위 (#70)

| 집합 | τ 평균 / 최소 | top-1 일치 | 기본 모델 선택의 변형 기준 손해 평균 / 최대 |
|---|---|---|---|
| N32·N64 배치 218개 | 1.000 / 1.000 | 12/12 | 0 / 0 |
| 생성 N16 | 0.999 / 0.70 | 3993/4000 | 0.00 / 2.9% |
| 생성 N32, N64 | 1.000 / 1.000 | 4000/4000 | 0 / 0 |
| 생성 N128 | 1.000 / 0.71 | 3999/4000 | 0.00 / 4.6% |
| 생성 N8 | 0.996 / 0.58 | 3954/4000 | 0.02 / 5.4% |
| N8 전수 최적 (seed 1000–1099) | | 95/100 | 0.05 / 2.5% |
| swap 국소 탐색 최적 (N16–N128 각 100개, 2000회) | | 같은 배치 400/400 | 0 |

- 속도 2.9, 3.81, 5.16에서도 소수 둘째 자리까지 같다.
- 두 목적함수로 같은 시작점·같은 난수에서 국소 탐색을 돌리면 400개 모두 같은 경로를 탄다. 모든 수락 판단이 같았다는 뜻이다.

## 4. 바뀌는 배치의 성격

- 뒤집힌 쌍은 모두 DP-local 배치(stage의 replica들이 한 지역)와 pipeline-local 배치(replica 하나가 한 지역) 사이다.
  올라가는 쪽은 항상 기본 모델에서 DP가 가려진 DP-local 배치다.
  - 기본 모델은 DP 동기화 4 s짜리와 1.5 s짜리를 같은 4.93 s로 친다. 변형은 T_dp를 그대로 친다.
- 먼 지역에 걸친 DP는 두 모델 모두에서 이미 T_dp만큼 비싸다. 그래서 "더 비싸진다"는 상대적으로만 맞다.
- N8 최적이 바뀐 5개:
  - 3개는 DP-local 안에서 바뀐다 (T_dp 3.5–5.4 → 3.2–4.5 s, 손해 0.35–1.24%).
  - 2개(seed 1045, 1077)는 종류가 바뀐다.
    - 기본: 지역 안 파이프라인 + 지역 간 DP (T_pipe 17 s + T_dp 26–31 s).
    - 변형: 지역 안 DP + 지역 간 파이프라인 (T_dp 3.5 s + T_pipe 40–44 s).
    - 기본 모델에서 둘은 0.5% 안의 동률이었다. 손해는 0.8 / 2.5%다.

## 5. 프로그램 점수 (#71)

policy agent의 새 프로그램은 `team07_wt/policy/adrs/dtfm_placement/opt_v2/best_program.py`를 읽기 전용으로 복사했다
(`sim/scratch/r8_policy_opt_v2.py`, sha256 e08d6ba2…, 08:25 시점). 이 프로그램은 v2 기준으로 최적화됐다.

| 프로그램 | v3.1 train / held-out (vs ga_sim) | 배포 변형, 다시 탐색 | v3.1 배치를 변형으로 다시 잼 |
|---|---|---|---|
| agent_cc | 1.191 / 1.188 (0.975 / 0.939) | 1.195 / 1.200 (0.977 / 0.948) | 1.193 / 1.188 |
| EvoX | 1.192 / 1.176 (0.976 / 0.929) | 1.194 / 1.176 (0.976 / 0.929) | 1.194 / 1.176 |
| adaevolve | **1.230 / 1.304** (1.007 / 1.031) | **1.230 / 1.304** (1.005 / 1.031) | 1.232 / 1.304 |
| policy opt_v2 | 1.188 / 1.200 (0.973 / 0.949) | 1.187 / 1.190 (0.970 / 0.940) | |

- 같은 배치에서 모델만 바꾼 효과는 +0.000–0.002다. N8_s0 하나만 DP가 가려진 배치라 그 topology의 비가 1.418 → 1.444다.
- 다시 탐색한 값의 차이는 실행 잡음이다.
  - held-out을 같은 모델로 다시 돌리면 agent_cc는 1.188 → 1.196, opt_v2는 1.200 → 1.186이다 (v3.1).
  - 변형에서는 agent_cc 1.200 → 1.188, opt_v2 1.190 → 1.187이다.
  - N32_s102가 61.2 s와 66.6–67.8 s 사이를 오간다.
- 순서는 같다. adaevolve가 1위이고 ga_sim을 넘는 유일한 프로그램이다. agent_cc, EvoX, opt_v2는 잡음 안이다.
- opt_v2는 v2 기준으로 train 1.270 / held-out 1.314였다 (policy log). 그 이득은 v3.1로 넘어오지 않는다.
- 변형 캐시의 paper_ga·random 최선·ga_sim·greedy 배치와 N8 최적 6개는 v3.1 캐시와 모두 같은 배치다.

## 6. 결론과 권고 (#72)

- **기본값(경합 속도 13.49)을 유지한다.** 배포 변형은 예측 전용 옵션으로 둔다.
  - 효과가 잡음 수준이다: 순위는 N8의 거의 동률인 경우에만 바뀌고, 점수와 프로그램 순서는 그대로다.
  - 13.49는 보정 데이터가 실제로 잰 값이다. 2.10은 PP8 11 run의 경합 모델에서 외삽한 값이고, k 가정에 따라 3.8까지 간다.
- 문서에 밝힐 채점 가정 (`docs/simulator.md` 6절 끝):
  - 점수는 testbed처럼 한 호스트 CPU를 여러 pod가 나눠 쓰는 optimizer 시간을 쓴다.
  - 그래서 optimizer가 하한(PP4 4.9 s, PP8 2.9 s)이 되고, 그보다 짧은 DP 동기화는 공짜다.
  - pod마다 호스트가 따로면 iteration이 0.1–0.2 s 짧고(지역 안 DP 배치는 최대 약 2.4 s), N8에서 DP-local 배치가 조금 유리하다.
  - 결론은 바뀌지 않는다.

## 코드와 문서

- 새 파일
  - `sim/theta_v31_deploy.json` (gitignore 대상이라 `git add -f`가 필요하다).
  - `adrs/dtfm_placement/output/sim_v31_deploy/{theta,reference,baselines}.json` (gitignore).
  - `sim/scratch/r8_opt_rate.py`, `r8_dep.py`, `r8_rank.py`, `r8_n8exact.py`, `r8_char.py`, `r8_search_an.py`, `r8_fixed.py`,
    `r8_build_dep.py`, `r8_score_all.sh`, `r8_policy_opt_v2.py`.
  - 결과: `r8_opt_rate.json`, `r8_parts.npz`, `r8_search.json`, `r8_n8exact.json`, `r8_build_dep.log`, `r8_scores/`.
- 수정: `sim/scratch/score_ver.py`(버전 `v31_deploy` 추가; v2·v3·v31 동작은 그대로).
- 문서: `sim/v3_log.md` Round 8, `docs/simulator.md`(머리말, 0절 용어, 2절 표, 5절 optimizer 행, 6절 끝, 7절),
  `docs/handoff.md`, `docs/overview.md`, `docs/README.md`.

## 가정

- pod마다 호스트가 따로라는 배포 가정. 채점 topology에는 호스트 정보가 없다.
- 혼자 속도가 stage 파라미터 수에 비례한다 (PP8 stage 0.15–0.21 Gparam에서 N8·N16 stage 0.37 Gparam으로 외삽).
- rank 0의 "optimizer step"에는 cuda sync와 마지막 barrier가 들어 있다. 혼자 속도에도 그 고정비가 섞여 있다.
- 생성 topology의 배치 집합(무작위 12 + 지역 정렬 12)과 2000회 swap 탐색이 실제 탐색 결과를 대표한다고 봤다.
  채점 topology에서는 실제 프로그램으로 다시 탐색해 확인했다.
