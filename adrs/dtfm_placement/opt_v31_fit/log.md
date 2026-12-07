# opt_v31_fit: 시뮬레이터 상수를 cost_fn으로 실행 중에 적합하는 opt_v31

Worktree `team07_wt/optv3`, 2026-12-05 19:20부터. LLM / OpenRouter는 쓰지 않았다. opt_v31(`../opt_v31/`)은 바꾸지 않았다.

**문제.** opt_v31의 surrogate는 `docs/simulator.md`의 보정 상수(F_LAYER, B_LAYER, F_EMB, B_EMB, OPT_PER_GPARAM, BETA,
TCP_WINDOW, DP_BW_EFF, SOCK_BUF, NCCL_READ_AHEAD, FILL_K, EMB_PARAMS, HEAD_PARAMS)를 그대로 쓴다. 채점기의 정보가 새는
것이다. 여기서는 그 상수를 모두 없애고, 같은 2,000회 / 30초 안에서 cost_fn 측정값에 적합한다.

**요약.** 최종 `best_program.py`: 구조만 남긴 surrogate(14개 파라미터) → 다양한 배치 240회 측정 → 적합 →
screening 6회 → 최선 주변 무작위 move 60회 측정 + 재적합 → screening 6회 → refinement 3회 → cost_fn 국소 탐색
(250회마다 재적합). 적합은 log 시간 최소제곱(무작위 시작 300개 → successive halving LM → grid scan 교대).

| 공식 채점 (같은 세션, 같은 기계 부하) | opt_v31_fit | opt_v31 (상수 유출) |
|---|---|---|
| v3.1 train combined / vs_ga_sim | 1.2558 / 1.0284 | 1.2591 / 1.0311 |
| v3.1 held-out | 1.3257 / 1.0479 | 1.3261 / 1.0482 |
| v3.2 train (optv32 worktree) | 1.2615 / 1.0299 | 1.2659 / 1.0335 |
| v3.2 held-out | 1.3344 / 1.0345 | 1.3347 / 1.0347 |
| failures / mean time / max time | 0 / 12.1–13.7 s / 19.4 s | 0 / 11.4–13.6 s / 16.5 s |

차이는 거의 한 topology씩에서 난다: v3.1 train N64_s0 +2.2%, v3.2 train N64_s2 +4.4% (나머지는 ±0.6% 이내).
opt_v31의 v3.1 train은 이전 기록 1.2568과 이번 1.2591로 실행마다 ~0.2% 흔들린다.

## 무엇을 넣었고 무엇을 뺐나

- **남긴 것 (구조).** v3.1 모델의 식: T = 2·(max F + max B) + overlap(opt, max Y, β), phase = 63·P + Σc + k·Σd,
  P의 cycle 항들, 버퍼 regime(A > channels·buf), 공유 큐 판정, DP reduce/broadcast chain, link rate
  min(eff·B, W/RTT). NCCL channel 규칙(pp ≤ 4: 2, 그 외 1)도 구조로 보았다.
- **prompt / 공개 정보.** 24 layer, hidden 2048 → layer당 12h²+13h = 50,358,272 (공개 GPT-3 XL), activation 8 MiB
  (2048 token × 2048 × fp16), iteration당 128 micro-batch (구조상 GA 2 × 64), fp16 gradient 2 byte/param, TCP window ~10 MB.
- **적합하는 14개.** c_fwd, c_fwd_end, c_bwd, c_bwd_end (stage 단위 계산: 이 topology의 pp에서 중간 stage와 끝 stage 두 값만
  있으므로 layer 단위가 아니라 stage 단위로 적합), buf (channel당 소켓 버퍼), read_ahead, fill_k, pipe_eff, opt (optimizer
  step 초 단위; opt_per_gparam × params 대신), beta, window, dp_eff, emb, head.
- **초기값·범위의 근거** (docstring에 같은 내용): 계산 = 2·params·tokens를 100 TFLOP/s(A100 fp16 peak의 1/3)로 →
  layer당 ~2 ms, ÷20..×20; backward = 2×forward; 끝 stage 추가분 = 공개 vocab 50257×2048 LM head ≈ 2 layer;
  buf = 10 MB (prompt의 window), 0.5–20 MiB; read_ahead 0, 0–4 MiB(NCCL 기본 buffer); fill_k 18 (RFC 6928 초기 cwnd
  10 segment에서 8 MB까지 slow start ≈ 9 RTT), 0–60; 효율 1, 0.25–1; opt = 설계 단계 최소 측정값의 1/3, 1/90–1배;
  beta 0.5 ("partly"), 0–1; window 10 MB, 2.5–40 MB; emb = 공개 token+position embedding 1.07e8, head 0 (tied), 0–2.1e8.
  보정값과 같은 값을 고른 것은 없다 (예: fill_k 18 vs 보정 14, buf 10 MB vs 4.5 MiB, c_fwd ~2 ms vs 4.09 ms).
- 프로그램은 저장소 파일을 읽지 않고 evaluator의 FORBIDDEN 정규식에 걸리지 않는다 (`grep`으로 확인).

## 확인 도구 (`scratch/`)

- `common.py`: 상수를 임의로 바꾼 시뮬레이터(`sim/stepsim.py`에 theta와 EMB/HEAD/NF 모듈 상수를 바꿔 넣음),
  프로그램 로더(적합 로그 `_DIAG`, 첫 적합 뒤 내부 closure를 넘기는 `_HOOK`을 source patch로 넣음),
  oracle = opt_v31 모듈의 상수를 실제(교란된) 값으로 바꾼 것.
  교란: mild = 각 상수 × U[0.6, 1.6] (요청된 시험), harsh = × log-uniform[1/3, 3] (regime이 바뀔 수 있음).
  beta, dp_bw_eff는 1 이하로 자른다 (비율이므로).
- `check_model.py`: 실제 상수를 넣은 프로그램 surrogate vs 시뮬레이터 (무작위 배치 100개, 최대 상대오차 2–4e-16,
  v3.1과 교란 draw 모두). 즉 구조는 정확하고, 남는 것은 적합 문제뿐이다.
- `fit_lab.py`: 프로그램의 `fit()`을 다른 예산 / 시작점으로 다시 돌린다. `prof_fit.py`: 적합 profile.
- `compare.py`: fit / orig(opt_v31 그대로) / oracle(opt_v31 + 실제 교란 상수)을 같은 교란 시뮬레이터에서 실행
  (공식 runner와 같은 30초 alarm·예산 검사). 비율 = sim(program) / 세 프로그램 중 최선. `summarize.py`, `analyze_fits.py`.
- 개발은 dev seed 7000–7005 (N32/N64), 최종 시험은 처음 쓰는 7100–7107 (N16/N32/N64). 공식 train/held-out seed는
  마지막 채점에만 썼다.

## 시도 목록

비율은 세 프로그램 중 최선 대비 geomean, dev 7000–7005, 9 worker 병렬.

| # | 시도 | 결과 | 판단 |
|---|---|---|---|
| 1 | 설계 240회(행/열 chunk, chunk + 무작위 swap, 무작위 순열) → LM(수치 Jacobian, log 시간) 1회, 이후 opt_v31 탐색 그대로 | surrogate 정확(2e-16); N32 7001은 상수를 거의 정확히 복원. N64 7002는 opt/β basin에 갇힘(rms 1%) | 구조 OK, 적합이 문제 |
| 2 | 단일 파라미터 grid scan + LM 교대, phase_time의 `max()` 제거 | 갇힌 경우 일부 해결; 첫 적합이 3초 CPU 상한에 걸림 | 유지 |
| 3 | regime을 pp가 아니라 적합된 buf로 결정 (A > channels·buf) | 교란이 regime을 바꾸는 경우를 표현 가능 | 유지 (구조에 맞음) |
| 4 | r1: mild draw 0,1 + 교란 없음 (36 case) | fit 1.0011, orig 1.0008, oracle 1.0002 | 이 시험은 orig와 oracle 차이가 0.06%뿐이라 판별력이 낮다 → harsh 추가 |
| 5 | 무작위 시작 200개를 loss로 고르고 상위 6개에서 LM, bound에 걸린 파라미터 고정(projected LM), 정확 적합(rms 1e-5)이면 중단 | 대부분 1초 안에 rms 0 | 유지 |
| 6 | r2 (108 case: 교란 없음 / mild 4 / harsh 4) | harsh N32/N64: fit 1.0042/1.0058, orig 1.0099/1.0146, oracle 1.0019/1.0010; mild: fit 1.0046/1.0068, orig 1.0035/1.0041 | 실패 유형 2가지: (a) 적합이 rms 4–8%에 갇히고 warm-start refit이 못 빠져나옴, (b) rms 0인데 SA basin을 놓침(oracle도 같이 놓침) |
| 7 | successive halving(상위 12 시작점, 3회 → 반 → 2배), refit이 rms > 1%면 무작위 시작 100개도 | r3: harsh N32 1.0008, N64 1.0073 (N64 7000 d100에서 1.15) | 1.15 원인: 첫 적합이 나빠서 screening 12회가 전부 틀린 모델 위에서 돌았다 |
| 8 | screening 중간에 refit (앞 6회는 첫 적합, 뒤 6회는 refit 모델) | r4: harsh 1.0032/1.0045, 최악 1.054 | 유지 |
| 9 | (opt, β, window, dp_eff) 4차원 grid scan (DP link의 두 한계가 뒤바뀐 basin: window ×3.8, dp_eff 하한) | 갇혔던 5개 중 4개가 rms ~0; r5: harsh 1.0012/1.0047, mild 1.0015/1.0076, 교란 없음 1.0022/1.0010 | 최종 |

dev 결과에서 1%가 넘는 손실의 절반 정도는 rms 0인 적합에서 나왔고, 그중 N64 7005 d1/d2(5%)는 oracle도 똑같이 놓친다
(SA basin; orig는 우연히 다른 basin). 같은 상수를 가진 orig와 oracle이 교란 없는 경우에 0.1% 다른 것도 같은 잡음이다.

## 최종 교란 시험 (처음 쓰는 seed 7100–7107, N16/N32/N64, 216 case, 9 worker 병렬)

비율 = sim / (fit, orig, oracle 중 최선), geomean (괄호: 최댓값).

| 교란 | N | fit | orig (opt_v31 그대로) | oracle (opt_v31 + 실제 상수) |
|---|---|---|---|---|
| 없음 (v3.1) | 16 / 32 / 64 | 1.0000 / 1.0062 / 1.0050 | 1.0000 / 1.0011 / 1.0104 | 1.0000 / 1.0003 / 1.0015 |
| mild ×U[0.6,1.6] | 16 / 32 / 64 | 1.0000 / 1.0049 (1.126) / 1.0052 | 1.0007 / 1.0028 / 1.0034 | 1.0013 / 1.0024 / 1.0059 |
| harsh ×[1/3,3] | 16 / 32 / 64 | 1.0000 / 1.0015 / 1.0066 | 1.0256 (1.147) / 1.0168 (1.082) / 1.0092 | 1.0000 / 1.0015 / 1.0023 |
| 합계 | | 없음 1.0037, mild 1.0034, harsh 1.0027 | 1.0038, 1.0023, 1.0172 | 1.0006, 1.0032, 1.0013 |

- 해석. 교란 없음에서 orig와 oracle은 상수가 같은데(반올림만 다름) 0.3% 차이가 난다. 이것이 잡음 수준이다.
  mild 교란은 opt_v31을 거의 해치지 않는다 (orig 1.0023 ≈ oracle 1.0032): 상수가 ±60% 틀려도 surrogate의 순위가
  크게 바뀌지 않고 cost_fn 국소 탐색이 고친다. 그래서 mild 시험으로는 "적합이 실제로 적응하는가"를 판별할 수 없고,
  fit(1.0034)은 oracle과 같은 수준이다. harsh 교란(regime이 바뀔 수 있음)에서는 orig가 1.7% 잃고 (N16 최대 14.7%),
  fit은 0.27%로 oracle(0.13%)에 가깝다. 이것이 적합이 지식 없이 적응한다는 증거다.
- fit의 큰 손실(>2%) 10개 중 7개는 마지막 적합 rms가 0.3% 이하였다: 모델이 아니라 annealing 꼬리다. 예: N32 7102 d1 1.126은
  부하 없이 다시 돌리면 fit과 oracle 모두 같은 최적값(42.944)을 찾는다. oracle도 N64 7105 d0에서 1.068을 낸다.
  남은 3개(N64 7104 d-1, 7105 d0, 7107 d101)는 마지막 적합 rms 0.4–1.6%였다 (7105 d0은 oracle도 같은 1.068).
- v3.2 시뮬레이터 (구조 불일치; dev 7100–7107, 교란 없음): fit / orig = N16 1.0000 / 1.0000, N32 1.0011 / 1.0022,
  N64 1.0063 / 1.0028.

## 적합된 상수 vs 실제 상수 (최종 시험, 마지막 적합, |log(fit/true)| 중앙값과 10% 안 비율)

- 적합 rms(log 시간): 첫 적합 중앙값 1.3e-4 (66%가 0.1% 미만, 최대 12%), 마지막 적합 중앙값 0 (86%가 0.1% 미만,
  98%가 1% 미만, 최대 5.9%). 실제 상수를 넣으면 rms는 정확히 0이다 (구조가 정확하므로).
- 잘 식별되는 것: fill_k (중앙값 오차 0.000, 97%가 10% 안), buf 0.000 (82%), pipe_eff (84%), dp_eff (76%), emb (85%),
  head (78%), read_ahead 0.002 (67%), c_fwd 0.012 (56%), c_bwd 0.079 (52%).
- 식별되지 않는 것: opt (중앙값 ×2.3 차이, 7%), beta (×4.5, 4%), window (×1.6, 31%), c_fwd_end / c_bwd_end (대부분 0으로
  적합). 이유: 측정한 배치에서 gradient sync가 늘 optimizer보다 길면 T = Y + β·opt이므로 opt와 β는 곱으로만 보이고,
  window는 dp_eff와 opt/β 조합으로 보상된다. 끝 stage 계산은 파이프라인 주기를 결정하지 않으면 Σc 상수항으로만 들어간다.
  순위에는 영향이 없다 (rms가 0이므로 측정된 모든 배치의 순위가 같다).

## 남은 문제와 판단이 필요한 점

- **규칙 판단이 필요한 것.** (1) GA 2 × 64 micro-batch 분할: prompt는 128만 말한다. 구조의 일부로 넣었다
  (63·P 대신 127·P로 써도 fill/계산 항이 흡수하지만 정확한 구조는 아니다). (2) NCCL channel 규칙 (pp ≤ 4: 2, 그 외 1)과
  공유 netem 큐 판정(같은 (지연, 대역폭) 쌍)은 문서의 구조로 보고 남겼다. (3) 초기 계산 추정에 쓴 100 TFLOP/s와
  공개 vocab 50257은 초기값에만 쓴다. (4) 활성값을 8 MiB(2048×2048×fp16)로 썼다; prompt는 "8 MB".
  (5) mild/harsh 교란에서 beta, dp_eff를 1 이하로 잘랐다 (비율).
- **적합 실패.** 첫 적합이 basin에 갇히는 경우가 아직 있다 (최종 시험 첫 적합 rms 최대 12%). 중간 재적합으로
  screening 절반만 망치게 했지만, 그 경우 N64에서 1–4% 손실이 남는다.
- **시간.** fit은 적합에 3–5초를 써서 annealing이 opt_v31보다 ~2초 짧다 (SA_CPU 11 vs 13). 평균 시간은 1–2초 길다.
- **v3.2.** 구조가 v3.2와 다르다 (inflight/wire_eff). pipe_eff가 wire_eff 일부를 흡수하지만 rms가 0이 되지 않는다.
  공식 v3.2 train에서 N64_s2가 4.4% 나빴다; dev에서는 N64 1.0063 vs 1.0028.
- **해보지 않은 것.** 순위 기반 loss(측정 쌍의 순서), 정보량이 큰 배치를 고르는 능동 설계, N32에서 남는 예산
  (~1300회)과 시간을 다시 annealing에 쓰기.
