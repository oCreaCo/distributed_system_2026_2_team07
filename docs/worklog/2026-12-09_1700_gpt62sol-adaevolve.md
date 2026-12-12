# AdaEvolve with GPT-6.2 Sol (2026-12-09)

## 목표
탐색에 쓰는 LLM을 `deepseek/deepseek-v4.1-flash`에서 `openai/gpt-6.2-sol`로 바꿨을 때의 비용과 결과를 한 번 잰다.
비교 대상은 모델만 다른 12-05 실행(`output/v32_adaevolve_100`)이다.

## 수행
- 설정: `adrs/dtfm_placement/config_gpt62sol.yaml` (`config.yaml`에서 모델 이름만 바꿈). effort는 지정하지 않았고
  OpenRouter 목록의 기본값은 medium이다. simulator v3.2, 기본 train 12개, 출발 프로그램 동일.
- 시험 5회: `OUT_NAME=pilot_gpt62sol_5 repro/run_skydiscover.sh adaevolve 5 <config>` → 338 s, $0.265.
- 본 실행: `OUT_NAME=v32_adaevolve_gpt62sol_100 repro/run_skydiscover.sh adaevolve 100 adrs/dtfm_placement/config_gpt62sol.yaml`
  → 7201 s, $17.59 (누적 $54.80 / 한도 $150). 요청 113회 모두 200. 입력 약 6.3M 토큰(로그 글자 수 ÷ 3.5).
- 채점: `evaluator.py <best> heldout`, 넓힌 held-out 86개는 `output/wide_heldout/score_one.py sol_100 <best> 6`
  (결과 `scores_plus.json`).

## 결과
| | train 12 | held-out 12 | 넓힌 held-out 86 | seen 52 | unseen 34 | N ≤ 24 | N32–64 | N ≥ 72 |
|---|---|---|---|---|---|---|---|---|
| GPT-6.2 Sol 100회 | 1.2514 | 1.3088 | 1.242 | 1.258 | 1.219 | 1.219 | 1.240 | 1.277 |
| 12-05 DeepSeek 100회 | 1.2453 | 1.3063 | 1.238 | 1.248 | 1.224 | 1.212 | 1.226 | 1.294 |
| 11-14 DeepSeek 100회 | – | – | 1.253 | 1.273 | 1.223 | 1.209 | 1.243 | 1.333 |
| opt_v31_fit | – | – | 1.293 | 1.307 | 1.273 | 1.240 | 1.286 | 1.380 |

넓힌 held-out의 짝 비교 (bootstrap 95% 구간, 승 / 패):
- Sol vs 12-05: +0.3% [−0.8, +1.3], 40 / 30
- Sol vs 11-14: −0.9% [−2.1, +0.2], 28 / 38
- Sol vs opt_v31_fit: −4.0% [−5.2, −2.8], 0 / 67

- best-so-far: 5회 1.2473, 35회 1.2495, 55회 1.2498, 75회 이후 1.2514 (최고 프로그램은 56회차).
- 최고 프로그램은 1,520줄 / 65.7 KB (12-05는 31 KB).

## 판단
- 한 번의 실행에서 Sol 프로그램은 12-05 DeepSeek 프로그램과 구분되지 않는다(구간이 0을 포함). 비용은 3배($17.59 vs $5.85).
- 5회 만에 12-05의 최종 train 점수를 넘었으므로 초반 수렴은 빠르다. 이후 95회 동안 +0.004만 올랐다.
- 설정당 1회라 모델 차이라고 결론 낼 수 없다.
