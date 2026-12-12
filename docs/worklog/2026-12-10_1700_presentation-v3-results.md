# 2026-12-10 17:00 v3 deck: simulator design, richer results, annealing variant

Request (v3 deck only): explain the simulator design and its difference from DT-FM's cost model in 2–3 slides; analyse
the results in more detail as DT-FM original vs DT-FM GA + simulator vs ours, every metric a speedup over the
original; show measured and simulator-based results on separate, clearly labeled slides and say that 8 GPUs make the
best placement easy to reach; then a second deck with the same flow whose method is annealing, stressing only that
the simulator makes a long search affordable.

Decisions by the user (asked before starting): "ours" in the main deck is the AdaEvolve program found with DeepSeek
and the prompt that explains the simulator (`team07_wt/simv3/.../output/v32_deepseek_struct_100`); the annealing deck
uses the opt algorithm with its fitted formula replaced by direct simulator calls.

## Files
- `docs/presentation/en_v3/build.js`: one generator, two variants. `node build.js <out.pptx> [adaevolve|anneal]`.
  The variants share every slide except the Search section and differ in which method is "ours".
- `docs/presentation/en_v3/data.json`: new key `r2` (every new number) and `_source_r2` (where each comes from).
  The older keys are kept; slides 1–8, the validation slide and the slow-hops slide still read them.
- `docs/presentation/en_v3/team07_placement_v3_en.pptx` (29 slides, AdaEvolve) and
  `team07_placement_v3_anneal_en.pptx` (annealing). Validator passes on both.
- Artifacts: AdaEvolve deck https://claude.ai/artifact/NVMicp7KQx9sFhfrmiovzW (republished, all 30 slide images);
  annealing deck https://claude.ai/artifact/S8FnTEBiYQaTbAorzHphck (new, 29 slide images). Both private.
- Scratch (session scratchpad `deck4/`): `assemble.py` (builds `r2`), `gap2.py`, `extra.py`, `render.sh`, `mkart.py`.

## New structure (AdaEvolve deck)
1–8 unchanged except the numbers on slide 2. Then:
- Model (9–12): simulator design 1/2 (micro-batch timeline: period, fill, the TCP in-flight cap), design 2/2 (one
  iteration, gradient-sync chain, what is fitted), cost model vs simulator table, validation (unchanged).
- Search (13–17): method, 12 search networks, search curve and cost, what the program does, what mattered
  (prompt / LLM / budget / strategy on 86 networks).
- Results, simulator (18–22), each slide tagged "SIMULATOR SCORES": 86 unseen networks by size, per-network
  histogram, by PP × DP shape, 20 more networks against the best known, time to produce a placement.
- Results, real GPUs (23–28), each tagged "MEASURED ON A100 GPUS": headline with the 8-GPU caveat, per network,
  predicted vs measured (124 runs), first vs final simulator, one network drawn, slow hops (unchanged).
- Summary, end.

## Numbers (speedup over DT-FM original; GA + sim = DT-FM's GA scored by our simulator, 2,000 calls)

| | GA + sim | AdaEvolve | annealing |
|---|---|---|---|
| Simulator, 86 unseen networks | 1.215 | 1.273 | 1.295 |
| – 8–24 / 32–64 / 72–128 GPUs | 1.209 / 1.218 / 1.218 | 1.231 / 1.253 / 1.367 | 1.241 / 1.285 / 1.385 |
| Simulator, 20 more networks, N16 / 32 / 64 / 128 | 1.066 / 1.302 / 1.261 / 1.185 | 1.067 / 1.325 / 1.327 / 1.214 | 1.081 / 1.339 / 1.349 / 1.266 |
| Measured, PP4 × DP2 (10 networks) | 1.172 | 1.176 | 1.177 |
| Measured, PP2 × DP4 (4 networks) | 1.131 | 1.171 | 1.164 |

- Best known on the 20 networks: 1.081 / 1.339 / 1.350 / 1.270. Annealing equals it on 17 of 20 networks.
- Per network (86): AdaEvolve is better than GA + sim on 57, equal on 18, worse on 11 (−2.8% to +36%); no method is
  slower than DT-FM on any network.
- Time per placement at 128 GPUs: DT-FM 1,258 s, GA + sim 551 s, AdaEvolve 6 s, annealing 227 s.
- Measured: at N = 8 there are 40,320 placements. AdaEvolve and annealing return the simulator's best (brute force)
  on 14 of 14 networks, GA + sim on 6 (within 2% on 12). So the measured difference between search methods is within
  the ±1% noise on PP4 × DP2; only PP2 × DP4 shows one (1.131 vs 1.17).
- 124 runs measured on 12-10, none used in the fit: time error 2.1% (max 6.2%) with the final simulator, 13.7%
  (max 28.7%) with the first one. GA on the first simulator: 1.172 / 1.020 measured.
- Search ablation on the 86 networks (one run per setting): first prompt DeepSeek 1.238, EvoX 1.209, GPT-6.2 Sol
  1.242, Sol evolved with 16× calls 1.243; prompt that explains the simulator: Sol 1.273, DeepSeek 1.273 (ours);
  Sol with our annealing idea as a hint 1.294 (shown, not counted as ours).
- AdaEvolve run: 100 edits, best at edit 98, within 0.5% of the final score at edit 23, 3.3 h, $4.36 (difference of the
  OpenRouter cumulative spend before and after the run).

## Annealing deck
- Same slides except the Search section (13–16): the annealing loop, the 12 development networks, quality against the
  number of simulator calls, the schedule. The "what mattered" slide of the AdaEvolve deck has no counterpart.
- Method: opt_v31_fit's algorithm with its fitted formula replaced by simulator calls, same number of evaluations per
  phase (scratch `direct/opt_direct.py`). 1.30 M simulator calls per network on average, 361 s (86 networks).
- 12 search networks 1.264, 12 held-out 1.335 (GA + sim 1.225 / 1.290; DT-FM reference times read from the evaluator's
  feedback text, 2 decimals).
- Calls vs quality on the 86 networks, every phase length multiplied by 1/256, 1/64, 1/16, 1/4, 1:
  4.9 k calls 1.186, 19.5 k 1.202, 78 k 1.249, 312 k 1.291, 1.3 M 1.295. Below about 50 k calls it is worse than the
  GA with 2,000 calls (1.215); the slide shows this.
- "6 min vs ~20 years": one A100 measurement takes about 8 min (9 runs per 75-minute batch), times 1.3 M.
- The best-known slide says that annealing is itself the best known on 17 of 20 networks, so "0.3% off" is not an
  independent check.
- Time per placement: 324 / 401 / 456 / 227 s at 16 / 32 / 64 / 128 GPUs, slower than DT-FM's GA up to 64 GPUs.

## Checks and caveats
- The cost-model row "one transfer per stage pair; slowest link, summed over stages" and "every GPU pair inside a
  stage; slowest GPU" were read from `DT-FM/scheduler/heuristic_evolutionary_solver/scheduler.py`
  (`compute_pipeline_parallel_cost`, `compute_data_parallel_cost`).
- The simulator slides simplify the model in `docs/simulator.md` (simv3): the period is described as "the slowest of
  compute, link transfer, and a stage's compute plus the round trips of both its links"; the two regimes (message
  larger than the buffer or not) and the shared-queue term are left out.
- Scores in data.json keep 4 decimals so that 2- and 3-decimal labels in text and in chart labels round the same way.
- The scatter slide draws its diagonal as a separate line placed from the chart's plot-area layout; if the chart is
  resized in PowerPoint the line has to be moved with it.
- "Slowest of 86: never slower than DT-FM" holds for all three methods (minimum 1.001).
- One measured run is flagged incomplete (`adrs_N8_2x4_s100_p_solb32k`); it is not used in the deck.
- The v2 deck is unchanged: the request was for the v3 deck.

## Slide 3: PP and DP groups outlined (all three decks)
- Request: mark the pipeline and data-parallel groups with borders, as in the project slides.
- Each replica (one pipeline, the PP group) is a tinted band with a blue border; each stage (one DP group) is a dashed
  orange outline around its column. The legend names both. Same code in `en_v2/build.js` and `en_v3/build.js`.
- The three pptx were rebuilt (validator passes) and slide 3 was republished in the v2, v3 and annealing artifacts.

## Later edits on 12-10 (user review)
- Source tags ("SIMULATOR SCORES", "MEASURED ON A100 GPUS") moved up so they no longer touch the title (v3 decks).
- Greedy bar removed from the search-networks chart in all three decks (it wins on 7 and loses on 5 of the 12 networks;
  its 1.032 mostly comes from two 8-GPU networks, so the bar invited a wrong reading).
- AdaEvolve deck, search section: the slide "What mattered" was removed (deck now 29 slides). The deck shows one
  AdaEvolve result only, the final program. Removed: the run with the annealing idea as a hint, EvoX, the GPT-6.2 Sol
  runs, and every run that used the prompt written for the earlier simulator, including its curve on the search-curve
  slide. Reason (user): only the final AdaEvolve version belongs in the deck, and describing the current simulator in
  the prompt is a correction, not a finding to compare against. The removed numbers stay in `data.json`
  (`r2.wide.ablation`, `r2.ours.curve_old`).

## 추가 (12-10 22:00): 슬라이드 3 간격

artifact 코멘트 요청: PP group(파란 띠) 오른쪽 끝이 마지막 DP group 윤곽선과 너무 붙어 있음.

- 변경 (`en_v2/build.js`, `en_v3/build.js` 동일): stage 간격 `dx` 1.55 → 1.5, 시작 위치 `gx` 2.08 → 2.1, DP 윤곽선 여백 ±0.12 → ±0.1, 파란 띠 오른쪽 여백 0.17 → 0.33.
- 결과: 마지막 DP 윤곽선과 띠 오른쪽 끝 사이 0.05 → 0.23 인치.
- pptx 3개 재생성(검증 통과), artifact 3개의 슬라이드 3 이미지 교체.

## 추가 (12-11): 발표 대본, 덱 정리

- 최종 발표는 AdaEvolve 덱(sim v3.2)으로 정해졌다. sim v2 덱과 annealing 덱의 artifact 제목 앞에 `[OUTDATED]`를 붙였다 (삭제하지 않음, 이후 변경도 반영하지 않음).
- 한국어 발표 대본을 슬라이드 노트로 넣었다. 원본은 `docs/presentation/en_v3/notes_ko.json` (슬라이드당 1개, 29개), `build.js`가 AdaEvolve 덱을 만들 때 `addNotes`로 넣는다.
  artifact에는 각 슬라이드의 `<aside>`로 넣었다. 분량은 공백 제외 5,583자로 약 15–16분 (분당 350자 기준).

## 추가 (12-12): 탐색 비용(달러) 제거

요청: 슬라이드에서 LLM에 쓴 금액을 뺀다. 최종 덱(AdaEvolve)만 수정했다.

- 슬라이드 15: 제목 "The search is cheap: ~25 LLM edits, about $4" → "The search converges fast: ~25 LLM edits". 카드 "COST · $4.4 · 3.3 h" → "SEARCH TIME · 3.3 h".
- 슬라이드 28 (Takeaways) 3번: 끝의 ", for about $4" 삭제.
- 대본(`notes_ko.json`) 15, 28번에서 달러 언급 삭제.
- 확인: 덱 검증 통과, PDF 전체 텍스트에 `$` 0건. artifact는 두 장의 그림과 노트를 교체했다.
- `data.json`의 `cost_usd` 값은 기록으로 남겨 두었다 (덱에는 쓰이지 않음).

## 추가 (12-12): 결과 순서를 실측 → simulator로

요청: 결과는 실측(real GPU)을 먼저 보이고, "실측은 GPU 8개라 한계가 있어 simulator로 추가 분석했다"는 흐름으로. 최종 덱(AdaEvolve)만 수정했다.

- `build.js`: "Results: real GPUs" 섹션(6장)을 "Results: simulator" 섹션(5장) 앞으로 옮겼다. 슬라이드 17–22가 실측, 23–27이 simulator. 섹션 안의 순서는 그대로.
- 전환: simulator 첫 장(23) 제목을 "Beyond 8 GPUs: 1.27× faster on 86 unseen networks"로, 머리말을 "RESULTS · BEYOND 8 GPUS · SIMULATOR"로 바꿨다. 한계 설명은 실측 첫 장(17)의 "LIMIT: ONLY 8 GPUS" 카드에 이미 있다.
- 같은 순서로 맞춘 곳: 슬라이드 2의 숫자 카드(실측 1.18×가 첫 번째, 강조), Takeaways 3·4번.
- 대본(`notes_ko.json`)도 같은 순서로 옮기고 2, 17, 23, 28번 문장을 고쳤다.
- 확인: 덱 검증 통과, 29장 노트가 원본과 일치, 바뀐 장을 렌더링해 확인. artifact는 13장(2, 17–28)과 섹션 시작 위치를 교체.
- `build.js`는 annealing 덱과 공유하므로 그 덱을 다시 빌드하면 같은 순서가 된다 (outdated라 다시 빌드하지 않았다).
