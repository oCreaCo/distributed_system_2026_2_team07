# 2026-12-08 00:10 simulator-v3 / policy-simv3 / policy-simv32를 한 브랜치로

요청: 같은 커밋(102a4e7)을 가리키던 세 브랜치를 하나로 합친다. 작업 폴더는 그대로 둔다. 시뮬레이터별 캐시를 여러 개 두고
실행할 때 고를 수 있게 한다.

## 한 일
- `simulator-v3`에 세 폴더의 미커밋 변경을 차례로 커밋했다 (`team07_wt/simv3`에서 작업).
  1. `simv3`: 기본 시뮬레이터를 v3.2로 (`sim/theta.json`), 이전 기본값은 `sim/theta_v31.json`.
  2. `optv3`: opt_v31, opt_v31_fit, v3.1 탐색 3개의 best program, `run_skydiscover.sh`의 OUT_NAME / INIT.
  3. `optv32`: 다양화 topology 세트, CHECKPOINT 이어 돌리기, v3.2 탐색의 best program, `output/wide_heldout/`.
  4. 시뮬레이터 선택 `DTFM_SIM` (아래).
- 겹친 파일: `sim/theta.json`은 simv3와 optv32가 같았다. `run_skydiscover.sh`는 optv32가 optv3의 변경을 포함한다.
  `opt_v31_fit/`은 optv3 쪽이 log.md와 scratch/를 더 갖고 있어 그쪽을 썼다. `docs/overview.md`는 G2 줄(simv3)과
  G3 줄(optv3)이 서로 다른 줄이라 둘 다 반영했다.
- `output/wide_heldout/topos.py`의 절대 경로를 파일 위치 기준으로 바꿨다.
- `optv3`, `optv32` 폴더는 파일을 건드리지 않고 HEAD만 detach했고, `policy-simv3`, `policy-simv32` 브랜치를 지웠다.

## DTFM_SIM
- `reference.py`: `DTFM_SIM=<이름>`이면 `sim/theta_<이름>.json`과 `cache/<이름>/reference.json`, 없으면 기존 경로.
  `baselines.py`는 같은 폴더의 `baselines.json`. `.gitignore`에 `adrs/dtfm_placement/cache/` 추가.
- 로컬 캐시: 기본값은 optv32의 58개(기존 24개와 값이 같음을 확인), `cache/v31/`은 optv3의 24개를 복사했다.
- 확인 (simv3 폴더에서):
  - 기본값, 12-05 AdaEvolve: 1.2453 / 1.3063 (기록과 같음). 다양화 세트, 200 iteration 프로그램 train 1.3086 (같음).
  - `DTFM_SIM=v31`, v31_adaevolve_100: 1.2034. optv3 폴더에서 같은 프로그램 1.2034 (같음).
  - `DTFM_SIM=v31`, opt_v31_fit: 1.2535 / 1.3233. 기록은 1.2558 / 1.3257. 같은 시각 optv3 폴더에서도 1.2539가 나왔다.
    이 프로그램은 시간 상한 안에서 탐색하므로 기계 부하에 따라 0.2% 정도 달라진다 (다른 작업이 코어 절반 사용 중).

## 남은 것
- 실행 결과물(checkpoint, 로그)은 git 밖이고 각 폴더의 `output/`에 그대로 있다.
- `a100_score.py`와 `sim/` 분석 스크립트는 `DTFM_SIM`을 따르지 않는다 (자체 버전 인자).
