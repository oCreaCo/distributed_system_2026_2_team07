# 프로젝트 발표 자료

- 웹 슬라이드: https://claude.ai/artifact/UUZ1LAh4nrDrSPXGCMgKDV (private, 공유는 페이지의 Share 메뉴에서). PPTX·PDF로 내보낼 수 있다.
- 이 폴더는 그 슬라이드의 원본이다: `project/deck.json`(순서·섹션·글꼴), `project/deck.css`(공통 스타일), `project/slides/<id>.html`(슬라이드 18장, 발표자 노트는 각 파일의 `<aside>`).
- 주 방법은 AdaEvolve로 표기한다. 근거는 [2026-12-05 worklog](../worklog/2026-12-05_0200_presentation.md).

## 영어 덱 (pptx 생성 스크립트)

- `en_v2/`: simulator v2 기준 덱. `node build.js <out.pptx>`.
- `en_v3/`: simulator v3.2 기준 덱. `node build.js <out.pptx> [adaevolve|anneal]`로 두 버전을 만든다.
  두 버전은 Search 절만 다르고, "ours"가 AdaEvolve 프로그램인지 simulator 위의 annealing인지가 다르다.
  숫자는 모두 `en_v3/data.json`에 있고 출처는 그 파일의 `_source`, `_source_r2`에 적혀 있다.
- 변경 기록: [12-06 worklog](../worklog/2026-12-06_0330_presentation-v3.md), [12-10 worklog](../worklog/2026-12-10_1700_presentation-v3-results.md).
