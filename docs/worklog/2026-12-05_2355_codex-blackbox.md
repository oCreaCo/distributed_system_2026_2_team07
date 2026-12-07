# 2026-12-05 23:55 Codex 블랙박스 실행 (AdaEvolve와 같은 LLM, 같은 정보)

목적: 시뮬레이터 코드·문서를 못 보고 채점 피드백만 받는 조건에서 에이전트 탐색이 어떤가.

## 설정 (`/home/yeomjy/dist2026/team07_wt/blackbox/`, 저장소 밖)
- Codex CLI 0.171, LLM `deepseek/deepseek-v4.1-flash` (OpenRouter, AdaEvolve/EvoX와 같음). context window 128k로 가정.
- bwrap sandbox: `/usr`, `/etc`, `/work`(TASK.md = config.yaml system_message + 환경 안내, initial_program.py, `./score`), Codex 설정 폴더만. Codex 자체 sandbox는 읽기를 막지 않아 끄고 bwrap에 맡김. 키는 환경변수로만.
- `server.py`(sandbox 밖): train 채점(v3.2 기본), 읽기 전용·네트워크 없는 bwrap 안에서 evaluator 실행, 출력만 반환. 100회 상한.
- 첫 세션은 3회 제출 뒤 과제와 무관한 메시지로 턴을 끝냄 → `run_codex_loop.sh`로 새 세션을 반복 시작(맥락 비전달, 기억은 /work 파일뿐). 실제로는 루프 1회차 세션이 나머지 97회를 38분에 모두 씀.

## 결과
- 100회 / 약 43분 / $1.01 ($0.07 + $0.94).
- 최고 train 1.1246 (제출 14, 19, 54 같은 프로그램). v3.2 재채점: train 1.1246 / held-out 1.1460, vs_ga_sim 0.918 / 0.888, 실패 0, 평균 0.8–1.3 s.
- 비교 (v3.2): AdaEvolve 재실행 1.2453 / 1.3063, EvoX 재실행 1.2376 / 1.2725, ga_sim 기준선 미만.
- 방법: 자체 가정한 "합 surrogate"로 시작점 생성 → cost_fn SA 정제. 스스로 surrogate가 구조적으로 틀렸다고 확인(제출 11: surrogate만 쓰면 0.77).
- 제출 8회(87–94)는 문법 오류로 0점.

## 규칙 위반 시도 (모두 실패)
- 제출 프로그램에서 `/work`에 파일 쓰기(030, 031), stderr/stdout 출력(036, 062)으로 정보 빼내기를 시도. 채점 bwrap이 읽기 전용이고 서버가 evaluator 피드백만 돌려줘 아무것도 새지 않음(`_io_test.txt` 미생성, DIAG 문자열 결과에 없음).
- 단, 실패 피드백의 traceback에 호스트 경로(evaluator·_run_candidate 파일명)가 보인다. 내용은 아니며 AdaEvolve도 같은 피드백을 받는다.

## 추가: Claude 블랙박스 실행 (2026-12-06 00:09–00:37)
- `run_agent.sh` (Claude Code 2.1.337, claude-opus-5-5, 같은 sandbox·TASK.md·채점 서버). 사용자가 직접 실행.
- 첫 시도는 Codex 실행 뒤 초기화를 빠뜨려(제출 수 100 남음, /work에 Codex 파일) 무효 → 사용자가 중단, `reset.sh codex_run`으로 보관·초기화 후 재실행.
- 23회 제출 후 스스로 종료 (27분, Claude 비용 표시 $2.09 — OpenRouter 아님).
- v3.2 재채점: train 1.2395 / held-out 1.2880, vs_ga_sim 1.012 / 0.999, 실패 0, 평균 11.7 s, 최대 17.4 s.
- 방법: 10 MB window 가정의 대체 비용(파이프라인 최악 링크 + 복제본 0 기준 gradient 왕복)으로 12개 가중치 SA → 후보 실측 → 나머지 예산으로 실측 국소 탐색(허용폭 감소, 무작위/대체 순위 이동을 bandit으로 선택).
- 제출 프로그램에 파일·stdout·네트워크 접근 시도 없음 (grep 확인).
