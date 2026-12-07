# 2026-12-05 21:30 영문 발표자료: 처음 보는 청중용으로 개편

요청: 표지의 부제("Reproducing DT-FM · a measured simulator · …") 대신 제목만, 내부 보고가 아니라 프로젝트 결과를 처음 보는 사람에게 발표하는 형태로.

`docs/presentation/en_v2/build.js` 수정 (숫자·그림·슬라이드 수 20장은 그대로, v2 기준 유지):
- 표지: "Where Should Each GPU Go? / Faster Training Across Regions", 부제 없음.
- 2장: 목차 표 → "Results at a glance" (1.16× 실측, 최적 대비 ≤ 6%, 순서 89%)와 한 줄 방법 요약.
- C1–C4 기여 번호를 없애고 Measure → Model → Search → Verify 4단계로 섹션·eyebrow 이름을 바꿨다.
- 내부 용어 제거: topology ID(N8_s1), "start program", "held-out", "leave-one-topology-out", "SEARCH SKILL" 등 → 일반 표현.
- 제목을 결론 문장형으로 (예: "Evolved programs beat DT-FM's search on equal terms", "What real GPUs taught us: slow hops add up").
- 요약: C1–C4 표 → 번호 붙은 결론 4개.
- 렌더 확인: LibreOffice → PDF → 이미지, 제목 줄바꿈 3곳과 4단계 카드 넘침을 고침. validate.py 통과.
- artifact(https://claude.ai/artifact/XNB4U7jfYqQN5e2ZZdmnKm) 20장 이미지 교체, 제목 변경.
