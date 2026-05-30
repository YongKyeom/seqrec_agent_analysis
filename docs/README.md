# docs — 설계 문서와 이미지 자산

코드를 읽기 전에 전체 구조와 산출물 위치를 파악하는 진입점이다. 시스템 설계와 단계별
산출물을 두 문서로 나눠 정리하고, README에 쓰는 이미지 자산을 함께 둔다.

## 문서

### [`ARCHITECTURE.md`](ARCHITECTURE.md) — 시스템 구조와 데이터 흐름

- 소스 트리 기준 패키지 경계와 역할
- 데이터 흐름 6단계: 상호작용 데이터 준비 → SASRec 학습·평가 → preset 분석 입력 →
  metadata 파이프라인 → 런타임 서비스(추론·Gateway·Agent) → Streamlit 화면
- 학습과 서비스 계층의 분리, 구현 방향성

### [`ARTIFACTS.md`](ARTIFACTS.md) — 단계별 산출물과 용도

- 학습 산출물: canonical 상호작용 시퀀스, checkpoint·metric, 추론 번들
- preset 분석 입력
- metadata 산출물: 기본·최종 카탈로그, 제목 검색 색인, coverage 요약, TMDb 응답 캐시
- 런타임 로그·trace: 서비스 로그, Agent trace, LangSmith tracing
- 산출물이 없을 때의 fallback 원칙

## 이미지 자산

`assets/readme/`에 README에 쓰는 캡처·도식 이미지를 둔다.

| 파일 | 내용 |
| --- | --- |
| `sasrec_architecture.png` | SASRec self-attention 구조 도식 |
| `attention_demo.png` | 시퀀스 편집 전후 attention 집중 지점 이동 비교 |
| `metadata_demo.png` | 추천 카드에 붙는 포스터·장르·개요 |
| `streamlit_demo.png` | Streamlit 메인 화면 |
