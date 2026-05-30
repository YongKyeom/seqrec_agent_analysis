# `data/`

MovieLens 100K 원본, 학습용 상호작용 로그, 분석용 가공 산출물, TMDb 메타데이터 캐시를 둔다.

## 출처

- 평점·영화 데이터: GroupLens Research, MovieLens 100K — https://grouplens.org/datasets/movielens/
  (Harper & Konstan, 2015, https://doi.org/10.1145/2827872)
- 영화 메타데이터: TMDb(The Movie Database) API — https://developer.themoviedb.org/

## 구성

| 경로 | 내용 |
| --- | --- |
| `raw/ml-100k/u.data` | 원본 평점 로그 10만 건. 탭 구분 `user · item · rating · timestamp` |
| `raw/ml-100k/u.item` | 원본 영화 정보. 파이프 구분 제목·개봉연도·장르 (Latin-1 인코딩) |
| `ml-100k.txt` | 학습용 상호작용 로그. 공백 구분 `user · item · timestamp` |
| `metadata/ml-100k/movies_base.csv` | `u.item`을 정리한 영화 기본 정보 |
| `processed/ml-100k/metadata_coverage.json` | TMDb 보강 커버리지 요약 |
| `processed/ml-100k/title_search_index.json` | 제목 검색 색인 |
| `cache/metadata/tmdb/*.json` | TMDb API 응답 캐시 |

## 비고

- 원본 평점·영화 정보는 GroupLens 배포본을 그대로 둔다.
- `cache/`는 TMDb API 응답을 저장해, 같은 영화를 다시 요청하지 않고 화면·해석에 재사용한다.
- 메타데이터는 사례 해석과 화면 표시에만 쓴다. SASRec 학습 입력에는 넣지 않는다.
