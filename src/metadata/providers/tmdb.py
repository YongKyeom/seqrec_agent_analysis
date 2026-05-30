"""TMDb optional metadata provider.

TMDb search/movie API로 포스터·줄거리·외부 id를 보강한다. 자격 증명이 없으면
MovieLens 기본 메타만 쓰고, 응답은 MovieLens movie id 기준으로 캐시한다.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.metadata.cache.store import load_cache, save_cache
from src.metadata.common import MovieLensMovie, normalize_title, utc_now_iso
from src.utils.logger import get_logger

TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"


class TMDbProvider:
    """TMDb optional provider를 감싼 메타데이터 조회기.

    Args:
        cache_root: TMDb raw 응답 캐시 루트.
        api_key: TMDb API key.
        bearer_token: TMDb bearer token.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        logger를 초기화한다.
    """

    def __init__(
        self,
        *,
        cache_root: Path,
        api_key: str | None = None,
        bearer_token: str | None = None,
        log_dir: Path | None = None,
    ) -> None:
        """TMDb provider를 초기화한다.

        Args:
            cache_root: TMDb raw 응답 캐시 루트.
            api_key: TMDb API key.
            bearer_token: TMDb bearer token.
            log_dir: 로그 파일 저장 디렉터리.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            logger가 초기화된다.
        """
        self.cache_root = cache_root
        self.api_key = api_key
        self.bearer_token = bearer_token
        self.logger = get_logger(name="tmdb_provider", log_dir=log_dir)

    @classmethod
    def from_env(
        cls,
        *,
        cache_root: Path,
        env_path: Path | None = None,
        log_dir: Path | None = None,
    ) -> TMDbProvider:
        """환경 변수에서 TMDb provider를 생성한다.

        Args:
            cache_root: TMDb raw 응답 캐시 루트.
            env_path: `.env` 경로. None이면 기본 검색 경로를 사용한다.
            log_dir: 로그 파일 저장 디렉터리.

        Returns:
            TMDbProvider: 환경 변수 기반 provider.

        Raises:
            없음.

        Side Effects:
            `.env`를 로드할 수 있다.
        """
        if env_path is not None:
            load_dotenv(env_path)
        else:
            load_dotenv()

        return cls(
            cache_root=cache_root,
            api_key=os.getenv("TMDB_API_KEY"),
            bearer_token=os.getenv("TMDB_BEARER_TOKEN"),
            log_dir=log_dir,
        )

    def has_credentials(self) -> bool:
        """TMDb 자격 증명 존재 여부를 반환한다.

        Args:
            없음.

        Returns:
            bool: API key 또는 bearer token이 있으면 True.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return bool(self.api_key or self.bearer_token)

    def _cache_path(self, movielens_movie_id: str) -> Path:
        """MovieLens movie id 기준 캐시 경로를 만든다.

        Args:
            movielens_movie_id: MovieLens 원본 movie id.

        Returns:
            Path: 캐시 파일 경로.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return self.cache_root / f"{movielens_movie_id}.json"

    def _request_search(self, *, query: str, year: int | None) -> dict[str, Any]:
        """TMDb search/movie 요청을 수행한다.

        요청 파라미터는 `query`, `include_adult=false`, 연도가 있으면 `year`다.
        인증은 api_key 쿼리 파라미터 또는 bearer token 헤더로 처리한다. 응답은
        TMDb 원본 JSON이며 `results` 배열에 후보 영화가 담긴다. 재시도는 하지 않고
        timeout은 20초다. 실패는 호출자(`fetch_movie_metadata`)가 잡는다.

        Args:
            query: 검색할 제목.
            year: 검색 연도.

        Returns:
            dict[str, Any]: TMDb raw JSON 응답. `results` 키에 후보 목록이 들어간다.

        Raises:
            urllib.error.URLError: 네트워크 요청이 실패할 때 발생한다.
            json.JSONDecodeError: 응답 JSON 파싱이 실패할 때 발생한다.

        Side Effects:
            네트워크 요청을 수행한다.
        """
        params: dict[str, str] = {
            "query": query,
            "include_adult": "false",
        }
        headers = {"accept": "application/json"}
        # 연도를 함께 넘기면 동명 영화 중 개봉 연도가 맞는 후보로 좁혀진다.
        if year is not None:
            params["year"] = str(year)

        # api_key는 쿼리 파라미터로, bearer token은 헤더로 인증한다. 둘 다 있으면 함께 보낸다.
        if self.api_key:
            params["api_key"] = self.api_key
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"

        url = f"{TMDB_SEARCH_URL}?{urllib.parse.urlencode(params)}"
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))

    def _match_result(self, *, movie: MovieLensMovie, results: list[dict[str, Any]]) -> dict[str, Any] | None:
        """검색 결과 중 보수적으로 일치하는 TMDb 결과를 선택한다.

        Args:
            movie: MovieLens 기본 메타.
            results: TMDb 검색 결과 목록.

        Returns:
            dict[str, Any] | None: 일치 결과 또는 None.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        alias_set = {movie.normalized_title, *movie.title_aliases}
        for result in results:
            # release_date 앞 4자리에서 후보 연도를 뽑는다. 형식이 다르면 None으로 둔다.
            candidate_year = None
            release_date = result.get("release_date")
            if isinstance(release_date, str) and len(release_date) >= 4 and release_date[:4].isdigit():
                candidate_year = int(release_date[:4])

            # 양쪽 연도를 모두 알 때 다르면 오매칭으로 보고 건너뛴다(보수적 매칭).
            if movie.release_year is not None and candidate_year is not None and movie.release_year != candidate_year:
                continue

            # title과 original_title을 정규화해 MovieLens 별칭 집합과 교집합을 확인한다.
            result_titles = {
                normalize_title(result.get("title", "")),
                normalize_title(result.get("original_title", "")),
            }
            # 정규화 제목이 하나라도 겹치면 일치로 보고 첫 결과를 반환한다.
            if alias_set.intersection(result_titles):
                return result
        return None

    def fetch_movie_metadata(self, movie: MovieLensMovie) -> dict[str, Any]:
        """단일 MovieLens 영화에 대한 TMDb optional 메타를 가져온다.

        캐시 히트면 네트워크 요청 없이 저장된 payload를 그대로 반환한다. 자격 증명이
        없으면 `no_api_key` 상태로 빠른 fallback한다. 요청이 실패해도 예외를 올리지
        않고 `request_failed` 상태 payload를 반환해 파이프라인이 멈추지 않게 한다.
        성공 응답은 캐시에 저장한다. 재시도는 하지 않는다.

        Args:
            movie: MovieLens 기본 메타.

        Returns:
            dict[str, Any]: `status`, `matched_result`, `cache_path` 등을 담은 payload.

        Raises:
            없음.

        Side Effects:
            캐시 파일을 읽고 쓸 수 있으며, 필요 시 네트워크 요청을 수행한다.
        """
        # 캐시가 있으면 네트워크 호출 없이 저장된 payload를 반환한다(cache hit).
        cache_path = self._cache_path(movie.movielens_movie_id)
        cached = load_cache(cache_path)
        if cached is not None:
            cached["cache_path"] = str(cache_path)
            return cached

        # 자격 증명이 없으면 MovieLens 기본 메타만 쓰도록 no_api_key로 빠르게 빠진다.
        if not self.has_credentials():
            return {
                "status": "no_api_key",
                "matched_result": None,
                "response": None,
                "fetched_at": utc_now_iso(),
                "cache_path": None,
            }

        try:
            # 성공하면 응답을 캐시에 저장해 다음 실행에서 재요청을 막는다.
            response = self._request_search(query=movie.canonical_title, year=movie.release_year)
            matched_result = self._match_result(movie=movie, results=response.get("results", []))
            payload = {
                "status": "matched" if matched_result else "no_match",
                "request": {
                    "query": movie.canonical_title,
                    "year": movie.release_year,
                },
                "matched_result": matched_result,
                "response": response,
                "fetched_at": utc_now_iso(),
            }
            save_cache(cache_path, payload)
            payload["cache_path"] = str(cache_path)
            return payload
        except Exception as error:
            # 실패해도 예외를 올리지 않고 상태 payload만 돌려 다른 영화 처리를 이어간다.
            self.logger.exception("TMDb 요청 중 오류가 발생했습니다.", exc_info=True)
            return {
                "status": "request_failed",
                "error_type": error.__class__.__name__,
                "error_message": str(error),
                "matched_result": None,
                "response": None,
                "fetched_at": utc_now_iso(),
                "cache_path": None,
            }
