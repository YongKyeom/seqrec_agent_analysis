"""catalog 레코드로 title-search 정규화 인덱스를 만드는 하위 패키지."""

from src.metadata.index.title_search import build_title_search_index, write_title_search_index

__all__ = ["build_title_search_index", "write_title_search_index"]
