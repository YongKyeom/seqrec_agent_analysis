"""Rich 기반 Logger 구성 유틸리티.

콘솔에는 RichHandler를 붙이고, 파일에는 Rich traceback 포맷을 적용한 로그를 남긴다.
get_logger로 이름별 Logger를 한 번만 구성하고 재사용한다.
"""
from __future__ import annotations

import datetime
import io
import logging
from pathlib import Path
from types import TracebackType

from rich.console import Console
from rich.logging import RichHandler
from rich.traceback import Traceback


class _RichTracebackFileFormatter(logging.Formatter):
    """파일 로그용 Rich traceback 포맷터.

    Args:
        fmt: 로그 기본 포맷 문자열.
        traceback_width: traceback 렌더링 폭.
        show_locals: True면 traceback에 로컬 변수를 함께 출력한다.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    def __init__(self, fmt: str, *, traceback_width: int = 140, show_locals: bool = False) -> None:
        """포맷터를 초기화한다.

        Args:
            fmt: 로그 기본 포맷 문자열.
            traceback_width: traceback 렌더링 폭.
            show_locals: 로컬 변수 표시 여부.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        super().__init__(fmt)
        self._traceback_width = int(traceback_width)
        self._show_locals = bool(show_locals)

    def formatException(
        self,
        ei: tuple[type[BaseException], BaseException, TracebackType | None],
    ) -> str:
        """예외 정보를 Rich traceback 문자열로 포맷한다.

        Args:
            ei: logging이 전달하는 예외 정보 튜플.

        Returns:
            str: Rich 스타일 traceback 문자열.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        exc_type, exc_value, exc_tb = ei
        buffer = io.StringIO()
        console = Console(file=buffer, force_terminal=False, color_system=None, width=self._traceback_width)
        console.print(Traceback.from_exception(exc_type, exc_value, exc_tb, show_locals=self._show_locals))
        return buffer.getvalue().rstrip()


def get_logger(
    name: str | None = None,
    log_dir: str | Path | None = None,
    level: int = logging.INFO,
    log_filename: str | None = None,
    rich_traceback_in_file: bool = True,
) -> logging.Logger:
    """Rich 기반 Logger 생성 함수.

    Args:
        name: 로거 이름. None이면 호출 모듈 이름을 사용한다.
        log_dir: 로그 파일 저장 경로. None이면 파일 저장을 생략한다.
        level: 파일 핸들러 로깅 레벨.
        log_filename: 로그 파일명. None이면 기본 포맷을 사용한다.
        rich_traceback_in_file: True면 파일 로그도 Rich traceback 형식으로 기록한다.

    Returns:
        logging.Logger: 구성된 Logger.

    Raises:
        없음.

    Side Effects:
        log_dir가 지정되면 파일 핸들러를 생성해 로그 파일을 기록한다.
    """
    logger_name = name or __name__
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s %(module)s %(funcName)s Line %(lineno)d [%(levelname)s]: %(message)s")
    file_formatter: logging.Formatter = (
        _RichTracebackFileFormatter(formatter._fmt) if rich_traceback_in_file else formatter
    )

    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        filename = log_filename or f"{logger_name}_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}.log"
        log_path = log_dir / filename
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    console_handler = RichHandler(rich_tracebacks=True, markup=True)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger
