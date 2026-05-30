"""pytest 공통 설정 모듈.

테스트가 `src` 패키지를 절대 import 경로로 읽도록 프로젝트 루트를 sys.path에 넣는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

# 테스트 모듈이 어디서 실행되든 `src.*` import가 풀리도록 프로젝트 루트를 경로 앞에 둔다.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
