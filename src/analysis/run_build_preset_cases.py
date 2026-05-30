"""Preset 사례 생성 CLI 진입 모듈.

preset_cases.main을 그대로 호출하는 얇은 실행 진입점이다.
`python -m src.analysis.run_build_preset_cases`로 사용한다.
"""

from __future__ import annotations

from src.analysis.preset_cases import main

if __name__ == "__main__":
    main()
