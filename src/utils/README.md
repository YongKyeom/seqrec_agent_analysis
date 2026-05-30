# `src/utils`

프로젝트 전역에서 쓰는 보조 유틸리티 패키지다. 지금은 로깅 구성 하나만 담는다.
학습·추론·서비스·화면 코드가 같은 형식의 로그를 남기도록 Logger를 한곳에서 만든다.

## 모듈

| 모듈 | 역할 |
| --- | --- |
| `logger.py` | `get_logger`로 이름별 Logger를 한 번만 구성한다. 콘솔에는 RichHandler를 붙이고, `log_dir`을 주면 파일 핸들러를 더해 Rich traceback 형식으로 예외를 기록한다. `_RichTracebackFileFormatter`가 파일 로그의 traceback 폭과 로컬 변수 표시를 맡는다. |

## 사용

```python
from src.utils.logger import get_logger

logger = get_logger("seqrec.train", log_dir="log")
logger.info("학습 시작")
```

- `get_logger`는 이름별 Logger를 한 번만 구성하고, 이미 핸들러가 있으면 그대로 재사용한다.
- `log_dir`을 주면 파일 핸들러를 추가하고, 주지 않으면 콘솔 출력만 한다.
- `level`은 파일 핸들러에만 적용하고, 콘솔 핸들러는 항상 DEBUG로 둔다.
- `propagate`를 끄므로 루트 Logger로 로그가 중복 전파되지 않는다.

## 의존 관계

- `rich`: 콘솔 출력과 파일 traceback 렌더링에 쓴다.
- 이 패키지를 호출하는 쪽: `src.data`, `src.training`, `src.metadata`, `src.analysis`, `src.services`(Agent·Gateway·추론), `src.ui` 등 로그가 필요한 모듈.
