"""추천 모델 구현을 모은 패키지. SASRec과 그 출력 계약을 노출한다."""

from src.models.sasrec import SASRec, SASRecForwardOutput, SASRecPredictionOutput

__all__ = [
    "SASRec",
    "SASRecForwardOutput",
    "SASRecPredictionOutput",
]
