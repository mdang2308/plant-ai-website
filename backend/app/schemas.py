from pydantic import BaseModel
from typing import Optional, List


class PredictionItem(BaseModel):
    class_name: str
    score: float


class AnalysisResponse(BaseModel):
    success: bool
    mode: str
    message: str

    image_prediction: Optional[List[PredictionItem]] = None
    text_prediction: Optional[List[PredictionItem]] = None
    fusion_prediction: Optional[List[PredictionItem]] = None

    clip_retrieval: Optional[list] = None
    details: Optional[dict] = None