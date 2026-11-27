from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from predictor import predict

app = FastAPI(title="Water Potability API", version="1.0")

class WaterSample(BaseModel):
    ph: Optional[float] = Field(None, ge=0, le=14)
    Hardness: Optional[float] = Field(None, ge=0)
    Solids: Optional[float] = Field(None, ge=0)
    Chloramines: Optional[float] = Field(None, ge=0)
    Sulfate: Optional[float] = Field(None, ge=0)
    Conductivity: Optional[float] = Field(None, ge=0)
    Organic_carbon: Optional[float] = Field(None, ge=0)
    Trihalomethanes: Optional[float] = Field(None, ge=0)
    Turbidity: Optional[float] = Field(None, ge=0)

    model_config = ConfigDict(json_schema_extra={"example": {"ph": 7.0, "Hardness": 196,
                                                             "Solids": 21000, "Chloramines": 7.1,
                                                             "Sulfate": 333, "Conductivity": 426,
                                                             "Organic_carbon": 14,"Trihalomethanes": 66,
                                                             "Turbidity": 4,}})


class Prediction(BaseModel):
    potable: bool
    label: str
    probability: float
    threshold: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict_water(sample: WaterSample):
    return predict(sample.model_dump())
