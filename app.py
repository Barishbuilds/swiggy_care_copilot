from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot")
sessions = {}


class OrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    order_id: str = Field(pattern=r"^ORD[0-9]{6}$")
    customer_id: str = Field(pattern=r"^C[0-9]{4}$")
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(gt=0)
    order_value_inr: float = Field(ge=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=0)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    is_high_value_order: bool


class TicketInput(BaseModel):
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("Text must not be blank.")
        return value.strip()


class AskInput(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)

    @field_validator("message", "session_id")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("Message and session ID must not be blank.")
        return value.strip()


@app.get("/health")
def health():
    return {"status": "ok", "model_version": "v2"}


@app.post("/predict-risk")
def predict_risk(order: OrderInput):
    try:
        probability = predict_one(order.model_dump(mode="json"))
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"risk_probability": probability, "threshold": RISK_THRESHOLD,
            "flag": bool(probability >= RISK_THRESHOLD)}


@app.post("/triage")
def triage(ticket: TicketInput):
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(request: AskInput):
    if request.session_id not in sessions:
        sessions[request.session_id] = Memory()
    return run_agent(request.message, sessions[request.session_id])
