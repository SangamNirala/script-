from fastapi import FastAPI, APIRouter, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import uuid
from datetime import datetime
import joblib
import pickle
import numpy as np
import json
from functools import lru_cache


ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# Model paths - adjusted to look in parent directory where model files are located
MODEL_DIR = ROOT_DIR.parent
MODEL_PATH = MODEL_DIR / "trained_disease_model.joblib"
SYMPTOM_NAMES_PATH = MODEL_DIR / "trained_symptom_names.pkl"
DISEASE_NAMES_PATH = MODEL_DIR / "trained_disease_names.pkl"
LABEL_ENCODER_PATH = MODEL_DIR / "trained_label_encoder.pkl"
MODEL_METADATA_PATH = MODEL_DIR / "trained_model_metadata.json"

# Global variables for model components
disease_model = None
symptom_names = None
disease_names = None
label_encoder = None
model_metadata = None

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")


# Define Models
class StatusCheck(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class StatusCheckCreate(BaseModel):
    client_name: str

# Disease Prediction Models
class SymptomInput(BaseModel):
    symptoms: List[str] = Field(..., description="List of symptom names")

class PredictionResult(BaseModel):
    disease: str
    probability: float
    confidence_level: str

class PredictionResponse(BaseModel):
    predictions: List[PredictionResult]
    total_symptoms_provided: int
    processing_time_ms: float

class ModelInfo(BaseModel):
    model_type: str
    accuracy: float
    f1_score: float
    training_date: str
    total_features: int
    total_diseases: int
    model_size_mb: float

class SymptomsResponse(BaseModel):
    symptoms: List[str]
    total_count: int

# Add your routes to the router instead of directly to app
@api_router.get("/")
async def root():
    return {"message": "Hello World"}

@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.dict()
    status_obj = StatusCheck(**status_dict)
    _ = await db.status_checks.insert_one(status_obj.dict())
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    status_checks = await db.status_checks.find().to_list(1000)
    return [StatusCheck(**status_check) for status_check in status_checks]

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
