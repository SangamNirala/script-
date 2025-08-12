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
SYMPTOM_NAMES_PATH = MODEL_DIR / "symptom_names.pkl"  # Use working file
DISEASE_NAMES_PATH = MODEL_DIR / "disease_names.pkl"  # Use working file
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"  # Use working file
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

# Model Loading Functions
@lru_cache(maxsize=1)
def load_disease_model():
    """Load the trained disease prediction model and related components"""
    global disease_model, symptom_names, disease_names, label_encoder, model_metadata
    
    try:
        # Load model
        logger.info(f"Loading model from: {MODEL_PATH}")
        disease_model = joblib.load(MODEL_PATH)
        
        # Load symptom names
        logger.info(f"Loading symptom names from: {SYMPTOM_NAMES_PATH}")
        with open(SYMPTOM_NAMES_PATH, 'rb') as f:
            symptom_names = pickle.load(f)
        
        # Load disease names
        logger.info(f"Loading disease names from: {DISEASE_NAMES_PATH}")
        with open(DISEASE_NAMES_PATH, 'rb') as f:
            disease_names = pickle.load(f)
        
        # Load label encoder
        logger.info(f"Loading label encoder from: {LABEL_ENCODER_PATH}")
        with open(LABEL_ENCODER_PATH, 'rb') as f:
            label_encoder = pickle.load(f)
        
        # Load model metadata
        logger.info(f"Loading model metadata from: {MODEL_METADATA_PATH}")
        with open(MODEL_METADATA_PATH, 'r') as f:
            model_metadata = json.load(f)
        
        logger.info("All model components loaded successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Error loading model components: {str(e)}")
        return False

def get_confidence_level(probability: float) -> str:
    """Determine confidence level based on probability"""
    if probability >= 0.8:
        return "High"
    elif probability >= 0.6:
        return "Medium"
    elif probability >= 0.4:
        return "Low"
    else:
        return "Very Low"

def create_symptom_vector(input_symptoms: List[str]) -> np.ndarray:
    """Convert input symptoms to binary feature vector"""
    if symptom_names is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    # Create binary vector
    symptom_vector = np.zeros(len(symptom_names))
    
    # Set 1 for symptoms that are present
    for symptom in input_symptoms:
        if symptom in symptom_names:
            symptom_index = list(symptom_names).index(symptom)
            symptom_vector[symptom_index] = 1
        else:
            logger.warning(f"Unknown symptom: {symptom}")
    
    return symptom_vector.reshape(1, -1)

# Disease Prediction API Endpoints
@api_router.post("/predict", response_model=PredictionResponse)
async def predict_disease(input_data: SymptomInput):
    """Predict diseases based on input symptoms"""
    import time
    start_time = time.time()
    
    try:
        # Ensure model is loaded
        if disease_model is None:
            load_success = load_disease_model()
            if not load_success:
                raise HTTPException(status_code=500, detail="Failed to load disease prediction model")
        
        # Validate input
        if not input_data.symptoms:
            raise HTTPException(status_code=400, detail="No symptoms provided")
        
        # Create symptom vector
        symptom_vector = create_symptom_vector(input_data.symptoms)
        
        # Get predictions with probabilities
        probabilities = disease_model.predict_proba(symptom_vector)[0]
        
        # Get top 5 predictions
        top_indices = np.argsort(probabilities)[-5:][::-1]
        
        predictions = []
        for idx in top_indices:
            disease_name = disease_names[idx]
            probability = float(probabilities[idx])
            confidence = get_confidence_level(probability)
            
            predictions.append(PredictionResult(
                disease=disease_name,
                probability=round(probability, 4),
                confidence_level=confidence
            ))
        
        processing_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        return PredictionResponse(
            predictions=predictions,
            total_symptoms_provided=len(input_data.symptoms),
            processing_time_ms=round(processing_time, 2)
        )
        
    except HTTPException:
        # Re-raise HTTPExceptions (like 400 errors) without modification
        raise
    except Exception as e:
        logger.error(f"Error in disease prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@api_router.get("/symptoms", response_model=SymptomsResponse)
async def get_all_symptoms():
    """Get all available symptoms for disease prediction"""
    try:
        # Ensure model is loaded
        if symptom_names is None:
            load_success = load_disease_model()
            if not load_success:
                raise HTTPException(status_code=500, detail="Failed to load model components")
        
        return SymptomsResponse(
            symptoms=sorted(list(symptom_names)),
            total_count=len(symptom_names)
        )
        
    except Exception as e:
        logger.error(f"Error fetching symptoms: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch symptoms: {str(e)}")

@api_router.get("/model-info", response_model=ModelInfo)
async def get_model_info():
    """Get model performance metrics and information"""
    try:
        # Ensure model is loaded
        if model_metadata is None:
            load_success = load_disease_model()
            if not load_success:
                raise HTTPException(status_code=500, detail="Failed to load model metadata")
        
        # Get model file size
        model_size_bytes = MODEL_PATH.stat().st_size
        model_size_mb = model_size_bytes / (1024 * 1024)
        
        return ModelInfo(
            model_type="XGBoost Classifier",
            accuracy=1.0,  # From training results - 100% accuracy
            f1_score=1.0,  # From training results - 100% F1 score
            training_date=model_metadata.get("training_date", "Unknown"),
            total_features=model_metadata.get("n_features", 131),
            total_diseases=model_metadata.get("n_classes", 41),
            model_size_mb=round(model_size_mb, 2)
        )
        
    except Exception as e:
        logger.error(f"Error fetching model info: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch model info: {str(e)}")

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

@app.on_event("startup")
async def startup_event():
    """Load the disease prediction model on startup"""
    logger.info("Loading disease prediction model on startup...")
    load_success = load_disease_model()
    if load_success:
        logger.info("Disease prediction model loaded successfully!")
    else:
        logger.error("Failed to load disease prediction model on startup")

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
