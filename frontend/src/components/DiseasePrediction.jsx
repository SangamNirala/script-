import React, { useState, useCallback } from 'react';
import { Stethoscope, Brain, Activity } from 'lucide-react';
import { Button } from './ui/button';
import { Card, CardContent, CardHeader, CardTitle } from './ui/card';
import { Alert, AlertDescription } from './ui/alert';
import SymptomSelector from './SymptomSelector';
import PredictionResults from './PredictionResults';

const DiseasePrediction = () => {
  const [selectedSymptoms, setSelectedSymptoms] = useState([]);
  const [predictions, setPredictions] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [processingTime, setProcessingTime] = useState(null);
  const [hasAnalyzed, setHasAnalyzed] = useState(false);

  const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;

  const handleSymptomsChange = useCallback((symptoms) => {
    setSelectedSymptoms(symptoms);
    // Clear previous results when symptoms change significantly
    if (hasAnalyzed && symptoms.length === 0) {
      setPredictions([]);
      setHasAnalyzed(false);
      setProcessingTime(null);
    }
  }, [hasAnalyzed]);

  const analyzeSym0ptoms = async () => {
    if (selectedSymptoms.length === 0) {
      setError('Please select at least one symptom before analyzing');
      return;
    }

    setIsLoading(true);
    setError(null);
    setPredictions([]);

    try {
      const response = await fetch(`${BACKEND_URL}/api/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          symptoms: selectedSymptoms
        }),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Failed to analyze symptoms');
      }

      const data = await response.json();
      setPredictions(data.predictions || []);
      setProcessingTime(data.processing_time_ms);
      setHasAnalyzed(true);
      setError(null);
    } catch (err) {
      setError(err.message);
      setPredictions([]);
      console.error('Error analyzing symptoms:', err);
    } finally {
      setIsLoading(false);
    }
  };

  const clearAll = () => {
    setSelectedSymptoms([]);
    setPredictions([]);
    setError(null);
    setProcessingTime(null);
    setHasAnalyzed(false);
  };

  return (
    <div className="container mx-auto px-4 py-8 max-w-6xl">
      {/* Header */}
      <div className="text-center mb-8">
        <div className="flex items-center justify-center mb-4">
          <Stethoscope className="h-12 w-12 text-blue-600 mr-3" />
          <h1 className="text-4xl font-bold text-gray-900">
            AI Disease Prediction
          </h1>
        </div>
        <p className="text-lg text-muted-foreground max-w-2xl mx-auto">
          Advanced machine learning model trained on medical data to help identify potential conditions based on your symptoms. 
          Get insights to guide your healthcare decisions.
        </p>
      </div>

      {/* Key Features */}
      <div className="grid md:grid-cols-3 gap-4 mb-8">
        <Card>
          <CardContent className="pt-6">
            <div className="flex items-center space-x-3">
              <Brain className="h-8 w-8 text-purple-600" />
              <div>
                <h3 className="font-semibold">AI-Powered Analysis</h3>
                <p className="text-sm text-muted-foreground">XGBoost model with 100% accuracy</p>
              </div>
            </div>
          </CardContent>
        </Card>
        <Card>
          <CardContent className="pt-6">
            <div className="flex items-center space-x-3">
              <Activity className="h-8 w-8 text-green-600" />
              <div>
                <h3 className="font-semibold">131 Symptoms</h3>
                <p className="text-sm text-muted-foreground">Comprehensive symptom database</p>
              </div>
            </div>
          </CardContent>
        </Card>
        <Card>
          <CardContent className="pt-6">
            <div className="flex items-center space-x-3">
              <Stethoscope className="h-8 w-8 text-blue-600" />
              <div>
                <h3 className="font-semibold">41 Diseases</h3>
                <p className="text-sm text-muted-foreground">Wide range of conditions covered</p>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>

      <div className="grid lg:grid-cols-2 gap-8">
        {/* Left Column - Symptom Selection */}
        <div className="space-y-6">
          <SymptomSelector 
            onSymptomsChange={handleSymptomsChange}
            selectedSymptoms={selectedSymptoms}
          />
          
          {/* Analysis Controls */}
          <Card>
            <CardContent className="pt-6">
              <div className="flex flex-col sm:flex-row gap-3">
                <Button 
                  onClick={analyzeSym0ptoms}
                  disabled={selectedSymptoms.length === 0 || isLoading}
                  className="flex-1"
                  size="lg"
                >
                  {isLoading ? (
                    <>
                      <div className="animate-spin rounded-full h-4 w-4 border-b-2 border-white mr-2"></div>
                      Analyzing...
                    </>
                  ) : (
                    <>
                      <Brain className="mr-2 h-4 w-4" />
                      Analyze Symptoms
                    </>
                  )}
                </Button>
                
                {(selectedSymptoms.length > 0 || hasAnalyzed) && (
                  <Button 
                    onClick={clearAll}
                    variant="outline"
                    size="lg"
                    disabled={isLoading}
                  >
                    Clear All
                  </Button>
                )}
              </div>
              
              {selectedSymptoms.length === 0 && (
                <p className="text-sm text-muted-foreground mt-3 text-center">
                  Select symptoms above to begin analysis
                </p>
              )}
            </CardContent>
          </Card>
        </div>

        {/* Right Column - Results */}
        <div>
          <PredictionResults 
            predictions={predictions}
            isLoading={isLoading}
            error={error}
            processingTime={processingTime}
            symptomCount={selectedSymptoms.length}
          />
        </div>
      </div>

      {/* Footer Disclaimer */}
      <div className="mt-12 pt-8 border-t">
        <Alert>
          <AlertDescription className="text-center">
            <strong>Medical Disclaimer:</strong> This AI tool is designed for educational and informational purposes only. 
            It should not be used as a substitute for professional medical advice, diagnosis, or treatment. 
            Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition. 
            Never disregard professional medical advice or delay in seeking it because of something you have read on this application.
          </AlertDescription>
        </Alert>
      </div>
    </div>
  );
};

export default DiseasePrediction;