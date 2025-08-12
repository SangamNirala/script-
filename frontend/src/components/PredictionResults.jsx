import React from 'react';
import { AlertTriangle, CheckCircle, XCircle, Info } from 'lucide-react';
import { Card, CardContent, CardHeader, CardTitle } from './ui/card';
import { Progress } from './ui/progress';
import { Badge } from './ui/badge';
import { Alert, AlertDescription } from './ui/alert';

const PredictionResults = ({ predictions, isLoading, error, processingTime, symptomCount }) => {
  const getConfidenceColor = (confidence) => {
    switch (confidence) {
      case 'High': return 'bg-green-500';
      case 'Medium': return 'bg-yellow-500';
      case 'Low': return 'bg-orange-500';
      case 'Very Low': return 'bg-red-500';
      default: return 'bg-gray-500';
    }
  };

  const getConfidenceIcon = (confidence) => {
    switch (confidence) {
      case 'High': return <CheckCircle className="h-4 w-4 text-green-600" />;
      case 'Medium': return <Info className="h-4 w-4 text-yellow-600" />;
      case 'Low': return <AlertTriangle className="h-4 w-4 text-orange-600" />;
      case 'Very Low': return <XCircle className="h-4 w-4 text-red-600" />;
      default: return <Info className="h-4 w-4 text-gray-600" />;
    }
  };

  const formatDiseaseName = (disease) => {
    return disease.charAt(0).toUpperCase() + disease.slice(1);
  };

  if (isLoading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Analyzing Symptoms...</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex items-center justify-center p-8">
            <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
            <span className="ml-2">Processing your symptoms...</span>
          </div>
        </CardContent>
      </Card>
    );
  }

  if (error) {
    return (
      <Card>
        <CardHeader>
          <CardTitle className="text-red-600">Analysis Error</CardTitle>
        </CardHeader>
        <CardContent>
          <Alert variant="destructive">
            <AlertTriangle className="h-4 w-4" />
            <AlertDescription>
              {error}
            </AlertDescription>
          </Alert>
        </CardContent>
      </Card>
    );
  }

  if (!predictions || predictions.length === 0) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Disease Prediction Results</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-center p-8 text-muted-foreground">
            <Info className="h-12 w-12 mx-auto mb-4 opacity-50" />
            <p>No predictions available. Please select symptoms and click "Analyze" to get started.</p>
          </div>
        </CardContent>
      </Card>
    );
  }

  return (
    <div className="space-y-6">
      {/* Results Header */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center justify-between">
            Disease Prediction Results
            <Badge variant="outline">
              {predictions.length} Predictions
            </Badge>
          </CardTitle>
          {processingTime && (
            <p className="text-sm text-muted-foreground">
              Analysis completed in {processingTime}ms • Based on {symptomCount} symptoms
            </p>
          )}
        </CardHeader>
      </Card>

      {/* Medical Disclaimer */}
      <Alert>
        <AlertTriangle className="h-4 w-4" />
        <AlertDescription>
          <strong>Important Medical Disclaimer:</strong> This tool is for informational purposes only and should not replace professional medical advice. 
          Always consult with a qualified healthcare provider for proper diagnosis and treatment. In case of emergency, seek immediate medical attention.
        </AlertDescription>
      </Alert>

      {/* Prediction Results */}
      <div className="space-y-4">
        {predictions.map((prediction, index) => (
          <Card key={index} className="relative overflow-hidden">
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardTitle className="text-lg">
                  #{index + 1} {formatDiseaseName(prediction.disease)}
                </CardTitle>
                <div className="flex items-center gap-2">
                  {getConfidenceIcon(prediction.confidence_level)}
                  <Badge 
                    variant="outline" 
                    className={`${getConfidenceColor(prediction.confidence_level)} text-white border-0`}
                  >
                    {prediction.confidence_level}
                  </Badge>
                </div>
              </div>
            </CardHeader>
            <CardContent>
              <div className="space-y-3">
                {/* Probability Bar */}
                <div className="space-y-2">
                  <div className="flex justify-between text-sm">
                    <span>Probability</span>
                    <span className="font-medium">
                      {(prediction.probability * 100).toFixed(2)}%
                    </span>
                  </div>
                  <Progress 
                    value={prediction.probability * 100} 
                    className="h-2"
                  />
                </div>

                {/* Confidence Level Description */}
                <div className="text-sm text-muted-foreground">
                  {prediction.confidence_level === 'High' && 
                    'High confidence - Strong match with symptoms provided'}
                  {prediction.confidence_level === 'Medium' && 
                    'Medium confidence - Good match with some uncertainty'}
                  {prediction.confidence_level === 'Low' && 
                    'Low confidence - Possible match but consider other options'}
                  {prediction.confidence_level === 'Very Low' && 
                    'Very low confidence - Weak match, consult healthcare provider'}
                </div>

                {/* Additional Information */}
                {index === 0 && (
                  <div className="mt-4 p-3 bg-blue-50 rounded-lg border-l-4 border-blue-400">
                    <p className="text-sm text-blue-800">
                      <strong>Top Match:</strong> This is the most likely condition based on your symptoms. 
                      However, please consult a healthcare professional for proper evaluation.
                    </p>
                  </div>
                )}
              </div>
            </CardContent>
          </Card>
        ))}
      </div>

      {/* Additional Information */}
      <Card>
        <CardContent className="pt-6">
          <div className="text-sm text-muted-foreground space-y-2">
            <p><strong>How to interpret these results:</strong></p>
            <ul className="list-disc list-inside space-y-1 ml-4">
              <li>Results are ranked by probability from highest to lowest</li>
              <li>Confidence levels indicate how certain the AI model is about each prediction</li>
              <li>Multiple conditions may share similar symptoms</li>
              <li>Early consultation with healthcare providers is always recommended</li>
            </ul>
          </div>
        </CardContent>
      </Card>
    </div>
  );
};

export default PredictionResults;