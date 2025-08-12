#!/usr/bin/env python3
"""
Backend API Testing for Disease Prediction System
Tests all Disease Prediction API endpoints with comprehensive scenarios
"""

import requests
import json
import time
from typing import List, Dict, Any
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv('/app/frontend/.env')

# Get backend URL from environment
BACKEND_URL = os.getenv('REACT_APP_BACKEND_URL', 'http://localhost:8001')
API_BASE_URL = f"{BACKEND_URL}/api"

class DiseaseAPITester:
    def __init__(self):
        self.base_url = API_BASE_URL
        self.test_results = []
        
    def log_test(self, test_name: str, success: bool, details: str = "", response_data: Any = None):
        """Log test results"""
        result = {
            'test_name': test_name,
            'success': success,
            'details': details,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'response_data': response_data
        }
        self.test_results.append(result)
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} - {test_name}")
        if details:
            print(f"    Details: {details}")
        if not success and response_data:
            print(f"    Response: {response_data}")
        print()

    def test_get_symptoms(self):
        """Test GET /api/symptoms endpoint"""
        print("🧪 Testing GET /api/symptoms...")
        
        try:
            response = requests.get(f"{self.base_url}/symptoms", timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                
                # Check if response has required fields
                if 'symptoms' not in data or 'total_count' not in data:
                    self.log_test("GET /api/symptoms - Response Structure", False, 
                                "Missing required fields: symptoms or total_count", data)
                    return
                
                symptoms = data['symptoms']
                total_count = data['total_count']
                
                # Test 1: Check if we have 131 symptoms
                if total_count == 131:
                    self.log_test("GET /api/symptoms - Count Check", True, 
                                f"Correctly returned {total_count} symptoms")
                else:
                    self.log_test("GET /api/symptoms - Count Check", False, 
                                f"Expected 131 symptoms, got {total_count}")
                
                # Test 2: Check if symptoms are sorted
                sorted_symptoms = sorted(symptoms)
                if symptoms == sorted_symptoms:
                    self.log_test("GET /api/symptoms - Sorting Check", True, 
                                "Symptoms are correctly sorted")
                else:
                    self.log_test("GET /api/symptoms - Sorting Check", False, 
                                "Symptoms are not sorted alphabetically")
                
                # Test 3: Check if symptoms are medical terms (basic validation)
                medical_terms_found = 0
                common_medical_terms = ['fever', 'cough', 'headache', 'nausea', 'fatigue', 'pain']
                for term in common_medical_terms:
                    if any(term in symptom.lower() for symptom in symptoms):
                        medical_terms_found += 1
                
                if medical_terms_found >= 3:
                    self.log_test("GET /api/symptoms - Medical Terms Check", True, 
                                f"Found {medical_terms_found} common medical terms")
                else:
                    self.log_test("GET /api/symptoms - Medical Terms Check", False, 
                                f"Only found {medical_terms_found} common medical terms")
                
                # Test 4: Check response format
                if isinstance(symptoms, list) and all(isinstance(s, str) for s in symptoms):
                    self.log_test("GET /api/symptoms - Data Types", True, 
                                "All symptoms are strings in a list")
                else:
                    self.log_test("GET /api/symptoms - Data Types", False, 
                                "Symptoms are not properly formatted as list of strings")
                    
            else:
                self.log_test("GET /api/symptoms - HTTP Status", False, 
                            f"Expected 200, got {response.status_code}", response.text)
                
        except requests.exceptions.RequestException as e:
            self.log_test("GET /api/symptoms - Connection", False, 
                        f"Request failed: {str(e)}")

    def test_get_model_info(self):
        """Test GET /api/model-info endpoint"""
        print("🧪 Testing GET /api/model-info...")
        
        try:
            response = requests.get(f"{self.base_url}/model-info", timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                
                # Check required fields
                required_fields = ['model_type', 'accuracy', 'f1_score', 'training_date', 
                                 'total_features', 'total_diseases', 'model_size_mb']
                missing_fields = [field for field in required_fields if field not in data]
                
                if missing_fields:
                    self.log_test("GET /api/model-info - Response Structure", False, 
                                f"Missing fields: {missing_fields}", data)
                    return
                
                # Test 1: Check model type
                if data['model_type'] == "XGBoost Classifier":
                    self.log_test("GET /api/model-info - Model Type", True, 
                                f"Correct model type: {data['model_type']}")
                else:
                    self.log_test("GET /api/model-info - Model Type", False, 
                                f"Expected 'XGBoost Classifier', got '{data['model_type']}'")
                
                # Test 2: Check accuracy (should be 100% = 1.0)
                if data['accuracy'] == 1.0:
                    self.log_test("GET /api/model-info - Accuracy", True, 
                                f"Correct accuracy: {data['accuracy']} (100%)")
                else:
                    self.log_test("GET /api/model-info - Accuracy", False, 
                                f"Expected 1.0, got {data['accuracy']}")
                
                # Test 3: Check F1 score (should be 100% = 1.0)
                if data['f1_score'] == 1.0:
                    self.log_test("GET /api/model-info - F1 Score", True, 
                                f"Correct F1 score: {data['f1_score']} (100%)")
                else:
                    self.log_test("GET /api/model-info - F1 Score", False, 
                                f"Expected 1.0, got {data['f1_score']}")
                
                # Test 4: Check features count (should be 131)
                if data['total_features'] == 131:
                    self.log_test("GET /api/model-info - Features Count", True, 
                                f"Correct features count: {data['total_features']}")
                else:
                    self.log_test("GET /api/model-info - Features Count", False, 
                                f"Expected 131, got {data['total_features']}")
                
                # Test 5: Check diseases count (should be 41)
                if data['total_diseases'] == 41:
                    self.log_test("GET /api/model-info - Diseases Count", True, 
                                f"Correct diseases count: {data['total_diseases']}")
                else:
                    self.log_test("GET /api/model-info - Diseases Count", False, 
                                f"Expected 41, got {data['total_diseases']}")
                
                # Test 6: Check if training date exists and is not "Unknown"
                if data['training_date'] and data['training_date'] != "Unknown":
                    self.log_test("GET /api/model-info - Training Date", True, 
                                f"Training date provided: {data['training_date']}")
                else:
                    self.log_test("GET /api/model-info - Training Date", False, 
                                f"Training date missing or unknown: {data['training_date']}")
                
                # Test 7: Check model size
                if isinstance(data['model_size_mb'], (int, float)) and data['model_size_mb'] > 0:
                    self.log_test("GET /api/model-info - Model Size", True, 
                                f"Model size: {data['model_size_mb']} MB")
                else:
                    self.log_test("GET /api/model-info - Model Size", False, 
                                f"Invalid model size: {data['model_size_mb']}")
                    
            else:
                self.log_test("GET /api/model-info - HTTP Status", False, 
                            f"Expected 200, got {response.status_code}", response.text)
                
        except requests.exceptions.RequestException as e:
            self.log_test("GET /api/model-info - Connection", False, 
                        f"Request failed: {str(e)}")

    def test_predict_valid_symptoms(self):
        """Test POST /api/predict with valid symptoms"""
        print("🧪 Testing POST /api/predict with valid symptoms...")
        
        test_cases = [
            {
                "name": "Common symptoms",
                "symptoms": ["fever", "cough", "headache"]
            },
            {
                "name": "Single symptom",
                "symptoms": ["fever"]
            },
            {
                "name": "Multiple symptoms",
                "symptoms": ["fever", "cough", "headache", "nausea", "fatigue"]
            }
        ]
        
        for test_case in test_cases:
            try:
                payload = {"symptoms": test_case["symptoms"]}
                response = requests.post(f"{self.base_url}/predict", 
                                       json=payload, timeout=30)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # Check required fields
                    required_fields = ['predictions', 'total_symptoms_provided', 'processing_time_ms']
                    missing_fields = [field for field in required_fields if field not in data]
                    
                    if missing_fields:
                        self.log_test(f"POST /api/predict - {test_case['name']} - Structure", False, 
                                    f"Missing fields: {missing_fields}", data)
                        continue
                    
                    # Test 1: Check if we get top 5 predictions
                    predictions = data['predictions']
                    if len(predictions) == 5:
                        self.log_test(f"POST /api/predict - {test_case['name']} - Predictions Count", True, 
                                    f"Returned {len(predictions)} predictions")
                    else:
                        self.log_test(f"POST /api/predict - {test_case['name']} - Predictions Count", False, 
                                    f"Expected 5 predictions, got {len(predictions)}")
                    
                    # Test 2: Check prediction structure
                    valid_predictions = True
                    for i, pred in enumerate(predictions):
                        required_pred_fields = ['disease', 'probability', 'confidence_level']
                        missing_pred_fields = [field for field in required_pred_fields if field not in pred]
                        if missing_pred_fields:
                            valid_predictions = False
                            break
                        
                        # Check probability is between 0 and 1
                        if not (0 <= pred['probability'] <= 1):
                            valid_predictions = False
                            break
                        
                        # Check confidence level is valid
                        valid_confidence_levels = ['Very Low', 'Low', 'Medium', 'High']
                        if pred['confidence_level'] not in valid_confidence_levels:
                            valid_predictions = False
                            break
                    
                    if valid_predictions:
                        self.log_test(f"POST /api/predict - {test_case['name']} - Prediction Structure", True, 
                                    "All predictions have valid structure")
                    else:
                        self.log_test(f"POST /api/predict - {test_case['name']} - Prediction Structure", False, 
                                    "Invalid prediction structure found")
                    
                    # Test 3: Check symptoms count matches
                    if data['total_symptoms_provided'] == len(test_case["symptoms"]):
                        self.log_test(f"POST /api/predict - {test_case['name']} - Symptoms Count", True, 
                                    f"Correct symptoms count: {data['total_symptoms_provided']}")
                    else:
                        self.log_test(f"POST /api/predict - {test_case['name']} - Symptoms Count", False, 
                                    f"Expected {len(test_case['symptoms'])}, got {data['total_symptoms_provided']}")
                    
                    # Test 4: Check processing time exists and is reasonable
                    processing_time = data['processing_time_ms']
                    if isinstance(processing_time, (int, float)) and 0 < processing_time < 10000:
                        self.log_test(f"POST /api/predict - {test_case['name']} - Processing Time", True, 
                                    f"Processing time: {processing_time} ms")
                    else:
                        self.log_test(f"POST /api/predict - {test_case['name']} - Processing Time", False, 
                                    f"Invalid processing time: {processing_time}")
                        
                else:
                    self.log_test(f"POST /api/predict - {test_case['name']} - HTTP Status", False, 
                                f"Expected 200, got {response.status_code}", response.text)
                    
            except requests.exceptions.RequestException as e:
                self.log_test(f"POST /api/predict - {test_case['name']} - Connection", False, 
                            f"Request failed: {str(e)}")

    def test_predict_edge_cases(self):
        """Test POST /api/predict with edge cases"""
        print("🧪 Testing POST /api/predict edge cases...")
        
        # Test 1: Empty symptoms list
        try:
            payload = {"symptoms": []}
            response = requests.post(f"{self.base_url}/predict", 
                                   json=payload, timeout=30)
            
            if response.status_code == 400:
                self.log_test("POST /api/predict - Empty Symptoms - Error Handling", True, 
                            "Correctly returned 400 for empty symptoms")
            else:
                self.log_test("POST /api/predict - Empty Symptoms - Error Handling", False, 
                            f"Expected 400, got {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            self.log_test("POST /api/predict - Empty Symptoms - Connection", False, 
                        f"Request failed: {str(e)}")
        
        # Test 2: Unknown symptoms
        try:
            payload = {"symptoms": ["unknown_symptom_xyz", "another_fake_symptom"]}
            response = requests.post(f"{self.base_url}/predict", 
                                   json=payload, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                # Should still return predictions even with unknown symptoms
                if 'predictions' in data and len(data['predictions']) == 5:
                    self.log_test("POST /api/predict - Unknown Symptoms - Graceful Handling", True, 
                                "Gracefully handled unknown symptoms")
                else:
                    self.log_test("POST /api/predict - Unknown Symptoms - Graceful Handling", False, 
                                "Did not handle unknown symptoms gracefully")
            else:
                self.log_test("POST /api/predict - Unknown Symptoms - HTTP Status", False, 
                            f"Expected 200, got {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            self.log_test("POST /api/predict - Unknown Symptoms - Connection", False, 
                        f"Request failed: {str(e)}")
        
        # Test 3: Large number of symptoms (stress test)
        try:
            # Create a list with many symptoms (some real, some fake)
            large_symptom_list = ["fever", "cough", "headache"] * 20  # 60 symptoms
            payload = {"symptoms": large_symptom_list}
            response = requests.post(f"{self.base_url}/predict", 
                                   json=payload, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                if 'predictions' in data and len(data['predictions']) == 5:
                    self.log_test("POST /api/predict - Large Symptoms List - Performance", True, 
                                f"Handled {len(large_symptom_list)} symptoms successfully")
                else:
                    self.log_test("POST /api/predict - Large Symptoms List - Performance", False, 
                                "Failed to handle large symptoms list")
            else:
                self.log_test("POST /api/predict - Large Symptoms List - HTTP Status", False, 
                            f"Expected 200, got {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            self.log_test("POST /api/predict - Large Symptoms List - Connection", False, 
                        f"Request failed: {str(e)}")

    def test_invalid_requests(self):
        """Test invalid request formats"""
        print("🧪 Testing invalid request formats...")
        
        # Test 1: Invalid JSON for predict endpoint
        try:
            response = requests.post(f"{self.base_url}/predict", 
                                   data="invalid json", timeout=30)
            
            if response.status_code in [400, 422]:
                self.log_test("POST /api/predict - Invalid JSON - Error Handling", True, 
                            f"Correctly returned {response.status_code} for invalid JSON")
            else:
                self.log_test("POST /api/predict - Invalid JSON - Error Handling", False, 
                            f"Expected 400/422, got {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            self.log_test("POST /api/predict - Invalid JSON - Connection", False, 
                        f"Request failed: {str(e)}")
        
        # Test 2: Missing symptoms field
        try:
            payload = {"not_symptoms": ["fever"]}
            response = requests.post(f"{self.base_url}/predict", 
                                   json=payload, timeout=30)
            
            if response.status_code in [400, 422]:
                self.log_test("POST /api/predict - Missing Field - Error Handling", True, 
                            f"Correctly returned {response.status_code} for missing symptoms field")
            else:
                self.log_test("POST /api/predict - Missing Field - Error Handling", False, 
                            f"Expected 400/422, got {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            self.log_test("POST /api/predict - Missing Field - Connection", False, 
                        f"Request failed: {str(e)}")

    def run_all_tests(self):
        """Run all tests"""
        print(f"🚀 Starting Disease Prediction API Tests")
        print(f"📍 Testing against: {self.base_url}")
        print("=" * 60)
        
        # Run all test methods
        self.test_get_symptoms()
        self.test_get_model_info()
        self.test_predict_valid_symptoms()
        self.test_predict_edge_cases()
        self.test_invalid_requests()
        
        # Print summary
        self.print_summary()
    
    def print_summary(self):
        """Print test summary"""
        print("=" * 60)
        print("📊 TEST SUMMARY")
        print("=" * 60)
        
        total_tests = len(self.test_results)
        passed_tests = sum(1 for result in self.test_results if result['success'])
        failed_tests = total_tests - passed_tests
        
        print(f"Total Tests: {total_tests}")
        print(f"✅ Passed: {passed_tests}")
        print(f"❌ Failed: {failed_tests}")
        print(f"Success Rate: {(passed_tests/total_tests)*100:.1f}%")
        
        if failed_tests > 0:
            print("\n🔍 FAILED TESTS:")
            for result in self.test_results:
                if not result['success']:
                    print(f"  ❌ {result['test_name']}: {result['details']}")
        
        print("\n" + "=" * 60)
        
        return passed_tests, failed_tests

if __name__ == "__main__":
    print("🧬 Disease Prediction API Testing Suite")
    print(f"🌐 Backend URL: {API_BASE_URL}")
    print()
    
    tester = DiseaseAPITester()
    tester.run_all_tests()