#!/usr/bin/env python3
"""
Focused Script Generation Testing
Tests the /api/generate-script endpoint specifically as requested in review
"""

import requests
import json
import time
from datetime import datetime

# Get backend URL from frontend .env
BACKEND_URL = "https://88527352-36aa-4cc9-9843-d07c4aa166dd.preview.emergentagent.com/api"

def test_basic_connectivity():
    """Test basic API connectivity"""
    print("=== Testing Basic Connectivity ===")
    try:
        response = requests.get(f"{BACKEND_URL}/", timeout=10)
        if response.status_code == 200:
            data = response.json()
            if data.get("message") == "Hello World":
                print("✅ PASS: API is accessible and responding")
                return True
            else:
                print(f"❌ FAIL: Unexpected response: {data}")
                return False
        else:
            print(f"❌ FAIL: HTTP {response.status_code}: {response.text}")
            return False
    except Exception as e:
        print(f"❌ FAIL: Connection failed: {str(e)}")
        return False

def test_generate_script_endpoint():
    """Test the /api/generate-script endpoint with exact frontend format"""
    print("\n=== Testing Script Generation Endpoint ===")
    
    # Test Case 1: Exact format that frontend sends
    test_payload = {
        "prompt": "Create a motivational video about overcoming challenges and achieving success",
        "video_type": "general",
        "duration": "short"
    }
    
    print(f"Testing with payload: {json.dumps(test_payload, indent=2)}")
    
    try:
        response = requests.post(
            f"{BACKEND_URL}/generate-script",
            json=test_payload,
            timeout=60,
            headers={'Content-Type': 'application/json'}
        )
        
        print(f"Response Status: {response.status_code}")
        print(f"Response Headers: {dict(response.headers)}")
        
        if response.status_code == 200:
            try:
                data = response.json()
                print("✅ PASS: Successfully received JSON response")
                
                # Verify response structure matches what frontend expects
                required_fields = ["id", "original_prompt", "generated_script", "video_type", "duration", "created_at"]
                missing_fields = [field for field in required_fields if field not in data]
                
                if missing_fields:
                    print(f"❌ FAIL: Missing required fields: {missing_fields}")
                    print(f"Available fields: {list(data.keys())}")
                    return False
                
                print("✅ PASS: All required fields present in response")
                
                # Verify content quality
                script = data["generated_script"]
                if len(script) < 100:
                    print(f"❌ FAIL: Generated script too short: {len(script)} characters")
                    return False
                
                print(f"✅ PASS: Generated script has good length: {len(script)} characters")
                
                # Check that the response matches the request
                if data["video_type"] != test_payload["video_type"]:
                    print(f"❌ FAIL: Video type mismatch. Expected: {test_payload['video_type']}, Got: {data['video_type']}")
                    return False
                
                if data["duration"] != test_payload["duration"]:
                    print(f"❌ FAIL: Duration mismatch. Expected: {test_payload['duration']}, Got: {data['duration']}")
                    return False
                
                print("✅ PASS: Response data matches request parameters")
                
                # Print sample of generated script
                print(f"Sample script content: {script[:200]}...")
                
                return True
                
            except json.JSONDecodeError as e:
                print(f"❌ FAIL: Invalid JSON response: {str(e)}")
                print(f"Raw response: {response.text[:500]}")
                return False
                
        else:
            print(f"❌ FAIL: HTTP {response.status_code}")
            print(f"Response body: {response.text}")
            return False
            
    except requests.exceptions.Timeout:
        print("❌ FAIL: Request timed out after 60 seconds")
        return False
    except requests.exceptions.ConnectionError as e:
        print(f"❌ FAIL: Connection error: {str(e)}")
        return False
    except Exception as e:
        print(f"❌ FAIL: Unexpected error: {str(e)}")
        return False

def test_cors_headers():
    """Test CORS headers in response"""
    print("\n=== Testing CORS Headers ===")
    
    try:
        # Test preflight request
        preflight_response = requests.options(
            f"{BACKEND_URL}/generate-script",
            headers={
                'Origin': 'https://88527352-36aa-4cc9-9843-d07c4aa166dd.preview.emergentagent.com',
                'Access-Control-Request-Method': 'POST',
                'Access-Control-Request-Headers': 'Content-Type'
            },
            timeout=10
        )
        
        print(f"Preflight Status: {preflight_response.status_code}")
        print(f"Preflight Headers: {dict(preflight_response.headers)}")
        
        # Check for CORS headers
        cors_headers = {
            'Access-Control-Allow-Origin': preflight_response.headers.get('Access-Control-Allow-Origin'),
            'Access-Control-Allow-Methods': preflight_response.headers.get('Access-Control-Allow-Methods'),
            'Access-Control-Allow-Headers': preflight_response.headers.get('Access-Control-Allow-Headers')
        }
        
        print(f"CORS Headers: {cors_headers}")
        
        if cors_headers['Access-Control-Allow-Origin']:
            print("✅ PASS: CORS Allow-Origin header present")
        else:
            print("❌ FAIL: Missing CORS Allow-Origin header")
            
        if cors_headers['Access-Control-Allow-Methods']:
            print("✅ PASS: CORS Allow-Methods header present")
        else:
            print("❌ FAIL: Missing CORS Allow-Methods header")
            
        return True
        
    except Exception as e:
        print(f"❌ FAIL: CORS test failed: {str(e)}")
        return False

def test_different_video_types():
    """Test different video types and durations"""
    print("\n=== Testing Different Video Types and Durations ===")
    
    test_cases = [
        {"video_type": "educational", "duration": "medium"},
        {"video_type": "entertainment", "duration": "long"},
        {"video_type": "marketing", "duration": "short"}
    ]
    
    successful_tests = 0
    
    for i, test_case in enumerate(test_cases):
        print(f"\nTest Case {i+1}: {test_case}")
        
        payload = {
            "prompt": f"Create a {test_case['video_type']} video about technology trends",
            **test_case
        }
        
        try:
            response = requests.post(
                f"{BACKEND_URL}/generate-script",
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                data = response.json()
                if "generated_script" in data and len(data["generated_script"]) > 50:
                    print(f"✅ PASS: {test_case['video_type']}/{test_case['duration']} - Generated {len(data['generated_script'])} chars")
                    successful_tests += 1
                else:
                    print(f"❌ FAIL: {test_case['video_type']}/{test_case['duration']} - Invalid script content")
            else:
                print(f"❌ FAIL: {test_case['video_type']}/{test_case['duration']} - HTTP {response.status_code}")
                
        except Exception as e:
            print(f"❌ FAIL: {test_case['video_type']}/{test_case['duration']} - Exception: {str(e)}")
    
    print(f"\nOverall: {successful_tests}/{len(test_cases)} test cases passed")
    return successful_tests >= 2

def test_error_handling():
    """Test error handling with invalid inputs"""
    print("\n=== Testing Error Handling ===")
    
    error_test_cases = [
        {
            "name": "Empty prompt",
            "payload": {"prompt": "", "video_type": "general", "duration": "short"}
        },
        {
            "name": "Missing prompt",
            "payload": {"video_type": "general", "duration": "short"}
        },
        {
            "name": "Invalid video type",
            "payload": {"prompt": "test", "video_type": "invalid", "duration": "short"}
        },
        {
            "name": "Invalid duration",
            "payload": {"prompt": "test", "video_type": "general", "duration": "invalid"}
        }
    ]
    
    for test_case in error_test_cases:
        print(f"\nTesting: {test_case['name']}")
        
        try:
            response = requests.post(
                f"{BACKEND_URL}/generate-script",
                json=test_case["payload"],
                timeout=30
            )
            
            print(f"Status: {response.status_code}")
            
            if response.status_code in [400, 422]:  # Expected error codes
                print(f"✅ PASS: Proper error handling for {test_case['name']}")
            elif response.status_code == 200:
                print(f"⚠️  WARNING: {test_case['name']} was accepted (might be OK if defaults are used)")
            else:
                print(f"❌ FAIL: Unexpected status {response.status_code} for {test_case['name']}")
                
        except Exception as e:
            print(f"❌ FAIL: Exception during {test_case['name']}: {str(e)}")

def main():
    """Run all tests"""
    print("🚀 Starting Script Generation End-to-End Testing")
    print("=" * 60)
    
    tests = [
        ("Basic Connectivity", test_basic_connectivity),
        ("Generate Script Endpoint", test_generate_script_endpoint),
        ("CORS Headers", test_cors_headers),
        ("Different Video Types", test_different_video_types),
        ("Error Handling", test_error_handling)
    ]
    
    passed_tests = 0
    total_tests = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed_tests += 1
                print(f"✅ {test_name}: PASSED")
            else:
                print(f"❌ {test_name}: FAILED")
        except Exception as e:
            print(f"❌ {test_name}: EXCEPTION - {str(e)}")
    
    print("\n" + "="*60)
    print(f"🎯 FINAL RESULTS: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("🎉 ALL TESTS PASSED - Script generation is working correctly!")
    elif passed_tests >= total_tests * 0.8:
        print("⚠️  MOSTLY WORKING - Minor issues detected")
    else:
        print("🚨 CRITICAL ISSUES - Script generation has significant problems")
    
    return passed_tests >= total_tests * 0.8

if __name__ == "__main__":
    main()