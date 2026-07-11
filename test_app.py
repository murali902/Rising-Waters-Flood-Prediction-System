import requests
import json

BASE_URL = 'http://127.0.0.1:5000'

def test_homepage():
    print("Testing GET / ...")
    r = requests.get(f"{BASE_URL}/")
    print(f"Status Code: {r.status_code}")
    assert r.status_code == 200, "Homepage failed to load"
    print("Homepage loads successfully.\n")

def test_predict_scenario_1():
    print("Testing POST /predict for Scenario 1 (Early Flood Warning)...")
    payload = {
        "Region": "Scenario 1: District 4 - Lower Basin",
        "AnnualRainfall": 3600,
        "MonsoonRainfall": 2900,
        "CloudVisibility": 1.5,
        "WetDays": 85,
        "PreviousFloods": 4,
        "RiverLevel": 8.5,
        "DrainageEfficiency": 2.5
    }
    r = requests.post(f"{BASE_URL}/predict", json=payload)
    print(f"Status Code: {r.status_code}")
    print("Response JSON:")
    print(json.dumps(r.json(), indent=2))
    assert r.status_code == 200, "Prediction failed"
    result = r.json()
    assert result['success'] is True, "Prediction call failed"
    assert result['result']['prediction'] == 1, "Scenario 1 should predict Flood (1)"
    print("Scenario 1 predictions verified successfully.\n")

def test_predict_scenario_2():
    print("Testing POST /predict for Scenario 2 (Resource Allocation)...")
    payload = {
        "Region": "Scenario 2: High-Risk Northern Delta",
        "AnnualRainfall": 4200,
        "MonsoonRainfall": 3400,
        "CloudVisibility": 2.0,
        "WetDays": 92,
        "PreviousFloods": 6,
        "RiverLevel": 9.2,
        "DrainageEfficiency": 3.5
    }
    r = requests.post(f"{BASE_URL}/predict", json=payload)
    print(f"Status Code: {r.status_code}")
    print("Response JSON:")
    print(json.dumps(r.json(), indent=2))
    assert r.status_code == 200, "Prediction failed"
    result = r.json()
    assert result['success'] is True, "Prediction call failed"
    assert result['result']['prediction'] == 1, "Scenario 2 should predict Flood (1)"
    print("Scenario 2 predictions verified successfully.\n")

def test_history():
    print("Testing GET /api/history ...")
    r = requests.get(f"{BASE_URL}/api/history")
    print(f"Status Code: {r.status_code}")
    history = r.json()
    print(f"History list length: {len(history)}")
    assert len(history) >= 2, "History should record the past two predictions"
    print("History verified successfully.\n")

if __name__ == '__main__':
    try:
        test_homepage()
        test_predict_scenario_1()
        test_predict_scenario_2()
        test_history()
        print("ALL TESTS PASSED SUCCESSFULLY!")
    except Exception as e:
        print(f"TEST RUN ENCOUNTERED AN ERROR: {e}")
