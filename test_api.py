#!/usr/bin/env python3
import json
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

if __name__ == "__main__":
    from app import app
    with app.test_client() as client:
        response = client.get("/api/data")
        data = response.get_json()
        print(json.dumps(data, indent=2))
