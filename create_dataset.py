"""
create_dataset.py
==================
Generates a synthetic air pollution dataset with 1000 rows.

Pollution_Status is assigned to one dominant pollution type from:
  - Dust_pollution
  - NO2_pollution
  - CO2_pollution
  - CH4_pollution

Assignment rules:
  1. Dust >= 3000 -> Dust_pollution
  2. NO2 >= 150  -> NO2_pollution
  3. CO2 >= 100  -> CO2_pollution
  4. CH4 >= 300  -> CH4_pollution
  5. Otherwise, choose the sensor with the highest scaled ratio to its threshold.

Run this file before training the model.
"""

import pandas as pd
import numpy as np
import os
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(BASE_DIR, "pollution_dataset.csv")

np.random.seed(42)
NUM_ROWS = 1000

# Sensor sampling ranges
# Dust: sampled 500 to 4500
# NO2: sampled 20 to 250
# CO2: sampled 10 to 180
# CH4: sampled 50 to 500
dust = np.random.uniform(500, 4500, NUM_ROWS)
no2 = np.random.uniform(20, 250, NUM_ROWS)
co2 = np.random.uniform(10, 180, NUM_ROWS)
ch4 = np.random.uniform(50, 500, NUM_ROWS)

pollution_status = np.full(NUM_ROWS, "Normal", dtype=object)
mask_dust = dust >= 3000
pollution_status[mask_dust] = "Dust_pollution"
mask_no2 = (~mask_dust) & (no2 >= 150)
pollution_status[mask_no2] = "NO2_pollution"
mask_co2 = (~mask_dust) & (~mask_no2) & (co2 >= 100)
pollution_status[mask_co2] = "CO2_pollution"
mask_ch4 = (~mask_dust) & (~mask_no2) & (~mask_co2) & (ch4 >= 300)
pollution_status[mask_ch4] = "CH4_pollution"

# Assign one dominant pollution type for any remaining rows
remaining = np.where(pollution_status == "Normal")[0]
if remaining.size > 0:
    ratios = np.vstack([
        dust[remaining] / 3000.0,
        no2[remaining] / 150.0,
        co2[remaining] / 100.0,
        ch4[remaining] / 300.0,
    ]).T
    dominant_index = np.argmax(ratios, axis=1)
    dominant_labels = np.array(["Dust_pollution", "NO2_pollution", "CO2_pollution", "CH4_pollution"])
    pollution_status[remaining] = dominant_labels[dominant_index]

# Build DataFrame with exactly four pollution classes
f = pd.DataFrame({
    "Dust": np.round(dust, 2),
    "NO2": np.round(no2, 2),
    "CO2": np.round(co2, 2),
    "CH4": np.round(ch4, 2),
    "Pollution_Status": pollution_status,
})

logger.info("Dataset created with %d rows.", len(f))
logger.info("Label distribution:\n%s", f["Pollution_Status"].value_counts().to_string())

f.to_csv(OUTPUT_PATH, index=False)
logger.info("Dataset saved to: %s", OUTPUT_PATH)
print(f"\n✅ Dataset saved → {OUTPUT_PATH}")
print(f.head(10).to_string(index=False))
