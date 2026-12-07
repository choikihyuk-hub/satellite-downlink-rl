"""global-land-mask의 1km 지도(약 1GB)를 0.1° 격자(약 6.5MB)로 줄여 land_mask_0p1deg.npy로 저장한다.

학습 프로세스마다 1GB 지도를 올리면 메모리가 부족해서, 한 번만 실행해 작은 지도를 만든다.
격자 칸의 중심점이 육지인지로 판단한다 (위성이 1분에 약 450km 이동하므로 11km 해상도면 충분).

실행: python make_land_mask.py
"""

import os

import numpy as np
from global_land_mask import globe

GRID_DEGREES = 0.1
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "land_mask_0p1deg.npy")

if __name__ == "__main__":
    latitude_centers = -90 + GRID_DEGREES / 2 + GRID_DEGREES * np.arange(int(180 / GRID_DEGREES))
    longitude_centers = -180 + GRID_DEGREES / 2 + GRID_DEGREES * np.arange(int(360 / GRID_DEGREES))
    land_rows = []
    for latitude in latitude_centers:
        land_rows.append(globe.is_land(np.full_like(longitude_centers, latitude), longitude_centers))
    land_mask = np.array(land_rows, dtype=bool)  # [위도 칸, 경도 칸]
    np.save(OUTPUT_PATH, land_mask)
    print(f"saved {OUTPUT_PATH}: shape={land_mask.shape}, land fraction={land_mask.mean():.3f}")
