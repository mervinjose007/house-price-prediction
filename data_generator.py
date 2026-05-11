import numpy as np
import pandas as pd
import os

def generate_housing_data(n: int = 5000):
    print(f"Generating {n} synthetic house records...")
    bedrooms = np.random.choice([1, 2, 3, 4, 5, 6], n,p=[0.05, 0.20, 0.35, 0.25, 0.10, 0.05])
    bathrooms = np.round(np.random.uniform(1, bedrooms + 1), 2).clip(1, 7)
    floors= np.random.choice([1.0, 1.5, 2.0, 2.5, 3.0], n,p=[0.45, 0.10, 0.30, 0.05, 0.10])
    grade= np.random.choice(range(4, 13), n,p=[0.02, 0.04, 0.10, 0.20, 0.28,0.18, 0.10, 0.05, 0.03])
    condition  = np.random.choice([1, 2, 3, 4, 5], n,p=[0.02, 0.08, 0.50, 0.30, 0.10])
    waterfront = np.random.choice([0, 1], n, p=[0.97, 0.03])
    view       = np.random.choice([0, 1, 2, 3, 4], n,p=[0.70, 0.10, 0.10, 0.06, 0.04])
    sqft_living  = (bedrooms * 400 + grade * 120+ np.random.normal(0, 300, n)).clip(400, 12000).astype(int)
    sqft_lot     = np.random.lognormal(8.5, 0.9, n).clip(500, 1_500_000).astype(int)
    sqft_above   = (sqft_living * np.random.uniform(0.6, 1.0, n)).astype(int)
    sqft_living15 = (sqft_living + np.random.normal(0, 200, n)).clip(400, 10000).astype(int)
    sqft_lot15   = (sqft_lot * np.random.uniform(0.7, 1.3, n)).clip(500, 500_000).astype(int)
    yr_built     = np.random.randint(1900, 2020, n)
    yr_renovated = np.where(np.random.random(n) < 0.15,np.random.randint(1990, 2023, n),0)
    lat  = np.random.normal(47.5, 0.15, n).clip(47.0, 48.0)
    long = np.random.normal(-122.2, 0.15, n).clip(-122.5, -121.3)
    zipcode = np.random.choice(range(98001, 98200), n)
    price = (
          sqft_living  * 150
        + grade        * 25_000
        + condition    * 8_000
        + bedrooms     * 10_000
        + bathrooms    * 15_000
        + waterfront   * 400_000
        + view         * 30_000
        + (lat - 47.3) * 200_000 
        + np.random.normal(0, 40_000, n)).clip(80_000, 3_000_000).astype(int)
    price = np.where(waterfront == 1, price * 2.5, price).astype(int)
    df = pd.DataFrame({
        'id':           np.arange(1, n + 1),
        'date':         '20230101T000000',
        'price':        price,
        'bedrooms':     bedrooms,
        'bathrooms':    bathrooms,
        'sqft_living':  sqft_living,
        'sqft_lot':     sqft_lot,
        'floors':       floors,
        'waterfront':   waterfront,
        'view':         view,
        'condition':    condition,
        'grade':        grade,
        'sqft_above':   sqft_above,
        'sqft_living15': sqft_living15,
        'sqft_lot15':   sqft_lot15,
        'yr_built':     yr_built,
        'yr_renovated': yr_renovated,
        'zipcode':      zipcode,
        'lat':          lat,
        'long':         long,
    })
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/housing.csv', index=False)
    print(f"Saved {n} records to data/housing.csv")
    print(f"Price range: ${price.min():,} — ${price.max():,}")
    print(f"Mean price:  ${price.mean():,.0f}")
    return df
if __name__ == '__main__':
    df = generate_housing_data(n=5000)
    print("Sample rows:")
    print(df[['price', 'bedrooms', 'bathrooms', 'sqft_living', 'grade','waterfront', 'yr_built']].head())

    