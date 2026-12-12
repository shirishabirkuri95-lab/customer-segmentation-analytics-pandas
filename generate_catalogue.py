import pandas as pd
import numpy as np
import random

np.random.seed(42)
n = 20000
categories = ['Electronics','Fashion','Home & Kitchen','Beauty','Sports','Grocery']
brands = ['BrandA','BrandB','BrandC','BrandD']

data = {
    'product_id': [f"P{i:05d}" for i in range(1, n+1)],
    'product_name': [f"Product {i} {random.choice(categories)}" for i in range(1, n+1)],
    'category': [random.choice(categories) for _ in range(n)],
    'price': np.random.lognormal(mean=7, sigma=1.0, size=n).round(2),
    'stock': np.random.randint(0, 500, size=n),
    'rating': np.random.uniform(1, 5, size=n).round(1),
    'reviews_count': np.random.randint(0, 5000, size=n),
    'brand': [random.choice(brands) for _ in range(n)]
}
df = pd.DataFrame(data)
df.to_csv('products.csv', index=False)
print(f"Generated {len(df)} products -> products.csv")
print(df.head())
print(df.describe())
