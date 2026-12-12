# product_eda.py - Pandas Exploratory Analysis: E-commerce Product Catalogue
import pandas as pd
import numpy as np

class EDAError(Exception):
    pass

def load_catalogue(filepath_or_df):
    if isinstance(filepath_or_df, str):
        if not filepath_or_df.endswith('.csv'):
            raise EDAError("Only CSV supported")
        try:
            df = pd.read_csv(filepath_or_df)
        except FileNotFoundError:
            raise EDAError("File not found")
    elif isinstance(filepath_or_df, pd.DataFrame):
        df = filepath_or_df.copy()
    else:
        raise EDAError("Input must be CSV path or DataFrame")
    if df.empty:
        raise EDAError("Empty dataframe")
    return df

def clean_catalogue(df):
    if df.empty:
        raise EDAError("Empty dataframe")
    df = df.copy()
    required = ['product_id','product_name','category','price','stock','rating','reviews_count']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise EDAError(f"Missing columns: {missing}")
    df = df.drop_duplicates(subset=['product_id'])
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    df['stock'] = pd.to_numeric(df['stock'], errors='coerce')
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    df['reviews_count'] = pd.to_numeric(df['reviews_count'], errors='coerce')
    df = df.dropna(subset=['price','product_id'])
    df = df[df['price'] > 0]
    df = df[df['stock'] >= 0]
    df = df[(df['rating'] >= 0) & (df['rating'] <= 5)]
    df['category'] = df['category'].fillna('Unknown')
    df['product_name'] = df['product_name'].fillna('Unknown Product')
    df['stock'] = df['stock'].fillna(0)
    df['rating'] = df['rating'].fillna(0)
    df['reviews_count'] = df['reviews_count'].fillna(0)
    return df.reset_index(drop=True)

def category_summary(df):
    if df.empty:
        raise EDAError("Empty dataframe")
    summary = df.groupby('category').agg(
        product_count=('product_id','count'),
        avg_price=('price','mean'),
        median_price=('price','median'),
        min_price=('price','min'),
        max_price=('price','max'),
        total_stock=('stock','sum'),
        avg_rating=('rating','mean'),
        total_reviews=('reviews_count','sum'),
    ).reset_index().sort_values('product_count', ascending=False)
    summary['total_inventory_value'] = summary.apply(
        lambda r: round(float(df[df['category']==r['category']]['price'].mul(df[df['category']==r['category']]['stock']).sum()),2), axis=1)
    summary['avg_price'] = summary['avg_price'].round(2)
    summary['avg_rating'] = summary['avg_rating'].round(2)
    summary['median_price'] = summary['median_price'].round(2)
    return summary

def price_distribution(df):
    bins = [0, 500, 1000, 5000, 10000, 50000, float('inf')]
    labels = ['0-500','501-1000','1001-5000','5001-10000','10001-50000','50000+']
    df = df.copy()
    df['price_range'] = pd.cut(df['price'], bins=bins, labels=labels)
    dist = df.groupby('price_range', observed=True).agg(
        count=('product_id','count'),
        avg_rating=('rating','mean'),
        avg_price=('price','mean')
    ).reset_index()
    dist['percentage'] = round(dist['count']/dist['count'].sum()*100, 2)
    dist['avg_rating'] = dist['avg_rating'].round(2)
    dist['avg_price'] = dist['avg_price'].round(2)
    return dist

def top_products(df, n=10, by='reviews_count'):
    if by not in df.columns:
        raise EDAError(f"Column {by} not found")
    return df.sort_values(by, ascending=False).head(n)[['product_id','product_name','category','price','rating',by]]

def stock_analysis(df):
    if df.empty:
        raise EDAError("Empty dataframe")
    out_of_stock = int(len(df[df['stock']==0]))
    low_stock = int(len(df[(df['stock']>0) & (df['stock']<10)]))
    return {
        'total_products': int(len(df)),
        'out_of_stock': out_of_stock,
        'low_stock_lt_10': low_stock,
        'out_of_stock_pct': round(out_of_stock/len(df)*100,2) if len(df)>0 else 0,
        'total_inventory_value': round(float((df['price']*df['stock']).sum()),2),
        'avg_price': round(float(df['price'].mean()),2),
        'median_price': round(float(df['price'].median()),2),
        'price_std': round(float(df['price'].std()),2),
        'avg_rating': round(float(df['rating'].mean()),2),
        'correlation_price_rating': round(float(df['price'].corr(df['rating'])),3) if len(df)>1 else 0,
        'correlation_price_reviews': round(float(df['price'].corr(df['reviews_count'])),3) if len(df)>1 else 0
    }

def detect_outliers(df, column='price'):
    if column not in df.columns:
        raise EDAError(f"Column {column} not found")
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = df[(df[column] < lower) | (df[column] > upper)]
    return outliers, float(lower), float(upper)

def profile_data(df):
    return {
        'rows': int(len(df)),
        'columns': list(df.columns),
        'missing_values': df.isnull().sum().to_dict(),
        'dtypes': {k: str(v) for k, v in df.dtypes.to_dict().items()},
        'memory_mb': round(float(df.memory_usage(deep=True).sum() / 1024 / 1024), 2),
        'price_stats': df['price'].describe().to_dict() if 'price' in df.columns else {}
    }

def run_full_eda(csv_path='products.csv'):
    df = load_catalogue(csv_path)
    df = clean_catalogue(df)
    print("=== PROFILE ===")
    print(profile_data(df))
    print("\n=== CATEGORY SUMMARY ===")
    print(category_summary(df).to_string())
    print("\n=== PRICE DISTRIBUTION ===")
    print(price_distribution(df).to_string())
    print("\n=== STOCK ANALYSIS ===")
    print(stock_analysis(df))
    print("\n=== TOP 10 BY REVIEWS ===")
    print(top_products(df, 10, 'reviews_count').to_string())
    print("\n=== OUTLIERS ===")
    out, lo, hi = detect_outliers(df)
    print(f"Outliers: {len(out)} | Lower: {lo:.2f} | Upper: {hi:.2f}")
    return df

if __name__ == "__main__":
    run_full_eda()
