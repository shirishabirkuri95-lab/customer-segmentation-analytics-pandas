import pytest
import pandas as pd
from product_eda import *

@pytest.fixture
def df():
    return pd.DataFrame({
        'product_id': ['P1','P2','P3','P4'],
        'product_name': ['Laptop','T-Shirt','Phone','Mixer'],
        'category': ['Electronics','Fashion','Electronics','Home & Kitchen'],
        'price': [55000, 499, 15000, 2500],
        'stock': [10, 100, 0, 5],
        'rating': [4.5, 4.0, 3.5, 4.8],
        'reviews_count': [500, 200, 100, 50]
    })

def test_clean_removes_negative_price(df):
    df.loc[0, 'price'] = -100
    assert len(clean_catalogue(df)) == 3

def test_clean_removes_invalid_rating(df):
    df.loc[0, 'rating'] = 9.0
    assert len(clean_catalogue(df)) == 3

def test_clean_removes_duplicates(df):
    df2 = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    assert len(clean_catalogue(df2)) == 4

def test_clean_empty():
    with pytest.raises(EDAError):
        clean_catalogue(pd.DataFrame())

def test_missing_columns():
    with pytest.raises(EDAError):
        clean_catalogue(pd.DataFrame({'a': [1]}))

def test_load_invalid_type():
    with pytest.raises(EDAError):
        load_catalogue(123)

def test_category_summary(df):
    s = category_summary(clean_catalogue(df))
    assert 'total_inventory_value' in s.columns
    assert s[s['category']=='Electronics']['product_count'].iloc[0] == 2
    assert s[s['category']=='Electronics']['total_inventory_value'].iloc[0] == 55000*10 + 15000*0

def test_price_distribution_sums_100(df):
    d = price_distribution(clean_catalogue(df))
    assert d['percentage'].sum() == pytest.approx(100, abs=0.1)
    assert 'price_range' in d.columns

def test_stock_analysis(df):
    a = stock_analysis(clean_catalogue(df))
    assert a['total_products'] == 4
    assert a['out_of_stock'] == 1
    assert a['low_stock_lt_10'] == 1
    assert a['total_inventory_value'] == 55000*10 + 499*100 + 2500*5

def test_top_products(df):
    t = top_products(clean_catalogue(df), n=1)
    assert t.iloc[0]['product_id'] == 'P1'
    t2 = top_products(clean_catalogue(df), n=1, by='rating')
    assert t2.iloc[0]['product_id'] == 'P4'

def test_top_invalid_column(df):
    with pytest.raises(EDAError):
        top_products(clean_catalogue(df), by='wrong_col')

def test_outliers():
    df = pd.DataFrame({'price': [100,110,120,130,10000]})
    out, lo, hi = detect_outliers(df)
    assert len(out) == 1
    assert out.iloc[0]['price'] == 10000

def test_profile(df):
    p = profile_data(clean_catalogue(df))
    assert p['rows'] == 4
    assert p['memory_mb'] > 0
    assert 'price' in p['columns']

def test_correlation_range(df):
    a = stock_analysis(clean_catalogue(df))
    assert -1 <= a['correlation_price_rating'] <= 1
