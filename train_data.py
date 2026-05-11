import pandas as pd
import numpy as np
import pickle
import json
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
import sys
import os
from preprocessing import HouseDataPreprocessor




def load_data(filepath):
    df = pd.read_csv(filepath)
    print(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
    df.fillna(df.median(numeric_only=True), inplace=True)
    if 'price' in df.columns:
        mean, std = df['price'].mean(), df['price'].std()
        before = len(df)
        df = df[(df['price'] > mean - 3 * std) & (df['price'] < mean + 3 * std)]
        print(f"Removed {before - len(df)} outlier rows from target.")
    return df
def build_pipeline(model):
    return Pipeline([
        ('preprocessor', HouseDataPreprocessor(scale_features=True)),
        ('model', model)
    ])

def train_and_select_best_model(X, y):
    models = {
        'LinearRegression': LinearRegression(),
        'Ridge':            Ridge(alpha=10.0),
        'Lasso':            Lasso(alpha=0.01, max_iter=5000),
        'ElasticNet':       ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000),
    }
    results = {}
    for name, model in models.items():
        pipeline = build_pipeline(model)
        scores = cross_val_score(pipeline, X, y, cv=5, scoring='r2', n_jobs=-1)
        results[name] = {
            'mean_r2': round(float(scores.mean()), 4),
            'std_r2':  round(float(scores.std()), 4),
            'scores':  scores.tolist()
        }
        print(f"  {name:<20} R² = {scores.mean():.4f} ± {scores.std():.4f}")
    best_name = max(results, key=lambda k: results[k]['mean_r2'])
    print(f"Best Model: {best_name} (R² = {results[best_name]['mean_r2']})")
    best_pipeline = build_pipeline(models[best_name])
    best_pipeline.fit(X, y)
    with open('model.pkl', 'wb') as f:
        pickle.dump(best_pipeline, f)
    print("Model saved to model.pkl")
    with open('cv_results.json', 'w') as f:
        json.dump({'best_model': best_name, 'results': results}, f, indent=2)
    return best_pipeline, results, best_name
if __name__ == '__main__':
    import os
    if not os.path.exists('data/housing.csv'):
        print("data/housing.csv not found.")
        print("Auto-generating synthetic dataset...\n")
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from data_generator import generate_housing_data
        generate_housing_data(n=5000)
    df = load_data('data/housing.csv')
    X = df.drop(columns=['price'])
    y = np.log1p(df['price'])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_test.to_csv('data/X_test.csv', index=False)
    y_test.to_csv('data/y_test.csv', index=False)
    X_train.to_csv('data/X_train.csv', index=False)
    y_train.to_csv('data/y_train.csv', index=False)

    best_model, results, best_name = train_and_select_best_model(X_train, y_train)

        





