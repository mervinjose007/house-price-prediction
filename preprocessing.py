import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

class HouseDataPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, scale_features=True):
        self.scale_features = scale_features
        self.scaler = StandardScaler()
        self.feature_names_ = None
    def fit(self, X, y=None):
        X_transformed = self._engineer_features(X)
        if self.scale_features:
            self.scaler.fit(X_transformed)
        self.feature_names_ = X_transformed.columns.tolist()
        return self
    def transform(self, X):
        X_transformed = self._engineer_features(X)
        if self.scale_features:
            X_scaled = self.scaler.transform(X_transformed)
            return pd.DataFrame(X_scaled, columns=self.feature_names_,
                                index=X_transformed.index)
        return X_transformed    
    def _engineer_features(self, X):
        X = X.copy()
        drop_cols = ['id', 'date']
        X.drop(columns=[c for c in drop_cols if c in X.columns], inplace=True)
        if 'yr_built' in X.columns:
            X['house_age'] = 2024 - X['yr_built']
            X.drop(columns=['yr_built'], inplace=True)
        if 'yr_renovated' in X.columns:
            X['is_renovated'] = (X['yr_renovated'] > 0).astype(int)
            X['years_since_renovated'] = X.apply(
                lambda row: 2024 - row['yr_renovated']
                if row['yr_renovated'] > 0 else row.get('house_age', 0), axis=1
            )
            X.drop(columns=['yr_renovated'], inplace=True)
        if 'bedrooms' in X.columns and 'bathrooms' in X.columns:
            X['total_rooms'] = X['bedrooms'] + X['bathrooms']
            X['bed_bath_ratio'] = X['bedrooms'] / (X['bathrooms'] + 1)
        if 'sqft_living' in X.columns and 'sqft_lot' in X.columns:
            X['sqft_ratio'] = X['sqft_living'] / (X['sqft_lot'] + 1)
        if 'sqft_living' in X.columns and 'sqft_above' in X.columns:
            X['basement_sqft'] = X['sqft_living'] - X['sqft_above']
        log_cols = ['sqft_living', 'sqft_lot', 'sqft_above',
                    'sqft_living15', 'sqft_lot15']
        for col in log_cols:
            if col in X.columns:
                X[col] = np.log1p(X[col])
        return X
    


