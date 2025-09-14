"""
Machine Learning Models for IPL Analytics Platform
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
import lightgbm as lgb

class MatchWinPredictor:
    """
    Predicts the winner of a match based on teams, venue, and other features
    """
    
    def __init__(self):
        self.model = None
        self.encoders = {}
        self.features = []
        
    def train(self, matches_df):
        """
        Train the match prediction model
        """
        # Prepare data
        match_data = pd.DataFrame({
            'match_id': matches_df['match_id'],
            'venue': matches_df['venue'],
            'batting_team': matches_df['batting_team'], 
            'bowling_team': matches_df['bowling_team'],
            'toss_winner': matches_df['toss_winner'],
            'toss_decision': matches_df['toss_decision'],
            'winner': matches_df['match_won_by']
        }).dropna(subset=['winner'])
        
        # Encode categorical features
        self.features = ['venue', 'batting_team', 'bowling_team', 'toss_winner', 'toss_decision']
        
        for feature in self.features:
            self.encoders[feature] = LabelEncoder()
            match_data[feature] = self.encoders[feature].fit_transform(match_data[feature])
        
        # Create target variable
        match_data['result'] = (match_data['winner'] == match_data['batting_team']).astype(int)
        
        # Split data
        X = match_data[self.features]
        y = match_data['result']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
        
        # Calculate and return accuracy
        accuracy = self.model.score(X_test, y_test)
        return accuracy
    
    def predict(self, venue, team1, team2, toss_winner, toss_decision):
        """
        Predict the outcome of a match
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Encode inputs
        encoded_venue = self.encoders['venue'].transform([venue])[0]
        encoded_team1 = self.encoders['batting_team'].transform([team1])[0]
        encoded_team2 = self.encoders['bowling_team'].transform([team2])[0]
        encoded_toss_winner = self.encoders['toss_winner'].transform([toss_winner])[0]
        encoded_toss_decision = self.encoders['toss_decision'].transform([toss_decision])[0]
        
        # Create feature vector for team1 batting
        X_team1_batting = np.array([[
            encoded_venue, 
            encoded_team1, 
            encoded_team2, 
            encoded_toss_winner,
            encoded_toss_decision
        ]])
        
        # Create feature vector for team2 batting
        X_team2_batting = np.array([[
            encoded_venue, 
            encoded_team2, 
            encoded_team1, 
            encoded_toss_winner,
            encoded_toss_decision
        ]])
        
        # Predict probabilities
        team1_win_prob = self.model.predict_proba(X_team1_batting)[0][1]
        team2_win_prob = self.model.predict_proba(X_team2_batting)[0][1]
        
        # Normalize to sum to 1
        total_prob = team1_win_prob + team2_win_prob
        team1_win_prob = team1_win_prob / total_prob
        team2_win_prob = team2_win_prob / total_prob
        
        return {
            team1: team1_win_prob * 100,
            team2: team2_win_prob * 100
        }
    
    def save(self, model_path='../models/match_win_predictor.joblib'):
        """
        Save the trained model
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        model_data = {
            'model': self.model,
            'encoders': self.encoders,
            'features': self.features
        }
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model_data, model_path)
    
    def load(self, model_path='../models/match_win_predictor.joblib'):
        """
        Load a trained model
        """
        if not os.path.exists(model_path):
            raise ValueError(f"Model file {model_path} not found.")
        
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.encoders = model_data['encoders']
        self.features = model_data['features']


class FirstInningsScorePredictor:
    """
    Predicts the first innings score based on teams and venue
    """
    
    def __init__(self):
        self.model = None
        self.encoders = {}
        self.features = []
        
    def train(self, df):
        """
        Train the score prediction model
        """
        # Prepare data
        score_df = df[df['innings'] == 1].groupby('match_id').agg(
            batting_team=('batting_team', 'first'),
            bowling_team=('bowling_team', 'first'),
            venue=('venue', 'first'),
            total_runs=('team_runs', 'max')
        ).reset_index()
        
        self.features = ['batting_team', 'bowling_team', 'venue']
        
        # Encode categorical features
        for col in self.features:
            if col in score_df.columns and score_df[col].dtype == 'object':
                self.encoders[col] = LabelEncoder()
                score_df[col] = self.encoders[col].fit_transform(score_df[col])
        
        X = score_df[self.features]
        y = score_df['total_runs']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        self.model = lgb.LGBMRegressor(random_state=42, n_estimators=200)
        self.model.fit(X_train, y_train)
        
        # Calculate and return RMSE
        y_pred = self.model.predict(X_test)
        rmse = np.sqrt(np.mean((y_pred - y_test)**2))
        return rmse
    
    def predict(self, venue, batting_team, bowling_team):
        """
        Predict the first innings score
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Encode inputs
        encoded_venue = self.encoders['venue'].transform([venue])[0]
        encoded_batting_team = self.encoders['batting_team'].transform([batting_team])[0]
        encoded_bowling_team = self.encoders['bowling_team'].transform([bowling_team])[0]
        
        # Create feature vector
        X = np.array([[encoded_batting_team, encoded_bowling_team, encoded_venue]])
        
        # Predict score
        predicted_score = self.model.predict(X)[0]
        
        return round(predicted_score)
    
    def save(self, model_path='../models/first_innings_score_predictor.joblib'):
        """
        Save the trained model
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        model_data = {
            'model': self.model,
            'encoders': self.encoders,
            'features': self.features
        }
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model_data, model_path)
    
    def load(self, model_path='../models/first_innings_score_predictor.joblib'):
        """
        Load a trained model
        """
        if not os.path.exists(model_path):
            raise ValueError(f"Model file {model_path} not found.")
        
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.encoders = model_data['encoders']
        self.features = model_data['features']
