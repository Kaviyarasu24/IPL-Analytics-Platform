"""
Analytics Utilities for IPL Data Analysis Platform
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import lightgbm as lgb

def create_team_statistics(matches_df):
    """
    Generate team-level statistics from match data
    """
    # Get all unique teams from batting and bowling teams
    batting_teams = set(matches_df['batting_team'].unique())
    bowling_teams = set(matches_df['bowling_team'].unique())
    all_teams = list(batting_teams.union(bowling_teams))
    
    # Basic team statistics - wins
    team_wins = matches_df.groupby('match_won_by').size().reset_index()
    team_wins.columns = ['Team', 'Matches_Won']
    
    # Create comprehensive team stats with all teams
    team_stats = pd.DataFrame({'Team': all_teams})
    team_stats = team_stats.merge(team_wins, on='Team', how='left')
    team_stats['Matches_Won'] = team_stats['Matches_Won'].fillna(0)
    
    # Calculate total matches played and win rate for each team
    win_rates = []
    total_matches = []
    
    for team in team_stats['Team']:
        # Get all matches for this team (either batting or bowling)
        team_matches = matches_df[(matches_df['batting_team'] == team) | (matches_df['bowling_team'] == team)]
        total_match_count = len(team_matches)
        total_matches.append(total_match_count)
        
        # Calculate win rate
        wins = team_stats.loc[team_stats['Team'] == team, 'Matches_Won'].values[0]
        win_rate = wins / total_match_count if total_match_count > 0 else 0
        win_rates.append(win_rate)
    
    team_stats['Total_Matches'] = total_matches
    team_stats['Win_Rate'] = win_rates
    
    return team_stats

def create_batting_statistics(df):
    """
    Generate batsman-level statistics
    """
    # Get total runs scored by each batsman
    runs_stats = df.groupby(['batting_team', 'batter'])['runs_batter'].sum().reset_index()
    
    # Get total balls faced by each batsman (only valid balls)
    balls_stats = df[df['valid_ball'] == 1].groupby(['batting_team', 'batter']).size().reset_index()
    balls_stats.columns = ['batting_team', 'batter', 'balls_faced']
    
    # Merge runs and balls data
    batting_stats = runs_stats.merge(balls_stats, on=['batting_team', 'batter'], how='left')
    batting_stats.columns = ['Team', 'Batsman', 'Total_Runs', 'Balls_Faced']
    
    # Calculate strike rate (runs per 100 balls)
    batting_stats['Balls_Faced'] = batting_stats['Balls_Faced'].fillna(0)
    batting_stats['Strike_Rate'] = (batting_stats['Total_Runs'] / batting_stats['Balls_Faced'] * 100).fillna(0)
    
    # Calculate batting average (need to get out data)
    dismissals = df[df['wicket_kind'].notna()].groupby(['batting_team', 'player_out']).size().reset_index()
    dismissals.columns = ['Team', 'Batsman', 'Dismissals']
    
    batting_stats = batting_stats.merge(dismissals, on=['Team', 'Batsman'], how='left')
    batting_stats['Dismissals'] = batting_stats['Dismissals'].fillna(0)
    batting_stats['Average'] = (batting_stats['Total_Runs'] / batting_stats['Dismissals']).replace([np.inf, -np.inf], np.nan).fillna(0)
    
    return batting_stats

def create_bowling_statistics(df):
    """
    Generate bowler-level statistics
    """
    # Basic wicket counts
    bowling_stats = df[df['wicket_kind'].notna()].groupby(['bowling_team', 'bowler']).size().reset_index()
    bowling_stats.columns = ['Team', 'Bowler', 'Wickets']
    
    # Calculate balls bowled and runs conceded
    bowler_stats = df[df['valid_ball'] == 1].groupby(['bowling_team', 'bowler']).agg({
        'runs_bowler': 'sum',
        'valid_ball': 'count'  # Total balls bowled
    }).reset_index()
    
    # Rename columns for consistency
    bowler_stats.rename(columns={
        'bowling_team': 'Team',
        'bowler': 'Bowler',
        'valid_ball': 'Balls_Bowled'
    }, inplace=True)
    
    # Merge with wicket data
    bowling_stats = bowling_stats.merge(bowler_stats, on=['Team', 'Bowler'], how='right')
    bowling_stats['Wickets'] = bowling_stats['Wickets'].fillna(0)
    
    # Calculate overs (6 balls = 1 over)
    bowling_stats['Overs'] = bowling_stats['Balls_Bowled'] / 6
    
    # Calculate economy rate (runs per over)
    bowling_stats['Economy'] = (bowling_stats['runs_bowler'] / bowling_stats['Overs']).fillna(0)
    
    # Calculate bowling average (runs per wicket)
    bowling_stats['Average'] = (bowling_stats['runs_bowler'] / bowling_stats['Wickets']).replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # Calculate strike rate (balls per wicket)
    bowling_stats['Strike_Rate'] = (bowling_stats['Balls_Bowled'] / bowling_stats['Wickets']).replace([np.inf, -np.inf], np.nan).fillna(0)
    
    return bowling_stats

def create_yearly_performance(matches_df):
    """
    Generate year-by-year team performance
    """
    yearly_perf = matches_df.groupby(['year', 'match_won_by']).size().reset_index()
    yearly_perf.columns = ['Year', 'Team', 'Matches_Won']
    
    return yearly_perf

def train_match_prediction_model(df):
    """
    Train a model to predict match outcomes
    """
    # Prepare data
    match_df = df.drop_duplicates(subset='match_id', keep='first').copy()
    
    # Create features
    match_data = pd.DataFrame({
        'match_id': match_df['match_id'],
        'venue': match_df['venue'],
        'batting_team': match_df['batting_team'], 
        'bowling_team': match_df['bowling_team'],
        'toss_winner': match_df['toss_winner'],
        'toss_decision': match_df['toss_decision'],
        'winner': match_df['match_won_by']
    }).dropna(subset=['winner'])
    
    # Encode categorical features
    features = ['venue', 'batting_team', 'bowling_team', 'toss_winner', 'toss_decision']
    encoders = {}
    
    for feature in features:
        encoders[feature] = LabelEncoder()
        match_data[feature] = encoders[feature].fit_transform(match_data[feature])
    
    # Create target variable
    match_data['result'] = (match_data['winner'] == match_data['batting_team']).astype(int)
    
    # Split data
    X = match_data[features]
    y = match_data['result']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, encoders, features, accuracy

def train_score_predictor(df):
    """
    Train a model to predict first innings score
    """
    # Prepare data
    score_df = df[df['innings'] == 1].groupby('match_id').agg(
        batting_team=('batting_team', 'first'),
        bowling_team=('bowling_team', 'first'),
        venue=('venue', 'first'),
        total_runs=('team_runs', 'max')
    ).reset_index()
    
    score_features = ['batting_team', 'bowling_team', 'venue']
    
    # Encode categorical features
    score_encoders = {}
    for col in score_features:
        if col in score_df.columns and score_df[col].dtype == 'object':
            score_encoders[col] = LabelEncoder()
            score_df[col] = score_encoders[col].fit_transform(score_df[col])
    
    X_score = score_df[score_features]
    y_score = score_df['total_runs']
    
    # Train model
    score_model = lgb.LGBMRegressor(random_state=42, n_estimators=200)
    score_model.fit(X_score, y_score)
    
    return score_model, score_encoders, score_features

def get_head_to_head_stats(matches_df, team1, team2):
    """
    Get head-to-head statistics between two teams
    """
    # Find all matches between these teams
    h2h_matches = matches_df[
        ((matches_df['batting_team'] == team1) & (matches_df['bowling_team'] == team2)) | 
        ((matches_df['batting_team'] == team2) & (matches_df['bowling_team'] == team1))
    ]
    
    total_matches = len(h2h_matches)
    
    if total_matches == 0:
        return {
            'total_matches': 0,
            'team1_wins': 0,
            'team2_wins': 0,
            'team1_win_pct': 0,
            'team2_win_pct': 0,
            'recent_form': []
        }
    
    team1_wins = sum(h2h_matches['match_won_by'] == team1)
    team2_wins = sum(h2h_matches['match_won_by'] == team2)
    
    # Calculate win percentages
    team1_win_pct = (team1_wins / total_matches) * 100
    team2_win_pct = (team2_wins / total_matches) * 100
    
    # Get recent form (last 5 matches)
    recent_matches = h2h_matches.sort_values('date', ascending=False).head(5)
    recent_form = [1 if winner == team1 else 2 for winner in recent_matches['match_won_by']]
    
    return {
        'total_matches': total_matches,
        'team1_wins': team1_wins,
        'team2_wins': team2_wins,
        'team1_win_pct': team1_win_pct,
        'team2_win_pct': team2_win_pct,
        'recent_form': recent_form
    }

def get_venue_statistics(matches_df, venue):
    """
    Get statistics for a specific venue
    """
    venue_matches = matches_df[matches_df['venue'] == venue]
    total_matches = len(venue_matches)
    
    if total_matches == 0:
        return {
            'total_matches': 0,
            'avg_first_innings': 0,
            'avg_second_innings': 0,
            'batting_first_wins': 0,
            'batting_first_win_pct': 0
        }
    
    # Calculate average scores
    first_inns_matches = venue_matches[venue_matches['innings'] == 1]
    second_inns_matches = venue_matches[venue_matches['innings'] == 2]
    
    avg_first_innings = first_inns_matches.groupby('match_id')['team_runs'].max().mean() if len(first_inns_matches) > 0 else 0
    avg_second_innings = second_inns_matches.groupby('match_id')['team_runs'].max().mean() if len(second_inns_matches) > 0 else 0
    
    # Calculate batting first advantage
    first_innings_batting = venue_matches[(venue_matches['innings'] == 1)].copy()
    first_innings_batting['batting_first'] = first_innings_batting['batting_team']
    first_inns_teams = first_innings_batting[['match_id', 'batting_first']].drop_duplicates()
    
    venue_matches_with_first = venue_matches.merge(first_inns_teams, on='match_id')
    batting_first_wins = venue_matches_with_first[venue_matches_with_first['match_won_by'] == venue_matches_with_first['batting_first']]
    batting_first_win_pct = len(batting_first_wins) / total_matches * 100
    
    return {
        'total_matches': total_matches,
        'avg_first_innings': avg_first_innings,
        'avg_second_innings': avg_second_innings,
        'batting_first_wins': len(batting_first_wins),
        'batting_first_win_pct': batting_first_win_pct
    }

def suggest_playing_xi(team_data, opponent, venue):
    """
    Suggest an optimal playing XI based on team data, opponent, and venue
    """
    # This is a placeholder function that would use more sophisticated analytics in a real implementation
    
    # For demonstration purposes, we'll return a simple XI
    batsmen = team_data.sort_values('Total_Runs', ascending=False).head(6)['Batsman'].tolist()
    bowlers = team_data.sort_values('Wickets', ascending=False).head(5)['Bowler'].tolist()
    
    playing_xi = batsmen + bowlers
    
    if len(playing_xi) < 11:
        # Add more players to reach 11
        remaining_players = team_data[~team_data['Batsman'].isin(playing_xi)].sort_values('Total_Runs', ascending=False)['Batsman'].head(11 - len(playing_xi)).tolist()
        playing_xi.extend(remaining_players)
    
    return playing_xi[:11]
