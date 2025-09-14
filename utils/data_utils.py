"""
Data Loading and Preprocessing Utilities for IPL Analytics Platform
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

def load_and_preprocess_data(file_path='../data/IPL.csv'):
    """
    Load IPL data and perform standard preprocessing steps
    """
    df = pd.read_csv(file_path, low_memory=False)
    
    # Basic cleaning
    if 'Unnamed: 0' in df.columns:
        df.drop('Unnamed: 0', axis=1, inplace=True)
        
    # Date conversion
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    
    # Standardize team names
    df = standardize_team_names(df)
    
    # Standardize venue names
    df = standardize_venue_names(df)
    
    return df

def standardize_team_names(df):
    """
    Standardize team names across all team-related columns
    """
    team_mapping = {
        'Delhi Daredevils': 'Delhi Capitals',
        'Rising Pune Supergiants': 'Rising Pune Supergiant',
        'Royal Challengers Bengaluru': 'Royal Challengers Bangalore',
        'Kings XI Punjab': 'Punjab Kings'
    }
    
    # Apply mapping to all team columns
    team_columns = ['batting_team', 'bowling_team', 'match_won_by', 'toss_winner', 'superover_winner']
    for col in team_columns:
        if col in df.columns:
            df[col] = df[col].replace(team_mapping)
    
    return df

def standardize_venue_names(df):
    """
    Standardize venue names with city information
    """
    venue_mapping = {
        # Arun Jaitley Stadium variations
        'Feroz Shah Kotla': 'Arun Jaitley Stadium, Delhi',
        'Arun Jaitley Stadium': 'Arun Jaitley Stadium, Delhi',
        
        # Brabourne Stadium variations
        'Brabourne Stadium': 'Brabourne Stadium, Mumbai',
        
        # Dr DY Patil Sports Academy variations
        'Dr DY Patil Sports Academy': 'Dr DY Patil Sports Academy, Mumbai',
        
        # Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium variations
        'Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium': 'Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam',
        
        # Eden Gardens variations
        'Eden Gardens': 'Eden Gardens, Kolkata',
        
        # Himachal Pradesh Cricket Association Stadium variations
        'Himachal Pradesh Cricket Association Stadium': 'Himachal Pradesh Cricket Association Stadium, Dharamsala',
        
        # Holkar Cricket Stadium variations
        'Holkar Cricket Stadium': 'Holkar Cricket Stadium, Indore',
        
        # JSCA International Stadium Complex variations
        'JSCA International Stadium Complex': 'JSCA International Stadium Complex, Ranchi',
        
        # M Chinnaswamy Stadium variations
        'M Chinnaswamy Stadium': 'M Chinnaswamy Stadium, Bengaluru',
        'M.Chinnaswamy Stadium': 'M Chinnaswamy Stadium, Bengaluru',
        
        # MA Chidambaram Stadium variations
        'MA Chidambaram Stadium': 'MA Chidambaram Stadium, Chepauk, Chennai',
        'MA Chidambaram Stadium, Chepauk': 'MA Chidambaram Stadium, Chepauk, Chennai',
        
        # Maharaja Yadavindra Singh International Stadium variations
        'Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur': 'Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh (Mullanpur)',
        
        # Maharashtra Cricket Association Stadium variations
        'Maharashtra Cricket Association Stadium': 'Maharashtra Cricket Association Stadium, Pune',
        'Subrata Roy Sahara Stadium': 'Maharashtra Cricket Association Stadium, Pune',
        
        # Punjab Cricket Association Stadium variations
        'Punjab Cricket Association Stadium, Mohali': 'Punjab Cricket Association IS Bindra Stadium, Mohali',
        'Punjab Cricket Association IS Bindra Stadium': 'Punjab Cricket Association IS Bindra Stadium, Mohali',
        'Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh': 'Punjab Cricket Association IS Bindra Stadium, Mohali',
        
        # Rajiv Gandhi International Stadium variations
        'Rajiv Gandhi International Stadium': 'Rajiv Gandhi International Stadium, Uppal, Hyderabad',
        'Rajiv Gandhi International Stadium, Uppal': 'Rajiv Gandhi International Stadium, Uppal, Hyderabad',
        
        # Narendra Modi Stadium (formerly Sardar Patel Stadium) variations
        'Sardar Patel Stadium, Motera': 'Narendra Modi Stadium, Ahmedabad',
        
        # Sawai Mansingh Stadium variations
        'Sawai Mansingh Stadium': 'Sawai Mansingh Stadium, Jaipur',
        
        # Saurashtra Cricket Association Stadium variations
        'Saurashtra Cricket Association Stadium': 'Saurashtra Cricket Association Stadium, Rajkot',
        
        # Vidarbha Cricket Association Stadium variations
        'Vidarbha Cricket Association Stadium, Jamtha': 'Vidarbha Cricket Association Stadium, Jamtha, Nagpur',
        
        # Wankhede Stadium variations
        'Wankhede Stadium': 'Wankhede Stadium, Mumbai',
        
        # UAE and other international venues
        'Dubai International Cricket Stadium': 'Dubai International Cricket Stadium, Dubai',
        'Sharjah Cricket Stadium': 'Sharjah Cricket Stadium, Sharjah',
        'Sheikh Zayed Stadium': 'Sheikh Zayed Stadium, Abu Dhabi',
        'Zayed Cricket Stadium, Abu Dhabi': 'Sheikh Zayed Stadium, Abu Dhabi',
        
        # South African venues
        'Buffalo Park': 'Buffalo Park, East London',
        'De Beers Diamond Oval': 'De Beers Diamond Oval, Kimberley',
        'Kingsmead': 'Kingsmead, Durban',
        'New Wanderers Stadium': 'New Wanderers Stadium, Johannesburg',
        'Newlands': 'Newlands, Cape Town',
        'OUTsurance Oval': 'OUTsurance Oval, Bloemfontein',
        'St George\'s Park': 'St George\'s Park, Gqeberha (Port Elizabeth)',
        'SuperSport Park': 'SuperSport Park, Centurion',
        
        # Other Indian venues
        'Barabati Stadium': 'Barabati Stadium, Cuttack',
        'Barsapara Cricket Stadium, Guwahati': 'Barsapara Cricket Stadium, Guwahati',
        'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow': 'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow',
        'Green Park': 'Green Park, Kanpur',
        'Nehru Stadium': 'Nehru Stadium, Kochi',
        'Shaheed Veer Narayan Singh International Stadium': 'Shaheed Veer Narayan Singh International Stadium, Raipur'
    }
    
    # Apply venue standardization
    if 'venue' in df.columns:
        df['venue'] = df['venue'].replace(venue_mapping)
    
    return df

def get_active_teams(df):
    """
    Get list of active teams in the dataset
    """
    batting_teams = set(df['batting_team'].unique())
    bowling_teams = set(df['bowling_team'].unique())
    winning_teams = set(df['match_won_by'].dropna().unique())
    
    # Combine all team mentions
    all_teams = batting_teams.union(bowling_teams).union(winning_teams)
    
    # Filter out potential non-team values
    active_teams = [team for team in all_teams if isinstance(team, str) and team != 'nan']
    
    return sorted(active_teams)

def create_match_df(df):
    """
    Create a dataframe with one row per match
    """
    return df.drop_duplicates(subset='match_id', keep='first').copy()

def get_team_color(team_name):
    """
    Return a consistent color for each IPL team
    """
    team_colors = {
        'Mumbai Indians': '#004BA0',
        'Chennai Super Kings': '#F9CD05',
        'Royal Challengers Bangalore': '#EC1C24',
        'Kolkata Knight Riders': '#3A225D',
        'Delhi Capitals': '#0078BC',
        'Punjab Kings': '#ED1B24',
        'Rajasthan Royals': '#FF1744',
        'Sunrisers Hyderabad': '#FF822A',
        'Gujarat Titans': '#1C1C1C',
        'Lucknow Super Giants': '#A5E0E5',
        # Legacy teams
        'Delhi Daredevils': '#0078BC',
        'Kings XI Punjab': '#ED1B24',
        'Rising Pune Supergiant': '#D11D9B',
        'Rising Pune Supergiants': '#D11D9B',
        'Deccan Chargers': '#D9A031',
        'Pune Warriors': '#2F9BE3',
        'Kochi Tuskers Kerala': '#633A21',
        'Gujarat Lions': '#E04A16'
    }
    
    return team_colors.get(team_name, '#333333')  # Default color for unknown teams
