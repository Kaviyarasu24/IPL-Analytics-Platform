import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error
import lightgbm as lgb
import joblib
from datetime import datetime
import os

# Set page configuration
st.set_page_config(
    page_title="IPL Advanced Analytics Dashboard",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for corporate styling
st.markdown("""
<style>
    /* Main styling for corporate look */
    .main {
        background-color: #f9f9f9;
    }
    
    /* Header styling */
    .title-container {
        background-color: #001f3f;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
    }
    
    .title {
        color: white;
        text-align: center;
        font-weight: bold;
        font-size: 2.5rem;
    }
    
    .subtitle {
        color: #aaa;
        text-align: center;
        font-size: 1.2rem;
        margin-top: -0.5rem;
    }
    
    /* Card styling */
    .card {
        background-color: white;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1.5rem;
    }
    
    /* Metric styling */
    .metric-container {
        background-color: #f0f0f0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #001f3f;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #666;
    }
    
    /* Team colors */
    .team-csk { background-color: #FFFF00; color: #0000FF; }
    .team-mi { background-color: #004BA0; color: white; }
    .team-rcb { background-color: #EC1C24; color: white; }
    .team-kkr { background-color: #2E0854; color: #B3A123; }
    .team-dc { background-color: #00008B; color: #FF5A1F; }
    .team-srh { background-color: #FF822A; color: black; }
    .team-rr { background-color: #FF1493; color: white; }
    .team-pbks { background-color: #ED1B24; color: silver; }
    .team-gt { background-color: #0b4973; color: white; }
    .team-lsg { background-color: #A9A9A9; color: #87CEEB; }
</style>

<div class="title-container">
    <h1 class="title">IPL Advanced Analytics Platform</h1>
    <p class="subtitle">Professional Team Intelligence System | 2008-2025</p>
</div>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('IPL.csv', low_memory=False)
    if 'Unnamed: 0' in df.columns:
        df.drop('Unnamed: 0', axis=1, inplace=True)
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    
    # Standardize team names
    team_mapping = {
        'Delhi Daredevils': 'Delhi Capitals',
        'Rising Pune Supergiants': 'Rising Pune Supergiant',
        'Royal Challengers Bengaluru': 'Royal Challengers Bangalore',
        'Kings XI Punjab': 'Punjab Kings'  # Additional standardization
    }

    # Apply mapping to all team columns
    team_columns = ['batting_team', 'bowling_team', 'match_won_by', 'toss_winner', 'superover_winner']
    for col in team_columns:
        if col in df.columns:
            df[col] = df[col].replace(team_mapping)
            
    # Standardize venue names with city information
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
        'Nehru Stadium': 'Nehru Stadium, Kochi', # Assuming IPL matches were in Kochi
        'Shaheed Veer Narayan Singh International Stadium': 'Shaheed Veer Narayan Singh International Stadium, Raipur'
    }
    
    # Apply venue standardization
    if 'venue' in df.columns:
        df['venue'] = df['venue'].replace(venue_mapping)
    
    return df

# Load once
df = load_data()
matches_df = df.drop_duplicates(subset='match_id', keep='first').copy()

# Create dataframes for different analyses
@st.cache_data
def create_analysis_dfs():
    # Team statistics
    team_stats = matches_df.groupby('match_won_by').size().reset_index()
    team_stats.columns = ['Team', 'Matches_Won']
    
    # Calculate win rate properly for each team
    win_rates = []
    unique_teams = team_stats['Team'].unique()
    for team in unique_teams:
        # Get all matches for this team (either batting or bowling)
        team_matches = matches_df[(matches_df['batting_team'] == team) | (matches_df['bowling_team'] == team)]
        total_matches = len(team_matches)
        # Get number of wins for this team
        wins = team_stats.loc[team_stats['Team'] == team, 'Matches_Won'].values[0] if team in team_stats['Team'].values else 0
        win_rate = wins / total_matches if total_matches > 0 else 0
        win_rates.append(win_rate)
    
    # Make sure team_stats and win_rates align correctly
    team_stats['Win_Rate'] = [win_rates[list(unique_teams).index(team)] if team in unique_teams else 0 for team in team_stats['Team']]
    
    # Batting statistics
    batting_stats = df.groupby(['batting_team', 'batter'])['runs_batter'].agg(['sum', 'count', 'mean']).reset_index()
    batting_stats.columns = ['Team', 'Batsman', 'Total_Runs', 'Balls_Faced', 'Average_per_Ball']
    batting_stats['Strike_Rate'] = batting_stats['Average_per_Ball'] * 100
    
    # Bowling statistics
    bowling_stats = df[df['wicket_kind'].notna()].groupby(['bowling_team', 'bowler']).size().reset_index()
    bowling_stats.columns = ['Team', 'Bowler', 'Wickets']
    
    # Year by year performance
    yearly_perf = matches_df.groupby(['year', 'match_won_by']).size().reset_index()
    yearly_perf.columns = ['Year', 'Team', 'Matches_Won']
    
    return team_stats, batting_stats, bowling_stats, yearly_perf

team_stats, batting_stats, bowling_stats, yearly_perf = create_analysis_dfs()

# Active Teams (for filters)
active_teams = sorted([
    'Chennai Super Kings', 'Delhi Capitals', 'Gujarat Titans', 
    'Kolkata Knight Riders', 'Lucknow Super Giants', 'Mumbai Indians', 
    'Punjab Kings', 'Rajasthan Royals', 'Royal Challengers Bangalore', 'Sunrisers Hyderabad'
])

# Create a sidebar for navigation
st.sidebar.title("IPL Analytics Navigator")
page = st.sidebar.selectbox(
    "Choose Analysis Module",
    ["Overview Dashboard", "Team Performance Analyzer", "Venue Analytics", "Player Intelligence System",
     "Head-to-Head Analysis", "Match Predictor", "Future Projections"]
)

# Apply team filter for all pages
selected_team = st.sidebar.selectbox("Select Team to Focus", ["All Teams"] + active_teams)

# Overview Dashboard
if page == "Overview Dashboard":
    # Display Key Metrics in 4 columns
    st.markdown("<div class='card'><h2>IPL Key Performance Indicators</h2>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    
    # KPI 1: Total Matches
    with col1:
        st.markdown("<div class='metric-container'>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-value'>{matches_df.shape[0]}</div>", unsafe_allow_html=True)
        st.markdown("<div class='metric-label'>Total Matches</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    # KPI 2: Most Successful Team
    most_successful = team_stats.sort_values('Matches_Won', ascending=False).iloc[0]
    with col2:
        st.markdown("<div class='metric-container'>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-value'>{most_successful['Team']}</div>", unsafe_allow_html=True)
        st.markdown("<div class='metric-label'>Most Successful Team</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    # KPI 3: Highest Total
    highest_total = df[df['innings'] == 1].groupby('match_id')['team_runs'].max().max()
    with col3:
        st.markdown("<div class='metric-container'>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-value'>{highest_total}</div>", unsafe_allow_html=True)
        st.markdown("<div class='metric-label'>Highest Team Total</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    # KPI 4: Seasons Covered
    seasons = df['year'].nunique()
    with col4:
        st.markdown("<div class='metric-container'>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-value'>{seasons}</div>", unsafe_allow_html=True)
        st.markdown("<div class='metric-label'>Seasons Analyzed</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Team Success Chart
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Team Success Analysis")
    
    chart_type = st.radio("Select Chart Type", ["Matches Won", "Win Percentage"], horizontal=True)
    
    if chart_type == "Matches Won":
        team_success_chart = px.bar(
            team_stats.sort_values('Matches_Won', ascending=False),
            x='Team',
            y='Matches_Won',
            title='Total Matches Won by Each Team (2008-2025)',
            color='Team'
        )
    else:
        # Calculate win percentage
        win_percentage = team_stats.copy()
        total_matches = matches_df.groupby('batting_team').size().reset_index()
        total_matches.columns = ['Team', 'Total_Matches']
        win_percentage = win_percentage.merge(total_matches, on='Team', how='left')
        win_percentage['Win_Percentage'] = win_percentage['Matches_Won'] / win_percentage['Total_Matches'] * 100
        
        team_success_chart = px.bar(
            win_percentage.sort_values('Win_Percentage', ascending=False),
            x='Team',
            y='Win_Percentage',
            title='Win Percentage by Each Team (2008-2025)',
            color='Team'
        )
    
    team_success_chart.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(team_success_chart, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Toss Impact
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Impact of Winning the Toss")
    
    col1, col2 = st.columns(2)
    
    with col1:
        toss_impact = (matches_df['toss_winner'] == matches_df['match_won_by']).value_counts()
        toss_labels = ['Toss Winner is Match Winner', 'Toss Winner is Not Match Winner']
        toss_chart = px.pie(
            names=toss_labels,
            values=toss_impact.values,
            title='Impact of Winning the Toss on Match Outcome',
            color_discrete_sequence=px.colors.sequential.Aggrnyl,
            hole=0.3
        )
        st.plotly_chart(toss_chart, use_container_width=True)
    
    with col2:
        # Decision after winning toss
        toss_decision = matches_df['toss_decision'].value_counts().reset_index()
        toss_decision.columns = ['Decision', 'Count']
        decision_chart = px.pie(
            toss_decision,
            names='Decision',
            values='Count',
            title='Decision After Winning Toss',
            color_discrete_sequence=px.colors.sequential.Plasma,
            hole=0.3
        )
        st.plotly_chart(decision_chart, use_container_width=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

    # Season-wise Analysis
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Season-by-Season Analysis")
    
    season_winners = matches_df.groupby('year')['match_won_by'].apply(
        lambda x: x.value_counts().index[0]
    ).reset_index()
    season_winners.columns = ['Year', 'Most_Winning_Team']
    
    season_chart = px.bar(
        season_winners,
        x='Year',
        y=[1] * len(season_winners),
        color='Most_Winning_Team',
        title='Dominant Team Each Season',
        text='Most_Winning_Team'
    )
    season_chart.update_traces(textposition='inside', textangle=0)
    season_chart.update_layout(yaxis_title='', yaxis_showticklabels=False)
    st.plotly_chart(season_chart, use_container_width=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Team Performance Analyzer":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("Team Performance Analytics")
    
    if selected_team != "All Teams":
        team_filter = selected_team
        st.subheader(f"Focused Analysis: {team_filter}")
    else:
        team_filter = st.selectbox("Select a team to analyze", active_teams)
    
    # Team performance metrics
    team_matches = matches_df[(matches_df['batting_team'] == team_filter) | (matches_df['bowling_team'] == team_filter)]
    team_wins = team_matches[team_matches['match_won_by'] == team_filter]
    win_percentage = len(team_wins) / len(team_matches) * 100 if len(team_matches) > 0 else 0
    
    # Display team KPIs
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Matches Played", len(team_matches))
    with col2:
        st.metric("Matches Won", len(team_wins))
    with col3:
        st.metric("Win Percentage", f"{win_percentage:.2f}%")
    with col4:
        # Calculate the most successful year for this team
        if len(team_wins) > 0:
            best_year = team_wins.groupby('year').size().sort_values(ascending=False).index[0]
            st.metric("Most Successful Year", best_year)
        else:
            st.metric("Most Successful Year", "N/A")
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Year-by-year performance
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Season-by-Season Performance")
    
    # Calculate yearly performance
    yearly_team_perf = matches_df[matches_df['match_won_by'] == team_filter].groupby('year').size().reset_index()
    yearly_team_perf.columns = ['Year', 'Wins']
    
    yearly_matches = matches_df[(matches_df['batting_team'] == team_filter) | (matches_df['bowling_team'] == team_filter)]
    yearly_matches = yearly_matches.groupby('year').size().reset_index()
    yearly_matches.columns = ['Year', 'Matches']
    
    yearly_analysis = yearly_team_perf.merge(yearly_matches, on='Year', how='right')
    yearly_analysis['Wins'] = yearly_analysis['Wins'].fillna(0)
    yearly_analysis['Win_Rate'] = yearly_analysis['Wins'] / yearly_analysis['Matches'] * 100
    
    yearly_chart = px.line(
        yearly_analysis, 
        x='Year', 
        y='Win_Rate',
        title=f"{team_filter} - Win Rate Over Seasons",
        markers=True,
        line_shape='linear'
    )
    yearly_chart.update_traces(line=dict(color='green', width=3))
    yearly_chart.update_layout(yaxis_title='Win Rate (%)')
    st.plotly_chart(yearly_chart, use_container_width=True)
    
    # Add a data table below the chart
    st.dataframe(yearly_analysis, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Venue Performance Analysis
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Venue Performance Analysis")
    
    # Calculate venue-wise performance
    venue_perf = matches_df[(matches_df['batting_team'] == team_filter) | (matches_df['bowling_team'] == team_filter)]
    venue_wins = venue_perf[venue_perf['match_won_by'] == team_filter].groupby('venue').size().reset_index()
    venue_wins.columns = ['Venue', 'Wins']
    
    venue_matches = venue_perf.groupby('venue').size().reset_index()
    venue_matches.columns = ['Venue', 'Matches']
    
    venue_analysis = venue_wins.merge(venue_matches, on='Venue', how='right')
    venue_analysis['Wins'] = venue_analysis['Wins'].fillna(0)
    venue_analysis['Win_Rate'] = venue_analysis['Wins'] / venue_analysis['Matches'] * 100
    venue_analysis = venue_analysis.sort_values('Win_Rate', ascending=False)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        venue_chart = px.bar(
            venue_analysis.head(10), 
            x='Venue', 
            y='Win_Rate',
            title=f"Top 10 Venues for {team_filter} (by Win Rate)",
            color='Matches',
            color_continuous_scale='Viridis'
        )
        venue_chart.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(venue_chart, use_container_width=True)
    
    with col2:
        st.subheader("Venue Insights")
        if not venue_analysis.empty:
            best_venue = venue_analysis.iloc[0]
            worst_venue = venue_analysis.iloc[-1]
            
            st.info(f"**Best Venue**: {best_venue['Venue']}\n\nWin Rate: {best_venue['Win_Rate']:.1f}%\n\nMatches: {int(best_venue['Matches'])}")
            st.error(f"**Challenging Venue**: {worst_venue['Venue']}\n\nWin Rate: {worst_venue['Win_Rate']:.1f}%\n\nMatches: {int(worst_venue['Matches'])}")
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Player Performance for the Team
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Key Player Analysis")
    
    # Top batters for the team
    team_batters = batting_stats[batting_stats['Team'] == team_filter].sort_values('Total_Runs', ascending=False).head(10)
    
    # Top bowlers for the team
    team_bowlers = bowling_stats[bowling_stats['Team'] == team_filter].sort_values('Wickets', ascending=False).head(10)
    
    col1, col2 = st.columns(2)
    
    with col1:
        batters_chart = px.bar(
            team_batters,
            x='Batsman',
            y='Total_Runs',
            title=f"Top 10 Run Scorers for {team_filter}",
            color='Strike_Rate',
            color_continuous_scale='Reds'
        )
        batters_chart.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(batters_chart, use_container_width=True)
    
    with col2:
        bowlers_chart = px.bar(
            team_bowlers,
            x='Bowler',
            y='Wickets',
            title=f"Top 10 Wicket Takers for {team_filter}",
            color='Wickets',
            color_continuous_scale='Blues'
        )
        bowlers_chart.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(bowlers_chart, use_container_width=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Venue Analytics":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("Venue Analysis")
    
    # Get standardized venue list
    venues = sorted(df['venue'].unique())
    
    # Option to filter by city
    cities = sorted(set([venue.split(', ')[-1] if ', ' in venue else 'Other' for venue in venues]))
    
    col1, col2 = st.columns(2)
    with col1:
        selected_city = st.selectbox("Filter by City", ["All Cities"] + cities)
    
    # Filter venues by selected city if needed
    if selected_city != "All Cities":
        filtered_venues = [venue for venue in venues if venue.endswith(f", {selected_city}")]
    else:
        filtered_venues = venues
    
    with col2:
        selected_venue = st.selectbox("Select a venue", filtered_venues)
    
    # Venue statistics
    venue_matches = matches_df[matches_df['venue'] == selected_venue]
    total_venue_matches = len(venue_matches)
    
    if total_venue_matches > 0:
        # Basic venue stats
        avg_first_innings = venue_matches[venue_matches['innings'] == 1].groupby('match_id')['team_runs'].max().mean()
        avg_second_innings = venue_matches[venue_matches['innings'] == 2].groupby('match_id')['team_runs'].max().mean()
        
        # Win statistics by innings
        first_innings_batting = venue_matches[(venue_matches['innings'] == 1)].copy()
        first_innings_batting['batting_first'] = first_innings_batting['batting_team']
        first_inns_teams = first_innings_batting[['match_id', 'batting_first']].drop_duplicates()
        venue_matches_with_first = venue_matches.merge(first_inns_teams, on='match_id')
        
        batting_first_wins = venue_matches_with_first[venue_matches_with_first['match_won_by'] == venue_matches_with_first['batting_first']]
        batting_first_win_pct = len(batting_first_wins) / total_venue_matches * 100
        
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Matches", f"{total_venue_matches}")
        with col2:
            st.metric("Avg 1st Innings Score", f"{avg_first_innings:.1f}")
        with col3:
            st.metric("Avg 2nd Innings Score", f"{avg_second_innings:.1f}")
        with col4:
            st.metric("Batting First Win%", f"{batting_first_win_pct:.1f}%")
        
        # Team performances at this venue
        st.subheader("Team Performances at this Venue")
        
        team_venue_stats = []
        for team in active_teams:
            team_matches = venue_matches[(venue_matches['batting_team'] == team) | (venue_matches['bowling_team'] == team)]
            if len(team_matches) > 0:
                team_wins = team_matches[team_matches['match_won_by'] == team]
                win_rate = len(team_wins) / len(team_matches) * 100
                team_venue_stats.append({
                    'Team': team,
                    'Matches': len(team_matches),
                    'Wins': len(team_wins),
                    'Win Rate': win_rate
                })
        
        venue_team_df = pd.DataFrame(team_venue_stats)
        if not venue_team_df.empty:
            # Sort by win rate for teams with at least 2 matches
            venue_team_df_filtered = venue_team_df[venue_team_df['Matches'] >= 2].sort_values('Win Rate', ascending=False)
            
            if not venue_team_df_filtered.empty:
                # Bar chart for team win rates at this venue
                fig = px.bar(
                    venue_team_df_filtered,
                    x='Team',
                    y='Win Rate',
                    text_auto='.1f',
                    color='Win Rate',
                    color_continuous_scale='RdYlGn',
                    title=f"Team Win Rates at {selected_venue}"
                )
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)
                
                # Display the data table
                st.dataframe(venue_team_df.sort_values('Win Rate', ascending=False), use_container_width=True)
            
        # Highest scores at this venue
        st.subheader("Highest Team Scores at this Venue")
        venue_innings = df[df['venue'] == selected_venue].copy()
        venue_innings['match_date'] = venue_innings['date'].dt.strftime('%Y-%m-%d')
        highest_scores = venue_innings.groupby(['match_id', 'match_date', 'batting_team'])['team_runs'].max().reset_index().sort_values('team_runs', ascending=False).head(5)
        
        if not highest_scores.empty:
            fig = px.bar(
                highest_scores,
                x='batting_team',
                y='team_runs',
                text='team_runs',
                color='batting_team',
                hover_data=['match_date'],
                title=f"Highest Team Scores at {selected_venue}"
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.info(f"No matches found for {selected_venue}")
    
    # Add a section to display all standardized venues
    with st.expander("Show Complete Standardized Venue List"):
        # Group venues by country/region
        india_venues = [v for v in sorted(venues) if not any(city in v for city in ['Dubai', 'Sharjah', 'Abu Dhabi', 'East London', 'Kimberley', 'Durban', 'Johannesburg', 'Cape Town', 'Bloemfontein', 'Gqeberha', 'Centurion'])]
        uae_venues = [v for v in sorted(venues) if any(city in v for city in ['Dubai', 'Sharjah', 'Abu Dhabi'])]
        sa_venues = [v for v in sorted(venues) if any(city in v for city in ['East London', 'Kimberley', 'Durban', 'Johannesburg', 'Cape Town', 'Bloemfontein', 'Gqeberha', 'Centurion'])]
        
        st.subheader("Indian Venues")
        india_df = pd.DataFrame({"Venue": india_venues})
        st.dataframe(india_df, use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("UAE Venues")
            uae_df = pd.DataFrame({"Venue": uae_venues})
            st.dataframe(uae_df)
        
        with col2:
            st.subheader("South Africa Venues")
            sa_df = pd.DataFrame({"Venue": sa_venues})
            st.dataframe(sa_df)
    
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Player Intelligence System":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("Player Intelligence System")
    
    # Player search functionality
    player_type = st.radio("Select Player Type", ["Batsman", "Bowler"], horizontal=True)
    
    if player_type == "Batsman":
        # Get all batsmen
        all_batsmen = sorted(batting_stats['Batsman'].unique())
        selected_batsman = st.selectbox("Select Batsman", all_batsmen)
        
        # Filter data for selected batsman
        batsman_data = batting_stats[batting_stats['Batsman'] == selected_batsman]
        
        # Display player statistics
        st.subheader(f"Career Statistics: {selected_batsman}")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Runs", int(batsman_data['Total_Runs'].sum()))
        with col2:
            st.metric("Balls Faced", int(batsman_data['Balls_Faced'].sum()))
        with col3:
            total_runs = batsman_data['Total_Runs'].sum()
            total_balls = batsman_data['Balls_Faced'].sum()
            strike_rate = (total_runs / total_balls) * 100 if total_balls > 0 else 0
            st.metric("Strike Rate", f"{strike_rate:.2f}")
        with col4:
            teams_played = batsman_data['Team'].nunique()
            st.metric("Teams Represented", teams_played)
        
        # Team-wise performance
        st.subheader("Team-wise Performance")
        team_perf = batsman_data.groupby('Team').agg({
            'Total_Runs': 'sum',
            'Balls_Faced': 'sum'
        }).reset_index()
        team_perf['Strike_Rate'] = (team_perf['Total_Runs'] / team_perf['Balls_Faced']) * 100
        
        fig = px.bar(
            team_perf,
            x='Team',
            y='Total_Runs',
            color='Strike_Rate',
            title=f"{selected_batsman}'s Performance by Team",
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Check if we have year-wise data for this player
        batsman_yearly = df[df['batter'] == selected_batsman].groupby('year')['runs_batter'].sum().reset_index()
        batsman_yearly.columns = ['Year', 'Runs']
        
        if not batsman_yearly.empty:
            st.subheader("Year-wise Performance")
            fig_yearly = px.line(
                batsman_yearly,
                x='Year',
                y='Runs',
                title=f"{selected_batsman}'s Performance Over the Years",
                markers=True
            )
            st.plotly_chart(fig_yearly, use_container_width=True)
    
    else:  # Bowler analysis
        # Get all bowlers
        all_bowlers = sorted(bowling_stats['Bowler'].unique())
        selected_bowler = st.selectbox("Select Bowler", all_bowlers)
        
        # Filter data for selected bowler
        bowler_data = bowling_stats[bowling_stats['Bowler'] == selected_bowler]
        
        # Display player statistics
        st.subheader(f"Career Statistics: {selected_bowler}")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Wickets", int(bowler_data['Wickets'].sum()))
        with col2:
            teams_played = bowler_data['Team'].nunique()
            st.metric("Teams Represented", teams_played)
        with col3:
            # Calculate economy if available
            bowler_economy = df[df['bowler'] == selected_bowler].groupby('bowler').agg({
                'runs_bowler': 'sum',
                'valid_ball': 'sum'
            })
            if not bowler_economy.empty:
                economy = bowler_economy['runs_bowler'].values[0] / (bowler_economy['valid_ball'].values[0] / 6)
                st.metric("Economy Rate", f"{economy:.2f}")
            else:
                st.metric("Economy Rate", "N/A")
        
        # Team-wise performance
        st.subheader("Team-wise Performance")
        team_perf = bowler_data.groupby('Team').agg({
            'Wickets': 'sum'
        }).reset_index()
        
        fig = px.bar(
            team_perf,
            x='Team',
            y='Wickets',
            color='Wickets',
            title=f"{selected_bowler}'s Performance by Team",
            color_continuous_scale='Blues'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Check if we have year-wise data for this player
        bowler_yearly = df[df['bowler'] == selected_bowler].groupby('year').apply(
            lambda x: sum(x['wicket_kind'].notna())
        ).reset_index()
        bowler_yearly.columns = ['Year', 'Wickets']
        
        if not bowler_yearly.empty and len(bowler_yearly) > 1:
            st.subheader("Year-wise Performance")
            fig_yearly = px.line(
                bowler_yearly,
                x='Year',
                y='Wickets',
                title=f"{selected_bowler}'s Performance Over the Years",
                markers=True
            )
            st.plotly_chart(fig_yearly, use_container_width=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Head-to-Head Analysis":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("Head-to-Head Analysis")
    
    analysis_type = st.radio("Select Analysis Type", ["Team vs Team", "Batsman vs Bowler"], horizontal=True)
    
    if analysis_type == "Team vs Team":
        col1, col2 = st.columns(2)
        
        with col1:
            team1 = st.selectbox("Select Team 1", active_teams)
        
        with col2:
            # Filter to not repeat the same team
            team2_options = [t for t in active_teams if t != team1]
            team2 = st.selectbox("Select Team 2", team2_options)
        
        # Calculate head-to-head statistics
        team_vs_team = matches_df[
            ((matches_df['batting_team'] == team1) & (matches_df['bowling_team'] == team2)) |
            ((matches_df['batting_team'] == team2) & (matches_df['bowling_team'] == team1))
        ]
        
        if not team_vs_team.empty:
            team1_wins = sum(team_vs_team['match_won_by'] == team1)
            team2_wins = sum(team_vs_team['match_won_by'] == team2)
            
            st.subheader(f"Head-to-Head: {team1} vs {team2}")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Matches", len(team_vs_team))
            with col2:
                st.metric(f"{team1} Wins", team1_wins)
            with col3:
                st.metric(f"{team2} Wins", team2_wins)
            
            # Create head-to-head visualization
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=['Wins'],
                y=[team1_wins],
                name=team1,
                marker_color='royalblue'
            ))
            fig.add_trace(go.Bar(
                x=['Wins'],
                y=[team2_wins],
                name=team2,
                marker_color='crimson'
            ))
            
            fig.update_layout(
                title=f"Head-to-Head Comparison: {team1} vs {team2}",
                xaxis_title="",
                yaxis_title="Number of Wins",
                legend_title="Teams",
                barmode='group'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Year-wise head-to-head
            yearly_h2h = team_vs_team.groupby(['year', 'match_won_by']).size().reset_index()
            yearly_h2h.columns = ['Year', 'Winner', 'Matches']
            
            if len(yearly_h2h) > 1:
                st.subheader("Year-wise Head-to-Head Performance")
                
                fig_yearly = px.bar(
                    yearly_h2h,
                    x='Year',
                    y='Matches',
                    color='Winner',
                    title=f"Year-wise Head-to-Head: {team1} vs {team2}",
                    barmode='group'
                )
                
                st.plotly_chart(fig_yearly, use_container_width=True)
            
            # Venue-wise head-to-head
            venue_h2h = team_vs_team.groupby(['venue', 'match_won_by']).size().reset_index()
            venue_h2h.columns = ['Venue', 'Winner', 'Matches']
            
            if len(venue_h2h) > 1:
                st.subheader("Venue-wise Head-to-Head Performance")
                
                fig_venue = px.bar(
                    venue_h2h,
                    x='Venue',
                    y='Matches',
                    color='Winner',
                    title=f"Venue-wise Head-to-Head: {team1} vs {team2}",
                    barmode='group'
                )
                
                fig_venue.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig_venue, use_container_width=True)
        
        else:
            st.warning(f"No head-to-head matches found between {team1} and {team2}.")
    
    else:  # Batsman vs Bowler
        all_batsmen = sorted(df['batter'].unique())
        all_bowlers = sorted(df['bowler'].unique())
        
        col1, col2 = st.columns(2)
        
        with col1:
            selected_batsman = st.selectbox("Select Batsman", all_batsmen)
        
        with col2:
            selected_bowler = st.selectbox("Select Bowler", all_bowlers)
        
        # Get head-to-head data
        h2h_data = df[(df['batter'] == selected_batsman) & (df['bowler'] == selected_bowler)]
        
        if not h2h_data.empty:
            runs = h2h_data['runs_batter'].sum()
            balls = len(h2h_data)
            dismissals = sum(h2h_data['striker_out'] == True) if 'striker_out' in h2h_data.columns else 0
            
            st.subheader(f"Head-to-Head: {selected_batsman} vs {selected_bowler}")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Runs Scored", runs)
            with col2:
                st.metric("Balls Faced", balls)
            with col3:
                st.metric("Dismissals", dismissals)
            with col4:
                strike_rate = (runs / balls) * 100 if balls > 0 else 0
                st.metric("Strike Rate", f"{strike_rate:.2f}")
            
            # Create detailed head-to-head visualization
            st.subheader("Run Distribution")
            run_dist = h2h_data['runs_batter'].value_counts().sort_index().reset_index()
            run_dist.columns = ['Runs', 'Count']
            
            fig_runs = px.bar(
                run_dist,
                x='Runs',
                y='Count',
                title=f"Run Distribution: {selected_batsman} vs {selected_bowler}",
                color='Runs',
                text='Count'
            )
            
            fig_runs.update_traces(textposition='inside')
            st.plotly_chart(fig_runs, use_container_width=True)
        
        else:
            st.warning(f"No head-to-head data found between {selected_batsman} and {selected_bowler}.")
    
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Match Predictor":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("IPL Match Predictor")
    st.subheader("AI-Powered Match Outcome Prediction Engine")
    
    # Train the model (normally we would save/load this for production)
    @st.cache_resource
    def train_match_predictor():
        # Prepare data
        match_features = ['batting_team', 'bowling_team', 'toss_winner', 'toss_decision', 'venue']
        target = 'match_won_by'
        model_df = matches_df.dropna(subset=[target]).copy()
        
        # Encode categorical features
        encoders = {}
        for col in match_features + [target]:
            if col in model_df.columns and model_df[col].dtype == 'object':
                encoders[col] = LabelEncoder()
                model_df[col] = encoders[col].fit_transform(model_df[col])
        
        X = model_df[match_features]
        y = model_df[target]
        
        # Train model
        model = RandomForestClassifier(n_estimators=150, random_state=42)
        model.fit(X, y)
        
        return model, encoders, match_features
    
    model, encoders, match_features = train_match_predictor()
    
    # Create prediction interface
    st.write("Enter match details to predict the outcome:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        batting_team = st.selectbox("Batting Team", active_teams)
        # Filter to avoid same team
        bowling_options = [team for team in active_teams if team != batting_team]
        bowling_team = st.selectbox("Bowling Team", bowling_options)
        
        # Get all venues
        all_venues = sorted(matches_df['venue'].unique())
        venue = st.selectbox("Venue", all_venues)
    
    with col2:
        toss_winner = st.selectbox("Toss Winner", [batting_team, bowling_team])
        toss_decision = st.selectbox("Toss Decision", ['bat', 'field'])
    
    # Prediction button
    if st.button("Predict Match Winner"):
        # Create a DataFrame with the user input
        input_data = pd.DataFrame({
            'batting_team': [batting_team],
            'bowling_team': [bowling_team],
            'toss_winner': [toss_winner],
            'toss_decision': [toss_decision],
            'venue': [venue]
        })
        
        # Encode the input data
        for col in match_features:
            if col in encoders:
                try:
                    input_data[col] = encoders[col].transform(input_data[col])
                except:
                    # Handle unseen categories
                    st.error(f"Error: {col} contains values not seen during training.")
                    break
        
        # Make prediction
        prediction_index = model.predict(input_data)[0]
        predicted_team = encoders['match_won_by'].inverse_transform([prediction_index])[0]
        
        # Get prediction probability
        probs = model.predict_proba(input_data)[0]
        winning_prob = probs[prediction_index] * 100
        
        # Display prediction
        st.markdown("### Prediction Results")
        
        winner_col, prob_col = st.columns(2)
        
        with winner_col:
            st.metric("Predicted Winner", predicted_team)
        
        with prob_col:
            st.metric("Confidence", f"{winning_prob:.2f}%")
        
        # Visualize prediction probabilities
        team1 = encoders['match_won_by'].inverse_transform([0])[0]
        team1_prob = probs[0] * 100
        team2 = encoders['match_won_by'].inverse_transform([1])[0]
        team2_prob = probs[1] * 100
        
        # Only visualize the relevant teams (this is simplified, in production we'd match exactly)
        teams_to_show = [batting_team, bowling_team]
        probs_to_show = []
        
        for team in teams_to_show:
            try:
                idx = list(encoders['match_won_by'].classes_).index(team)
                probs_to_show.append(probs[idx] * 100)
            except:
                probs_to_show.append(0)  # Team not in training data
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=teams_to_show,
            y=probs_to_show,
            text=[f"{p:.1f}%" for p in probs_to_show],
            textposition='auto',
            marker_color=['royalblue', 'crimson']
        ))
        
        fig.update_layout(
            title="Win Probability by Team",
            yaxis_title="Probability (%)",
            yaxis_range=[0, 100]
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Additional insights
        st.subheader("Key Insights")
        
        # Historical head-to-head
        h2h_matches = matches_df[
            ((matches_df['batting_team'] == batting_team) & (matches_df['bowling_team'] == bowling_team)) |
            ((matches_df['batting_team'] == bowling_team) & (matches_df['bowling_team'] == batting_team))
        ]
        
        team1_wins = sum(h2h_matches['match_won_by'] == batting_team)
        team2_wins = sum(h2h_matches['match_won_by'] == bowling_team)
        
        st.write(f"**Historical Head-to-Head:** {batting_team} {team1_wins} - {team2_wins} {bowling_team}")
        
        # Venue performance
        venue_matches_team1 = matches_df[(matches_df['venue'] == venue) & ((matches_df['batting_team'] == batting_team) | (matches_df['bowling_team'] == batting_team))]
        venue_wins_team1 = sum(venue_matches_team1['match_won_by'] == batting_team)
        venue_win_rate1 = venue_wins_team1 / len(venue_matches_team1) * 100 if len(venue_matches_team1) > 0 else 0
        
        venue_matches_team2 = matches_df[(matches_df['venue'] == venue) & ((matches_df['batting_team'] == bowling_team) | (matches_df['bowling_team'] == bowling_team))]
        venue_wins_team2 = sum(venue_matches_team2['match_won_by'] == bowling_team)
        venue_win_rate2 = venue_wins_team2 / len(venue_matches_team2) * 100 if len(venue_matches_team2) > 0 else 0
        
        st.write(f"**Venue Performance:**")
        st.write(f"- {batting_team}: {venue_win_rate1:.1f}% win rate at {venue} ({venue_wins_team1}/{len(venue_matches_team1)} matches)")
        st.write(f"- {bowling_team}: {venue_win_rate2:.1f}% win rate at {venue} ({venue_wins_team2}/{len(venue_matches_team2)} matches)")
        
        # Toss advantage
        toss_advantage = sum(matches_df['toss_winner'] == matches_df['match_won_by']) / len(matches_df) * 100
        st.write(f"**Toss Advantage:** Teams winning the toss win {toss_advantage:.1f}% of matches")
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # First Innings Score Predictor
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("First Innings Score Predictor")
    
    @st.cache_resource
    def train_score_predictor():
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
    
    score_model, score_encoders, score_features = train_score_predictor()
    
    # Create score prediction interface
    st.write("Enter match details to predict the first innings score:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        batting_team_score = st.selectbox("Batting Team (1st Innings)", active_teams, key="batting_team_score")
        # Filter to avoid same team
        bowling_options_score = [team for team in active_teams if team != batting_team_score]
        bowling_team_score = st.selectbox("Bowling Team (1st Innings)", bowling_options_score, key="bowling_team_score")
    
    with col2:
        # Get all venues
        all_venues = sorted(matches_df['venue'].unique())
        venue_score = st.selectbox("Venue", all_venues, key="venue_score")
    
    # Prediction button
    if st.button("Predict First Innings Score"):
        # Create a DataFrame with the user input
        input_data = pd.DataFrame({
            'batting_team': [batting_team_score],
            'bowling_team': [bowling_team_score],
            'venue': [venue_score]
        })
        
        # Encode the input data
        for col in score_features:
            if col in score_encoders:
                try:
                    input_data[col] = score_encoders[col].transform(input_data[col])
                except:
                    # Handle unseen categories
                    st.error(f"Error: {col} contains values not seen during training.")
                    break
        
        # Make prediction
        predicted_score = score_model.predict(input_data)[0]
        
        # Display prediction
        st.markdown("### Score Prediction Results")
        
        st.metric("Predicted First Innings Score", int(round(predicted_score)))
        
        # Get historical scores at this venue
        venue_scores = df[df['venue'] == venue_score].groupby('match_id')['team_runs'].max()
        
        # Plot historical score distribution
        if len(venue_scores) > 0:
            st.subheader(f"Historical Score Distribution at {venue_score}")
            
            fig = px.histogram(
                venue_scores,
                x="team_runs",
                nbins=20,
                title=f"Score Distribution at {venue_score}"
            )
            
            # Add vertical line for the prediction
            fig.add_vline(x=predicted_score, line_dash="dash", line_color="red")
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Additional insights
            st.subheader("Score Insights")
            
            st.write(f"**Average Score at {venue_score}:** {venue_scores.mean():.1f}")
            st.write(f"**Highest Score at {venue_score}:** {venue_scores.max():.0f}")
            st.write(f"**Lowest Score at {venue_score}:** {venue_scores.min():.0f}")
    
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Future Projections":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("Future Projections & Upcoming Season Analysis")
    
    # Current year for projections
    current_year = datetime.now().year
    projection_years = list(range(current_year, current_year + 6))
    
    # Select year for projection
    projection_year = st.selectbox("Select Year for Projection", projection_years)
    
    # Historical trend analysis and projection for active teams
    st.subheader("Team Performance Projection")
    
    # Calculate historical performance for each active team
    historical_trends = {}
    projected_performance = {}
    
    for team in active_teams:
        # Get historical win rate by year
        team_matches = matches_df[(matches_df['batting_team'] == team) | (matches_df['bowling_team'] == team)]
        
        if team_matches.empty:
            continue
            
        yearly_stats = []
        
        for year in sorted(team_matches['year'].unique()):
            year_matches = team_matches[team_matches['year'] == year]
            wins = sum(year_matches['match_won_by'] == team)
            win_rate = wins / len(year_matches) if len(year_matches) > 0 else 0
            yearly_stats.append((year, win_rate))
        
        historical_trends[team] = yearly_stats
        
        # Simple projection - use average of last 3 years or available data
        recent_years = [rate for year, rate in yearly_stats if year >= current_year - 3]
        if recent_years:
            projected_rate = sum(recent_years) / len(recent_years)
        else:
            projected_rate = sum([rate for _, rate in yearly_stats]) / len(yearly_stats) if yearly_stats else 0
        
        # Add some randomness for future years (simplified projection)
        projected_performance[team] = min(1.0, max(0.0, projected_rate + (np.random.random() - 0.5) * 0.1))
    
    # Create projection chart
    fig_projection = go.Figure()
    
    # Add historical data lines
    for team, yearly_data in historical_trends.items():
        if not yearly_data:
            continue
            
        years = [year for year, _ in yearly_data]
        rates = [rate for _, rate in yearly_data]
        
        fig_projection.add_trace(go.Scatter(
            x=years,
            y=rates,
            mode='lines+markers',
            name=team,
            line=dict(width=2)
        ))
    
    # Add projection points
    projection_df = pd.DataFrame({
        'Team': list(projected_performance.keys()),
        'Projected_Win_Rate': list(projected_performance.values())
    }).sort_values('Projected_Win_Rate', ascending=False)
    
    # Project top teams
    st.subheader(f"Projected Team Rankings for {projection_year}")
    
    # Create a ranking table
    projection_df['Rank'] = range(1, len(projection_df) + 1)
    projection_df['Projected_Win_Rate'] = projection_df['Projected_Win_Rate'] * 100
    projection_df = projection_df[['Rank', 'Team', 'Projected_Win_Rate']]
    projection_df.columns = ['Rank', 'Team', 'Projected Win Rate (%)']
    projection_df['Projected Win Rate (%)'] = projection_df['Projected Win Rate (%)'].round(1)
    
    st.table(projection_df)
    
    # Create a bar chart for the projected performance
    fig_proj_bar = px.bar(
        projection_df,
        x='Team',
        y='Projected Win Rate (%)',
        title=f"Projected Team Performance for {projection_year}",
        color='Projected Win Rate (%)',
        color_continuous_scale='Viridis',
        text='Projected Win Rate (%)'
    )
    
    fig_proj_bar.update_traces(texttemplate='%{text:.1f}%', textposition='inside')
    fig_proj_bar.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig_proj_bar, use_container_width=True)
    
    # Playoff qualification probability
    st.subheader("Playoff Qualification Probability")
    
    # Simple model - teams with higher projected win rates have higher playoff probabilities
    projection_df['Playoff Probability (%)'] = 100 * (1 - (projection_df['Rank'] - 1) / 10)
    projection_df['Playoff Probability (%)'] = projection_df['Playoff Probability (%)'].clip(5, 95).round(1)
    
    fig_playoff = px.bar(
        projection_df,
        x='Team',
        y='Playoff Probability (%)',
        title=f"Projected Playoff Qualification Probability for {projection_year}",
        color='Playoff Probability (%)',
        color_continuous_scale='Reds',
        text='Playoff Probability (%)'
    )
    
    fig_playoff.update_traces(texttemplate='%{text:.1f}%', textposition='inside')
    fig_playoff.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig_playoff, use_container_width=True)
    
    # Championship win probability
    st.subheader("Championship Win Probability")
    
    # Even more skewed for championship
    projection_df['Championship Probability (%)'] = 100 * (1 - (projection_df['Rank'] - 1) / 5) ** 2
    projection_df['Championship Probability (%)'] = projection_df['Championship Probability (%)'].clip(1, 80).round(1)
    # Normalize to sum to 100%
    total_prob = projection_df['Championship Probability (%)'].sum()
    projection_df['Championship Probability (%)'] = projection_df['Championship Probability (%)'] / total_prob * 100
    
    fig_champ = px.pie(
        projection_df,
        names='Team',
        values='Championship Probability (%)',
        title=f"Projected Championship Win Probability for {projection_year}",
        hole=0.4
    )
    
    st.plotly_chart(fig_champ, use_container_width=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Player projections section
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Player Performance Projections")
    
    # Top run scorer projection
    top_batsmen = batting_stats.groupby('Batsman')['Total_Runs'].sum().sort_values(ascending=False).head(10).reset_index()
    
    fig_batsmen = px.bar(
        top_batsmen,
        x='Batsman',
        y='Total_Runs',
        title=f"Projected Top Run Scorers for {projection_year}",
        color='Total_Runs',
        color_continuous_scale='Oranges'
    )
    
    fig_batsmen.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig_batsmen, use_container_width=True)
    
    # Top wicket taker projection
    top_bowlers = bowling_stats.groupby('Bowler')['Wickets'].sum().sort_values(ascending=False).head(10).reset_index()
    
    fig_bowlers = px.bar(
        top_bowlers,
        x='Bowler',
        y='Wickets',
        title=f"Projected Top Wicket Takers for {projection_year}",
        color='Wickets',
        color_continuous_scale='Greens'
    )
    
    fig_bowlers.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig_bowlers, use_container_width=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

# Add a footer
st.markdown("""
<div style='text-align: center; padding: 20px; color: #666;'>
    <p>IPL Advanced Analytics Platform © 2025 | Developed with Streamlit</p>
    <p>Data sourced from comprehensive IPL records (2008-2025)</p>
</div>
""", unsafe_allow_html=True)
