"""
IPL Team Analysis & Decision Support System
A professional analytics platform for IPL teams
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
import joblib

# Import custom modules
import sys
sys.path.append('utils')
sys.path.append('models')

from utils.data_utils import (
    load_and_preprocess_data,
    get_active_teams,
    create_match_df,
    get_team_color
)

from utils.analytics import (
    create_team_statistics,
    create_batting_statistics,
    create_bowling_statistics,
    create_yearly_performance,
    get_head_to_head_stats,
    get_venue_statistics,
    suggest_playing_xi
)

from models.predictive_models import (
    MatchWinPredictor,
    FirstInningsScorePredictor
)

# Set page configuration
st.set_page_config(
    page_title="IPL Team Analysis & Decision Support System",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
with open('static/css/style.css') as f:
    st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Page header
st.markdown("""
<div class="title-container">
    <h1 class="title">IPL Team Analysis & Decision Support System</h1>
    <p class="subtitle">Professional analytics for team management, coaching staff, and owners</p>
</div>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    df = load_and_preprocess_data('./data/IPL.csv')
    return df

# Load once
df = load_data()
matches_df = create_match_df(df)
active_teams = get_active_teams(df)

# Create dataframes for different analyses
@st.cache_data
def create_analysis_dfs():
    # Team statistics
    team_stats = create_team_statistics(matches_df)
    
    # Batting statistics
    batting_stats = create_batting_statistics(df)
    
    # Bowling statistics
    bowling_stats = create_bowling_statistics(df)
    
    # Year by year performance
    yearly_perf = create_yearly_performance(matches_df)
    
    return team_stats, batting_stats, bowling_stats, yearly_perf

team_stats, batting_stats, bowling_stats, yearly_perf = create_analysis_dfs()

# Utility functions for searchable dropdowns
def searchable_team_select(label, teams_list, key=None, default_index=0):
    """Create a searchable team selection dropdown"""
    search_term = st.text_input(f"🔍 {label}", key=f"{key}_search" if key else None, 
                               placeholder="Type team name to search...")
    
    # Filter teams based on search
    if search_term:
        filtered_teams = [team for team in teams_list if search_term.lower() in team.lower()]
        if filtered_teams:
            selected = st.selectbox(
                "Select from filtered results:",
                filtered_teams,
                key=key,
                index=0
            )
        else:
            st.warning(f"No teams found matching '{search_term}'")
            selected = None
    else:
        selected = st.selectbox(
            "Or select from all teams:",
            teams_list,
            key=key,
            index=default_index
        )
    
    return selected

def searchable_player_select(label, players_list, key=None, default_index=0):
    """Create a searchable player selection dropdown"""
    search_term = st.text_input(f"🔍 {label}", key=f"{key}_search" if key else None,
                               placeholder="Type player name to search...")
    
    # Filter players based on search
    if search_term:
        filtered_players = [player for player in players_list if search_term.lower() in player.lower()]
        if filtered_players:
            # Limit to top 20 matches for better UX
            display_players = filtered_players[:20] if len(filtered_players) > 20 else filtered_players
            selected = st.selectbox(
                f"Select from {len(filtered_players)} matching players:",
                display_players,
                key=key,
                index=0
            )
            if len(filtered_players) > 20:
                st.info(f"Showing top 20 of {len(filtered_players)} matches. Refine search for more specific results.")
        else:
            st.warning(f"No players found matching '{search_term}'")
            selected = None
    else:
        # Show top 50 players initially
        display_players = players_list[:50]
        selected = st.selectbox(
            f"Or select from top {len(display_players)} players:",
            display_players,
            key=key,
            index=default_index
        )
        if len(players_list) > 50:
            st.info(f"Showing top 50 of {len(players_list)} players. Use search above to find specific players.")
    
    return selected

def searchable_venue_select(label, venues_list, key=None, default_index=0):
    """Create a searchable venue selection dropdown"""
    search_term = st.text_input(f"🔍 {label}", key=f"{key}_search" if key else None,
                               placeholder="Type venue or city name to search...")
    
    # Filter venues based on search
    if search_term:
        filtered_venues = [venue for venue in venues_list if search_term.lower() in venue.lower()]
        if filtered_venues:
            selected = st.selectbox(
                f"Select from {len(filtered_venues)} matching venues:",
                filtered_venues,
                key=key,
                index=0
            )
        else:
            st.warning(f"No venues found matching '{search_term}'")
            selected = None
    else:
        # Show first 20 venues initially
        display_venues = venues_list[:20]
        selected = st.selectbox(
            f"Or select from venues:",
            display_venues,
            key=key,
            index=default_index
        )
        if len(venues_list) > 20:
            st.info(f"Showing first 20 of {len(venues_list)} venues. Use search above to find specific venues.")
    
    return selected

# Train predictive models
@st.cache_resource
def load_or_train_models():
    # Match win predictor
    win_predictor = MatchWinPredictor()
    score_predictor = FirstInningsScorePredictor()
    
    # Check if models exist, otherwise train them
    try:
        win_predictor.load('./models/match_win_predictor.joblib')
        score_predictor.load('./models/first_innings_score_predictor.joblib')
    except:
        # Train models
        win_predictor.train(matches_df)
        win_predictor.save('./models/match_win_predictor.joblib')
        
        score_predictor.train(df)
        score_predictor.save('./models/first_innings_score_predictor.joblib')
    
    return win_predictor, score_predictor

win_predictor, score_predictor = load_or_train_models()

# Create a sidebar for navigation
st.sidebar.title("IPL Analytics Navigator")
page = st.sidebar.selectbox(
    "Choose Analysis Module",
    ["Overview Dashboard", "Team Performance Analyzer", "Venue Analytics", "Player Intelligence System",
     "Head-to-Head Analysis", "Match Predictor", "Auction & Planning"]
)

# Apply team filter for all pages
selected_team = st.sidebar.selectbox("Select Team to Focus", ["All Teams"] + active_teams)

# Main content based on selected page
if page == "Overview Dashboard":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("IPL Overview Dashboard")
    
    # Show key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_matches = len(matches_df)
        st.metric("Total Matches", f"{total_matches}")
    
    with col2:
        total_runs = df['runs_batter'].sum() + df['runs_extras'].sum()
        st.metric("Total Runs", f"{total_runs:,}")
    
    with col3:
        total_wickets = df['wicket_kind'].notna().sum()
        st.metric("Total Wickets", f"{total_wickets:,}")
    
    with col4:
        # Calculate first innings average correctly using the ball-by-ball data
        avg_first_innings = df[df['innings'] == 1].groupby('match_id')['team_runs'].max().mean()
        st.metric("Avg. First Innings Score", f"{avg_first_innings:.1f}")
    
    # Team performance summary
    st.subheader("Team Performance Summary")
    fig = px.bar(
        team_stats.sort_values('Win_Rate', ascending=False),
        x='Team',
        y='Win_Rate',
        color='Win_Rate',
        text_auto='.1f',
        color_continuous_scale='RdYlGn',
        title="Team Win Rates (%)"
    )
    fig.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig, width='stretch')
    
    # Season-wise trend
    st.subheader("Season-wise Trend")
    
    # Get matches by year
    yearly_matches = matches_df.groupby('year').size().reset_index()
    yearly_matches.columns = ['Year', 'Matches']
    
    # Create trend chart
    fig = px.line(
        yearly_matches,
        x='Year',
        y='Matches',
        markers=True,
        title="IPL Matches Per Season"
    )
    st.plotly_chart(fig, width='stretch')
    
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Team Performance Analyzer":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("Team Performance Analytics")
    
    if selected_team != "All Teams":
        team_filter = selected_team
        st.subheader(f"Focused Analysis: {team_filter}")
    else:
        team_filter = searchable_team_select("Select a team to analyze", active_teams, key="team_analyzer")
    
    # Team performance metrics
    team_matches = matches_df[(matches_df['batting_team'] == team_filter) | (matches_df['bowling_team'] == team_filter)]
    team_wins = team_matches[team_matches['match_won_by'] == team_filter]
    win_percentage = len(team_wins) / len(team_matches) * 100 if len(team_matches) > 0 else 0
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Matches", len(team_matches))
    
    with col2:
        st.metric("Matches Won", len(team_wins))
    
    with col3:
        st.metric("Win Rate", f"{win_percentage:.1f}%")
    
    with col4:
        # Find best venue
        team_venues = team_matches.groupby('venue').agg(
            matches=('match_id', 'count'),
            wins=('match_won_by', lambda x: sum(x == team_filter))
        )
        team_venues['win_rate'] = team_venues['wins'] / team_venues['matches'] * 100
        
        # Find best venue with at least 3 matches
        best_venues = team_venues[team_venues['matches'] >= 3].sort_values('win_rate', ascending=False)
        
        if len(best_venues) > 0:
            best_venue = best_venues.index[0]
            best_venue_winrate = best_venues['win_rate'].iloc[0]
            st.metric("Best Venue", f"{best_venue}\n({best_venue_winrate:.1f}%)")
        else:
            st.metric("Best Venue", "Not enough data")
    
    # Season performance
    st.subheader("Season Performance")
    
    team_yearly = yearly_perf[yearly_perf['Team'] == team_filter]
    yearly_analysis = pd.DataFrame({
        'Year': sorted(matches_df['year'].unique())
    })
    
    # Merge with team yearly data
    if not team_yearly.empty:
        yearly_analysis = yearly_analysis.merge(team_yearly, on='Year', how='left')
        yearly_analysis['Matches_Won'].fillna(0, inplace=True)
        
        # Calculate total matches per year
        yearly_total_matches = matches_df[
            (matches_df['batting_team'] == team_filter) | (matches_df['bowling_team'] == team_filter)
        ].groupby('year').size().reset_index()
        yearly_total_matches.columns = ['Year', 'Total_Matches']
        
        yearly_analysis = yearly_analysis.merge(yearly_total_matches, on='Year', how='left')
        yearly_analysis['Total_Matches'].fillna(0, inplace=True)
        
        # Calculate win rate
        yearly_analysis['Win_Rate'] = yearly_analysis['Matches_Won'] / yearly_analysis['Total_Matches'] * 100
        yearly_analysis['Win_Rate'].fillna(0, inplace=True)
        
        # Create chart
        fig = px.line(
            yearly_analysis,
            x='Year',
            y='Win_Rate',
            markers=True,
            title=f"{team_filter} Season-wise Win Rate (%)"
        )
        st.plotly_chart(fig, width='stretch')
    
    # Add a data table below the chart
    st.dataframe(yearly_analysis, width='stretch')
    
    # Player performance
    st.subheader("Key Player Performance")
    
    # Year selection for seasonal key players
    available_years = sorted(df['year'].unique())
    col1, col2 = st.columns([2, 3])
    
    with col1:
        selected_year = st.selectbox(
            "Select Season for Key Players Analysis",
            ["All Seasons"] + [str(year) for year in available_years],
            key="team_year_selector"
        )
    
    with col2:
        if selected_year != "All Seasons":
            st.info(f"📊 Showing key players performance for {selected_year} season only")
        else:
            st.info("📊 Showing key players performance across all seasons")
    
    # Filter data based on selected year
    if selected_year == "All Seasons":
        year_filtered_df = df
        year_display = "All Seasons"
    else:
        year_filtered_df = df[df['year'] == int(selected_year)]
        year_display = selected_year
    
    # Create year-filtered statistics
    from utils.analytics import create_batting_statistics, create_bowling_statistics
    year_batting_stats = create_batting_statistics(year_filtered_df)
    year_bowling_stats = create_bowling_statistics(year_filtered_df)
    
    # Top batsmen
    team_batsmen = year_batting_stats[year_batting_stats['Team'] == team_filter].sort_values('Total_Runs', ascending=False).head(5)
    
    if not team_batsmen.empty:
        st.write("**Top Batsmen**")
        fig = px.bar(
            team_batsmen,
            x='Batsman',
            y='Total_Runs',
            text_auto=True,
            color='Strike_Rate',
            color_continuous_scale='Blues',
            title=f"Top 5 Batsmen for {team_filter} ({year_display})"
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, width='stretch')
    else:
        st.warning(f"No batting data found for {team_filter} in {year_display}")
    
    # Top bowlers
    team_bowlers = year_bowling_stats[year_bowling_stats['Team'] == team_filter].sort_values('Wickets', ascending=False).head(5)
    
    if not team_bowlers.empty:
        st.write("**Top Bowlers**")
        fig = px.bar(
            team_bowlers,
            x='Bowler',
            y='Wickets',
            text_auto=True,
            color='Economy',
            color_continuous_scale='Blues',
            title=f"Top 5 Bowlers for {team_filter} ({year_display})"
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, width='stretch')
    else:
        st.warning(f"No bowling data found for {team_filter} in {year_display}")
    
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
        selected_venue = searchable_venue_select("Select a venue", filtered_venues, key="venue_selector")
    
    # Venue statistics
    venue_matches = df[df['venue'] == selected_venue]
    total_venue_matches = venue_matches['match_id'].nunique()
    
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
        batting_first_win_pct = batting_first_wins['match_id'].nunique() / total_venue_matches * 100
        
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
                # Count unique matches, not ball-by-ball records
                unique_matches = team_matches['match_id'].nunique()
                team_wins = team_matches[team_matches['match_won_by'] == team]
                unique_wins = team_wins['match_id'].nunique()
                win_rate = unique_wins / unique_matches * 100
                team_venue_stats.append({
                    'Team': team,
                    'Matches': unique_matches,
                    'Wins': unique_wins,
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
                st.plotly_chart(fig, width='stretch')
                
                # Display the data table
                st.dataframe(venue_team_df.sort_values('Win Rate', ascending=False), width='stretch')
            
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
            st.plotly_chart(fig, width='stretch')
    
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
        st.dataframe(india_df, width='stretch')
        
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
    
    player_type = st.radio("Select Player Type", ["Batsman", "Bowler"])
    
    if player_type == "Batsman":
        # Batsman analysis
        
        if selected_team != "All Teams":
            batsmen_list = batting_stats[batting_stats['Team'] == selected_team]['Batsman'].unique()
        else:
            batsmen_list = batting_stats['Batsman'].unique()
        
        selected_batsman = searchable_player_select("Select Batsman", sorted(batsmen_list), key="batsman_selector")
        
        if selected_batsman:
            # Filter data for selected batsman
            batsman_data = batting_stats[batting_stats['Batsman'] == selected_batsman]
            
            # Display metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Runs", int(batsman_data['Total_Runs'].sum()))
            
            with col2:
                st.metric("Balls Faced", int(batsman_data['Balls_Faced'].sum()))
            
            with col3:
                total_runs = batsman_data['Total_Runs'].sum()
                total_balls = batsman_data['Balls_Faced'].sum()
                strike_rate = (total_runs / total_balls * 100) if total_balls > 0 else 0
                st.metric("Strike Rate", f"{strike_rate:.2f}")
            
            with col4:
                teams_played = batsman_data['Team'].nunique()
                st.metric("Teams", teams_played)
            
            # Team-wise performance
            st.subheader(f"{selected_batsman}'s Team-wise Performance")
            team_perf = batsman_data.groupby('Team').agg({
                'Total_Runs': 'sum',
                'Balls_Faced': 'sum'
            }).reset_index()
            
            team_perf['Strike_Rate'] = team_perf['Total_Runs'] / team_perf['Balls_Faced'] * 100
            
            # Create chart
            fig = px.bar(
                team_perf.sort_values('Total_Runs', ascending=False),
                x='Team',
                y='Total_Runs',
                color='Strike_Rate',
                text_auto=True,
                color_continuous_scale='Blues',
                title=f"{selected_batsman}'s Performance by Team"
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, width='stretch')
            
            # Detailed statistics
            st.subheader("Detailed Statistics")
            st.dataframe(team_perf.sort_values('Total_Runs', ascending=False), width='stretch')
    
    else:
        # Bowler analysis
        if selected_team != "All Teams":
            bowlers_list = bowling_stats[bowling_stats['Team'] == selected_team]['Bowler'].unique()
        else:
            bowlers_list = bowling_stats['Bowler'].unique()
        
        selected_bowler = searchable_player_select("Select Bowler", sorted(bowlers_list), key="bowler_selector")
        
        if selected_bowler:
            # Filter data for selected bowler
            bowler_data = bowling_stats[bowling_stats['Bowler'] == selected_bowler]
            
            # Display metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Wickets", int(bowler_data['Wickets'].sum()))
            
            with col2:
                st.metric("Overs Bowled", f"{bowler_data['Overs'].sum():.1f}")
            
            with col3:
                total_wickets = bowler_data['Wickets'].sum()
                total_overs = bowler_data['Overs'].sum()
                bowling_avg = (bowler_data['runs_bowler'].sum() / total_wickets) if total_wickets > 0 else 0
                st.metric("Bowling Average", f"{bowling_avg:.2f}")
            
            with col4:
                total_runs = bowler_data['runs_bowler'].sum()
                economy = (total_runs / total_overs) if total_overs > 0 else 0
                st.metric("Economy Rate", f"{economy:.2f}")
            
            # Team-wise performance
            st.subheader(f"{selected_bowler}'s Team-wise Performance")
            team_perf = bowler_data.groupby('Team').agg({
                'Wickets': 'sum',
                'Overs': 'sum',
                'runs_bowler': 'sum'
            }).reset_index()
            
            team_perf['Economy'] = team_perf['runs_bowler'] / team_perf['Overs']
            
            # Create chart
            fig = px.bar(
                team_perf.sort_values('Wickets', ascending=False),
                x='Team',
                y='Wickets',
                color='Economy',
                text_auto=True,
                color_continuous_scale='Blues',
                title=f"{selected_bowler}'s Performance by Team"
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, width='stretch')
            
            # Detailed statistics
            st.subheader("Detailed Statistics")
            st.dataframe(team_perf.sort_values('Wickets', ascending=False), width='stretch')
    
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Head-to-Head Analysis":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("Head-to-Head Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if selected_team != "All Teams":
            team1 = selected_team
        else:
            team1 = searchable_team_select("Select Team 1", active_teams, key="team1")
    
    with col2:
        remaining_teams = [team for team in active_teams if team != team1]
        team2 = searchable_team_select("Select Team 2", sorted(remaining_teams), key="team2")
    
    # Get head-to-head stats
    h2h_matches = matches_df[
        ((matches_df['batting_team'] == team1) & (matches_df['bowling_team'] == team2)) | 
        ((matches_df['batting_team'] == team2) & (matches_df['bowling_team'] == team1))
    ]
    
    total_matches = len(h2h_matches)
    
    if total_matches > 0:
        team1_wins = sum(h2h_matches['match_won_by'] == team1)
        team2_wins = sum(h2h_matches['match_won_by'] == team2)
        
        # Calculate win percentages
        team1_win_pct = (team1_wins / total_matches) * 100
        team2_win_pct = (team2_wins / total_matches) * 100
        
        # Display head-to-head metrics
        st.subheader(f"{team1} vs {team2} Head-to-Head")
        
        # Create a gauge-like chart for win distribution
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=['Win Percentage'],
            x=[team1_win_pct],
            name=team1,
            orientation='h',
            marker=dict(color=get_team_color(team1))
        ))
        fig.add_trace(go.Bar(
            y=['Win Percentage'],
            x=[team2_win_pct],
            name=team2,
            orientation='h',
            marker=dict(color=get_team_color(team2))
        ))
        
        fig.update_layout(
            barmode='stack',
            title=f"Head-to-Head Win Rate: {team1}: {team1_win_pct:.1f}% vs {team2}: {team2_win_pct:.1f}%",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=150,
            margin=dict(l=20, r=20, t=80, b=20),
        )
        
        st.plotly_chart(fig, width='stretch')
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Matches", total_matches)
        
        with col2:
            st.metric(f"{team1} Wins", f"{team1_wins} ({team1_win_pct:.1f}%)")
        
        with col3:
            st.metric(f"{team2} Wins", f"{team2_wins} ({team2_win_pct:.1f}%)")
        
        # Recent form
        st.subheader("Recent Match History")
        recent_matches = h2h_matches.sort_values('date', ascending=False).head(5)
        
        # Create a dataframe for display
        recent_df = pd.DataFrame({
            'Date': recent_matches['date'].dt.strftime('%Y-%m-%d'),
            'Venue': recent_matches['venue'],
            'Winner': recent_matches['match_won_by'],
            'Win Type': recent_matches['win_outcome'].fillna('Normal'),
            'Toss Winner': recent_matches['toss_winner'],
            'Toss Decision': recent_matches['toss_decision']
        })
        
        st.dataframe(recent_df, width='stretch')
        
        # Venue analysis for these teams
        st.subheader("Venue-wise Performance")
        venue_stats = h2h_matches.groupby('venue').agg(
            matches=('match_id', 'nunique'),
            team1_wins=('match_won_by', lambda x: sum(x == team1)),
            team2_wins=('match_won_by', lambda x: sum(x == team2))
        ).reset_index()
        
        venue_stats['team1_win_pct'] = venue_stats['team1_wins'] / venue_stats['matches'] * 100
        venue_stats['team2_win_pct'] = venue_stats['team2_wins'] / venue_stats['matches'] * 100
        
        # Filter venues with multiple matches
        venue_stats = venue_stats[venue_stats['matches'] > 1]
        
        if not venue_stats.empty:
            # Create a stacked bar chart
            fig = go.Figure()
            
            for idx, row in venue_stats.iterrows():
                fig.add_trace(go.Bar(
                    x=[row['venue']],
                    y=[row['team1_win_pct']],
                    name=f"{team1}" if idx == 0 else None,
                    marker_color=get_team_color(team1),
                    showlegend=True if idx == 0 else False
                ))
                
                fig.add_trace(go.Bar(
                    x=[row['venue']],
                    y=[row['team2_win_pct']],
                    name=f"{team2}" if idx == 0 else None,
                    marker_color=get_team_color(team2),
                    showlegend=True if idx == 0 else False
                ))
            
            fig.update_layout(
                barmode='stack',
                title=f"Venue-wise Win % for {team1} vs {team2}",
                xaxis_title="Venue",
                yaxis_title="Win Percentage",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                xaxis_tickangle=-45
            )
            
            st.plotly_chart(fig, width='stretch')
            
            # Add a data table for details
            st.dataframe(venue_stats, width='stretch')
    
    else:
        st.info(f"No head-to-head matches found between {team1} and {team2}")
    
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Match Predictor":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("IPL Match Predictor")
    
    st.write("Use this tool to predict the outcome of an upcoming match.")
    
    # Match inputs
    col1, col2 = st.columns(2)
    
    with col1:
        if selected_team != "All Teams":
            batting_team = selected_team
        else:
            batting_team = searchable_team_select("Batting Team", active_teams, key="match_batting_team")
        
        toss_winner = searchable_team_select("Toss Winner", active_teams, key="match_toss_winner")
    
    with col2:
        remaining_teams = [team for team in active_teams if team != batting_team]
        bowling_team = searchable_team_select("Bowling Team", remaining_teams, key="match_bowling_team")
        
        toss_decision = st.selectbox("Toss Decision", ["bat", "field"])
    
    venue = searchable_venue_select("Venue", sorted(df['venue'].unique()), key="match_venue")
    
    if st.button("Predict Match Outcome", key="predict_match"):
        # Get prediction
        try:
            win_probabilities = win_predictor.predict(venue, batting_team, bowling_team, toss_winner, toss_decision)
            
            # Display prediction
            st.subheader("Match Prediction")
            
            # Create a gauge-like chart for win probability
            fig = go.Figure()
            fig.add_trace(go.Bar(
                y=['Win Probability'],
                x=[win_probabilities[batting_team]],
                name=batting_team,
                orientation='h',
                marker=dict(color=get_team_color(batting_team))
            ))
            fig.add_trace(go.Bar(
                y=['Win Probability'],
                x=[win_probabilities[bowling_team]],
                name=bowling_team,
                orientation='h',
                marker=dict(color=get_team_color(bowling_team))
            ))
            
            fig.update_layout(
                barmode='stack',
                title="Match Win Probability",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=150,
                margin=dict(l=20, r=20, t=80, b=20),
            )
            
            st.plotly_chart(fig, width='stretch')
            
            # Display metrics
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(f"{batting_team} Win Probability", f"{win_probabilities[batting_team]:.1f}%")
            
            with col2:
                st.metric(f"{bowling_team} Win Probability", f"{win_probabilities[bowling_team]:.1f}%")
            
            # Score prediction
            st.subheader("First Innings Score Prediction")
            
            predicted_score = score_predictor.predict(venue, batting_team, bowling_team)
            
            st.metric("Predicted First Innings Score", predicted_score)
            
            # Key factors
            st.subheader("Key Factors")
            
            # Head-to-head record
            h2h_stats = get_head_to_head_stats(matches_df, batting_team, bowling_team)
            
            st.write(f"**Head-to-Head Record:** {batting_team} has won {h2h_stats['team1_win_pct']:.1f}% of matches against {bowling_team} ({h2h_stats['team1_wins']} out of {h2h_stats['total_matches']} matches)")
            
            # Venue statistics
            venue_stats = get_venue_statistics(matches_df, venue)
            
            st.write(f"**Venue Advantage:** Teams batting first win {venue_stats['batting_first_win_pct']:.1f}% of matches at {venue}")
            
            # Toss advantage
            toss_advantage = sum(matches_df['toss_winner'] == matches_df['match_won_by']) / len(matches_df) * 100
            st.write(f"**Toss Advantage:** Teams winning the toss win {toss_advantage:.1f}% of matches")
            
            # Playing XI suggestion
            st.subheader("Suggested Playing XI")
            
            team_data = pd.merge(
                batting_stats[batting_stats['Team'] == batting_team],
                bowling_stats[bowling_stats['Team'] == batting_team],
                on=['Team', 'Batsman'],
                how='outer'
            )
            
            # This is a simplified suggestion and would need more sophisticated logic in a real app
            st.write(f"Based on performance against {bowling_team} at {venue}, we suggest the following playing XI:")
            
            # List top players - this is very simplistic and would need much more logic in a real app
            suggested_xi = suggest_playing_xi(team_data, bowling_team, venue)
            
            # Display in 2 columns
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Batsmen/All-rounders:**")
                for i, player in enumerate(suggested_xi[:6]):
                    st.write(f"{i+1}. {player}")
            
            with col2:
                st.write("**Bowlers/All-rounders:**")
                for i, player in enumerate(suggested_xi[6:]):
                    st.write(f"{i+7}. {player}")
        
        except Exception as e:
            st.error(f"Error in prediction: {e}")
            st.info("Try selecting different teams or venues with more historical data.")
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # First Innings Score Predictor
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("First Innings Score Predictor")
    
    st.write("Use this tool to predict the first innings score for a match.")
    
    # Score predictor inputs
    col1, col2 = st.columns(2)
    
    with col1:
        if selected_team != "All Teams":
            score_batting_team = selected_team
        else:
            score_batting_team = searchable_team_select("Batting Team", active_teams, key="score_batting_team")
    
    with col2:
        remaining_teams = [team for team in active_teams if team != score_batting_team]
        score_bowling_team = searchable_team_select("Bowling Team", remaining_teams, key="score_bowling_team")
    
    score_venue = searchable_venue_select("Venue", sorted(df['venue'].unique()), key="score_venue")
    
    if st.button("Predict Score", key="predict_score"):
        # Get prediction
        try:
            predicted_score = score_predictor.predict(score_venue, score_batting_team, score_bowling_team)
            
            # Display prediction
            st.subheader("Score Prediction")
            
            # Create a gauge chart for predicted score
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=predicted_score,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': f"Predicted First Innings Score for {score_batting_team}"},
                gauge={
                    'axis': {'range': [None, 250]},
                    'bar': {'color': get_team_color(score_batting_team)},
                    'steps': [
                        {'range': [0, 120], 'color': "red"},
                        {'range': [120, 160], 'color': "orange"},
                        {'range': [160, 200], 'color': "yellow"},
                        {'range': [200, 250], 'color': "green"}
                    ]
                }
            ))
            
            st.plotly_chart(fig, width='stretch')
            
            # Historical comparison
            team_scores = df[df['batting_team'] == score_batting_team].groupby('match_id')['team_runs'].max()
            avg_team_score = team_scores.mean()
            
            venue_team_scores = df[(df['batting_team'] == score_batting_team) & (df['venue'] == score_venue)].groupby('match_id')['team_runs'].max()
            avg_venue_score = venue_team_scores.mean() if len(venue_team_scores) > 0 else 0
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(f"{score_batting_team}'s Average Score", f"{avg_team_score:.1f}", f"{predicted_score - avg_team_score:.1f}")
            
            with col2:
                if avg_venue_score > 0:
                    st.metric(f"{score_batting_team}'s Average at {score_venue.split(',')[0]}", f"{avg_venue_score:.1f}", f"{predicted_score - avg_venue_score:.1f}")
                else:
                    st.metric(f"{score_batting_team}'s Average at {score_venue.split(',')[0]}", "No data")
            
            # Score distribution visualization
            st.subheader("Historical Score Distribution")
            
            fig = px.histogram(
                team_scores,
                nbins=20,
                title=f"{score_batting_team}'s Historical Score Distribution",
                labels={"value": "Score", "count": "Frequency"},
                color_discrete_sequence=[get_team_color(score_batting_team)]
            )
            
            # Add vertical line for predicted score
            fig.add_vline(x=predicted_score, line_dash="dash", line_color="red", annotation_text="Predicted Score", annotation_position="top right")
            
            st.plotly_chart(fig, width='stretch')
        
        except Exception as e:
            st.error(f"Error in score prediction: {e}")
            st.info("Try selecting different teams or venues with more historical data.")
    
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Auction & Planning":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("Auction & Season Planning")
    
    st.write("Use this module to plan for upcoming auctions and seasons.")
    
    # Team selection
    if selected_team != "All Teams":
        planning_team = selected_team
    else:
        planning_team = searchable_team_select("Select Team for Planning", active_teams, key="planning_team")
    
    # Player role analysis
    st.subheader("Squad Role Analysis")
    
    # Get team players
    team_batsmen = batting_stats[batting_stats['Team'] == planning_team]['Batsman'].unique()
    team_bowlers = bowling_stats[bowling_stats['Team'] == planning_team]['Bowler'].unique()
    
    all_players = set(team_batsmen).union(set(team_bowlers))
    
    # Categorize players (simplified - would need more logic in a real app)
    batsmen = []
    bowlers = []
    all_rounders = []
    
    for player in all_players:
        is_batsman = player in team_batsmen
        is_bowler = player in team_bowlers
        
        if is_batsman and is_bowler:
            all_rounders.append(player)
        elif is_batsman:
            batsmen.append(player)
        elif is_bowler:
            bowlers.append(player)
    
    # Display squad composition
    fig = go.Figure(data=[go.Pie(
        labels=['Batsmen', 'Bowlers', 'All-rounders'],
        values=[len(batsmen), len(bowlers), len(all_rounders)],
        hole=.3,
        marker_colors=['#ff9999', '#66b3ff', '#99ff99']
    )])
    
    fig.update_layout(
        title_text=f"{planning_team} Squad Composition",
        annotations=[dict(text=f'{len(all_players)} players', x=0.5, y=0.5, font_size=20, showarrow=False)]
    )
    
    st.plotly_chart(fig, width='stretch')
    
    # Squad details
    st.subheader("Current Squad Details")
    
    tab1, tab2, tab3 = st.tabs(["Batsmen", "Bowlers", "All-rounders"])
    
    with tab1:
        if batsmen:
            batsmen_stats = batting_stats[batting_stats['Team'] == planning_team]
            batsmen_stats = batsmen_stats[batsmen_stats['Batsman'].isin(batsmen)]
            
            st.dataframe(batsmen_stats.sort_values('Total_Runs', ascending=False), width='stretch')
        else:
            st.info("No specialist batsmen found for this team.")
    
    with tab2:
        if bowlers:
            bowlers_stats = bowling_stats[bowling_stats['Team'] == planning_team]
            bowlers_stats = bowlers_stats[bowlers_stats['Bowler'].isin(bowlers)]
            
            st.dataframe(bowlers_stats.sort_values('Wickets', ascending=False), width='stretch')
        else:
            st.info("No specialist bowlers found for this team.")
    
    with tab3:
        if all_rounders:
            # Get batting stats
            ar_batting = batting_stats[batting_stats['Team'] == planning_team]
            ar_batting = ar_batting[ar_batting['Batsman'].isin(all_rounders)]
            
            # Get bowling stats
            ar_bowling = bowling_stats[bowling_stats['Team'] == planning_team]
            ar_bowling = ar_bowling[ar_bowling['Bowler'].isin(all_rounders)]
            
            # Display
            st.write("**Batting Stats:**")
            st.dataframe(ar_batting.sort_values('Total_Runs', ascending=False), width='stretch')
            
            st.write("**Bowling Stats:**")
            st.dataframe(ar_bowling.sort_values('Wickets', ascending=False), width='stretch')
        else:
            st.info("No all-rounders found for this team.")
    
    # Player value analysis - simplified for demo
    st.subheader("Player Value Analysis")
    
    # Calculate simplified player values (would be more complex in a real system)
    player_values = []
    
    for player in batsmen:
        bat_stats = batting_stats[(batting_stats['Team'] == planning_team) & (batting_stats['Batsman'] == player)]
        
        if not bat_stats.empty:
            runs = bat_stats['Total_Runs'].sum()
            sr = bat_stats['Strike_Rate'].mean()
            
            # Simplified value formula for batsmen
            value = (runs * 0.7) + (sr * 0.3)
            
            player_values.append({
                'Player': player,
                'Role': 'Batsman',
                'Key Stat': f"{runs:.0f} runs",
                'Performance Index': value,
                'Retention Priority': 'High' if value > 1000 else 'Medium' if value > 500 else 'Low'
            })
    
    for player in bowlers:
        bowl_stats = bowling_stats[(bowling_stats['Team'] == planning_team) & (bowling_stats['Bowler'] == player)]
        
        if not bowl_stats.empty:
            wickets = bowl_stats['Wickets'].sum()
            economy = bowl_stats['Economy'].mean()
            
            # Simplified value formula for bowlers (lower economy is better)
            value = (wickets * 100) - (economy * 50)
            
            player_values.append({
                'Player': player,
                'Role': 'Bowler',
                'Key Stat': f"{wickets:.0f} wickets",
                'Performance Index': value,
                'Retention Priority': 'High' if value > 1000 else 'Medium' if value > 500 else 'Low'
            })
    
    for player in all_rounders:
        bat_stats = batting_stats[(batting_stats['Team'] == planning_team) & (batting_stats['Batsman'] == player)]
        bowl_stats = bowling_stats[(bowling_stats['Team'] == planning_team) & (bowling_stats['Bowler'] == player)]
        
        if not bat_stats.empty and not bowl_stats.empty:
            runs = bat_stats['Total_Runs'].sum()
            sr = bat_stats['Strike_Rate'].mean()
            wickets = bowl_stats['Wickets'].sum()
            economy = bowl_stats['Economy'].mean() if 'Economy' in bowl_stats.columns else 0
            
            # Simplified value formula for all-rounders
            bat_value = (runs * 0.7) + (sr * 0.3)
            bowl_value = (wickets * 100) - (economy * 50)
            value = (bat_value * 0.5) + (bowl_value * 0.5)
            
            player_values.append({
                'Player': player,
                'Role': 'All-rounder',
                'Key Stat': f"{runs:.0f} runs, {wickets:.0f} wickets",
                'Performance Index': value,
                'Retention Priority': 'High' if value > 1000 else 'Medium' if value > 500 else 'Low'
            })
    
    if player_values:
        # Create dataframe
        player_value_df = pd.DataFrame(player_values).sort_values('Performance Index', ascending=False)
        
        # Display table
        st.dataframe(player_value_df, width='stretch')
        
        # Retention recommendations
        high_priority = player_value_df[player_value_df['Retention Priority'] == 'High']['Player'].tolist()
        
        if high_priority:
            st.subheader("Key Retention Recommendations")
            st.write("Based on performance analysis, the following players should be prioritized for retention:")
            
            for i, player in enumerate(high_priority[:5]):  # Top 5 only
                st.write(f"{i+1}. **{player}**")
        
        # Areas for improvement
        st.subheader("Areas for Improvement")
        
        # Simple analysis of team strengths/weaknesses
        batsmen_count = len(batsmen)
        bowlers_count = len(bowlers)
        all_rounders_count = len(all_rounders)
        
        if batsmen_count < bowlers_count:
            st.write("**Batting:** Consider adding more specialist batsmen to balance the squad.")
        elif bowlers_count < batsmen_count:
            st.write("**Bowling:** Consider adding more specialist bowlers to balance the squad.")
        
        if all_rounders_count < 3:
            st.write("**All-rounders:** Consider adding more all-rounders for better squad flexibility.")
        
        # Simple overseas player analysis (placeholder - would need more data in a real app)
        st.write("**Overseas Players:** Ensure a balanced mix of overseas players across batting, bowling and all-rounder roles.")
    
    else:
        st.info("Not enough player data available for value analysis.")
    
    st.markdown("</div>", unsafe_allow_html=True)

# Create a footer
st.markdown("""
<div style="text-align: center; margin-top: 30px; padding: 10px; background-color: #f0f2f5; border-radius: 5px;">
    <p style="color: #666; font-size: 14px;">IPL Team Analysis & Decision Support System | Developed for Professional Team Management</p>
    <p style="color: #999; font-size: 12px;">Running locally for data security and offline access</p>
</div>
""", unsafe_allow_html=True)
