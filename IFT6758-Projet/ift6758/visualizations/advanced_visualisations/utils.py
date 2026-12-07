import pandas as pd
from ift6758.visualizations.advanced_visualisations.globals import (team_shots_coords, team_year_shot_count)

def get_teams_shots_for_year(data_frames, year) -> dict:
    """
    This function returns a structure that contains all coordinations of the shots
    for all sessions and all teams. 
    :param data_frames: all events
    :return: dict : a stucture of year_shots_coords[year][team] = {x,y of all events for this team of this year}
    """

    if year in team_shots_coords:
        return team_shots_coords[year]

    year_shots_coords = {}
    team_year_shot_count[year] = {}

    # Get all shots for current year and frop NaN
    year_df = data_frames[(data_frames["season"].astype(str).str[:4] == str(year))].dropna(subset=["x", "y"])

    # Each loop get all shots of a game for a team
    for (team, _), group_df in year_df.groupby(["team", "game_id"]):
        game_coords = build_all_shot_coord(group_df)
        year_shots_coords.setdefault(team, []).extend(game_coords)
        team_year_shot_count[year][team] = team_year_shot_count[year].get(team, 0) + 1


    team_shots_coords[year] = year_shots_coords

    return year_shots_coords

def build_all_shot_coord(shots_for_game) -> list:
    coords_list = []

    first_time_attack = shots_for_game[shots_for_game['zone_code'] == 'O'].iloc[0]
    
    inti_attack_side = determine_init_attack_side(first_time_attack)

    for _, row in shots_for_game.iterrows():
        coords_list.append(get_shot_coord(row, inti_attack_side))

    return coords_list

def determine_init_attack_side(first_time_attack_event):
    # x < 0 attacking to left else right
    side ='left' if first_time_attack_event['x'] < 0 else 'right'
    if first_time_attack_event['period'] % 2 == 0:
        side = 'right' if side == 'left' else 'left'
    return side


def get_shot_coord(event, inti_attack_side) -> tuple:
    """
    This function rebuild all coordinates of each shot into a vertical half rink
    :param event: all information for a single shot
    :param inti_attack_side: attack side from 1st period
    return: tuple : a tuple of coordinates (x,y)
    """
    coord = (0,0)

    if event["period"] == 1:
        coord = calculate_shot_coord(event, inti_attack_side)
    else:
        attack_side = switching_side(event["period"], inti_attack_side)
        coord = calculate_shot_coord(event, attack_side)

    return coord

def calculate_shot_coord(shot_event, side) -> tuple:
    """
    This function calculate new (x,y) after the rotation of 90 degree
    :param event: all information for a single shot
    :param side: attack side
    return: tuple : a tuple of coordinates (x,y)
    """
    coord = (0,0)

    # attacking to left, turn coord 90 degree clockwise rotation
    if side == "left":
        coord = (shot_event["y"], -shot_event["x"])
    else:
        # attacking to right, turn coord 90 degree counterclockwise rotation
        coord = (-shot_event["y"], shot_event["x"])

    return coord

def switching_side(period, inti_attack_side) -> str:
    """
    This function return the side after a period is changed
    :param period: current period
    :param inti_attack_side: attack side from 1st period
    return: str : left or right
    """

    if period % 2 == 0:
        return "left" if inti_attack_side == "right" else "right"
    else:
        return inti_attack_side

