import pandas as pd

SHOT_EVENTS = ("shot-on-goal", "goal")

# Fonction pour creer un dictionaire pour traduire les player id en noms et les team id en noms
def lookup(game):
    # id : nom
    players = {}
    for p in game["rosterSpots"]:
        first_name = p["firstName"]["default"]
        last_name = p["lastName"]["default"]
        players[p["playerId"]] = first_name + " " + last_name

    # id : equipe
    teams = {}
    home = game["homeTeam"]
    away = game["awayTeam"]
    teams[home["id"]] = home["abbrev"]
    teams[away["id"]] = away["abbrev"]

    return players, teams


# Fonction pour determiner la force et si le filet est vide
# Reference: https://gitlab.com/dword4/nhlapi/-/work_items/112
def decode_situation(code, attacker_is_home):

    # Edge case ou le situation code n'est pas disponible ou pas valide
    if code is None or len(code) != 4:
        return None, None

    # Interpreter le situation code dependament de si l'attaquant joue a domicile
    away_goalie = int(code[0])
    away_skaters = int(code[1])
    home_skaters = int(code[2])
    home_goalie = int(code[3])
    if attacker_is_home:
        own_skaters = home_skaters
        own_goalie = home_goalie
        opp_skaters = away_skaters
        opp_goalie = away_goalie
    else:
        own_skaters = away_skaters
        own_goalie = away_goalie
        opp_skaters = home_skaters
        opp_goalie = home_goalie

    # Determiner la force
    own_players = own_skaters + own_goalie
    opp_players = opp_skaters + opp_goalie
    if own_players > opp_players:
        strength = "Advantage"
    elif own_players < opp_players:
        strength = "Disadvantage"
    else:
        strength = "Equal"

    # Determiner si le but est vide
    is_empty = opp_goalie == 0

    return strength, is_empty

# Fonction qui converti un evenement en une ligne pour le dataframe
def convert_event(game, play, players, teams):

    # Utiliser get au lieu de [] et {} au lieu de None pour eviter de crash si ca n'existe pas
    d = play.get("details", {})

    # Tir ou but
    is_goal = play["typeDescKey"] == "goal"

    # Tireur et gardien
    if is_goal:
        shooter_id = d.get("scoringPlayerId")
    else:
        shooter_id = d.get("shootingPlayerId")
    goalie_id = d.get("goalieInNetId")

    # Statut de l'equipe qui attaque
    team_id = d.get("eventOwnerTeamId")
    if team_id is None:
        shooter_is_home = None
    else:
        shooter_is_home = team_id == game["homeTeam"]["id"]

    # Force et but vide
    if shooter_is_home is None:
        strength, empty_net = None, None
    else:
        strength, empty_net = decode_situation(play.get("situationCode"), shooter_is_home)

    # Filet vide (goalieInNetId est plus fiable que situationCode car il peut etre en retard autour des changements de gardien)
    if goalie_id is not None:
        empty_net = False
    elif is_goal:
        empty_net = True
    else:
        empty_net = None
    
    # Ligne dans le df
    row = {
        "game_id": game["id"],
        "event_id": play["eventId"],
        "season": game["season"],
        "game_type": game["gameType"],
        "period": play["periodDescriptor"]["number"],
        "period_type": play["periodDescriptor"].get("periodType"),
        "period_time": play["timeInPeriod"],
        "team": teams.get(team_id),
        "is_goal": is_goal,
        "x": d.get("xCoord"),
        "y": d.get("yCoord"),
        "shooter": players.get(shooter_id),
        "goalie": players.get(goalie_id),
        "shot_type": d.get("shotType"),
        "empty_net": empty_net,
        "strength": strength,
        "zone_code": d.get("zoneCode")
    }
    return row


# Fonction pour convertir un match entier en df
def game_to_df(game):
    players, teams = lookup(game)
    rows = []
    for play in game["plays"]:
        if play["typeDescKey"] not in SHOT_EVENTS:
            continue
        row = convert_event(game, play, players, teams)
        rows.append(row)

    return pd.DataFrame(rows)


# Fonction pour obtenir le df complet avec tous les match
def games_to_df(retriever, game_ids):
    dfs = []
    for gid in game_ids:
        game = retriever.get_game(gid)
        df_game = game_to_df(game)
        dfs.append(df_game)
    return pd.concat(dfs, ignore_index=True)


#  Fonction pour convertir une saison en df
def season_to_df(retriever, season_start_year):
    game_ids = retriever.get_season_game_ids(season_start_year)
    return games_to_df(retriever, game_ids)