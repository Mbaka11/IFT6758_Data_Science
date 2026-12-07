import pandas as pd

from ift6758.features.game_time import add_game_time_seconds

SHOT_EVENTS = ("shot-on-goal", "goal")
REMOVES_PLAYER = ("MIN", "MAJ", "BEN", "MAT")


def penalty_seconds(details):
    return details.get("duration", 0) * 60

# On considere que chaque penalite de type MIN, MAJ, BEN ou MAT retire un patineur à l'equipe penalisee pendant toute sa duree
def game_to_power_play_features(game):

    home_id = game["homeTeam"]["id"]

    # Tous les evenements dans l'ordre avec leur temps de jeu
    plays = sorted(game["plays"], key=lambda p: p["sortOrder"])
    rows = []
    for play in plays:
        period = play["periodDescriptor"]
        rows.append({
            "game_type": game["gameType"],
            "period": period["number"],
            "period_type": period.get("periodType"),
            "period_time": play.get("timeInPeriod"),
        })
    times = add_game_time_seconds(pd.DataFrame(rows))["game_time_seconds"]

    active = [] # (equipe, temps de fin)
    power_play_start = None
    current_advantage = None
    results = []

    # Chronologie triee par temps de jeu d'abord (sortOrder et timeInPeriod se contredisent parfois)
    timeline = []
    for play, t in zip(plays, times):
        if pd.isna(t):
            continue
        timeline.append((int(t), play["sortOrder"], play))
    timeline.sort(key=lambda item: (item[0], item[1]))

    for t, _, play in timeline:
        details = play.get("details", {})

        # Retirer les penalites terminees
        still_active = []
        for team_id, end in active:
            if end > t:
                still_active.append((team_id, end))
        active = still_active

        # Ajouter une nouvelle penalite qui retire un joueur
        if play["typeDescKey"] == "penalty" and details.get("typeCode") in REMOVES_PLAYER:
            active.append((details.get("eventOwnerTeamId"), t + penalty_seconds(details)))

        # Patineurs de chaque equipe (jamais moins de 3)
        home_penalties = 0
        for team_id, end in active:
            if team_id == home_id:
                home_penalties += 1
        away_penalties = len(active) - home_penalties
        home_skaters = max(3, 5 - home_penalties)
        away_skaters = max(3, 5 - away_penalties)

        # Debut et fin de l'avantage
        if home_skaters > away_skaters:
            advantage = "home"
        elif away_skaters > home_skaters:
            advantage = "away"
        else:
            advantage = None

        if advantage is None:
            power_play_start = None
        elif advantage != current_advantage:
            power_play_start = t
        current_advantage = advantage

        # Pour un tir, on note la situation du point de vue de l'equipe qui tire
        if play["typeDescKey"] in SHOT_EVENTS:
            if details.get("eventOwnerTeamId") == home_id:
                shooter, opponent = home_skaters, away_skaters
            else:
                shooter, opponent = away_skaters, home_skaters
            if power_play_start is None:
                elapsed = 0
            else:
                elapsed = t - power_play_start
            results.append({
                "game_id": game["id"],
                "event_id": play["eventId"],
                "shooter_skaters": shooter,
                "opponent_skaters": opponent,
                "power_play_seconds": elapsed,
            })

    return pd.DataFrame(results)