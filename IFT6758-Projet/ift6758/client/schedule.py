"""Find NHL games from the schedule API, so that a game can be picked instead of typing its ID."""
import requests

API_URL = "https://api-web.nhle.com/v1"


def _get(path):
    response = requests.get(f"{API_URL}/{path}", timeout=10)
    response.raise_for_status()
    return response.json()


def _label(game):
    return f"{game['awayTeam']['abbrev']} @ {game['homeTeam']['abbrev']}"


def games_on_date(date):
    """Games played on a date (YYYY-MM-DD) as a list of {"id", "label"}."""
    week = _get(f"schedule/{date}")["gameWeek"]
    games = next((day["games"] for day in week if day["date"] == date), [])
    return [{"id": game["id"], "label": f"{_label(game)} ({game['gameState']})"} for game in games]


def teams():
    """All the NHL teams as {abbreviation: full name}."""
    standings = _get("standings/now")["standings"]
    return {row["teamAbbrev"]["default"]: row["teamName"]["default"] for row in standings}


def team_games(abbrev, season):
    """Games of a team for a season (e.g. 20222023) that have started, as a list of {"id", "label"}."""
    games = _get(f"club-schedule-season/{abbrev}/{season}")["games"]
    return [{"id": game["id"], "label": f"{game['gameDate']}  {_label(game)}"}
            for game in games if game["gameState"] != "FUT"]
