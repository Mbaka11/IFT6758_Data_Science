from ift6758.visualizations.advanced_visualisations.globals import(team_shots_coords, team_year_shot_count)
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import base64

def avg_shots_per_game_per_location(total_games_per_year):
    """
    This function Compute aggregate statistics of shot locations across the entire league to compute league average shot rate per hour.
    :param total_games_per_year: it has all season and total games for that season.
    return: dict : all aggregated shot for each season
    """

    # For each spatial bin, divide all teams’ shot counts by 2 * number of league games in that season

    shot_by_season = {}

    for year, games_count in total_games_per_year.items():
        location_aggregated = {}
        teams_shots_coord = team_shots_coords[year]

        for _, coords in teams_shots_coord.items():
            for coord in coords:
                # Now I have all shots x,y for this team
                if coord not in location_aggregated:
                    # use coord as key and add shot result into it
                    location_aggregated[coord] = (1 / (2 * games_count))
                else:
                    location_aggregated[coord] += (1 / (2 * games_count))

        shot_info = pd.DataFrame(
            [
                {"x": x, "y": y, "shot_rate": shot_rate} for (x, y), shot_rate in location_aggregated.items()
            ]
        )

        shot_by_season[year] = shot_info


    return shot_by_season

def avg_shots_per_game_per_team(year, league_avg):
    """
    This function gives group shots by team, and use the league average shot rate per hour computed above to compute the excess shot rate per hour
    :param year: the year we want to calculate rate
    :param league_avg: league average rate per zone
    :param played_game_count: game played for a team in a season. Default 82

    return: dict : rate for games of each team
    """

    league_rates = {
        (row["x"], row["y"]): row["shot_rate"]
        for _, row in league_avg[year].iterrows()
    }

    team_excess = {}
    teams_shots_cood = team_shots_coords[year]

    for team, shots_coords in teams_shots_cood.items():
        location_counts = {}

        for coord in shots_coords:
            coord = tuple(coord)
            location_counts[coord] = location_counts.get(coord, 0) + 1

        games_played = team_year_shot_count[year][team]

        team_excess[team] = {}

        for coord, league_rate in league_rates.items():
            team_count = location_counts.get(coord, 0)
            team_rate = team_count / games_played
            team_excess[team][coord] = team_rate - league_rate

    return team_excess

def interactive_kde_heatmap(year, total_league_games, filename=None):
    """
    Plot each team's excess shot rate relative to the league average.

    Assumes each game lasts one hour.
    total_league_games and team game counts must cover the same
    season and game types as team_shots_coords[year].
    """
    teams_shots_data = team_shots_coords[year]
    team_names = list(teams_shots_data)

    # define 5×5 bins on the attacking half-rink.
    x_min, x_max = -42.5, 42.5
    y_min, y_max = 0, 100
    bin_size = 5

    x_edges = np.arange(x_min, x_max + bin_size, bin_size)
    y_edges = np.arange(y_min, y_max + bin_size, bin_size)

    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2

    # count each team shots in the same bins.
    team_counts = {}

    for team, shots_coords in teams_shots_data.items():
        coords = np.asarray(shots_coords, dtype=float).reshape(-1, 2)
        coords = coords[np.isfinite(coords).all(axis=1)]

        counts, _, _ = np.histogram2d(
            coords[:, 0],
            coords[:, 1],
            bins=[x_edges, y_edges],
        )
        team_counts[team] = counts

    # statistics of shot locations across the entire league to compute league average shot rate per hour
    league_counts = np.sum(list(team_counts.values()), axis=0)
    league_rate = league_counts / (2 * total_league_games)

    # compute the excess shot rate per hour
    team_excess = {}

    for team, counts in team_counts.items():
        games_played = team_year_shot_count[year][team]

        if games_played <= 0:
            raise ValueError(f"Invalid game count for {team} in {year}.")

        team_excess[team] = counts / games_played - league_rate

    color_limit = max(
        np.max(np.abs(excess))
        for excess in team_excess.values()
    )
    color_limit = color_limit or 1.0

    from pathlib import Path

    project_root = Path(__file__).resolve().parents[3]
    rink_path = project_root / "figures" / "half_rink_up.png"

    rink_base64 = base64.b64encode(rink_path.read_bytes()).decode("utf-8")

    fig = go.Figure()

    for index, team in enumerate(team_names):
        fig.add_trace(
            go.Heatmap(
                x=x_centers,
                y=y_centers,
                z=team_excess[team].T,
                zsmooth="best",
                colorscale="RdBu_r",
                zmin=-color_limit,
                zmax=color_limit,
                opacity=0.65,
                visible=(index == 0),
                name=team,
                colorbar=dict(title="Excess shots/team-hour"),
                hovertemplate=(
                    "x: %{x} ft<br>"
                    "y: %{y} ft<br>"
                    "Excess: %{z:.3f} shots/team-hour per bin"
                    "<extra></extra>"
                ),
            )
        )

    season_label = f"{year}–{str(int(year) + 1)[-2:]}"

    dropdown_buttons = [
        dict(
            label=team,
            method="update",
            args=[
                {"visible": [name == team for name in team_names]},
                {
                    "title": {
                        "text": f"Excess shot rate: {team} ({season_label})"
                    }
                },
            ],
        )
        for team in team_names
    ]

    fig.update_layout(
        title=f"Excess shot rate: {team_names[0]} ({season_label})",
        updatemenus=[
            dict(
                buttons=dropdown_buttons,
                direction="down",
                showactive=True,
            )
        ],
        xaxis=dict(
            title="",
            range=[x_min, x_max],
            constrain="domain",
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(
            title="",
            range=[y_min, y_max],
            scaleanchor="x",
            scaleratio=1,
            showgrid=False,
            zeroline=False,
        ),
        images=[
            dict(
                source="data:image/png;base64," + rink_base64,
                xref="x",
                yref="y",
                x=x_min,
                y=y_max,
                sizex=x_max - x_min,
                sizey=y_max - y_min,
                sizing="stretch",
                layer="below",
            )
        ],
        width=800,
        height=900,
    )

    if filename is not None:
        fig.write_html(filename, include_plotlyjs='cdn', full_html=False)

    fig.show()
    return fig