import pandas as pd

import constants as cns 
from core.team import Team 
from core.player import Player


def build_players_from_df(df):
    # Assign team IDs
    team_names = sorted(df["team_name"].unique())
    team_to_id = {name: i for i, name in enumerate(team_names)}

    players = []

    for _, row in df.iterrows():
        role = cns.ROLE_MAP.get(row["Role"])
        if role is None:
            continue  # skip unknown roles safely

        players.append({
            "name": row["player_name"],
            "role": role,
            "attack": float(row["Attack score"]),
            "defense": float(row["Defense score"]),
            "base_price": int(round(row["price"])),
            "original_team": team_to_id[row["team_name"]],
        })

    return players, team_names


def compute_globals_from_players(players):
    total_players_by_role = {r: 0 for r in cns.ROLE_LIST}
    max_attack = 0.0
    max_defense = 0.0

    for p in players:
        total_players_by_role[p["role"]] += 1
        max_attack = max(max_attack, p["attack"])
        max_defense = max(max_defense, p["defense"])

    return total_players_by_role, max_attack, max_defense



def get_data(path = "E:\ML\Projects\PKL Auction Sim\Multi Agent RL\Complete_data.csv"):
    df = pd.read_csv(path)  # your dataframe
    players, team_names = build_players_from_df(df)
    total_players_by_role, max_attack, max_defense = compute_globals_from_players(players)

    players = sorted(players, key = lambda x : [x['base_price'], x['attack'] * (0.4 if x['role'] in cns.defensive_role else 0.9) + 
                                            (1.1 if x['role'] in cns.defensive_role else 0.4) * x['defense']], reverse = True )

    Teams = []
    for tId, name in enumerate(team_names):
        Teams.append(Team(tId, name))

    Players = []

    for pId, player in enumerate(players):
        Players.append(Player(player['name'], player['role'], player['attack'], player['defense'], pId, player['base_price'], player['original_team']))

    return Teams, Players, total_players_by_role, max_attack, max_defense


