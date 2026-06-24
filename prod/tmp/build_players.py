import constants as cns



def build_players_from_df(df):
    # 1. Assign team IDs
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