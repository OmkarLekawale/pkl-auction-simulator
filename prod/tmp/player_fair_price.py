import constants as cns
def role_demand(teams):
    role_demand = {role : 0 for role in cns.ROLE_LIST}
    for team in teams:
        for role in cns.ROLE_LIST:
            role_demand[role] += 3 - team.role_count[role]
        pass
    pass

def build_fair_price_inputs(player_role,
                            player_req,
                            role_count,
                            players_left_by_role,
                            total_players_left,
                            total_players_needed,
                            remaining_purse,
                            base_price,
                            max_price,
                            targets_by_k,
                            current_player_index,
                            total_players,
                            price):

    k = sum(role_count.values())

    plyr_sarc = total_players_left / total_players

    role_sarc = players_left_by_role[player_role] / max(
        sum(players_left_by_role.values()), 1
    )

    slots_left = 12 - k

    expected_spend = base_price
    actual_spend = remaining_purse / max(slots_left, 1)

    spending_ratio = actual_spend / max(expected_spend, 1)

    pos_discount = 1.0 - 0.25 * (current_player_index / total_players)

    role_demand = 0
    for target in targets_by_k[12]:
        role_demand += max(target[player_role] - role_count[player_role], 0)

    role_pressure = role_demand / max(players_left_by_role[player_role], 1)
    role_pressure = min(role_pressure, 2.0)

    player_pressure = total_players_needed / max(total_players_left, 1)
    player_pressure = min(player_pressure, 2.0)

    future_role_need = 0
    for target in targets_by_k[12]:
        future_role_need = max(
            future_role_need,
            max(target[player_role] - role_count[player_role], 0)
        )

    remaining_slots = max(12 - sum(role_count.values()), 1)
    future_role_factor = 1 + future_role_need / remaining_slots

    return {
        "player_req": player_req,
        "plyr_sarc": plyr_sarc,
        "role_sarc": role_sarc,
        "spending_ratio": spending_ratio,
        "pos_discount": pos_discount,
        "base_price": base_price,
        "max_price": max_price,
        "player_pressure": player_pressure,
        "role_pressure": role_pressure,
        "future_role_factor": future_role_factor,
        "price": price
    }



def fair_price(player_req, plyr_sarc, role_sarc, spending_ratio, pos_discount, base_price, max_price):

    score = (
        0.7 * player_req +
        0.2 * (1 - role_sarc) +
        0.1 * (1 - plyr_sarc)
    )

    score = score / max(spending_ratio, 0.01)

    score *= pos_discount

    adjustment = 0.6 + 0.6 * score

    fair = base_price * adjustment
    fair = min(max_price, fair)
    return int(round(fair))