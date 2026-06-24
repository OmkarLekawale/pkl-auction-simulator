import pandas as pd

from constants import *
from auction_state_class import *


def finalize_sale(
    state: AuctionState 
):
    """
        team_id -> team that gets the player 
    """

    
    buyer = state.current_team()
    player = state.ctx.player
    price = state.ctx.current_price
    b_price = player.base_price
    # total_buys = state.current_team().total_buys

    
    print(f"{player.name} sold to {buyer.name} for {price}")

    
    C = (price / b_price - 1) * (0.5 if b_price >= 50 else 0.4)
    factor = min(C, 1)
    reduce = price * factor

    # Remove player from market
    state.ctx.players_left_by_role[player.role] -= 1

    # reduce fbm 
    if state.fbm_used:
        state.teams[player.original_team].fbm_left -= 1

    # End this player's auction
    state.phase = PHASE_DONE 

    prv_score = buyer.team_score
    buyer.add_player(player, price)
    del_score = buyer.team_score - prv_score
    reward = (del_score - reduce) / 100
    
    # Buyer pays and gets the player
    buyer.remaining_purse -= price
    buyer.role_count[player.role] += 1
    buyer.total_buys += 1
    
    if buyer.total_buys == MAX_TEAM_SIZE:
        reward += 1.0
    return  reward



def finalize_unsold(state: AuctionState):
    player = state.ctx.player
    state.ctx.players_left_by_role[player.role] -= 1
    state.phase = PHASE_DONE 
    print(f"{player.name} is unsold")
    return




def tranisition(state, env):
    player_orignal_team_id = state.ctx.player.original_team
    last_bidder = state.ctx.last_bidder
    if state.user_wants_to_bid and last_bidder != env.user_id:
        state.turn_idx = state.turn_index_of_team_id(env.user_id)
        return
    if state.ctx.last_bidder is None:
        finalize_unsold(state)
    else:
        state.phase = PHASE_FBM_ORIG
        state.turn_idx = state.turn_index_of_team_id(player_orignal_team_id)



def check(state: AuctionState):
    # weather to move to next iterator
    if state.turn_idx >= len(state.turn_order): return False
    team = state.current_team()
    price = state.ctx.current_price
    if (state.ctx.last_bidder is not None) and state.turn_idx == state.turn_index_of_team_id(state.ctx.last_bidder): return True
    elif state.current_team().total_buys >= MAX_TEAM_SIZE: return True
    elif team.remaining_purse < price + BID_INCREMENT : return True
    elif state.turn_idx == state.turn_index_of_team_id(env.user_id): return True
    else: return False

def advance_turn(state: AuctionState):
    """
        move to next phase or next turn_idx 
    """
    player_orignal_team_id = state.ctx.player.original_team
    # move to the next team
    state.turn_idx += 1

    # skip the teams if they can't bid

    while check(state):
        state.turn_idx += 1

    
    # normal case: still within the round
    if state.turn_idx < len(state.turn_order):
        return

    # End of round: 
    # If no one bid in this round -> if final bidder is None then unsold player, if final bidder is a team then move to PHASE_FBM_ORIG
    # if bid happened start new round
    if state.bid_happened_in_round: 
        state.start_new_round()
    else:
        tranisition(state)






def get_action_mask(state):
    """
    Returns list[bool] mask of length NUM_ACTIONS for the current acting team.
    state -> instance of class AuctionState stores the info about who is current agent
    """
    mask = [False] * NUM_ACTIONS
    acting_id = state.current_team_id()
    agent = state.current_team()
    ctx = state.ctx
    player = ctx.player
    price = ctx.current_price
    
    if state.phase == PHASE_NORMAL:
        mask[ACTION_PASS] = True
        if agent.can_bid(price):
            mask[ACTION_BID] = True

    elif state.phase == PHASE_FBM_ORIG:
        # we have to make sure the current team is acting agent
        # precaution
        if player.original_team != acting_id:
            print('PHASE_FBM_ORIG started without going to orignal team')
        if player.original_team == acting_id:
            mask[ACTION_PASS] = True
            if agent.can_use_fbm(price):
                mask[ACTION_FBM_USE] = True

    elif state.phase == PHASE_FBM_WINNER:
        # precaution
        if ctx.last_bidder != acting_id:
            print('PHASE_FBM_WINNER started without going to last bidder team')
        if ctx.last_bidder == acting_id:
            mask[ACTION_PASS] = True
            price_10 = int(round(price * FBM_MULT_10))
            price_20 = int(round(price * FBM_MULT_20))
            if agent.remaining_purse >= price_10:
                mask[ACTION_FBM_INCR_10] = True
            if agent.remaining_purse >= price_20:
                mask[ACTION_FBM_INCR_20] = True

    elif state.phase == PHASE_FBM_REPLY:
        # precaution
        if player.original_team != acting_id:
            print('PHASE_FBM_REPLY started without going to orignal team')
        if player.original_team == acting_id:
            mask[ACTION_PASS] = True
            if agent.remaining_purse >= price:
                mask[ACTION_FBM_TAKE] = True

    elif state.phase == PHASE_PAY:
        mask[ACTION_PAY] = True
    else:
        print(f"{state.phase} this is not the correct phase in action mask")
    return mask








def apply_action(state: AuctionState, action: int):
    """
    Apply action for current acting team (state.current_team_id()).
    Returns an event dict (or None) describing important outcomes.
    """

    team = state.current_team()
    cons = 0.01
    plyr_role = state.ctx.player.role
    if team.role_count[plyr_role] == 0:
        cons = 0.1
    if state.phase == PHASE_NORMAL:
        
        if action == ACTION_BID:
            flag = state.ctx.last_bidder is None
            state.ctx.current_price += BID_INCREMENT
            state.ctx.last_bidder = team.team_id
            state.bid_happened_in_round = True
            # return (cons * (team.total_buys + 1))
            # return 0.0, this was not lettting it to move to next step
                
            
        # PASS does nothing for normal besides advancing
        advance_turn(state)
        # no immediate finalize here
        return 0.0

    if state.phase == PHASE_FBM_ORIG: 
        if action == ACTION_FBM_USE:
            state.fbm_used = True
            state.phase = PHASE_FBM_WINNER
            state.turn_idx = state.turn_index_of_team_id(state.ctx.last_bidder)
            # return (cons * (team.total_buys + 1))
            return 0.0
             
        else:
            # PASS -> winner gets player at current price
            state.phase = PHASE_PAY
            state.turn_idx = state.turn_index_of_team_id(state.ctx.last_bidder)
        return 0.0

    if state.phase == PHASE_FBM_WINNER: # current team here is final bidder
        price = state.ctx.current_price
        state.turn_idx = state.turn_index_of_team_id(state.ctx.player.original_team)
        if action == ACTION_PASS:
            # original team gets player at original price (use_fbm True)
            state.phase = PHASE_PAY
            return 0.0
        elif action == ACTION_FBM_INCR_10:
            new_price = int(round(price * FBM_MULT_10))
        elif action == ACTION_FBM_INCR_20:
            new_price = int(round(price * FBM_MULT_20))
        else:
            raise ValueError("Invalid FBM winner action")
        state.ctx.current_price = new_price
        state.phase = PHASE_FBM_REPLY
        # return (cons * (team.total_buys + 1))
        return 0.0

    if state.phase == PHASE_FBM_REPLY:
        state.phase = PHASE_PAY
        if action == ACTION_FBM_TAKE:
            state.turn_idx = state.turn_index_of_team_id(state.ctx.player.original_team) 
            # return (cons * (team.total_buys + 1))
            return 0.0
        else:
            # PASS -> winner gets at increased price
            state.turn_idx = state.turn_index_of_team_id(state.ctx.last_bidder) 
        return 0.0 

    if state.phase == PHASE_PAY:
        return finalize_sale(state)

    raise RuntimeError("Invalid phase in apply_action")




def build_players_from_df(df):
    # 1. Assign team IDs
    team_names = sorted(df["team_name"].unique())
    team_to_id = {name: i for i, name in enumerate(team_names)}

    players = []

    for _, row in df.iterrows():
        role = ROLE_MAP.get(row["Role"])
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
    total_players_by_role = {r: 0 for r in ROLE_LIST}
    max_attack = 0.0
    max_defense = 0.0

    for p in players:
        total_players_by_role[p["role"]] += 1
        max_attack = max(max_attack, p["attack"])
        max_defense = max(max_defense, p["defense"])

    return total_players_by_role, max_attack, max_defense