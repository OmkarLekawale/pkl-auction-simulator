from constants import *
import numpy as np

def build_observation(state, max_attack, max_defense, total_players_by_role):

    """
        Build observation for the *current acting team* (i.e., team whose turn it is).
        state -> instance of Class AuctionState which store the info needed for the current player's auction
        max_attack -> max value of attack score acrross all the players
        max_defense -> max value of defense score acrross all the players
        total_players_by_role -> Dictionary of role and total count of players for that role
    """
    obs = []
    acting_team_id = state.current_team_id() 
    agent = state.current_team()
    player = state.ctx.player

    # Team Identity


    # A. Own team
    obs.append(agent.remaining_purse / MAX_PURSE)
    obs.append(agent.fbm_left / MAX_FBM)

    # Role saturation normalized by max team size
    for r in ROLE_LIST:
        obs.append(agent.role_count.get(r, 0) / MAX_TEAM_SIZE)

    # B. Current player stats
    obs.append(player.attack / max_attack)
    obs.append(player.defense / max_defense)
    role_onehot = [0.0] * len(ROLE_LIST)
    role_onehot[ROLE_TO_IDX[player.role]] = 1.0
    obs.extend(role_onehot)
    obs.append(player.base_price / MAX_PURSE)
    obs.append(state.ctx.current_price / MAX_PURSE)

    # C. Market scarcity
    for r in ROLE_LIST:
        left = state.ctx.players_left_by_role.get(r, 0)
        total = total_players_by_role.get(r, 1)
        obs.append(left / total)

    # D. Opponent pressure (aggregate across OTHER teams)
    opp_purses = [t.remaining_purse for t in state.teams if t.team_id != acting_team_id]
    if len(opp_purses) == 0: 
        active_frac = 0.0
    else: 
        active = sum(1 for p in opp_purses if p >= state.ctx.current_price + 1)
        active_frac = active / len(opp_purses)

    obs.append(active_frac)

    # E. FBM context (about original team and acting team)
    orig_team = state.teams[player.original_team]
    obs.append(orig_team.fbm_left / MAX_FBM)
    obs.append(orig_team.remaining_purse / MAX_PURSE)
    obs.append(1.0 if player.original_team == acting_team_id else 0.0)
    

    # F. Phase flags
    obs.extend([
        1.0 if state.phase == PHASE_NORMAL else 0.0,
        1.0 if state.phase == PHASE_FBM_ORIG else 0.0,
        1.0 if state.phase == PHASE_FBM_WINNER else 0.0,
        1.0 if state.phase == PHASE_FBM_REPLY else 0.0,
        1.0 if state.phase == PHASE_PAY else 0.0
    ])

    obs = np.array(obs, dtype=np.float32)
    assert obs.shape == (36,), f"Obs shape mismatch {obs.shape}"
    return obs