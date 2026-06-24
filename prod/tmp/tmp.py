import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import copy
import os, re, glob 
from heurestic_policy import HeuresticPolicy


# Auction constants
MAX_PURSE = 500
BID_INCREMENT = 1
MAX_FBM = 4
MAX_TEAM_SIZE = 12

FBM_MULT_10 = 1.10
FBM_MULT_20 = 1.20
ALPHA = 0.8
BETA = 0.35

ROLE_LIST = ["LR", "RR", "LC", "LCov", "RC", "RCov"]
defensive_role = ['RC', 'LC', 'LCov', 'RCov']
ROLE_TO_IDX = {r: i for i, r in enumerate(ROLE_LIST)}
NUM_ACTIONS = 7  # PASS, BID, FBM_USE, FBM_INCR_10, FBM_INCR_20, FBM_TAKE, PAY

ROLE_MAP = {
    "Left Raider": "LR",
    "Right Raider": "RR",
    "Left Corner": "LC",
    "Left Cover": "LCov",
    "Right Corner": "RC",
    "Right Cover": "RCov",
}
actions_ = ['ACTION_PASS', 'ACTION_BID', 'ACTION_FBM_USE', 'ACTION_FBM_INCR_10', 'ACTION_FBM_INCR_20', 'ACTION_FBM_TAKE', 'ACTION_PAY']
phases_ = [ "normal", "fbm_orig", "fbm_winner", "fbm_reply", "pay_current_price", "done"]

class Team:
    def __init__(self, team_id, name): 
        self.team_id = team_id
        self.name = name
        self.players = []
        self.remaining_purse = MAX_PURSE
        self.total_buys = 0
        self.fbm_left = MAX_FBM
        self.role_count = {r: 0 for r in ROLE_LIST}
        self.team_score = 0

    def can_bid(self, price):
        return (self.remaining_purse >= price + BID_INCREMENT) and self.total_buys < 12

    def can_use_fbm(self, price):
        return self.remaining_purse >= price and self.fbm_left > 0 and self.total_buys < MAX_TEAM_SIZE

    def __repr__(self):
        return f"TeamState(id={self.team_id}, purse={self.remaining_purse}, fbm={self.fbm_left}, roles={self.role_count})"
    

class Player:
    def __init__(self, name, role, attack, defense, index, base_price, original_team):
        """
            original_team -> is the id of the orignal team of the player
        """
        self.index = index
        self.name = name
        self.role = role
        self.attack = attack
        self.defense = defense
        self.base_price = base_price
        self.original_team = original_team 
 
    def __repr__(self):
        return f"Player({self.name}, {self.role}, A={self.attack}, D={self.defense}, base={self.base_price}, orig={self.original_team})"
    

class AuctionContext: 
    def __init__(self, player, players_left_by_role):
        """
            This class instance corresponds to each class instance
            player -> player is the instance of Class Player whose auction is going on.
            players_left_by_role -> Dictionary of role and count of remaining players for that role
        """
        self.player = player
        self.current_price = player.base_price
        self.last_bidder = None
        self.players_left_by_role = players_left_by_role # we dont take copy, bcoz we are going to update this & changes need to be through everywhere

    def __repr__(self):
        return f"AuctionContext(price={self.current_price}, last_bidder={self.last_bidder})"





PHASE_NORMAL = "normal"
PHASE_FBM_ORIG = "fbm_orig"
PHASE_FBM_WINNER = "fbm_winner"
PHASE_FBM_REPLY = "fbm_reply"
PHASE_PAY = "pay_current_price"
PHASE_DONE = "done"

class AuctionState:
    def __init__(self, teams, auction_ctx): 

        """
            This class instance stores info needed for the current player's auction for all rounds
            (there will be multiple round of bidding for a player, one round is going through all the teams and giving choice to bid or pass)
            teams -> list of instances of class Team
            auction_ctx -> instance of class AuctionContext
        """
        
        self.teams = teams                      
        self.ctx = auction_ctx                
        self.phase = PHASE_NORMAL

        # random turn order among teams for the current player
        self.turn_order = list(range(len(teams)))
        random.shuffle(self.turn_order)
        self.turn_idx = 0
        self.bid_happened_in_round = False
        self.turn_idx_team = [0] * len(teams)
        for i in range(len(self.teams)):
            self.turn_idx_team[self.turn_order[i]] = i

        # FBM bookkeeping
        self.fbm_used = False 

    def start_new_round(self):
        self.turn_idx = -1
        self.bid_happened_in_round = False
        random.shuffle(self.turn_order)
        for i in range(len(self.teams)):
            self.turn_idx_team[self.turn_order[i]] = i
        advance_turn(self)

    def current_team_id(self):
        return self.turn_order[self.turn_idx]

    def current_team(self):
        return self.teams[self.current_team_id()]

    def turn_index_of_team_id(self, team_id):
        return self.turn_idx_team[team_id]
        

    def __repr__(self):
        return f"AuctionState(phase={self.phase}, price={self.ctx.current_price}, turn={self.turn_idx}/{len(self.turn_order)}, last_bidder={self.ctx.last_bidder})"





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

    # Team Identity -> no need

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
        opp_mean = opp_min = opp_max = 0.0
        active_frac = 0.0
    else:
        opp_mean = np.mean(opp_purses)
        opp_min = np.min(opp_purses)
        opp_max = np.max(opp_purses)
        active = sum(1 for p in opp_purses if p >= state.ctx.current_price + 1)
        active_frac = active / len(opp_purses)

    obs.append(opp_mean / MAX_PURSE)
    obs.append(opp_min / MAX_PURSE)
    obs.append(opp_max / MAX_PURSE)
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




ACTION_PASS = 0
ACTION_BID = 1
ACTION_FBM_USE = 2
ACTION_FBM_INCR_10 = 3
ACTION_FBM_INCR_20 = 4
ACTION_FBM_TAKE = 5
ACTION_PAY = 6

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





def check(state: AuctionState):
    # weather to move to next iterator
    if state.turn_idx >= len(state.turn_order): return False
    team = state.current_team()
    price = state.ctx.current_price
    if (state.ctx.last_bidder is not None) and state.turn_idx == state.turn_index_of_team_id(state.ctx.last_bidder): return True
    elif state.current_team().total_buys >= MAX_TEAM_SIZE: return True
    elif team.remaining_purse < price + BID_INCREMENT : return True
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
        if state.ctx.last_bidder is None:
            finalize_unsold(state)
        else:
            state.phase = PHASE_FBM_ORIG
            state.turn_idx = state.turn_index_of_team_id(player_orignal_team_id)





def calculate_score(state):
    defensive_role = ['RC', 'LC', 'LCov', 'RCov']
    a = state.ctx.player.attack
    d = state.ctx.player.defense
    role = state.ctx.player.role
    team = state.current_team()
    cntr = team.role_count[role]
    a_w, d_w = 0, 0
    if role in defensive_role:
        a_w = 0.2
        d_w = 1.1 * (BETA ** cntr)
    else:
        cntr = 0
        for rl, ct in team.role_count.items():
            if rl not in defensive_role:
                cntr += ct
        a_w = (ALPHA ** cntr)
        d_w = 0.5
    return (a_w * a) + (d_w * d)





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
    total_buys = state.current_team().total_buys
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

    buyer.team_score += calculate_score(state)
    reward = (calculate_score(state) - reduce) / 100
    
    # Buyer pays and gets the player
    buyer.remaining_purse -= price
    buyer.role_count[player.role] += 1
    buyer.total_buys += 1
    
    if buyer.total_buys == MAX_TEAM_SIZE:
        reward += 1.0

    buyer.players.append({'name':player.name, 'role':player.role, 
                  'attack':player.attack, 'defense':player.defense,
                    'price' : price, 'del_score' : reward})
    
    return  reward




def finalize_unsold(state: AuctionState):
    player = state.ctx.player
    state.ctx.players_left_by_role[player.role] -= 1
    state.phase = PHASE_DONE 
    return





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

policies = {}




class PKLAuctionEnv(gym.Env):
    """
    Multi-actor environment where the same policy acts for each team in turn.
    Each call to env.step(action) is interpreted as action by the current acting team.
    """
    metadata = {"render_modes": []}

    def __init__(self, teams, players, total_players_by_role, max_attack, max_defense):
        super().__init__()
        self.team_names = teams      
        self.players = [
            Player(d['name'], d['role'], d['attack'], d['defense'], idx, d['base_price'], d['original_team'])
            for idx, d in enumerate(players)
        ]

        self.total_players_by_role = total_players_by_role
        self.max_attack = max_attack
        self.max_defense = max_defense
        # self.policies = policies

        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = spaces.Box(0.0, 1.0, (36,), dtype=np.float32)
        self.done = False
        
        # ADD THESE LINES - Track episode stats
        self.episode_reward = 0.0
        self.episode_length = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # fresh team states
        self.teams = [Team(i, name) for i, name in enumerate(self.team_names, start = 0)]

        self.players_left_by_role = {r: sum(1 for p in self.players if p.role == r) for r in ROLE_LIST}
        self.player_idx = 0
        self.done = False
        if MAX_TEAM_SIZE != len(self.teams):
            print("error team size is not matching")
        self.ctx = AuctionContext(self.players[self.player_idx], self.players_left_by_role)
        self.state = AuctionState(self.teams, self.ctx)
        
        # RESET EPISODE TRACKING
        self.episode_reward = 0.0
        self.episode_length = 0
        
        obs = self._get_obs()
        for i in range(len(self.teams)):
            policies[i] = HeuresticPolicy(i, self.state, self.teams, self.players)
        return obs, {}

    def _next_player(self):
        while self.state.phase == PHASE_DONE:
            if self.player_idx < len(self.players) - 1:
                self.player_idx += 1
            else:
                self.done = True
                return
            self.ctx = AuctionContext(self.players[self.player_idx], self.players_left_by_role)
            self.state = AuctionState(self.teams, self.ctx)          
            self.state.turn_idx = -1
            advance_turn(self.state)

    def _get_obs(self):
        return build_observation(self.state, self.max_attack, self.max_defense, self.total_players_by_role)

    def action_masks(self):
        return get_action_mask(self.state)

    def _check(self): 
        return sum(1 if (team.total_buys >= MAX_TEAM_SIZE or team.remaining_purse < 10) else 0 for team in self.teams) >= len(self.teams)

    def step(self, action):
        """
        Action is interpreted as chosen by the current acting team (state.current_team_id()).
        Returns obs(for the next agent), reward, terminated, truncated, info
        """
        assert not self.done, "step called after done"
        acting_team = self.state.current_team_id()

        # Apply the action for the current actor; capture event
        reward = apply_action(self.state, action)

        # TRACK EPISODE STATS
        self.episode_reward += reward
        self.episode_length += 1

        if self.state.phase == PHASE_DONE:
            self._next_player()
            
        # Observation is always for the next acting team (or zeros if done)
        obs = np.zeros(self.observation_space.shape, dtype=np.float32) if self.done else self._get_obs()
        terminated = self.done
        truncated = False
        
        # ADD EPISODE INFO WHEN DONE
        info = {}
        if terminated:
            info['episode'] = {
                'r': self.episode_reward,
                'l': self.episode_length
            }
            print(f"Episode finished! Reward: {self.episode_reward:.2f}, Length: {self.episode_length}")

        return obs, reward, terminated, truncated, info






import pandas as pd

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



df = pd.read_csv("E:\ML\Projects\PKL Auction Sim\Multi Agent RL\Complete_data.csv")  # your dataframe

players, team_names = build_players_from_df(df)
total_players_by_role, max_attack, max_defense = compute_globals_from_players(players)
players = sorted(players, key = lambda x : x['base_price'], reverse = True)
# print(players, sep='\n')
Players = []





 






epochs = 1
current_player = None
for _ in range(epochs):
    env = PKLAuctionEnv(team_names, players, total_players_by_role, max_attack, max_defense)
    obs, _ = env.reset()
    while not env.done:
        current_team = env.state.current_team_id()
        action_mask = get_action_mask(env.state)
        policies[current_team].AuctionState = env.state
        policies[current_team].Teams = env.teams  
        action, _ = policies[current_team].predict(
            obs,
            action_masks=action_mask,
            deterministic=True
            # deterministic=flag
        )
        
        # if current_player != env.state.ctx.player:
        #     current_player = env.state.ctx.player
            # print(current_player)
        
        acting_team = env.state.current_team()

        if current_player != env.state.ctx.player:
            print(env.player_idx)
        current_player = env.state.ctx.player
        # if actions_[action] == ACTION_BID:
        #     print(f"phase={env.state.phase}, player={current_player.name[:10]:10s},  "
        #         f"Price={env.ctx.current_price:6.1f},  "
        #         f"acting_team={acting_team.name[:10]:10s}, purse={acting_team.remaining_purse:6.1f},  ACTION={actions_[action][:15]:15s}, ")
        #     print('-' * 100) 


        # print(f"phase={env.state.phase}, player={current_player.name[:10]:10s},  "
        #     f"Price={env.ctx.current_price:6.1f},  "
        #     f"acting_team={acting_team.name[:10]:10s}, purse={acting_team.remaining_purse:6.1f},  ACTION={actions_[action][:15]:15s}, ")
        # print('-' * 100)

        
        obs, reward, terminated, truncated, info  = env.step(action)

    print()
    for team in env.teams:
        print(f"player index in the auction : {env.player_idx}")
        print(f"team name : {team.name}")
        print(f"remaining purse : {team.remaining_purse}")
        print(f"total buys : {team.total_buys}")
        print(f"team score : {team.team_score}")
        for player in team.players:
            print(f"  {player['name'][:30]:30s}  {player['role']:5s}  "
                  f"Price={player['price']:6.1f}  "
                  f"ATK={player['attack']:6.1f}  DEF={player['defense']:6.1f} "
                  f"Delta Team Score={player['del_score']:6.1f}")

        print()
        print("="*150)
        print()






























