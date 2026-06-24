import gymnasium as gym
from gymnasium import spaces

from player_class import *
from constants import *
from team_class import *
from auction_context_class import *
from auction_state_class import *
from env_observations import *
from function_calls import *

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
            Player(dict['name'], dict['role'], dict['attack'], dict['defense'], dict['base_price'], dict['original_team']) 
            for dict in players
        ]

        self.user_id = -1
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
        
        player = self.ctx.player
        print(f"{player.name} base price = {player.base_price}, atk = {player.attack}, def = {player.defense}, role = {player.role}")
        print("Print y/n")
        str_ = input("Skip the player ? : ")
        self.state.user_wants_to_bid = (str_ == 'n')
        print(self.state.user_wants_to_bid)
        
        advance_turn(self.state)
        
        # RESET EPISODE TRACKING
        self.episode_reward = 0.0
        self.episode_length = 0
        
        obs = self._get_obs()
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

        player = self.ctx.player
        print(f"{player.name} base price = {player.base_price}, atk = {player.attack}, def = {player.defense}, role = {player.role}")
        print("Print y/n")
        str_ = input("Skip the player ? : ")
        self.state.user_wants_to_bid = (str_ == 'n')
        print(self.state.user_wants_to_bid)
            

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