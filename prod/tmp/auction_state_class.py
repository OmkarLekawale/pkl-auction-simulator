from constants import *
from function_calls import *
import random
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
        self.user_wants_to_bid = True

        # random turn order among teams for the current player
        self.turn_order = list(range(len(teams)))
        random.shuffle(self.turn_order)
        self.turn_idx = -1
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