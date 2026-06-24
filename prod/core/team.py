import constants as cns
from core.team_eval import *

class Team:
    def __init__(self, team_id, name, eval = Optimal): 
        self.team_id = team_id
        self.name = name
        self.eval = eval()
        self.players = []

        self.remaining_purse = cns.MAX_PURSE
        self.total_buys = 0
        self.fbm_left = cns.MAX_FBM
        self.role_count = {r: 0 for r in cns.ROLE_LIST}
        self.team_score = 0
        

    def can_bid(self, price):
        return (self.remaining_purse >= price + cns.BID_INCREMENT) and self.total_buys < cns.MAX_TEAM_SIZE

    def can_use_fbm(self, price):
        return self.remaining_purse >= price and self.fbm_left > 0 and self.total_buys < cns.MAX_TEAM_SIZE
    
    def add_player(self, player, price):
        return self.eval.add_player(self.total_buys, player, price)

    def __repr__(self):
        return f"TeamState(id={self.team_id}, purse={self.remaining_purse}, fbm={self.fbm_left}, roles={self.role_count})"
    