from constants import *
from itertools import combinations, permutations
from defense_slot_weights import *


class Team:
    def __init__(self, team_id, name): 
        self.team_id = team_id
        self.name = name
        self.remaining_purse = MAX_PURSE
        self.total_buys = 0
        self.fbm_left = MAX_FBM
        self.role_count = {r: 0 for r in ROLE_LIST}

        BASE_PLAYER = {'name':"DUMMY", 'role':"NONE", 'attack':0.0, 'defense':0.0, 'price':0, 'del_score':0}
        self.players = [BASE_PLAYER.copy() for _ in range(12)]
        self.best_team = None
        self.team_score = 0
        self.r7_cache = {} 
        self.d7_cache = {}
        self.sub_d_cache = {}
        self.sub_r_cache = {}
        self.build_all_caches()

    # Full initial cache build 
    def build_all_caches(self):
        """
        Build caches for all combinations of the current players list.
        Call this once at initialization (e.g. when starting with 12 BASE players).
        """
        n = len(self.players)
    
        # play7 raider cache (3-combinations)
        for comb in combinations(range(n), 3):
            ordered = sorted(comb, key=lambda i: self.players[i]['attack'], reverse=True)
            atk = sum((ALPHA ** i) * self.players[ordered[i]]['attack'] for i in range(3))
            roles = {self.players[i]['role'] for i in comb}
            if 'LR' in roles and 'RR' in roles:
                atk *= SYNERGY_MULT

            ordered2 = sorted(comb, key=lambda i: self.players[i]['defense'], reverse=True)
            rdef =  ALPHA_DEF * sum(self.players[ordered2[i]]['defense'] for i in range(2))
            self.r7_cache[frozenset(comb)] = {"attack": atk, "defense": rdef, "order": ordered}
    
        # play7 defender cache (4-combinations)
        for comb in combinations(range(n), 4):
            ordered_atk = sorted(comb, key=lambda i: self.players[i]['attack'], reverse=True)
            raid_atk = sum((ALPHA ** (i + 4)) * self.players[ordered_atk[i]]['attack'] for i in range(4))
    
            best = -1e18
            best_assign = None
            for perm in permutations(comb):
                s = 0.0
                assign = {}
                for slot, idx in zip(PLAY_DEF_SLOTS, perm):
                    s += defense_slot_weight_play7(slot, self.players[idx]['role']) * self.players[idx]['defense']
                    assign[slot] = self.players[idx]['name']
                if s > best:
                    best = s
                    best_assign = assign
    
            self.d7_cache[frozenset(comb)] = {"defense": best, "raid_attack": raid_atk, "assignment": best_assign}
    
        # sub defenders (2-combinations)
        for comb in combinations(range(n), 2):
            best = -1e18
            best_assign = None
            for p1, p2 in permutations(comb):
                r1, r2 = self.players[p1]['role'], self.players[p2]['role']
                C3 = 1.1 if ((r1 in {'RC', 'RCov'} and r2 in {'LC', 'LCov'}) or
                             (r2 in {'RC', 'RCov'} and r1 in {'LC', 'LCov'})) else 1.0
                val = C3 * BETA * (
                    self.players[p1]['defense'] * defense_slot_weight_sub('left', r1) +
                    self.players[p2]['defense'] * defense_slot_weight_sub('right', r2)
                )
                if val > best:
                    best = val
                    best_assign = {'SubD1': self.players[p1]['name'], 'SubD2': self.players[p2]['name']}
            self.sub_d_cache[frozenset(comb)] = {"defense": best, "assignment": best_assign}

            
    
        # sub raiders (3-combinations)
        for comb in combinations(range(n), 3):
            roles = {self.players[i]['role'] for i in comb}
            C2 = 1.1 if 'LR' in roles and 'RR' in roles else 1.0
            atk = BETA * C2 * (self.players[comb[0]]['attack'] + self.players[comb[1]]['attack'] + ALPHA * self.players[comb[2]]['attack'])
            self.sub_r_cache[frozenset(comb)] = {"attack": atk, "order": comb}


    def update_play7_raider_cache(self, new_idx):
        # all 3-combinations that include new_idx: choose 2 older indices
        n = len(self.players)
        for i, j in combinations([x for x in range(n) if x != new_idx], 2):
            comb = (i, j, new_idx)
            ordered = sorted(comb, key=lambda x: self.players[x]['attack'], reverse=True)
            atk = sum((ALPHA ** k) * self.players[ordered[k]]['attack'] for k in range(3))
            roles = {self.players[x]['role'] for x in comb}
            if 'LR' in roles and 'RR' in roles:
                atk *= SYNERGY_MULT
            ordered2 = sorted(comb, key=lambda i: self.players[i]['defense'], reverse=True)
            rdef =  ALPHA_DEF * sum(self.players[ordered2[i]]['defense'] for i in range(2))
            self.r7_cache[frozenset(comb)] = {"attack": atk, "defense": rdef, "order": ordered}
    


    def update_play7_defender_cache(self, new_idx):
        n = len(self.players)
        # all 4-combinations including new_idx: choose 3 older indices
        for comb3 in combinations([x for x in range(n) if x != new_idx], 3):
            comb = (*comb3, new_idx)
            ordered_atk = sorted(comb, key=lambda i: self.players[i]['attack'], reverse=True)
            raid_atk = sum((ALPHA ** (k + 4)) * self.players[ordered_atk[k]]['attack'] for k in range(4))
    
            best = -1e18
            best_assign = None
            for perm in permutations(comb):
                s = 0.0
                assign = {}
                for slot, idx in zip(PLAY_DEF_SLOTS, perm):
                    s += defense_slot_weight_play7(slot, self.players[idx]['role']) * self.players[idx]['defense']
                    assign[slot] = self.players[idx]['name']
                if s > best:
                    best = s
                    best_assign = assign
    
            self.d7_cache[frozenset(comb)] = {"defense": best, "raid_attack": raid_atk, "assignment": best_assign}
    


    def update_sub_defender_cache(self, new_idx):
        n = len(self.players)
        # all 2-combinations including new_idx: pair new_idx with each older index
        for i in [x for x in range(n) if x != new_idx]:
            comb = (i, new_idx)
            best = -1e18
            best_assign = None
            for p1, p2 in permutations(comb):
                r1, r2 = self.players[p1]['role'], self.players[p2]['role']
                C3 = 1.1 if ((r1 in {'RC', 'RCov'} and r2 in {'LC', 'LCov'}) or
                             (r2 in {'RC', 'RCov'} and r1 in {'LC', 'LCov'})) else 1.0
                val = C3 * BETA * (
                    self.players[p1]['defense'] * defense_slot_weight_sub('left', r1) +
                    self.players[p2]['defense'] * defense_slot_weight_sub('right', r2)
                )
                if val > best:
                    best = val
                    best_assign = {'SubD1': self.players[p1]['name'], 'SubD2': self.players[p2]['name']}
            self.sub_d_cache[frozenset(comb)] = {"defense": best, "assignment": best_assign}
    


    def update_sub_raider_cache(self, new_idx):
        n = len(self.players)
        # all 3-combinations including new_idx: choose 2 older indices
        for i, j in combinations([x for x in range(n) if x != new_idx], 2):
            comb = (i, j, new_idx)
            best = -1e18
            best_order = None
            
            for perm in permutations(comb):
                r1, r2, r3 = perm
                role1 = self.players[r1]['role']
                role2 = self.players[r2]['role']
            
                C2 = 1.1 if (
                    (role1 == 'LR' and role2 == 'RR') or
                    (role1 == 'RR' and role2 == 'LR')
                ) else 1.0
            
                val = BETA * C2 * (
                    self.players[r1]['attack'] +
                    self.players[r2]['attack'] +
                    ALPHA * self.players[r3]['attack']
                )
            
                if val > best:
                    best = val
                    best_order = perm
            
            self.sub_r_cache[frozenset(comb)] = {
                "attack": best,
                "order": best_order,
            }
    

    # Compute exact best score using caches
    def compute_best_score(self):
        n = len(self.players)
        best_score = -1e18
        best_team = None
    
        # iterate over all raider triples (3)
        for raiders in combinations(range(n), 3):
            r = self.r7_cache[frozenset(raiders)]
            rem9 = set(range(n)) - set(raiders)
    
            # choose defenders (4)
            for defenders in combinations(rem9, 4):
                d = self.d7_cache[frozenset(defenders)]
                rem5 = rem9 - set(defenders)
    
                # sub defenders (2) and sub raiders (3) are complementary
                for sub_def in combinations(rem5, 2):
                    sd = self.sub_d_cache[frozenset(sub_def)]
                    sub_off = tuple(rem5 - set(sub_def))  # remaining 3 indices
                    sr = self.sub_r_cache[frozenset(sub_off)]
    
                    score = (
                        r["attack"] + r["defense"] +
                        d["defense"] + d["raid_attack"] +
                        sd["defense"] + sr["attack"]
                    )
    
                    if score > best_score:
                        best_score = score
                        best_team = {
                            "play7_raiders": [self.players[i]['name'] for i in r["order"]],
                            "play7_defenders": d["assignment"],
                            "sub_defenders": sd["assignment"],
                            "sub_raiders": [self.players[i]['name'] for i in sr['order']]
                        }
    
        return best_score, best_team




    def add_player(self, player, price):
        
        new_idx = self.total_buys 
        
        self.players[new_idx] = {'name':player.name, 'role':player.role, 'attack':player.attack, 'defense':player.defense, 'price':price}
        self.update_play7_raider_cache(new_idx)
        self.update_play7_defender_cache(new_idx)
        self.update_sub_defender_cache(new_idx)
        self.update_sub_raider_cache(new_idx)    

        prv = self.team_score

        self.team_score, self.best_team = self.compute_best_score()

        self.players[new_idx]['del_score'] = self.team_score - prv
    

    def can_bid(self, price):
        return (self.remaining_purse >= price + BID_INCREMENT) and self.total_buys < 12

    def can_use_fbm(self, price):
        return self.remaining_purse >= price and self.fbm_left > 0 and self.total_buys < MAX_TEAM_SIZE

    def __repr__(self):
        return f"Team(id={self.team_id}, purse={self.remaining_purse}, fbm={self.fbm_left}, roles={self.role_count})"