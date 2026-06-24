import random
from constants import *
class Player:
    def __init__(self, idx, name, role, attack, defense, base_price, original_team):
        """
            original_team -> is the id of the orignal team of the player
        """
        self.index = idx
        self.name = name
        self.role = role
        self.attack = attack
        self.defense = defense
        self.base_price = base_price
        self.original_team = original_team 
        
    def __repr__(self):
        return f"Player({self.name}, {self.role}, A={self.attack}, D={self.defense}, base={self.base_price}, orig={self.original_team})"