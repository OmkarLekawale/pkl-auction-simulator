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
        