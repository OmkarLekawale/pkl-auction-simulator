from auction_env import PKLAuctionEnv

df = pd.read_csv("Complete_data.csv")  # your dataframe

players, team_names = build_players_from_df(df)
total_players_by_role, max_attack, max_defense = compute_globals_from_players(players)
players = sorted(players, key = lambda x : x['base_price'], reverse = True)


env = PKLAuctionEnv(team_names, players, total_players_by_role, max_attack, max_defense)
obs, _ = env.reset()
while not env.done:
    current_team = env.state.current_team_id()
    action_mask = get_action_mask(env.state)
    if current_team in policies:
        # flag = (current_team == 0)
        # raise ValueError("There is no active policy")
        action, _ = policies[current_team].predict(
            obs,
            action_masks=action_mask,
            deterministic=True
            # deterministic=flag
        )
    else:
        valid = [i for i, v in enumerate(action_mask) if v]
        if env.state.phase == PHASE_NORMAL:
            action = find_action3(env)
        elif env.state.phase == PHASE_FBM_ORIG or env.state.phase == PHASE_FBM_REPLY:
            tmp = find_action3(env)
            if tmp == 1 and len(valid) > 1:
                action = valid[tmp]
            else:
                action = 0
        else:
            action = np.random.choice(valid) 
        
    current_player = env.state.ctx.player
    acting_team = env.state.current_team()
    
    print(f"phase={env.state.phase}, player={current_player.name[:10]:10s},  "
            f"Price={env.ctx.current_price:6.1f},  "
            f"acting_team={acting_team.name[:10]:10s}, purse={acting_team.remaining_purse:6.1f},  ACTION={actions_[action][:15]:15s}, ")
    print('-' * 100)
    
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