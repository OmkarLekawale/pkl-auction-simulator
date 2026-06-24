# role_requirement.py
from itertools import combinations
import math
import constants as cns

# 1 - 6 => 6Ci
# 7 => 2, left or right raider 
# 8 - 12 => (if defender check left or right) (if raider check left or right) 

ROLE_LIST = cns.ROLE_LIST
LEFT_DEF = cns.left_defense
RIGHT_DEF = cns.right_defense

ROLE_CAP = {r: 3 for r in ROLE_LIST}
SIDE_DEF_CAP = 3

MIN_REQ = 0.1
GAMMA = 1.0

# work on this for same delta1, delta2 requirement is getting 1 , solve this problem
def get_diff(target, role_count):
    delta = 0
    pos_wt = 3
    neg_wt = 2
    for role in cns.ROLE_LIST:
        d = target[role] - role_count[role]
        if d >= 0:  
            delta += pos_wt * (1 + d) * d // 2 # pos_wt, 2 * pos_wt, 3 * pos_wt
        else:
            d = abs(d) # neg_wt, 2 * neg_wt, 3 * neg_wt
            delta += d * (d + 1) * neg_wt // 2
    return delta


def _role_tuple_key(counts):
    return tuple(counts[r] for r in ROLE_LIST)

def generate_target_distributions(max_team_size=12):

    targets_by_k = {k: {} for k in range(1, max_team_size + 1)}

    for k in range(1, 7):
        for comb in combinations(ROLE_LIST, k):
            counts = {r: 0 for r in ROLE_LIST}
            for r in comb:
                counts[r] = 1
            key = _role_tuple_key(counts) # avoids duplicates
            targets_by_k[k][key] = counts

    base6 = {r: 1 for r in ROLE_LIST}
    for add in ['LR', 'RR']:
        if base6[add] + 1 <= ROLE_CAP[add]:
            new = base6.copy()
            new[add] += 1
            key = _role_tuple_key(new)
            targets_by_k[7][key] = new

    for k in range(8, max_team_size + 1):
        for prev in targets_by_k[k - 1].values():
            for r in ROLE_LIST:
                if _can_add_role_to_target(prev, r):
                    cand = prev.copy()
                    cand[r] += 1
                    key = _role_tuple_key(cand)
                    targets_by_k[k][key] = cand

    for k in range(1, max_team_size + 1):
        targets_by_k[k] = list(targets_by_k[k].values())

    return targets_by_k

def _can_add_role_to_target(target, role):
    if target[role] + 1 > ROLE_CAP[role]:
        return False

    if role in LEFT_DEF:
        if sum(target[r] for r in LEFT_DEF) + 1 > SIDE_DEF_CAP:
            return False

    if role in RIGHT_DEF:
        if sum(target[r] for r in RIGHT_DEF) + 1 > SIDE_DEF_CAP:
            return False

    return True


def compute_min_delta_to_targets(role_count, targets_for_k):
    best = math.inf
    best_dist = {}
    for target in targets_for_k:
        d = get_diff(target, role_count)
        if d < best:
            best_dist = target
            best = d
    # print(best, best_dist)
    return best


def role_requirement_by_target_method(role_count, targets_by_k):

    k = sum(role_count.values())
    if k >= 12:
        return {r: MIN_REQ for r in ROLE_LIST}

    targets_k = targets_by_k[k] if k >= 1 else []
    if not targets_k:
        delta_before = 10 ** 9
    else:
        delta_before = compute_min_delta_to_targets(role_count, targets_k)

    role_deltas = {}

    for role in ROLE_LIST:
        role_count2 = role_count.copy()
        role_count2[role] = role_count2.get(role, 0) + 1

        delta_after = compute_min_delta_to_targets(
            role_count2,
            targets_by_k[k + 1]
        )

        role_deltas[role] = delta_after - delta_before

    values = [-role_deltas[r] for r in ROLE_LIST]
    max_val = max(values)

    exp_vals = []
    for v in values:
        exp_vals.append(math.exp(v - max_val))

    sum_exp = sum(exp_vals)

    softmax_vals = []
    for v in exp_vals:
        softmax_vals.append(v / sum_exp)

    max_soft = max(softmax_vals)

    req = {}

    tau = 5
    for i, role in enumerate(ROLE_LIST):
        d = max_soft - softmax_vals[i]
        req_val = MIN_REQ + (1.0 - MIN_REQ) * math.exp(-tau * d)
        req[role] = req_val

    return req


if __name__ == "__main__":
    # See the ideal distribution
    targets_by_k = generate_target_distributions()

    for k in range(1, 13):
        print(f"\nTeam size {k} | total distributions = {len(targets_by_k[k])}")
        print("-" * 50)

        for dist in targets_by_k[k]:
            print(dist)

    # targets_by_k = generate_target_distributions()

    # role_count = {
    #     "LR": 1,
    #     "RR": 3,
    #     "LC": 1,
    #     "LCov": 2,
    #     "RC": 1,
    #     "RCov": 1
    # }

    # k = sum(role_count.values())

    # print("Current Team Distribution")
    # print(role_count)
    # print("Team size:", k)

    # print("\nRequirement for adding each role:\n")

    # req = role_requirement_by_target_method(
    #     role_count,
    #     targets_by_k
    # )

    # for role in ROLE_LIST:
    #     print(f"Add {role:4s} -> requirement={req[role]:.3f}")