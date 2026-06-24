left = {'LC', 'LCov'}
right = {'RC', 'RCov'}

def defense_slot_weight_play7(slot, role):
    if role == slot:
        return 1.1
    if slot in left:
        if role in left: return 0.75
        if role in right: return 0.50
        return 0.2
    else:
        if role in right: return 0.75
        if role in left: return 0.50
        return 0.2


def defense_slot_weight_sub(slot, role):

    if slot == 'left':
        if role in left: return 1.1
        if role in right: return 0.50
        return 0.2
    else:
        if role in right: return 1.1
        if role in left: return 0.50
        return 0.2