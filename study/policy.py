import numpy as np
ARMS=['postcheck','reject-stop','affordable','cheapest']
def choose(scores,costs,known,spent,budget,arm):
 unknown=[i for i in range(len(costs)) if not known>>i&1]
 if not unknown or spent>=budget:return None
 if arm in ['affordable','cheapest']:unknown=[i for i in unknown if spent+costs[i]<=budget]
 if not unknown:return None
 action=min(unknown,key=lambda i:(costs[i],i)) if arm=='cheapest' else min(unknown,key=lambda i:(-scores[i]/costs[i],i))
 if arm=='reject-stop' and spent+costs[action]>budget:return None
 return action
