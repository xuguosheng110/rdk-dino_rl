"""Only team members' visible ball ranges enter role arbitration."""

import random


def group(ids=range(4), positions=None, *, manual=False, seed=None):
    order = list(ids)
    if len(set(order)) != 4 or len(order) != 4:
        raise ValueError("需要四台不同的机器人")
    if positions is not None:
        order.sort(key=lambda i: positions[i][0])
        if not positions[order[1]][0] < 0 < positions[order[2]][0]:
            raise ValueError("请在每半场摆放两台机器人")
    elif not manual:
        random.Random(seed).shuffle(order)
    return {key: "red" if n < 2 else "blue" for n, key in enumerate(order)}


class Roles:
    def __init__(self):
        self.last = {}

    def assign(self, teams, views):
        result = {}
        for team in ("red", "blue"):
            ids = [i for i in teams if teams[i] == team]

            def cost(i, team=team):
                v = views[i]
                if v.fallen:
                    return 100
                return (v.ball.distance if v.ball else 20) - (
                    0.12 if i == self.last.get(team) else 0
                )

            self.last[team] = min(ids, key=cost)
            for i in ids:
                result[i] = "striker" if i == self.last[team] else "support"
        return result
