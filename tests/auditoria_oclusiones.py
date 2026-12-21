"""Reproduce the gap audit without loading the detector or its weights."""
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pandas as pd


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    roles = ModuleType("analytics.pipeline")
    roles.GOALKEEPER, roles.PLAYER, roles.REFEREE = 1, 2, 3
    roles.ROLE_NAMES = {1: "goalkeeper", 2: "player", 3: "referee"}
    with patch.dict(sys.modules, {"analytics.pipeline": roles}):
        from analytics.metrics import smooth_track, ball_track

    print("fps,gap,ball_filled,player_as_measured,player_estimated")
    for fps in (25, 30):
        for gap in (5, 6, 12, 13, 6 * fps, 6 * fps + 1, 8 * fps):
            data = pd.DataFrame(dict(frame=[0, gap + 1], x=[1., 2.], y=[1., 1.],
                                     x_px=[10., 20.], y_px=[10., 10.]))
            player = smooth_track(data, fps)
            ball = ball_track(data, gap + 2, set(range(gap + 2)))
            estimated = int(player.estimated.sum())
            print(f"{fps},{gap},{ball.x.count()-2},{len(player)-estimated-2},{estimated}")


if __name__ == "__main__":
    main()
