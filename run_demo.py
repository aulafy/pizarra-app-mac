"""Ejecuta los modos del ejemplo de roboflow/sports sin ventana (headless) y mide FPS.

Uso:
  .venv/bin/python run_demo.py --mode RADAR --video 0bfacc_0 --device mps
"""
import argparse
import sys
import time
from pathlib import Path

import supervision as sv

ROOT = Path(__file__).parent
SOCCER = ROOT / "sports" / "examples" / "soccer"
sys.path.insert(0, str(SOCCER))

import main as soccer  # noqa: E402

RUNNERS = {
    "PITCH_DETECTION": soccer.run_pitch_detection,
    "PLAYER_DETECTION": soccer.run_player_detection,
    "BALL_DETECTION": soccer.run_ball_detection,
    "PLAYER_TRACKING": soccer.run_player_tracking,
    "TEAM_CLASSIFICATION": soccer.run_team_classification,
    "RADAR": soccer.run_radar,
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="RADAR", choices=RUNNERS)
    p.add_argument("--video", default="0bfacc_0")
    p.add_argument("--device", default="mps")
    a = p.parse_args()

    src = SOCCER / "data" / f"{a.video}.mp4"
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / f"{a.video}_{a.mode.lower()}.mp4"

    info = sv.VideoInfo.from_video_path(str(src))
    print(f"{src.name}: {info.width}x{info.height} @ {info.fps} fps, {info.total_frames} frames")

    t0 = time.time()
    n = 0
    with sv.VideoSink(str(dst), info) as sink:
        for frame in RUNNERS[a.mode](source_video_path=str(src), device=a.device):
            sink.write_frame(frame)
            n += 1
            if n % 100 == 0:
                print(f"  {n}/{info.total_frames} frames, {n / (time.time() - t0):.1f} fps")
    dt = time.time() - t0
    print(f"Hecho: {n} frames en {dt:.1f}s ({n / dt:.1f} fps) -> {dst}")
