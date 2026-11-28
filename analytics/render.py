"""Vídeo de verificación: elipses por equipo, etiquetas, balón, minimapa y marcador de posesión."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from tqdm import tqdm

from sports.annotators.soccer import draw_pitch, draw_points_on_pitch

from .pipeline import CONFIG

BGR = {"A": (246, 130, 59), "B": (68, 68, 239), "REF": (8, 179, 234), None: (160, 160, 160)}
SV_COL = {k: sv.Color(r=v[2], g=v[1], b=v[0]) for k, v in BGR.items()}


def _key(row) -> str | None:
    if row["role"] == "referee":
        return "REF"
    return row["team_label"] if isinstance(row["team_label"], str) else None


def render(video: Path, dets: pd.DataFrame, res: dict, out: Path, trail: int = 25) -> None:
    info = sv.VideoInfo.from_video_path(str(video))
    tracks, ball, pos = res["tracks"], res["ball"], res["possession"].set_index("frame")
    labels = tracks.drop_duplicates("track_id").set_index("track_id")[["label", "role", "team_label"]]
    boxes = dets.merge(labels, left_on="track_id", right_index=True)
    boxes_by_f = dict(tuple(boxes.groupby("frame")))
    tracks_by_f = dict(tuple(tracks.groupby("frame")))
    ball_by_f = ball.set_index("frame")

    base_pitch = draw_pitch(CONFIG, scale=0.05, padding=25, line_thickness=2, point_radius=3)
    mw = info.width // 3
    mh = int(base_pitch.shape[0] * mw / base_pitch.shape[1])

    with sv.VideoSink(str(out), info) as sink:
        for f, frame in enumerate(tqdm(sv.get_video_frames_generator(str(video)),
                                       total=info.total_frames, desc="render")):
            if f >= res["summary"]["meta"]["frames"]:
                break
            img = frame.copy()
            holder = pos["possessor"].get(f)
            for _, r in boxes_by_f.get(f, pd.DataFrame()).iterrows():
                c = BGR[_key(r)]
                cx, cy = int(r["foot_x_px"]), int(r["foot_y_px"])
                w = int((r["x2"] - r["x1"]) * 0.6)
                cv2.ellipse(img, (cx, cy), (w, max(4, w // 3)), 0, -45, 235, c, 2, cv2.LINE_AA)
                txt = r["label"]
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                x0, y0 = int(r["x1"] + (r["x2"] - r["x1"]) / 2 - tw / 2), int(r["y1"]) - 6
                cv2.rectangle(img, (x0 - 3, y0 - th - 4), (x0 + tw + 3, y0 + 3),
                              (255, 255, 255) if txt == holder else c, -1)
                cv2.putText(img, txt, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 0, 0) if txt == holder else (255, 255, 255), 1, cv2.LINE_AA)

            if f in ball_by_f.index and not np.isnan(ball_by_f.loc[f, "x_px"]):
                b = ball_by_f.loc[f]
                col = (0, 255, 255) if b["detected"] else (0, 160, 255)
                bx, by = int(b["x_px"]), int(b["y_px"])
                cv2.drawMarker(img, (bx, by - 18), col, cv2.MARKER_TRIANGLE_DOWN, 14, 2)

            # Minimapa
            pitch = base_pitch.copy()
            tf = tracks_by_f.get(f)
            if tf is not None:
                for key in ["A", "B", "REF", None]:
                    sel = tf[[(_key(r) == key) for _, r in tf.iterrows()]]
                    if len(sel):
                        pitch = draw_points_on_pitch(CONFIG, sel[["x", "y"]].to_numpy() * 100,
                                                     face_color=SV_COL[key], radius=7, thickness=1,
                                                     padding=25, scale=0.05, pitch=pitch)
            if f in ball_by_f.index and not np.isnan(ball_by_f.loc[f, "x"]):
                pitch = draw_points_on_pitch(CONFIG, ball_by_f.loc[[f], ["x", "y"]].to_numpy() * 100,
                                             face_color=sv.Color.WHITE, radius=4, thickness=1,
                                             padding=25, scale=0.05, pitch=pitch)
            mini = cv2.resize(pitch, (mw, mh))
            y0, x0 = info.height - mh - 20, info.width - mw - 20
            img[y0:y0 + mh, x0:x0 + mw] = cv2.addWeighted(img[y0:y0 + mh, x0:x0 + mw], 0.25, mini, 0.75, 0)

            # Marcador de posesión acumulada
            upto = pos.loc[:f, "team"].value_counts()
            tot = upto.sum()
            pa = upto.get("A", 0) / tot if tot else 0.5
            bar_w = 360
            cv2.rectangle(img, (20, 20), (20 + bar_w, 44), BGR["B"], -1)
            cv2.rectangle(img, (20, 20), (20 + int(bar_w * pa), 44), BGR["A"], -1)
            cv2.putText(img, f"Posesion A {pa*100:.0f}%  |  B {(1-pa)*100:.0f}%   t={f/info.fps:05.2f}s",
                        (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            sink.write_frame(img)
