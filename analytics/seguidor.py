"""ByteTrack con apariencia e IoU con margen (prueba; aún no se usa en el análisis).

Subclase de supervision.ByteTrack (licencia MIT, Roboflow; basado en ByteTrack de Zhang et al.). Solo cambia la
primera asociación (detecciones de confianza alta frente a pistas vivas y perdidas):
- IoU con margen (C-BIoU): cajas agrandadas `expand` por lado solo para emparejar (jugadores pequeños y rápidos);
- apariencia: cada pista guarda la media móvil del histograma del torso; coste = (1 − IoU) + lam·(1 − parecido) y se
  prohíben parejas con parecido < `min_sim` (BoT-SORT). Para pistas perdidas se acepta además una pareja sin solape
  si está cerca (`cerca` alturas de jugador por segundo perdido) y se parece mucho (≥ `sim_rescate`).
Uso: t = SeguidorApariencia(...); t.update_with_detections(dets, feats)   # feats: (n, k) normalizados (√hist)
"""
from __future__ import annotations

import numpy as np
import supervision as sv
from supervision.tracker.byte_tracker import matching
from supervision.tracker.byte_tracker.core import STrack, TrackState, joint_tracks, remove_duplicate_tracks, sub_tracks


def _ex(b: np.ndarray, e: float) -> np.ndarray:
    if not e or not len(b):
        return b
    c = (b[:, :2] + b[:, 2:]) / 2; wh = (b[:, 2:] - b[:, :2]) * (1 + 2 * e) / 2
    return np.c_[c - wh, c + wh]


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return i / (ar(a)[:, None] + ar(b)[None, :] - i + 1e-9)


class SeguidorApariencia(sv.ByteTrack):
    def __init__(self, *a, expand: float = 0.3, lam: float = 1.0, min_sim: float = 0.5, cerca: float = 1.5,
                 sim_rescate: float = 0.85, alpha: float = 0.9, **k):
        super().__init__(*a, **k)
        self._fps = max(1, int(k.get("frame_rate", 30)))
        self.expand, self.lam, self.min_sim, self.cerca, self.sim_rescate, self.alpha = expand, lam, min_sim, cerca, sim_rescate, alpha
        self._feats = None

    def update_with_detections(self, detections: sv.Detections, feats: np.ndarray | None = None) -> sv.Detections:
        self._feats = feats
        return super().update_with_detections(detections)

    def _coste(self, tracks, dets, fd):
        tb = _ex(np.array([t.tlbr for t in tracks]).reshape(-1, 4), self.expand)
        db = _ex(np.array([d.tlbr for d in dets]).reshape(-1, 4), self.expand)
        io = _iou(tb, db); cost = 1 - io
        if fd is not None and len(tracks) and len(dets):
            u = np.full(fd.shape[1], 1 / np.sqrt(fd.shape[1]), np.float32)
            tf = np.array([t.feat if getattr(t, "feat", None) is not None else u for t in tracks])
            sim = tf @ fd.T
            cost = cost + self.lam * (1 - sim)
            cost[sim < self.min_sim] = 9
            # rescate de pistas perdidas: cerca y muy parecidas aunque no solapen
            h = np.maximum(tb[:, 3] - tb[:, 1], 8)[:, None] / (1 + 2 * self.expand)
            ct = (tb[:, :2] + tb[:, 2:]) / 2; cd = (db[:, :2] + db[:, 2:]) / 2
            dist = np.linalg.norm(ct[:, None] - cd[None], axis=2) / h
            perd = np.array([(self.frame_id - t.frame_id) / self._fps for t in tracks])[:, None]
            resc = (io == 0) & (perd > 0) & (dist < self.cerca * (0.5 + perd)) & (sim >= self.sim_rescate)
            cost[resc] = np.minimum(cost[resc], 0.9 + self.lam * (1 - sim[resc]))
            cost[(io == 0) & ~resc] = 9          # sin solape solo vale el rescate (antes faltaba: cambiazos lejanos)
        else:
            cost[io == 0] = 9
        return cost

    def _feat(self, track, f):
        if f is None:
            return
        old = getattr(track, "feat", None)
        v = f if old is None else self.alpha * old + (1 - self.alpha) * f
        track.feat = v / (np.linalg.norm(v) + 1e-9)

    # Copia de supervision.ByteTrack.update_with_tensors (MIT) con la primera asociación cambiada.
    def update_with_tensors(self, tensors: np.ndarray):
        self.frame_id += 1
        activated, refind, lost, removed = [], [], [], []
        scores, bboxes = tensors[:, 4], tensors[:, :4]
        F = self._feats if self._feats is not None and len(self._feats) == len(tensors) else None
        remain = scores > self.track_activation_threshold
        second = (scores > 0.1) & (scores < self.track_activation_threshold)
        mk = lambda b, s: STrack(STrack.tlbr_to_tlwh(b), s, self.minimum_consecutive_frames, self.shared_kalman,  # noqa: E731
                                 self.internal_id_counter, self.external_id_counter)
        dets = [mk(b, s) for b, s in zip(bboxes[remain], scores[remain])]
        fd = F[remain] if F is not None else None
        for d, f in zip(dets, fd if fd is not None else [None] * len(dets)):
            d.feat = f
        unconfirmed = [t for t in self.tracked_tracks if not t.is_activated]
        tracked = [t for t in self.tracked_tracks if t.is_activated]
        pool = joint_tracks(tracked, self.lost_tracks)
        STrack.multi_predict(pool, self.shared_kalman)
        cost = self._coste(pool, dets, fd)
        matches, u_track, u_det = matching.linear_assignment(cost, thresh=self.minimum_matching_threshold + self.lam * 0.5)
        for it, idt in matches:
            t, d = pool[it], dets[idt]
            if t.state == TrackState.Tracked:
                t.update(d, self.frame_id); activated.append(t)
            else:
                t.re_activate(d, self.frame_id); refind.append(t)
            self._feat(t, d.feat)
        dets2 = [mk(b, s) for b, s in zip(bboxes[second], scores[second])]
        r_tracked = [pool[i] for i in u_track if pool[i].state == TrackState.Tracked]
        d2 = matching.iou_distance(r_tracked, dets2)
        matches, u_track2, _ = matching.linear_assignment(d2, thresh=0.5)
        for it, idt in matches:
            t = r_tracked[it]
            if t.state == TrackState.Tracked:
                t.update(dets2[idt], self.frame_id); activated.append(t)
            else:
                t.re_activate(dets2[idt], self.frame_id); refind.append(t)
        for it in u_track2:
            t = r_tracked[it]
            if t.state != TrackState.Lost:
                t.state = TrackState.Lost; lost.append(t)
        dets = [dets[i] for i in u_det]
        d3 = matching.fuse_score(matching.iou_distance(unconfirmed, dets), dets)
        matches, u_unc, u_det = matching.linear_assignment(d3, thresh=0.7)
        for it, idt in matches:
            unconfirmed[it].update(dets[idt], self.frame_id); activated.append(unconfirmed[it]); self._feat(unconfirmed[it], dets[idt].feat)
        for it in u_unc:
            unconfirmed[it].state = TrackState.Removed; removed.append(unconfirmed[it])
        for i in u_det:
            t = dets[i]
            if t.score < self.det_thresh:
                continue
            t.activate(self.kalman_filter, self.frame_id); activated.append(t)
        for t in self.lost_tracks:
            if self.frame_id - t.frame_id > self.max_time_lost:
                t.state = TrackState.Removed; removed.append(t)
        self.tracked_tracks = [t for t in self.tracked_tracks if t.state == TrackState.Tracked]
        self.tracked_tracks = joint_tracks(joint_tracks(self.tracked_tracks, activated), refind)
        self.lost_tracks = sub_tracks(self.lost_tracks, self.tracked_tracks); self.lost_tracks.extend(lost)
        self.lost_tracks = sub_tracks(self.lost_tracks, self.removed_tracks); self.removed_tracks = removed
        self.tracked_tracks, self.lost_tracks = remove_duplicate_tracks(self.tracked_tracks, self.lost_tracks)
        return [t for t in self.tracked_tracks if t.is_activated]
