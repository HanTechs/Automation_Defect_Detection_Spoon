"""
Modul Deteksi Cacat Sendok Biner (OK vs NG) Berbasis Smart Hybrid Two-Stage YOLO (core/detector.py)
Proyek: Sistem Inspeksi QC Sendok Otomatis (PBLIF3-MD02) - YOLO26
Pengembang: Muhammad Farhan (Backend & AI) & M. Khairil Candra (Frontend & Testing)
"""

import csv
import io
import os
import threading
import time
from datetime import datetime

import cv2
from ultralytics import YOLO

MAX_HISTORY_ITEMS = 50
STREAK_CONFIRM_FRAMES = 3


class SpoonDefectDetector:
    """
    Detektor kualitas produk sendok biner (OK vs NG) berbasis Smart Hybrid Two-Stage YOLO26.
    Dilengkapi threshold adaptif untuk kelas NG, validasi silang IoU COCO Gatekeeper,
    dan log diagnostik real-time.
    """

    def __init__(
        self,
        model_path="models/best.pt",
        coco_model_path="models/yolo26n.pt",
        conf_thresh=0.45,
        ng_conf_thresh=0.25,
        coco_conf=0.20,
        two_stage=True,
        stainless_mode=False,
    ):
        self.lock = threading.Lock()
        self.conf_thresh = conf_thresh
        self.ng_conf_thresh = ng_conf_thresh
        self.coco_conf = coco_conf
        self.two_stage = two_stage
        self.stainless_mode = stainless_mode

        # ID kelas COCO untuk peralatan makan logam (42: fork, 43: knife, 44: spoon)
        self.COCO_CUTLERY_IDS = {42, 43, 44}
        self.min_spoon_area = 1500

        print(f"[Detector] [Stage 1] Memuat model COCO Gatekeeper: {coco_model_path}")
        if not os.path.exists(coco_model_path) and os.path.exists("yolo26n.pt"):
            coco_model_path = "yolo26n.pt"
        self.coco_model = YOLO(coco_model_path)

        print(f"[Detector] [Stage 2] Memuat model biner OK/NG: {model_path}")
        self.model = YOLO(model_path)
        self.class_names = self.model.names
        print(f"[Detector] Kelas model aktif: {self.class_names}")

        self.ng_class_id, self.ok_class_id = self._resolve_binary_class_ids()
        print(f"[Detector] Mapping Biner => NG_ID: {self.ng_class_id}, OK_ID: {self.ok_class_id}")

        self.stats = {
            "total_inspected": 0,
            "total_ok": 0,
            "total_ng": 0,
            "current_status": "STANDBY",
            "last_defect": "None",
            "history": [],
        }

        self.standby_timeout = 1.0
        self.cooldown_period = 1.0
        self.last_seen_time = time.time()
        self.last_counted_time = 0
        self.is_current_counted = False
        self.last_recorded_status = None
        self.ok_streak = 0
        self.ng_streak = 0
        self._last_log = 0.0

        self.fps = 24.0
        self.latency_ms = 40.0
        self.alpha_smooth = 0.15

        self.COLOR_OK = (16, 185, 129)   # Emerald #10B981
        self.COLOR_NG = (68, 68, 239)    # Crimson #EF4444

    def _resolve_binary_class_ids(self):
        """Mengidentifikasi ID kelas biner NG dan OK dari metadata model YOLO."""
        ng_id = None
        ok_id = None
        for cid, cname in self.class_names.items():
            name_upper = str(cname).strip().upper()
            if name_upper == "NG":
                ng_id = cid
            elif name_upper == "OK":
                ok_id = cid

        # Fallback jika urutan kelas standar (0: NG, 1: OK)
        if ng_id is None and ok_id is None and len(self.class_names) >= 2:
            ng_id = 0
            ok_id = 1
        return ng_id, ok_id

    def set_two_stage(self, enabled: bool) -> None:
        with self.lock:
            self.two_stage = enabled

    def set_stainless_mode(self, enabled: bool) -> None:
        with self.lock:
            self.stainless_mode = enabled

    def set_confidence(self, conf: float) -> None:
        with self.lock:
            self.conf_thresh = max(0.1, min(0.99, conf))
            # Jaga sensitivitas NG tetap proporsional di bawah threshold OK
            self.ng_conf_thresh = max(0.15, min(self.conf_thresh, round(self.conf_thresh * 0.65, 2)))

    def _is_valid_spoon_geometry(self, xyxy) -> bool:
        """Memvalidasi luas area dan rasio bentuk memanjang sendok."""
        width = max(1, xyxy[2] - xyxy[0])
        height = max(1, xyxy[3] - xyxy[1])
        if (width * height) < self.min_spoon_area:
            return False
        aspect_ratio = max(width, height) / min(width, height)
        return 1.5 <= aspect_ratio <= 9.0

    @staticmethod
    def _compute_iou(box_a, box_b) -> float:
        """Menghitung irisan Intersection over Union (IoU) antara box best.pt dan COCO."""
        inter_x1 = max(box_a[0], box_b[0])
        inter_y1 = max(box_a[1], box_b[1])
        inter_x2 = min(box_a[2], box_b[2])
        inter_y2 = min(box_a[3], box_b[3])

        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        if inter_area == 0:
            return 0.0

        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        return inter_area / float(area_a + area_b - inter_area)

    def preprocess_stainless_steel(self, frame):
        """CLAHE ringan opsional untuk mengurangi silau pantulan lampu."""
        if frame is None or not self.stainless_mode:
            return frame
        try:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8))
            cl = clahe.apply(l_chan)
            return cv2.cvtColor(cv2.merge((cl, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
        except Exception:
            return frame

    @staticmethod
    def _draw_modern_bbox(frame, x1: int, y1: int, x2: int, y2: int, color, label: str, conf_str: str) -> None:
        """Menggambar bounding box dengan aksen sudut dan badge label/confidence."""
        h_frame, w_frame = frame.shape[:2]
        x1 = max(0, min(x1, w_frame - 1))
        y1 = max(0, min(y1, h_frame - 1))
        x2 = max(0, min(x2, w_frame - 1))
        y2 = max(0, min(y2, h_frame - 1))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        corner_len = min(22, max(8, int((x2 - x1) * 0.12)))
        corner_thickness = 3
        corners = (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        )
        for cx, cy, dx, dy in corners:
            cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), color, corner_thickness)
            cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), color, corner_thickness)

        badge_text = f"{label} | {conf_str}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thick = 1

        (text_w, text_h), _ = cv2.getTextSize(badge_text, font, font_scale, font_thick)
        badge_h = text_h + 10
        badge_w = text_w + 14

        badge_y1 = y1 - badge_h if (y1 - badge_h) > 5 else y1 + 5
        badge_y2 = badge_y1 + badge_h
        cv2.rectangle(frame, (x1, badge_y1), (x1 + badge_w, badge_y2), color, -1)
        cv2.putText(
            frame,
            badge_text,
            (x1 + 7, badge_y2 - 6),
            font,
            font_scale,
            (255, 255, 255),
            font_thick,
            cv2.LINE_AA,
        )

    def _detect_coco_cutlery(self, frame):
        """Stage 1: Mendeteksi area alat makan menggunakan COCO Gatekeeper."""
        if not self.two_stage:
            return []

        coco_results = self.coco_model(
            frame,
            classes=list(self.COCO_CUTLERY_IDS),
            conf=self.coco_conf,
            verbose=False,
        )
        coco_boxes = coco_results[0].boxes if len(coco_results) > 0 else []
        valid_boxes = []
        for box in coco_boxes:
            xyxy = [int(v) for v in box.xyxy[0].tolist()]
            if self._is_valid_spoon_geometry(xyxy):
                valid_boxes.append(xyxy)
        return valid_boxes

    def _log_raw_detections(self, defect_boxes, coco_count: int, now: float) -> None:
        """Mencatat log diagnostik mentah setiap 1 detik di terminal."""
        if len(defect_boxes) == 0 or (now - self._last_log) < 1.0:
            return
        self._last_log = now
        raw_info = [
            f"{self.class_names[int(box.cls[0])]}: {float(box.conf[0]) * 100:.1f}%"
            for box in defect_boxes
        ]
        print(f"[RAW AI] Terdeteksi: {raw_info} | COCO Cutlery: {coco_count}")

    def _passes_coco_gatekeeper(self, xyxy, conf: float, is_ng: bool, coco_boxes_list) -> bool:
        """
        Validasi COCO hanya memfilter kelas OK agar meja/tangan tidak dianggap OK;
        kelas NG (sendok bengkok/cacat) lolos langsung tanpa diblokir COCO.
        """
        if not self.two_stage or is_ng:
            return True
        if coco_boxes_list:
            max_iou = max(self._compute_iou(xyxy, cbox) for cbox in coco_boxes_list)
            return max_iou >= 0.20
        return conf >= 0.55

    def _detect_valid_items(self, infer_frame, coco_boxes_list, now: float):
        """Stage 2: Inferensi model biner OK/NG dan penyaringan kandidat valid."""
        min_infer_conf = min(0.20, self.ng_conf_thresh, self.conf_thresh)
        defect_results = self.model(infer_frame, conf=min_infer_conf, verbose=False)
        defect_boxes = defect_results[0].boxes if len(defect_results) > 0 else []

        self._log_raw_detections(defect_boxes, len(coco_boxes_list), now)

        valid_items = []
        for box in defect_boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = [int(v) for v in box.xyxy[0].tolist()]

            if not self._is_valid_spoon_geometry(xyxy):
                continue

            is_ng = cls_id == self.ng_class_id
            required_conf = self.ng_conf_thresh if is_ng else self.conf_thresh
            if conf < required_conf:
                continue

            if not self._passes_coco_gatekeeper(xyxy, conf, is_ng, coco_boxes_list):
                continue

            valid_items.append({"box": xyxy, "is_ng": is_ng, "conf": conf})

        return valid_items

    def _decide_frame_status(self, valid_items):
        """Menentukan status biner frame (OK/NG/STANDBY) beserta daftar box untuk digambar."""
        if not valid_items:
            return "STANDBY", [], 0.0, 0.0

        ng_items = [item for item in valid_items if item["is_ng"]]
        ok_items = [item for item in valid_items if not item["is_ng"]]

        max_ng_conf = max((item["conf"] for item in ng_items), default=0.0)
        max_ok_conf = max((item["conf"] for item in ok_items), default=0.0)

        # Jika NG terdeteksi dengan skor layak (>= ng_conf_thresh), prioritaskan NG
        if ng_items and (max_ng_conf >= max_ok_conf or max_ng_conf >= 0.35):
            frame_status = "NG"
            selected_items = ng_items
            color = self.COLOR_NG
        else:
            frame_status = "OK"
            selected_items = ok_items
            color = self.COLOR_OK

        boxes_to_draw = [
            {
                "box": item["box"],
                "color": color,
                "label": frame_status,
                "conf": item["conf"],
            }
            for item in selected_items
        ]
        return frame_status, boxes_to_draw, max_ng_conf, max_ok_conf

    def _record_detection_if_confirmed(self, frame_status: str, frame_conf: float, now: float) -> None:
        """Memperbarui status real-time dan mencatat batch saat streak & cooldown terpenuhi."""
        with self.lock:
            self.stats["current_status"] = frame_status
            self.stats["last_defect"] = "NG" if frame_status == "NG" else "None"

            if self.is_current_counted:
                return

            if frame_status == "OK":
                self.ok_streak += 1
                self.ng_streak = 0
            elif frame_status == "NG":
                self.ng_streak += 1
                self.ok_streak = 0

            cooldown_ok = (now - self.last_counted_time) >= self.cooldown_period
            status_confirmed = (
                self.ok_streak >= STREAK_CONFIRM_FRAMES
                or self.ng_streak >= STREAK_CONFIRM_FRAMES
            )

            if not (cooldown_ok and status_confirmed):
                return

            self.stats["total_inspected"] += 1
            if frame_status == "NG":
                self.stats["total_ng"] += 1
            else:
                self.stats["total_ok"] += 1

            self.is_current_counted = True
            self.last_counted_time = now
            self.last_recorded_status = frame_status
            self.ok_streak = 0
            self.ng_streak = 0

            self.stats["history"].append(
                {
                    "id": self.stats["total_inspected"],
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "status": frame_status,
                    "confidence": f"{frame_conf * 100:.1f}%",
                }
            )
            if len(self.stats["history"]) > MAX_HISTORY_ITEMS:
                self.stats["history"].pop(0)

    def _reset_to_standby_if_expired(self, now: float) -> None:
        """Mengembalikan status ke STANDBY setelah timeout tanpa objek terdeteksi."""
        if (now - self.last_seen_time) <= self.standby_timeout:
            return
        with self.lock:
            self.stats["current_status"] = "STANDBY"
            self.stats["last_defect"] = "None"
            self.is_current_counted = False
            self.last_recorded_status = None
            self.ok_streak = 0
            self.ng_streak = 0

    def _update_performance_metrics(self, t_start: float) -> None:
        """Memperbarui metrik latency (ms) dan FPS dengan exponential moving average."""
        t_lat = (time.perf_counter() - t_start) * 1000.0
        self.latency_ms = (1.0 - self.alpha_smooth) * self.latency_ms + self.alpha_smooth * max(t_lat, 1.0)
        curr_fps = 1000.0 / max(self.latency_ms, 1.0)
        self.fps = (1.0 - self.alpha_smooth) * self.fps + self.alpha_smooth * curr_fps

    def process_frame(self, frame):
        """Menjalankan pipeline Two-Stage AI, anotasi bounding box, dan akumulasi statistik."""
        if frame is None:
            return frame

        t_start = time.perf_counter()
        annotated_frame = frame.copy()
        now = time.time()

        infer_frame = self.preprocess_stainless_steel(frame) if self.stainless_mode else frame

        coco_boxes_list = self._detect_coco_cutlery(frame)
        valid_items = self._detect_valid_items(infer_frame, coco_boxes_list, now)
        frame_status, boxes_to_draw, max_ng_conf, max_ok_conf = self._decide_frame_status(valid_items)

        if valid_items:
            self.last_seen_time = now

            if self.is_current_counted and self.last_recorded_status is not None:
                frame_status = self.last_recorded_status
                locked_color = self.COLOR_OK if self.last_recorded_status == "OK" else self.COLOR_NG
                for item in boxes_to_draw:
                    item["color"] = locked_color
                    item["label"] = self.last_recorded_status

            for item in boxes_to_draw:
                box = item["box"]
                self._draw_modern_bbox(
                    annotated_frame,
                    box[0],
                    box[1],
                    box[2],
                    box[3],
                    item["color"],
                    item["label"],
                    f"{item['conf'] * 100:.1f}%",
                )

            frame_conf = max_ng_conf if frame_status == "NG" else max_ok_conf
            self._record_detection_if_confirmed(frame_status, frame_conf, now)
        else:
            self._reset_to_standby_if_expired(now)

        self._update_performance_metrics(t_start)
        return annotated_frame

    def get_stats(self):
        with self.lock:
            return {
                "total_inspected": self.stats["total_inspected"],
                "total_ok": self.stats["total_ok"],
                "total_ng": self.stats["total_ng"],
                "current_status": self.stats["current_status"],
                "last_defect": self.stats["last_defect"],
                "history": list(self.stats["history"]),
                "fps": round(self.fps, 1),
                "latency_ms": round(self.latency_ms, 1),
                "two_stage": self.two_stage,
                "conf_thresh": self.conf_thresh,
                "stainless_mode": self.stainless_mode,
            }

    def reset_stats(self) -> bool:
        with self.lock:
            self.stats["total_inspected"] = 0
            self.stats["total_ok"] = 0
            self.stats["total_ng"] = 0
            self.stats["current_status"] = "STANDBY"
            self.stats["last_defect"] = "None"
            self.stats["history"] = []
            self.is_current_counted = False
            self.last_recorded_status = None
            self.ok_streak = 0
            self.ng_streak = 0
        return True

    def export_csv_string(self) -> str:
        with self.lock:
            history_data = list(self.stats["history"])

        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["No", "Waktu (Timestamp)", "Status (OK/NG)", "Confidence Score"])

        for item in history_data:
            writer.writerow(
                [
                    item.get("id", ""),
                    item.get("timestamp", ""),
                    item.get("status", ""),
                    item.get("confidence", ""),
                ]
            )

        return output.getvalue()
