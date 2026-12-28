"""
Modul Penangkapan Video OpenCV & Pengelola Kamera Manual (core/camera.py)
Proyek: Sistem Inspeksi QC Sendok Otomatis (PBLIF3-MD02) - YOLO26
Pengembang: Muhammad Farhan (Backend & AI) & M. Khairil Candra (Frontend & Testing)

Fitur:
- Penangkapan frame video thread-safe dan non-blocking untuk performa MJPEG optimal
- Pemilihan kamera manual: Kamera Laptop (0) dan IP Webcam HP (HTTP / MJPEG Stream)
- Cek ketersediaan koneksi cepat (socket pre-check) untuk mencegah hang pada stream jaringan
- Normalisasi otomatis URL IP Webcam (misal: 192.168.1.5:8080 -> http://192.168.1.5:8080/video)
- Penyimpanan persisten URL IP Webcam di camera_config.json
- Fallback frame grafis kamera standar profesional (ikon kamera modern + instruksi aktivasi)
- Auto-reconnect periodik saat IP Webcam HP terputus atau baru diaktifkan
"""

import json
import os
import socket
import threading
import time
from urllib.parse import urlparse

# Konfigurasi low-latency OpenCV FFmpeg untuk menghilangkan buffer delay pada IP Webcam stream
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "fflags;nobuffer|flags;low_delay"

import cv2
import numpy as np

CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "camera_config.json",
)
DEFAULT_IP_URL = "http://192.168.1.100:8080/video"
STREAM_PROTOCOLS = ("http://", "https://", "rtsp://")

DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 30
SOCKET_TIMEOUT_SEC = 1.2
RECONNECT_INTERVAL_SEC = 2.0
MAX_INIT_READ_ATTEMPTS = 6


def _is_stream_url(value) -> bool:
    """Mengecek apakah nilai berupa URL stream jaringan yang didukung."""
    return isinstance(value, str) and value.startswith(STREAM_PROTOCOLS)


def _safe_release(cap) -> None:
    """Melepaskan instance VideoCapture dengan aman tanpa melempar exception."""
    if cap is None:
        return
    try:
        cap.release()
    except Exception:
        pass


def normalize_ip_url(url: str) -> str:
    """
    Menormalkan input URL atau IP dari pengguna agar valid untuk stream OpenCV.
    Contoh:
    - '192.168.1.5:8080' -> 'http://192.168.1.5:8080/video'
    - 'http://192.168.1.5:8080' -> 'http://192.168.1.5:8080/video'
    - 'http://192.168.1.5:8080/video' -> 'http://192.168.1.5:8080/video'
    """
    if not url:
        return DEFAULT_IP_URL

    cleaned = str(url).strip()
    if not _is_stream_url(cleaned):
        cleaned = "http://" + cleaned

    parsed = urlparse(cleaned)
    if not parsed.path or parsed.path == "/":
        cleaned = f"{cleaned.rstrip('/')}/video"
    return cleaned


def load_saved_ip_url() -> str:
    """Memuat URL IP Webcam yang tersimpan di camera_config.json jika ada."""
    try:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r", encoding="utf-8") as file:
                data = json.load(file)
                return normalize_ip_url(data.get("ip_webcam_url", DEFAULT_IP_URL))
    except Exception as exc:
        print(f"[Camera] Gagal membaca camera_config.json: {exc}")
    return DEFAULT_IP_URL


def save_ip_url(url: str) -> None:
    """Menyimpan URL IP Webcam ke camera_config.json secara persisten."""
    try:
        normalized = normalize_ip_url(url)
        with open(CONFIG_PATH, "w", encoding="utf-8") as file:
            json.dump({"ip_webcam_url": normalized}, file, indent=2)
    except Exception as exc:
        print(f"[Camera] Gagal menyimpan camera_config.json: {exc}")


def is_ip_reachable(url: str, timeout: float = SOCKET_TIMEOUT_SEC) -> bool:
    """
    Cek cepat apakah host dan port URL dapat dijangkau sebelum inisialisasi VideoCapture
    agar terhindar dari hang thread hingga 30 detik jika server belum jalan.
    """
    try:
        parsed = urlparse(url)
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if not host:
            return False
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


class CameraManager:
    """
    Kelas pengelola kamera untuk menangkap video real-time
    berdasarkan pilihan manual pengguna (Kamera Laptop atau IP Webcam HP).
    """

    def __init__(self, default_source=0):
        self.lock = threading.Lock()
        self.current_source = default_source
        self.ip_webcam_url = load_saved_ip_url()
        self.cap = None
        self.is_connected = False
        self.status_message = "Memulai kamera..."

        self.current_raw_frame = None
        self.width = DEFAULT_WIDTH
        self.height = DEFAULT_HEIGHT

        self._init_camera(self.current_source)

        self.running = True
        self.capture_thread = threading.Thread(target=self._capture_worker, daemon=True)
        self.capture_thread.start()

    def set_ip_webcam_url(self, ip_url: str) -> None:
        """Memperbarui URL IP Webcam dan menyimpannya secara persisten."""
        if not ip_url:
            return
        normalized = normalize_ip_url(ip_url)
        self.ip_webcam_url = normalized
        save_ip_url(normalized)
        print(f"[Camera] URL IP Webcam disetel ke: {normalized}")

    @staticmethod
    def _normalize_source_id(source_id):
        """Menormalkan representasi ID sumber kamera (0 vs 'ipwebcam')."""
        if source_id in (1, "1"):
            return "ipwebcam"
        if source_id in (0, "0"):
            return 0
        return source_id

    @staticmethod
    def _is_ip_source(source_id) -> bool:
        """Mengecek apakah source_id merupakan sumber IP Webcam."""
        return source_id in ("ipwebcam", 1, "1") or _is_stream_url(source_id)

    def _configure_local_capture(self, cap) -> None:
        """Menerapkan resolusi dan FPS standar pada kamera hardware lokal."""
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, DEFAULT_FPS)

    def _resize_to_standard(self, frame):
        """Menyesuaikan ukuran frame ke resolusi standar (640x480) bila berbeda."""
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            return cv2.resize(frame, (self.width, self.height))
        return frame

    def _open_ip_capture(self, source_id):
        """Membuka stream jaringan IP Webcam dengan socket pre-check."""
        stream_url = source_id if _is_stream_url(source_id) else self.ip_webcam_url
        if not is_ip_reachable(stream_url, timeout=SOCKET_TIMEOUT_SEC):
            return None

        try:
            cap = cv2.VideoCapture(stream_url)
            if cap.isOpened():
                # Set buffer size ke 1 frame untuk mencegah akumulasi delay/lag
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            _safe_release(cap)
        except Exception:
            pass
        return None

    def _open_local_capture(self, source_id):
        """Membuka kamera hardware lokal dengan fallback backend Windows."""
        try:
            device_index = int(source_id)
        except Exception:
            device_index = 0

        for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            try:
                cap = cv2.VideoCapture(device_index, backend)
                if cap.isOpened():
                    return cap
                _safe_release(cap)
            except Exception:
                pass
        return None

    def _open_capture(self, source_id):
        """Membuka VideoCapture sesuai tipe sumber kamera (IP Webcam vs lokal)."""
        if self._is_ip_source(source_id):
            return self._open_ip_capture(source_id)
        return self._open_local_capture(source_id)

    def _read_initial_frame(self, cap) -> bool:
        """Mencoba membaca beberapa frame awal untuk memastikan sinyal video valid."""
        for _ in range(MAX_INIT_READ_ATTEMPTS):
            ret, test_frame = cap.read()
            if ret and test_frame is not None and not self._is_invalid_or_green(test_frame):
                self.current_raw_frame = self._resize_to_standard(test_frame)
                return True
            time.sleep(0.05)
        return False

    def _init_camera(self, source_id, ip_url=None) -> bool:
        """Membuka perangkat kamera yang dipilih secara manual."""
        if ip_url:
            self.set_ip_webcam_url(ip_url)

        source_id = self._normalize_source_id(source_id)
        is_ip_cam = self._is_ip_source(source_id)
        cam_name = "IP Webcam (HP)" if is_ip_cam else "Kamera Laptop"

        with self.lock:
            old_cap = self.cap
            try:
                new_cap = self._open_capture(source_id)
                if new_cap is None or not new_cap.isOpened():
                    _safe_release(old_cap)
                    self.cap = None
                    self.is_connected = False
                    self.current_source = source_id
                    if is_ip_cam:
                        self.status_message = (
                            f"Tidak dapat terhubung ke IP Webcam ({self.ip_webcam_url}). "
                            "Pastikan 'Start server' aktif di aplikasi IP Webcam HP."
                        )
                    else:
                        self.status_message = f"Perangkat {cam_name} belum terdeteksi di Windows."
                    return False

                if not is_ip_cam:
                    self._configure_local_capture(new_cap)

                if old_cap is not None and old_cap is not new_cap:
                    _safe_release(old_cap)

                self.cap = new_cap
                self.current_source = source_id

                if self._read_initial_frame(self.cap):
                    self.is_connected = True
                    self.status_message = f"{cam_name} aktif dan terhubung"
                else:
                    self.is_connected = False
                    self.status_message = (
                        f"Terhubung ke {self.ip_webcam_url}, menunggu sinyal video..."
                        if is_ip_cam
                        else f"{cam_name} aktif (Menunggu sinyal video)"
                    )
                return True

            except Exception as exc:
                self.is_connected = False
                self.status_message = f"Kesalahan koneksi kamera: {exc}"
                return False

    def _is_invalid_or_green(self, frame) -> bool:
        """Mendeteksi apakah frame kosong, rusak, atau memiliki sinyal uji kosong."""
        if frame is None or frame.size == 0:
            return True
        try:
            b_mean = float(np.mean(frame[:, :, 0]))
            g_mean = float(np.mean(frame[:, :, 1]))
            r_mean = float(np.mean(frame[:, :, 2]))
            mean_all = float(np.mean(frame))

            # 1. Layar hijau khas test signal driver virtual / uninitialized frame
            if g_mean > 65 and b_mean < 45 and r_mean < 45:
                return True
            if g_mean > 80 and g_mean > (b_mean + r_mean) * 1.8:
                return True

            # 2. Layar hitam kosong total
            return mean_all < 1.0
        except Exception:
            return False

    @staticmethod
    def _draw_camera_icon(img, cx: int, cy: int) -> None:
        """Menggambar ilustrasi ikon kamera modern pada frame standby."""
        bw, bh = 140, 90
        bx1, by1 = cx - bw // 2, cy - bh // 2 + 10
        bx2, by2 = cx + bw // 2, cy + bh // 2 + 10

        # Bodi kamera
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (71, 55, 41), -1)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (100, 80, 60), 2)

        # Viewfinder / top notch
        tw, th = 44, 16
        tx1, ty1 = cx - tw // 2 - 20, by1 - th
        tx2, ty2 = cx + tw // 2 - 20, by1
        cv2.rectangle(img, (tx1, ty1), (tx2, ty2), (71, 55, 41), -1)
        cv2.rectangle(img, (tx1, ty1), (tx2, ty2), (100, 80, 60), 2)

        # Flash indicator dot
        cv2.circle(img, (cx + 42, by1 + 22), 6, (148, 163, 184), -1)

        # Lensa kamera (concentric circles) & pantulan cahaya
        cv2.circle(img, (cx, cy + 10), 34, (51, 39, 29), -1)
        cv2.circle(img, (cx, cy + 10), 34, (148, 163, 184), 2)
        cv2.circle(img, (cx, cy + 10), 22, (30, 22, 16), -1)
        cv2.circle(img, (cx, cy + 10), 12, (51, 65, 85), -1)
        cv2.circle(img, (cx - 7, cy + 3), 4, (200, 210, 220), -1)

    @staticmethod
    def _put_centered_text(img, text: str, cx: int, y: int, scale: float, color, thickness: int) -> None:
        """Menempatkan teks rata tengah secara horizontal pada koordinat Y tertentu."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, _), _ = cv2.getTextSize(text, font, scale, thickness)
        cv2.putText(img, text, (cx - text_w // 2, y), font, scale, color, thickness, cv2.LINE_AA)

    def _generate_fallback_frame(self, message=None, sub_message=None):
        """
        Membuat antarmuka visual standar kamera standby dengan grafis kamera modern
        dan petunjuk aktivasi yang jelas.
        """
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Background dark slate #0b0f19 (BGR: 25, 15, 11)
        img[:] = (25, 15, 11)

        cx, cy = self.width // 2, self.height // 2 - 35
        self._draw_camera_icon(img, cx, cy)
        self._put_centered_text(img, "KAMERA STANDBY", cx, cy + 90, 0.65, (226, 232, 240), 2)

        if self._is_ip_source(self.current_source):
            line1 = message or "IP Webcam HP: Belum Terhubung"
            line2 = sub_message or f"URL: {self.ip_webcam_url}"
            line3 = "Di HP: Buka app IP Webcam -> Tap 'Start server'"
        else:
            line1 = message or "Menghubungkan ke Kamera Laptop..."
            line2 = sub_message or "Pastikan kamera laptop tidak digunakan aplikasi lain"
            line3 = ""

        self._put_centered_text(img, line1, cx, cy + 118, 0.42, (148, 163, 184), 1)
        self._put_centered_text(img, line2, cx, cy + 140, 0.38, (56, 189, 248), 1)
        if line3:
            self._put_centered_text(img, line3, cx, cy + 160, 0.35, (148, 163, 184), 1)

        return img

    def _read_single_frame(self, is_ip_cam: bool):
        """Membaca satu frame dari VideoCapture aktif (membuang buffer lama pada IP stream)."""
        if is_ip_cam:
            if not self.cap.grab():
                return False, None
            return self.cap.retrieve()
        return self.cap.read()

    def _attempt_reconnect(self, is_ip_cam: bool) -> None:
        """Melepaskan capture lama (jika ada) dan mencoba membuka ulang sumber kamera aktif."""
        with self.lock:
            _safe_release(self.cap)
            self.cap = self._open_capture(self.current_source)
            if self.cap is not None and self.cap.isOpened() and not is_ip_cam:
                self._configure_local_capture(self.cap)

    def _capture_worker(self) -> None:
        """
        Worker thread untuk membaca frame terbaru dari kamera secara kontinu.
        Dilengkapi auto-reconnect periodik saat IP Webcam terputus atau baru diaktifkan.
        """
        consecutive_failures = 0
        last_reconnect_time = 0.0

        while self.running:
            is_ip_cam = self._is_ip_source(self.current_source)

            if self.cap is None or not self.cap.isOpened():
                with self.lock:
                    self.is_connected = False
                now = time.time()
                if now - last_reconnect_time > RECONNECT_INTERVAL_SEC:
                    last_reconnect_time = now
                    self._attempt_reconnect(is_ip_cam)
                time.sleep(0.08)
                continue

            try:
                ret, frame = self._read_single_frame(is_ip_cam)
                if ret and frame is not None and not self._is_invalid_or_green(frame):
                    standardized_frame = self._resize_to_standard(frame)
                    cam_name = "IP Webcam (HP)" if is_ip_cam else "Kamera Laptop"
                    with self.lock:
                        self.current_raw_frame = standardized_frame
                        self.is_connected = True
                        self.status_message = f"{cam_name} aktif dan terhubung"
                    consecutive_failures = 0
                    continue

                consecutive_failures += 1
                if consecutive_failures > 15:  # ~0.5 detik tanpa frame valid
                    with self.lock:
                        self.is_connected = False
                        self.status_message = (
                            f"IP Webcam terputus. Mencoba reconnect ke {self.ip_webcam_url}..."
                            if is_ip_cam
                            else "Menunggu sinyal video..."
                        )

                now = time.time()
                if consecutive_failures > 25 and (now - last_reconnect_time > RECONNECT_INTERVAL_SEC):
                    last_reconnect_time = now
                    self._attempt_reconnect(is_ip_cam)

                time.sleep(0.02)
            except Exception:
                consecutive_failures += 1
                time.sleep(0.03)

    def switch_camera(self, source_id, ip_url=None):
        """
        Beralih ke sumber kamera yang dipilih secara manual oleh pengguna.
        Mengembalikan tuple (status_sukses: bool, pesan: str).
        """
        if ip_url:
            self.set_ip_webcam_url(ip_url)

        if _is_stream_url(source_id):
            self.set_ip_webcam_url(source_id)
            source_id = "ipwebcam"
        else:
            source_id = self._normalize_source_id(source_id)

        is_ip_cam = self._is_ip_source(source_id)
        cam_name = "IP Webcam (HP)" if is_ip_cam else "Kamera Laptop"

        if source_id == self.current_source and self.is_connected and not ip_url:
            return True, f"{cam_name} sudah aktif."

        if self._init_camera(source_id):
            return True, f"Beralih ke {cam_name}."

        if is_ip_cam:
            return (
                False,
                f"Tidak dapat terhubung ke IP Webcam ({self.ip_webcam_url}). "
                "Pastikan HP & Laptop dalam 1 Wi-Fi dan 'Start server' sudah aktif di aplikasi IP Webcam HP.",
            )
        return False, f"Tidak dapat membuka {cam_name}. Pastikan kamera laptop tidak digunakan aplikasi lain."

    def get_raw_frame(self):
        """
        Mengambil frame raw BGR terbaru.
        Jika kamera offline atau memancarkan frame kosong, kembalikan fallback frame standar.
        """
        with self.lock:
            frame = (
                self.current_raw_frame.copy()
                if (self.is_connected and self.current_raw_frame is not None)
                else None
            )

        if self._is_invalid_or_green(frame):
            return self._generate_fallback_frame()
        return frame

    def get_available_cameras(self):
        """Mendeteksi dan mengembalikan daftar sumber kamera yang tersedia di sistem."""
        return [
            {"id": 0, "name": "Kamera Laptop (Default)"},
            {"id": "ipwebcam", "name": "IP Webcam (Kamera HP)"},
        ]

    def get_cameras_info(self):
        """Mengembalikan dictionary status kamera untuk REST API /api/cameras."""
        return {
            "status": "success",
            "current_source": self.current_source,
            "cameras": self.get_available_cameras(),
            "ip_webcam_url": self.ip_webcam_url,
            "is_connected": self.is_connected,
            "status_message": self.status_message,
        }

    def get_camera_status(self):
        """Mengembalikan status kamera periodik untuk polling frontend /api/camera_status."""
        return {
            "is_connected": self.is_connected,
            "status_message": self.status_message,
            "current_source": self.current_source,
            "ip_webcam_url": self.ip_webcam_url,
        }

    def release(self) -> None:
        """Menghentikan thread dan melepaskan resource kamera."""
        self.running = False
        with self.lock:
            _safe_release(self.cap)
            self.cap = None
