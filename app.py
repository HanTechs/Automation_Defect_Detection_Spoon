"""
Entry Point Server Flask & API Dashboard QC Sendok (app.py)
Proyek: Sistem Inspeksi QC Sendok Otomatis (PBLIF3-MD02)
Pengembang: Muhammad Farhan (Backend & AI) & M. Khairil Candra (Frontend & Testing)
"""

from flask import Flask, render_template

app = Flask(__name__)


@app.route("/")
def index():
    """Menampilkan antarmuka utama Web Dashboard QC (Kiosk Mode)."""
    return render_template("index.html")


if __name__ == "__main__":
    print("[System] Menjalankan Server Flask QC Sendok pada http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
