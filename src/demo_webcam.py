"""Interactive testing tool for WL-BISINDO models (Webcam & Video file).

Supports:
1. Real-time webcam inference
2. Video file testing from testing/ folder (uniform 30-frame sampling)
Auto-detects LSTM, LSTM_Improved (516-dim velocity), Bi-LSTM, and Transformer checkpoints.
"""

import argparse
import math
import re
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

SEQUENCE_LENGTH = 30
BASE_FEATURES = 258
NUM_CLASSES = 32
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

GLOSS_NAMES = [
    "Air", "Belajar", "Cari", "Hari", "Ingat", "Lagi", "Maaf", "Makan",
    "Motor", "Saya", "Terima kasih", "Tuli", "Apa", "Siapa", "Kapan", "Di mana",
    "Mengapa", "Bagaimana", "Merah", "Kuning", "Hijau", "Hitam", "Dengar", "Berangkat",
    "Datang", "Teman", "Keluarga", "Rumah", "Pagi", "Siang", "Sore", "Malam",
]

HOLISTIC_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/holistic_landmarker/"
    "float16/1/holistic_landmarker.task"
)


class SequentialRNNClassifier(nn.Module):
    """Unidirectional LSTM baseline matching 03_train_lstm_baseline.ipynb."""

    def __init__(
        self,
        input_size: int = BASE_FEATURES,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = self.dropout(self.norm(out[:, -1, :]))
        return self.fc(last_hidden)


class LSTMImprovedClassifier(nn.Module):
    """Regularized LSTM with input projection and Mean+Last pooling."""

    def __init__(
        self,
        input_size: int = BASE_FEATURES * 2,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.45,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        out, _ = self.lstm(x)
        feat = torch.cat([out.mean(dim=1), out[:, -1, :]], dim=-1)
        return self.fc(self.dropout(self.norm(feat)))


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM matching results/Bi-LSTM checkpoint structure."""

    def __init__(
        self,
        input_size: int = BASE_FEATURES,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        out_dim = hidden_size * 2
        self.out_norm = nn.LayerNorm(out_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        out, _ = self.bilstm(x)
        out = self.out_norm(out)
        feat = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=-1)
        return self.classifier(feat)


class TransformerClassifier(nn.Module):
    """Transformer Encoder matching results/Transformer checkpoint & config."""

    def __init__(
        self,
        input_size: int = BASE_FEATURES,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        ff_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
        max_len: int = SEQUENCE_LENGTH,
    ) -> None:
        super().__init__()
        pe = torch.zeros(1, max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

        self.projection = nn.Linear(input_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="relu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection(x) + self.pe[:, : x.size(1), :]
        x = self.encoder(x)
        x = self.norm(x.mean(dim=1))
        return self.fc(x)


def load_model_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, int]:
    """Load any supported checkpoint (LSTM, LSTM_Improved, Bi-LSTM, Transformer)."""
    raw_obj = torch.load(ckpt_path, map_location=device)
    state_dict = raw_obj["model_state_dict"] if isinstance(raw_obj, dict) and "model_state_dict" in raw_obj else raw_obj

    if "projection.weight" in state_dict and "encoder.layers.0.self_attn.in_proj_weight" in state_dict:
        d_model, input_size = state_dict["projection.weight"].shape
        ff_dim = state_dict["encoder.layers.0.linear1.weight"].shape[0]
        num_classes = state_dict["fc.weight"].shape[0]
        max_len = state_dict["pe"].shape[1]
        layer_indices = {
            int(m.group(1))
            for k in state_dict
            if (m := re.match(r"encoder\.layers\.(\d+)\.", k))
        }
        num_layers = max(layer_indices) + 1 if layer_indices else 2
        model = TransformerClassifier(
            input_size=input_size,
            d_model=d_model,
            nhead=4,
            num_layers=num_layers,
            ff_dim=ff_dim,
            num_classes=num_classes,
            max_len=max_len,
        ).to(device)
    elif "bilstm.weight_ih_l0" in state_dict:
        w_ih = state_dict["bilstm.weight_ih_l0"]
        hidden_size = w_ih.shape[0] // 4
        input_size = w_ih.shape[1]
        num_classes = state_dict["classifier.4.weight"].shape[0]
        layer_indices = {
            int(m.group(1))
            for k in state_dict
            if (m := re.match(r"bilstm\.weight_ih_l(\d+)$", k))
        }
        num_layers = max(layer_indices) + 1 if layer_indices else 2
        model = BiLSTMClassifier(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=num_classes,
        ).to(device)
    elif "input_proj.0.weight" in state_dict:
        proj_w = state_dict["input_proj.0.weight"]
        input_size = proj_w.shape[1]
        hidden_size = proj_w.shape[0]
        num_classes = state_dict["fc.weight"].shape[0]
        layer_indices = {
            int(m.group(1))
            for k in state_dict
            if (m := re.match(r"lstm\.weight_ih_l(\d+)$", k))
        }
        num_layers = max(layer_indices) + 1 if layer_indices else 2
        model = LSTMImprovedClassifier(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=num_classes,
        ).to(device)
    else:
        bidirectional = any("reverse" in k for k in state_dict)
        w_ih = state_dict["lstm.weight_ih_l0"]
        hidden_size = w_ih.shape[0] // 4
        input_size = w_ih.shape[1]
        num_classes = state_dict["fc.weight"].shape[0]
        layer_indices = {
            int(m.group(1))
            for k in state_dict
            if (m := re.match(r"lstm\.weight_ih_l(\d+)$", k))
        }
        num_layers = max(layer_indices) + 1 if layer_indices else 2
        model = SequentialRNNClassifier(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=num_classes,
            bidirectional=bidirectional,
        ).to(device)

    model.load_state_dict(state_dict)
    model.eval()
    return model, input_size


def discover_available_models() -> list[dict]:
    """Find all (checkpoint, scaler) pairs in results/ and checkpoints/."""
    search_dirs = [
        Path("results/LSTM"),
        Path("results/LSTM_Improved"),
        Path("results/Bi-LSTM"),
        Path("results/Transformer"),
        Path("checkpoints"),
    ]
    found: list[dict] = []
    seen_paths: set[Path] = set()

    for folder in search_dirs:
        if not folder.exists():
            continue
        for pt_path in sorted(folder.glob("*.pt")):
            resolved = pt_path.resolve()
            if resolved in seen_paths:
                continue
            name_lower = pt_path.stem.lower()
            protocol = "split_sd" if "split_sd" in name_lower else ("split_si" if "split_si" in name_lower else "unknown")
            if "transformer" in name_lower or "transformer" in folder.name.lower():
                model_type = "Transformer"
            elif "improved" in name_lower or "improved" in folder.name.lower():
                model_type = "LSTM-Improved"
            elif "bilstm" in name_lower or "bi-lstm" in folder.name.lower():
                model_type = "Bi-LSTM"
            else:
                model_type = "LSTM"

            scaler_candidates = list(folder.glob(f"scaler*{protocol}*.npz"))
            if not scaler_candidates:
                scaler_candidates = list(folder.glob("scaler*.npz"))
            if not scaler_candidates:
                continue

            seen_paths.add(resolved)
            found.append({
                "label": f"{model_type} ({protocol}) — {pt_path}",
                "model_type": model_type,
                "protocol": protocol,
                "checkpoint": pt_path,
                "scaler": scaler_candidates[0],
            })

    return found


def choose_from_menu(title: str, options: list[str]) -> int:
    """Prompt user for a 1-based numbered menu selection and return 0-based index."""
    print(f"\n=== {title} ===")
    for idx, label in enumerate(options, start=1):
        print(f"  [{idx}] {label}")
    while True:
        choice = input(f"\nMasukkan nomor (1-{len(options)}): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return int(choice) - 1
        print("Pilihan tidak valid, coba lagi.")


def ensure_holistic_model(model_path: Path) -> Path:
    """Download MediaPipe holistic_landmarker.task if missing."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if not model_path.exists():
        print(f"Downloading MediaPipe Holistic model to {model_path}...")
        urllib.request.urlretrieve(HOLISTIC_MODEL_URL, str(model_path))
        print("Download complete.")
    return model_path


def landmarks_to_array(landmarks, count: int, features: int) -> tuple[np.ndarray, bool]:
    """Convert MediaPipe landmark list into zero-padded float32 array."""
    output = np.zeros((count, features), dtype=np.float32)
    detected = landmarks is not None and len(landmarks) == count
    if detected:
        for i, lm in enumerate(landmarks):
            output[i, :3] = [lm.x, lm.y, lm.z]
            if features == 4:
                output[i, 3] = lm.visibility if lm.visibility is not None else 0.0
    return output, detected


def normalize_keypoints(
    pose: np.ndarray,
    left_hand: np.ndarray,
    right_hand: np.ndarray,
    pose_ok: bool,
    left_ok: bool,
    right_ok: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize coordinates relative to shoulder midpoint and shoulder width."""
    if not pose_ok:
        return pose, left_hand, right_hand

    left_shoulder = pose[11, :2].copy()
    right_shoulder = pose[12, :2].copy()
    center = (left_shoulder + right_shoulder) / 2.0
    scale = float(np.linalg.norm(left_shoulder - right_shoulder))

    if scale < 1e-6:
        return pose, left_hand, right_hand

    pose[:, :2] = (pose[:, :2] - center) / scale
    pose[:, 2] = pose[:, 2] / scale

    if left_ok:
        left_hand[:, :2] = (left_hand[:, :2] - center) / scale
        left_hand[:, 2] /= scale

    if right_ok:
        right_hand[:, :2] = (right_hand[:, :2] - center) / scale
        right_hand[:, 2] /= scale

    return pose, left_hand, right_hand


def extract_frame_features(detector, frame_bgr: np.ndarray, timestamp_ms: int) -> tuple[np.ndarray, bool, bool]:
    """Extract normalized 258-dim feature vector from a single BGR frame."""
    rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb_frame),
    )
    result = detector.detect_for_video(mp_image, timestamp_ms)

    pose, pose_ok = landmarks_to_array(result.pose_landmarks, 33, 4)
    left_hand, left_ok = landmarks_to_array(result.left_hand_landmarks, 21, 3)
    right_hand, right_ok = landmarks_to_array(result.right_hand_landmarks, 21, 3)

    pose, left_hand, right_hand = normalize_keypoints(
        pose, left_hand, right_hand, pose_ok, left_ok, right_ok
    )

    features = np.concatenate([
        pose.flatten(),
        left_hand.flatten(),
        right_hand.flatten(),
    ]).astype(np.float32)

    return features, left_ok, right_ok


def prepare_model_input(
    seq_258: np.ndarray,
    expected_input_size: int,
    mean_vec: np.ndarray,
    std_vec: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Optionally append velocity features (516-dim) and standardize."""
    if expected_input_size == BASE_FEATURES * 2:
        vel = np.zeros_like(seq_258)
        vel[1:] = seq_258[1:] - seq_258[:-1]
        seq = np.concatenate([seq_258, vel], axis=-1).astype(np.float32)
    else:
        seq = seq_258

    seq_norm = (seq - mean_vec) / std_vec
    return torch.from_numpy(seq_norm).unsqueeze(0).to(device)


def draw_hud(
    frame: np.ndarray,
    model_title: str,
    status_line: str,
    top3: list[tuple[int, float]],
    hint_line: str,
) -> None:
    """Render prediction and detection status overlay on frame."""
    cv2.rectangle(frame, (10, 10), (590, 165), (20, 20, 20), -1)
    cv2.putText(frame, f"Model: {model_title}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (130, 210, 255), 1)
    cv2.putText(frame, status_line, (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)

    if top3:
        best_id, best_prob = top3[0]
        best_word = GLOSS_NAMES[best_id] if 0 <= best_id < len(GLOSS_NAMES) else f"Label {best_id}"
        color = (0, 255, 120) if best_prob >= 0.5 else (0, 200, 255)
        cv2.putText(frame, f"Pred: {best_word} ({best_prob * 100:.1f}%)", (20, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
        top3_text = "Top-3: " + " | ".join(
            f"{GLOSS_NAMES[idx] if 0 <= idx < len(GLOSS_NAMES) else idx} {p * 100:.0f}%"
            for idx, p in top3
        )
        cv2.putText(frame, top3_text, (20, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
    else:
        cv2.putText(frame, "Mengumpulkan 30 frame...", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 200, 255), 2)

    cv2.putText(frame, hint_line, (20, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 160, 160), 1)


def run_webcam_mode(model, expected_input_size, mean_vec, std_vec, device, options, model_title, camera_idx: int) -> None:
    """Run live real-time webcam prediction."""
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Tidak dapat membuka webcam index {camera_idx}.")

    buffer: deque[np.ndarray] = deque(maxlen=SEQUENCE_LENGTH)
    top3: list[tuple[int, float]] = []
    mirror_display = True
    start_time = time.monotonic()

    print(f"Webcam aktif ({model_title}). Tekan 'R' reset, 'M' mirror, 'Q' keluar.")
    with vision.HolisticLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            features, left_ok, right_ok = extract_frame_features(detector, frame, timestamp_ms)
            buffer.append(features)

            if len(buffer) == SEQUENCE_LENGTH:
                x_tensor = prepare_model_input(
                    np.stack(buffer, axis=0), expected_input_size, mean_vec, std_vec, device
                )
                with torch.no_grad():
                    probs = torch.softmax(model(x_tensor), dim=-1).squeeze(0).cpu().numpy()
                top3_idx = np.argsort(probs)[::-1][:3]
                top3 = [(int(i), float(probs[i])) for i in top3_idx]

            display_frame = cv2.flip(frame, 1) if mirror_display else frame.copy()
            status_line = f"Buffer: {len(buffer)}/{SEQUENCE_LENGTH} | L-Hand: {'OK' if left_ok else '--'} | R-Hand: {'OK' if right_ok else '--'}"
            hint_line = f"[R] Reset  [M] Mirror: {'ON' if mirror_display else 'OFF'}  [Q] Keluar"
            draw_hud(display_frame, model_title, status_line, top3, hint_line)
            cv2.imshow("WL-BISINDO Live Demo", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                buffer.clear()
                top3 = []
            if key == ord("m"):
                mirror_display = not mirror_display

    cap.release()
    cv2.destroyAllWindows()


def run_video_file_mode(model, expected_input_size, mean_vec, std_vec, device, options, model_title, testing_dir: Path) -> None:
    """Pick a video from testing/ by number, extract 30 uniform frames, and predict."""
    testing_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(
        f for f in testing_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise FileNotFoundError(
            f"Folder '{testing_dir}/' masih kosong. Masukkan dulu file video (.mp4/.avi/.mov) ke folder testing/."
        )

    idx = choose_from_menu("PILIH VIDEO DI FOLDER TESTING", [v.name for v in videos])
    video_path = videos[idx]
    print(f"\nMemproses video: {video_path.name} ...")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if w > 960:
            frame = cv2.resize(frame, (960, round(h * 960 / w)), interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()

    if len(frames) == 0:
        raise ValueError("Video tidak memiliki frame yang terbaca.")

    selected_indices = np.linspace(0, len(frames) - 1, SEQUENCE_LENGTH).astype(int)
    seq_list = []
    with vision.HolisticLandmarker.create_from_options(options) as detector:
        for i, frame_idx in enumerate(selected_indices):
            ts_ms = int((i * 1000) / fps)
            feat, _, _ = extract_frame_features(detector, frames[frame_idx], ts_ms)
            seq_list.append(feat)

    x_tensor = prepare_model_input(
        np.stack(seq_list, axis=0), expected_input_size, mean_vec, std_vec, device
    )
    with torch.no_grad():
        probs = torch.softmax(model(x_tensor), dim=-1).squeeze(0).cpu().numpy()

    top5_idx = np.argsort(probs)[::-1][:5]
    top3 = [(int(i), float(probs[i])) for i in top5_idx[:3]]

    print("\n=== HASIL PREDIKSI VIDEO ===")
    print(f"File  : {video_path.name} ({len(frames)} frames -> sampled {SEQUENCE_LENGTH})")
    print(f"Model : {model_title}")
    for rank, class_id in enumerate(top5_idx, start=1):
        word = GLOSS_NAMES[class_id] if 0 <= class_id < len(GLOSS_NAMES) else f"Label {class_id}"
        print(f"  #{rank}: {word:<15} ({probs[class_id] * 100:.2f}%)")

    delay_ms = max(int(1000 / fps), 20)
    print("\nMemutar video hasil prediksi... Tekan 'Q' untuk menutup jendela.")
    while True:
        for frame in frames:
            disp = frame.copy()
            draw_hud(disp, model_title, f"File: {video_path.name} ({len(frames)} frames)", top3, "[Q] Tutup Video")
            cv2.imshow("WL-BISINDO Video Test", disp)
            if cv2.waitKey(delay_ms) & 0xFF in (ord("q"), 27):
                cv2.destroyAllWindows()
                return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live webcam & video tester for WL-BISINDO models.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional explicit .pt path.")
    parser.add_argument("--scaler", type=Path, default=None, help="Optional explicit .npz scaler path.")
    parser.add_argument(
        "--holistic-task",
        type=Path,
        default=Path("checkpoints/holistic_landmarker.task"),
        help="Path to MediaPipe holistic_landmarker.task.",
    )
    parser.add_argument("--testing-dir", type=Path, default=Path("testing"), help="Folder containing test videos.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint is not None and args.scaler is not None:
        ckpt_path, scaler_path, model_title = args.checkpoint, args.scaler, args.checkpoint.stem
    else:
        available = discover_available_models()
        if not available:
            raise FileNotFoundError("Tidak ditemukan pasangan (.pt + scaler*.npz) di results/ atau checkpoints/.")
        sel_idx = choose_from_menu("PILIH MODEL YANG MAU DICOBA", [m["label"] for m in available])
        selected = available[sel_idx]
        ckpt_path, scaler_path = selected["checkpoint"], selected["scaler"]
        model_title = f"{selected['model_type']} ({selected['protocol']})"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, expected_input_size = load_model_checkpoint(ckpt_path, device)

    scaler = np.load(scaler_path)
    mean_vec = scaler["mean"].astype(np.float32)
    std_vec = scaler["std"].astype(np.float32)

    holistic_path = ensure_holistic_model(args.holistic_task)
    options = vision.HolisticLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(holistic_path)),
        running_mode=vision.RunningMode.VIDEO,
    )

    mode_idx = choose_from_menu(
        "PILIH MODE PENGUJIAN",
        [
            "Real-time Webcam (Kamera Langsung)",
            f"Uji File Video dari Folder '{args.testing_dir}/'",
        ],
    )

    if mode_idx == 0:
        run_webcam_mode(model, expected_input_size, mean_vec, std_vec, device, options, model_title, args.camera)
    else:
        run_video_file_mode(model, expected_input_size, mean_vec, std_vec, device, options, model_title, args.testing_dir)


if __name__ == "__main__":
    main()
