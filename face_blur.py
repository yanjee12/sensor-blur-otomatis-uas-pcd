import argparse
import contextlib
import os
import sys
import cv2


@contextlib.contextmanager
def suppress_stderr():
    """Menyembunyikan log stderr C++/FFmpeg sementara (mis. OpenH264)."""
    devnull = open(os.devnull, "w")
    old_stderr = sys.stderr
    try:
        sys.stderr = devnull
        yield
    finally:
        sys.stderr = old_stderr
        devnull.close()


def clamp_roi(frame, x, y, w, h):
    """Membatasi koordinat ROI agar tetap berada di dalam ukuran frame."""
    frame_h, frame_w = frame.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_w, x + w)
    y2 = min(frame_h, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def apply_gaussian_blur(frame, x, y, w, h, kernel_size=99, sigma=35):
    """Menerapkan Gaussian Blur pada area wajah."""
    bounds = clamp_roi(frame, x, y, w, h)
    if bounds is None:
        return frame
    x1, y1, x2, y2 = bounds

    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    roi = frame[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), sigma)
    return frame


def apply_pixelate(frame, x, y, w, h, blocks=12):
    """Menerapkan efek mozaik kotak-kotak pada area wajah."""
    bounds = clamp_roi(frame, x, y, w, h)
    if bounds is None:
        return frame
    x1, y1, x2, y2 = bounds

    roi = frame[y1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]

    grid_w = max(1, min(blocks, roi_w))
    grid_h = max(1, min(blocks, roi_h))

    small = cv2.resize(roi, (grid_w, grid_h), interpolation=cv2.INTER_LINEAR)
    mosaic = cv2.resize(small, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
    frame[y1:y2, x1:x2] = mosaic
    return frame


def create_writer(output_path, width, height, fps, quiet_codec_log=True):
    """Membuat VideoWriter MP4 dengan urutan codec yang rapi."""
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    safe_fps = fps if fps and 5.0 <= fps <= 60.0 else 20.0

    # Prioritaskan avc1/mp4v agar tidak selalu memicu log libopenh264
    codecs = ("avc1", "mp4v", "XVID")
    ctx = suppress_stderr() if quiet_codec_log else contextlib.nullcontext()

    with ctx:
        for codec in codecs:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(output_path, fourcc, safe_fps, (width, height))
            if writer.isOpened():
                print(f"Menggunakan codec: {codec} @ {safe_fps:.1f} FPS")
                return writer

    raise RuntimeError(f"Gagal membuat file video output: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Auto Face Blur (Gaussian & Mosaic)")
    parser.add_argument("--source", default="0", help="Indeks kamera (mis. 0) atau path file video")
    parser.add_argument("--output", default="output_face_blur.mp4", help="Path file MP4 hasil")
    parser.add_argument("--no-record", action="store_true", help="Nonaktifkan perekaman otomatis saat mulai")
    parser.add_argument("--mode", choices=["gaussian", "pixelate"], default="gaussian", help="Mode sensor awal")
    parser.add_argument("--blocks", type=int, default=12, help="Jumlah kotak mozaik per sisi wajah")
    parser.add_argument("--no-mirror", action="store_true", help="Matikan efek mirror horizontal kamera")
    parser.add_argument("--show-codec-log", action="store_true", help="Tampilkan log detail saat uji codec")
    return parser.parse_args()


def main():
    args = parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    local_xml = os.path.join(script_dir, "haarcascade_frontalface_default.xml")
    builtin_xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    cascade_path = local_xml if os.path.isfile(local_xml) else builtin_xml

    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError(f"Gagal memuat haarcascade_frontalface_default.xml dari: {cascade_path}")

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Sumber video tidak dapat dibuka: {args.source}")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS)

    writer = create_writer(
        args.output,
        frame_w,
        frame_h,
        fps,
        quiet_codec_log=not args.show_codec_log,
    )
    recording = not args.no_record
    blur_enabled = True
    mirror_enabled = not args.no_mirror
    mode = args.mode
    written_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame.shape[1] != frame_w or frame.shape[0] != frame_h:
                frame = cv2.resize(frame, (frame_w, frame_h))

            if mirror_enabled:
                frame = cv2.flip(frame, 1)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=(60, 60),
            )

            for (x, y, w, h) in faces:
                if blur_enabled:
                    if mode == "pixelate":
                        frame = apply_pixelate(frame, x, y, w, h, blocks=args.blocks)
                    else:
                        frame = apply_gaussian_blur(frame, x, y, w, h, kernel_size=99, sigma=35)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if recording:
                writer.write(frame)
                written_frames += 1

            blur_label = f"ON ({mode})" if blur_enabled else "OFF"
            rec_label = "REC" if recording else "PAUSED"
            mir_label = "ON" if mirror_enabled else "OFF"
            hud = f"Wajah: {len(faces)} | Blur: {blur_label} | Mirror: {mir_label} | {rec_label}"

            cv2.putText(frame, hud, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(
                frame,
                "[B] Blur  [M] Mode  [I] Mirror  [R] Rekam  [Q] Keluar",
                (12, frame_h - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
            )

            cv2.imshow("Auto Face Blur - Haar Cascade", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("b"), ord("B")):
                blur_enabled = not blur_enabled
            elif key in (ord("m"), ord("M")):
                mode = "pixelate" if mode == "gaussian" else "gaussian"
            elif key in (ord("i"), ord("I")):
                mirror_enabled = not mirror_enabled
            elif key in (ord("r"), ord("R")):
                recording = not recording
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        print(f"Selesai ({written_frames} frame). File tersimpan di: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()