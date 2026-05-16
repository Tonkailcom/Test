import time
import json
import threading
import queue
from dataclasses import dataclass

import numpy as np
import cv2
import mss
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from PIL import Image, ImageTk
import keyboard


# =========================================================
#  Queues / Shared state
# =========================================================
log_queue = queue.Queue(maxsize=2000)

cfg_lock = threading.Lock()
cfg = {
    # ROI
    "roi_left": 1500,
    "roi_top": 270,
    "roi_width": 30,
    "roi_height": 350,

    # PID / logic
    "kp": 4.6,
    "ki": 0.0,
    "kd": 2.5,
    "threshold": 12.0,
    "hysteresis": 0.35,
    "cooldown_ms": 50.0,

    # smoothing / visual
    "alpha_box": 0.60,
    "alpha_fish": 0.25,
    "red_offset": 20,

    # Start/Stop
    "running": False,

    # Auto Key (C hold)
    "auto_key": True,
    "key_name": "c",
}

frame_lock = threading.Lock()
latest_frame_bgr = None


def qput(msg: str):
    try:
        log_queue.put_nowait(msg)
    except queue.Full:
        try:
            for _ in range(50):
                log_queue.get_nowait()
        except Exception:
            pass
        try:
            log_queue.put_nowait(msg)
        except Exception:
            pass


# =========================================================
#  PID
# =========================================================
@dataclass
class PID:
    kp: float
    ki: float
    kd: float
    integral: float = 0.0
    prev_error: float = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0

    def update(self, error, dt):
        if dt <= 0:
            return 0.0
        self.integral += error * dt
        d = (error - self.prev_error) / dt
        self.prev_error = error
        return self.kp * error + self.ki * self.integral + self.kd * d


class PressDecision:
    def __init__(self, kp=3.0, ki=0.0, kd=1.2, threshold=12.0,
                 hysteresis=0.35, cooldown_ms=50, dt_min=1/240, dt_max=1/15):
        self.pid = PID(kp=kp, ki=ki, kd=kd)
        self.threshold = float(threshold)
        self.hys = float(hysteresis)
        self.cooldown = float(cooldown_ms) / 1000.0
        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)

        self.hold = False
        self._t_since_toggle = 999.0

    def set_params(self, kp, ki, kd, threshold, hysteresis, cooldown_ms):
        self.pid.kp = float(kp)
        self.pid.ki = float(ki)
        self.pid.kd = float(kd)
        self.threshold = float(threshold)
        self.hys = float(hysteresis)
        self.cooldown = float(cooldown_ms) / 1000.0

    def reset(self):
        self.pid.reset()
        self.hold = False
        self._t_since_toggle = 999.0

    def step(self, fish_y, box_y, dt):
        if dt <= 0:
            self.hold = False
            return self.hold

        dt = max(self.dt_min, min(self.dt_max, dt))
        self._t_since_toggle += dt

        if fish_y is None or box_y is None:
            self.hold = False
            return self.hold

        error = float(fish_y - box_y)
        u = self.pid.update(error, dt)

        th_on = -self.threshold
        th_off = +self.threshold * (1.0 - self.hys)

        if self._t_since_toggle >= self.cooldown:
            if (not self.hold) and (u < th_on):
                self.hold = True
                self._t_since_toggle = 0.0
            elif self.hold and (u > th_off):
                self.hold = False
                self._t_since_toggle = 0.0

        return self.hold


# =========================================================
#  CV detection
# =========================================================
def pick_best_blob_center(mask, min_area=8, max_area=350):
    if mask is None or mask.size == 0:
        return None

    H, W = mask.shape[:2]
    center_x = W // 2

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    best_y = None
    best_score = 1e18
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area or area > max_area:
            continue

        cx, cy = centroids[i]
        dist = abs(cx - center_x)
        score = dist + area * 0.2

        if score < best_score:
            best_score = score
            best_y = int(cy)

    return best_y


def find_orange_edges(orange_mask, min_row_pixels=3, gap_fill=2):
    if orange_mask is None or orange_mask.size == 0:
        return None, None

    row_count = np.count_nonzero(orange_mask, axis=1)
    rows = (row_count >= int(min_row_pixels)).astype(np.uint8)

    if gap_fill and gap_fill > 0:
        k = np.ones((gap_fill * 2 + 1, 1), np.uint8)
        rows = cv2.morphologyEx(rows.reshape(-1, 1), cv2.MORPH_CLOSE, k, iterations=1).ravel()

    idx = np.where(rows > 0)[0]
    if idx.size == 0:
        return None, None

    y_top = int(idx[0])
    y_bottom = int(idx[-1])

    if y_bottom - y_top < 4:
        return None, None

    return y_top, y_bottom


def detect_positions(frame_bgr, red_offset=12):
    if frame_bgr is None or frame_bgr.size == 0:
        return None, None, None

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # green eye
    eye_mask = cv2.inRange(hsv, (35, 80, 80), (85, 255, 255))
    k3 = np.ones((3, 3), np.uint8)
    eye_mask = cv2.morphologyEx(eye_mask, cv2.MORPH_OPEN, k3, iterations=1)
    eye_mask = cv2.morphologyEx(eye_mask, cv2.MORPH_CLOSE, k3, iterations=2)

    fish_y = pick_best_blob_center(eye_mask, min_area=8, max_area=350)

    # orange bar
    orange_mask = cv2.inRange(hsv, (5, 120, 120), (25, 255, 255))
    orange_mask = cv2.bitwise_and(orange_mask, cv2.bitwise_not(eye_mask))

    kv = np.ones((9, 1), np.uint8)
    orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_OPEN, k3, iterations=1)
    orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_CLOSE, kv, iterations=2)

    y_top, y_bottom = find_orange_edges(orange_mask, min_row_pixels=3, gap_fill=2)

    box_y = None
    if y_top is not None and y_bottom is not None:
        box_y = (y_top + y_bottom) // 2

    vis = frame_bgr.copy()

    if box_y is not None:
        cv2.circle(vis, (vis.shape[1] // 2, box_y), 5, (0, 255, 0), -1)

    if fish_y is not None:
        draw_y = max(0, fish_y - int(red_offset))
        cv2.circle(vis, (vis.shape[1] // 2, draw_y), 5, (0, 0, 255), -1)

    if y_top is not None:
        cv2.line(vis, (0, y_top), (vis.shape[1] - 1, y_top), (0, 165, 255), 2)
    if y_bottom is not None:
        cv2.line(vis, (0, y_bottom), (vis.shape[1] - 1, y_bottom), (0, 165, 255), 2)

    return fish_y, box_y, vis


# =========================================================
#  Helpers
# =========================================================
def clamp_roi(left, top, w, h, screen_w, screen_h):
    w = max(5, int(w))
    h = max(20, int(h))
    left = int(max(0, min(int(left), screen_w - 1)))
    top = int(max(0, min(int(top), screen_h - 1)))

    if left + w > screen_w:
        left = max(0, screen_w - w)
    if top + h > screen_h:
        top = max(0, screen_h - h)

    return left, top, w, h


# =========================================================
#  Capture worker (background thread)
# =========================================================
def capture_worker():
    global latest_frame_bgr

    controller = PressDecision()
    last_box_y = None
    last_fish_y = None
    key_is_down = False

    with mss.mss() as sct:
        mon = sct.monitors[1]
        screen_w = int(mon["width"])
        screen_h = int(mon["height"])

        last_t = time.perf_counter()

        while True:
            with cfg_lock:
                running = bool(cfg["running"])

                roi_left = cfg["roi_left"]
                roi_top = cfg["roi_top"]
                roi_w = cfg["roi_width"]
                roi_h = cfg["roi_height"]

                kp = cfg["kp"]
                ki = cfg["ki"]
                kd = cfg["kd"]
                thr = cfg["threshold"]
                hys = cfg["hysteresis"]
                cd_ms = cfg["cooldown_ms"]

                alpha_box = cfg["alpha_box"]
                alpha_fish = cfg["alpha_fish"]
                red_offset = cfg["red_offset"]

                auto_key = bool(cfg["auto_key"])
                key_name = str(cfg["key_name"])

            if not running:
                controller.reset()
                last_box_y = None
                last_fish_y = None

                if key_is_down:
                    try:
                        keyboard.release(key_name)
                    except Exception:
                        pass
                    key_is_down = False

                idle = np.zeros((420, 180, 3), dtype=np.uint8)
                cv2.putText(idle, "Stopped", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (255, 255, 255), 2, cv2.LINE_AA)
                with frame_lock:
                    latest_frame_bgr = idle
                time.sleep(0.03)
                continue

            now = time.perf_counter()
            dt = now - last_t
            last_t = now

            roi_left, roi_top, roi_w, roi_h = clamp_roi(roi_left, roi_top, roi_w, roi_h, screen_w, screen_h)
            with cfg_lock:
                cfg["roi_left"] = roi_left
                cfg["roi_top"] = roi_top
                cfg["roi_width"] = roi_w
                cfg["roi_height"] = roi_h

            controller.set_params(kp, ki, kd, thr, hys, cd_ms)

            grab_region = {"left": int(roi_left), "top": int(roi_top), "width": int(roi_w), "height": int(roi_h)}
            roi = np.array(sct.grab(grab_region))[:, :, :3]
            roi_bgr = np.ascontiguousarray(roi)

            fish_y, box_y, vis = detect_positions(roi_bgr, red_offset=int(red_offset))

            if box_y is None and last_box_y is not None:
                box_y = last_box_y
            elif box_y is not None and last_box_y is not None:
                box_y = int((1.0 - alpha_box) * last_box_y + alpha_box * box_y)
            last_box_y = box_y

            if fish_y is None and last_fish_y is not None:
                fish_y = last_fish_y
            elif fish_y is not None and last_fish_y is not None:
                fish_y = int((1.0 - alpha_fish) * last_fish_y + alpha_fish * fish_y)
            last_fish_y = fish_y

            press = controller.step(fish_y, box_y, dt)

            # Auto key C hold
            if auto_key:
                try:
                    if press and (not key_is_down):
                        keyboard.press(key_name)
                        key_is_down = True
                        qput(f"KEY DOWN: {key_name}")
                    elif (not press) and key_is_down:
                        keyboard.release(key_name)
                        key_is_down = False
                        qput(f"KEY UP: {key_name}")
                except Exception as e:
                    qput(f"AutoKey ERROR: {e}")
            else:
                if key_is_down:
                    try:
                        keyboard.release(key_name)
                    except Exception:
                        pass
                    key_is_down = False

            msg = f"fish={fish_y}  press_C={press}"
            print(msg, flush=True)
            qput(msg)

            with frame_lock:
                latest_frame_bgr = (vis if vis is not None else roi_bgr).copy()

            time.sleep(0.001)


# =========================================================
#  UI
# =========================================================
def ui_main():
    root = tk.Tk()
    root.title("Fishing CV PID - UI (Mouse ROI)")
    root.geometry("980x760")

    left = ttk.Frame(root)
    left.pack(side="left", fill="y", padx=10, pady=10)

    right = ttk.Frame(root)
    right.pack(side="right", fill="both", expand=True, padx=10, pady=10)

    def add_row(parent, label, default):
        f = ttk.Frame(parent)
        f.pack(fill="x", pady=3)
        ttk.Label(f, text=label, width=14).pack(side="left")
        v = tk.StringVar(value=str(default))
        e = ttk.Entry(f, textvariable=v, width=16)
        e.pack(side="left")
        return v

    # ROI
    ttk.Label(left, text="ROI", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
    v_left = add_row(left, "left", cfg["roi_left"])
    v_top  = add_row(left, "top", cfg["roi_top"])
    v_w    = add_row(left, "width", cfg["roi_width"])
    v_h    = add_row(left, "height", cfg["roi_height"])

    def refresh_roi_entries_from_cfg():
        with cfg_lock:
            v_left.set(str(cfg["roi_left"]))
            v_top.set(str(cfg["roi_top"]))
            v_w.set(str(cfg["roi_width"]))
            v_h.set(str(cfg["roi_height"]))

    def set_roi(left_px, top_px, w_px, h_px):
        with cfg_lock:
            cfg["roi_left"] = int(left_px)
            cfg["roi_top"] = int(top_px)
            cfg["roi_width"] = int(w_px)
            cfg["roi_height"] = int(h_px)
        refresh_roi_entries_from_cfg()
        qput(f"ROI set: left={left_px}, top={top_px}, w={w_px}, h={h_px}")

    def select_roi_with_mouse():
        root.withdraw()
        root.update_idletasks()

        overlay = tk.Toplevel()
        overlay.attributes("-topmost", True)

        sw = overlay.winfo_screenwidth()
        sh = overlay.winfo_screenheight()
        overlay.geometry(f"{sw}x{sh}+0+0")
        overlay.overrideredirect(True)

        overlay.attributes("-alpha", 0.25)
        overlay.configure(bg="black")

        canvas = tk.Canvas(overlay, bg="black", highlightthickness=0, cursor="cross")
        canvas.pack(fill="both", expand=True)

        canvas.create_text(
            sw // 2, 40,
            text="ลากเมาส์ครอบบริเวณที่จะจับ (ปล่อยเมาส์เพื่อยืนยัน) | ESC/คลิกขวา = ยกเลิก",
            fill="white",
            font=("Segoe UI", 14, "bold")
        )

        state = {"x0": None, "y0": None, "rect": None}

        def cancel(event=None):
            try:
                overlay.destroy()
            except Exception:
                pass
            root.deiconify()
            root.lift()
            qput("ROI select: canceled")

        def on_down(e):
            state["x0"], state["y0"] = e.x, e.y
            if state["rect"] is not None:
                canvas.delete(state["rect"])
            state["rect"] = canvas.create_rectangle(e.x, e.y, e.x + 1, e.y + 1, outline="cyan", width=3)

        def on_move(e):
            if state["x0"] is None or state["rect"] is None:
                return
            canvas.coords(state["rect"], state["x0"], state["y0"], e.x, e.y)

        def on_up(e):
            if state["x0"] is None:
                return
            x0, y0 = state["x0"], state["y0"]
            x1, y1 = e.x, e.y

            left_px = int(min(x0, x1))
            top_px = int(min(y0, y1))
            w_px = int(abs(x1 - x0))
            h_px = int(abs(y1 - y0))

            if w_px < 5 or h_px < 20:
                qput("ROI select: too small, canceled")
                cancel()
                return

            set_roi(left_px, top_px, w_px, h_px)

            try:
                overlay.destroy()
            except Exception:
                pass

            root.deiconify()
            root.lift()

        overlay.bind("<Escape>", cancel)
        overlay.bind("<Button-3>", cancel)

        canvas.bind("<Button-1>", on_down)
        canvas.bind("<B1-Motion>", on_move)
        canvas.bind("<ButtonRelease-1>", on_up)

        overlay.focus_force()

    ttk.Button(left, text="Select ROI (Mouse)", command=select_roi_with_mouse).pack(fill="x", pady=(6, 6))

    ttk.Separator(left).pack(fill="x", pady=10)

    # PID / Logic
    ttk.Label(left, text="PID / Logic", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
    v_kp = add_row(left, "Kp", cfg["kp"])
    v_ki = add_row(left, "Ki", cfg["ki"])
    v_kd = add_row(left, "Kd", cfg["kd"])
    v_thr = add_row(left, "threshold", cfg["threshold"])
    v_hys = add_row(left, "hysteresis", cfg["hysteresis"])
    v_cd = add_row(left, "cooldown_ms", cfg["cooldown_ms"])

    ttk.Separator(left).pack(fill="x", pady=10)

    # Smoothing / Visual
    ttk.Label(left, text="Smoothing / Visual", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
    v_ab = add_row(left, "alpha_box", cfg["alpha_box"])
    v_af = add_row(left, "alpha_fish", cfg["alpha_fish"])
    v_ro = add_row(left, "red_offset", cfg["red_offset"])

    ttk.Separator(left).pack(fill="x", pady=10)

    # Auto Key
    ttk.Label(left, text="Auto Key", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
    v_key = add_row(left, "key_name", cfg["key_name"])
    auto_key_var = tk.BooleanVar(value=cfg["auto_key"])
    ttk.Checkbutton(left, text="Enable Auto Key (C hold)", variable=auto_key_var).pack(anchor="w", pady=(4, 2))

    status = tk.StringVar(value="Stopped ⏹")
    ttk.Label(left, textvariable=status, foreground="green").pack(anchor="w", pady=(8, 0))

    def apply_values():
        try:
            with cfg_lock:
                cfg["roi_left"] = int(float(v_left.get()))
                cfg["roi_top"] = int(float(v_top.get()))
                cfg["roi_width"] = int(float(v_w.get()))
                cfg["roi_height"] = int(float(v_h.get()))

                cfg["kp"] = float(v_kp.get())
                cfg["ki"] = float(v_ki.get())
                cfg["kd"] = float(v_kd.get())
                cfg["threshold"] = float(v_thr.get())
                cfg["hysteresis"] = float(v_hys.get())
                cfg["cooldown_ms"] = float(v_cd.get())

                cfg["alpha_box"] = float(v_ab.get())
                cfg["alpha_fish"] = float(v_af.get())
                cfg["red_offset"] = int(float(v_ro.get()))

                cfg["auto_key"] = bool(auto_key_var.get())
                cfg["key_name"] = str(v_key.get()).strip() or "c"

            with cfg_lock:
                running = cfg["running"]
            status.set(("Running ▶" if running else "Stopped ⏹") + " | Applied ✅")
        except Exception as e:
            messagebox.showerror("Invalid value", f"กรอกค่าไม่ถูกต้อง:\n{e}")

    def toggle_run():
        with cfg_lock:
            cfg["running"] = not cfg["running"]
            running = cfg["running"]
        status.set("Running ▶" if running else "Stopped ⏹")
        qput("=== START ===" if running else "=== STOP ===")

    def save_preset():
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if not path:
            return
        with cfg_lock:
            data = dict(cfg)
        data["running"] = False
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        status.set("Saved preset ✅")

    def load_preset():
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not path:
            return
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        with cfg_lock:
            for k in cfg.keys():
                if k in data and k != "running":
                    cfg[k] = data[k]

        refresh_roi_entries_from_cfg()

        with cfg_lock:
            v_kp.set(str(cfg["kp"]))
            v_ki.set(str(cfg["ki"]))
            v_kd.set(str(cfg["kd"]))
            v_thr.set(str(cfg["threshold"]))
            v_hys.set(str(cfg["hysteresis"]))
            v_cd.set(str(cfg["cooldown_ms"]))

            v_ab.set(str(cfg["alpha_box"]))
            v_af.set(str(cfg["alpha_fish"]))
            v_ro.set(str(cfg["red_offset"]))

            auto_key_var.set(bool(cfg["auto_key"]))
            v_key.set(str(cfg["key_name"]))

        status.set("Loaded preset ✅")

    ttk.Button(left, text="Apply", command=apply_values).pack(fill="x", pady=6)
    ttk.Button(left, text="Start / Stop", command=toggle_run).pack(fill="x", pady=6)
    ttk.Button(left, text="Save preset", command=save_preset).pack(fill="x", pady=6)
    ttk.Button(left, text="Load preset", command=load_preset).pack(fill="x", pady=6)

    # Right: Preview
    ttk.Label(right, text="ROI Preview", font=("Segoe UI", 11, "bold")).pack(anchor="w")
    preview_label = ttk.Label(right)
    preview_label.pack(fill="both", expand=True, pady=(6, 10))
    preview_label._imgtk = None

    # Right: Console
    ttk.Label(right, text="Runtime console", font=("Segoe UI", 11, "bold")).pack(anchor="w")
    console = tk.Text(right, height=10, bg="black", fg="lime", font=("Consolas", 9))
    console.pack(fill="x", pady=(6, 0))
    console.insert("end", "=== Ready ===\n")

    def poll_console():
        updated = False
        while True:
            try:
                msg = log_queue.get_nowait()
            except queue.Empty:
                break
            console.insert("end", msg + "\n")
            updated = True
        if updated:
            console.see("end")
        root.after(30, poll_console)

    def update_preview():
        with frame_lock:
            frame = None if latest_frame_bgr is None else latest_frame_bgr.copy()

        if frame is None:
            frame = np.zeros((420, 180, 3), dtype=np.uint8)
            cv2.putText(frame, "Press Start", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2, cv2.LINE_AA)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        target_w = 420
        target_h = 560
        h, w = rgb.shape[:2]
        scale = min(target_w / max(1, w), target_h / max(1, h))
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        im = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=im)
        preview_label.configure(image=imgtk)
        preview_label._imgtk = imgtk

        root.after(33, update_preview)

    def on_close():
        with cfg_lock:
            cfg["running"] = False
            cfg["auto_key"] = False
        try:
            keyboard.release(cfg.get("key_name", "c"))
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    poll_console()
    update_preview()
    root.mainloop()


# =========================================================
#  Entry point
# =========================================================
def main():
    threading.Thread(target=capture_worker, daemon=True).start()
    ui_main()


if __name__ == "__main__":
    main()
