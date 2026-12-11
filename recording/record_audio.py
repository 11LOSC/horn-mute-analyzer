
import csv
import queue
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import sounddevice as sd
import soundfile as sf


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLE_RATE = 44100
CHANNELS = 1
DURATION = 1.0
AUDIO_SUBTYPE = "PCM_16"

FRAMES = int(SAMPLE_RATE * DURATION)

CATEGORIES = ["normal", "muted", "stopped"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
AUDIO_DIR = DATA_DIR / "audio"
LABELS_FILE = DATA_DIR / "labels.csv"

result_queue = queue.Queue()


# ============================================================
# FILE MANAGEMENT
# ============================================================

def initialize_storage():
    """Create directories and metadata file if necessary."""

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    if not LABELS_FILE.exists():
        with open(LABELS_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                "id",
                "filename",
                "label",
                "timestamp",
                "sample_rate",
                "channels",
                "duration"
            ])


def get_recordings():
    """Read recording metadata."""

    with open(LABELS_FILE, "r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def get_next_id():
    """Return the next available sequential ID."""

    existing_ids = []

    for file in AUDIO_DIR.glob("*.wav"):
        if file.stem.isdigit():
            existing_ids.append(int(file.stem))

    for recording in get_recordings():
        try:
            existing_ids.append(int(recording["id"]))
        except (ValueError, KeyError):
            pass

    return max(existing_ids, default=0) + 1


def save_metadata(recording_id, filename, category):
    """Append metadata for a new recording."""

    with open(LABELS_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            recording_id,
            filename,
            category,
            datetime.now().isoformat(timespec="seconds"),
            SAMPLE_RATE,
            CHANNELS,
            DURATION
        ])


def remove_metadata(recording_id):
    """Remove metadata for a specific recording."""

    recordings = get_recordings()

    recordings = [
        recording for recording in recordings
        if int(recording["id"]) != recording_id
    ]

    temporary_file = LABELS_FILE.with_suffix(".tmp")

    fieldnames = [
        "id",
        "filename",
        "label",
        "timestamp",
        "sample_rate",
        "channels",
        "duration"
    ]

    with open(temporary_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(recordings)

    temporary_file.replace(LABELS_FILE)


def delete_last_recording():
    """Delete the recording with the highest ID."""

    recordings = get_recordings()

    if not recordings:
        return False

    last_recording = max(
        recordings,
        key=lambda recording: int(recording["id"])
    )

    recording_id = int(last_recording["id"])
    filename = last_recording["filename"]

    audio_file = AUDIO_DIR / filename

    if audio_file.exists():
        audio_file.unlink()

    remove_metadata(recording_id)

    return True


# ============================================================
# AUDIO RECORDING
# ============================================================

def record_audio(category):
    """Record exactly one second of mono audio."""

    recording_id = get_next_id()
    filename = f"{recording_id:06d}.wav"
    filepath = AUDIO_DIR / filename

    try:
        audio = sd.rec(
            FRAMES,
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32"
        )

        sd.wait()

        if not np.isfinite(audio).all():
            raise ValueError("Invalid audio data detected.")

        if np.max(np.abs(audio)) < 1e-5:
            raise ValueError("The recording is silent.")

        sf.write(
            filepath,
            audio,
            SAMPLE_RATE,
            subtype=AUDIO_SUBTYPE
        )

        save_metadata(recording_id, filename, category)

        return True, recording_id, filename

    except Exception as error:

        if filepath.exists():
            filepath.unlink()

        return False, str(error), None


# ============================================================
# AUDIO PLAYBACK
# ============================================================

def play_audio(filename):
    """Play a saved recording."""

    filepath = AUDIO_DIR / filename

    if not filepath.exists():
        raise FileNotFoundError("Recording not found.")

    audio, samplerate = sf.read(filepath)

    sd.play(audio, samplerate)
    sd.wait()


# ============================================================
# GRAPHICAL USER INTERFACE
# ============================================================

class RecordingApp:

    def __init__(self, root):

        self.root = root

        self.root.title("Horn Mute Analyzer - Recording")
        self.root.geometry("460x390")
        self.root.resizable(False, False)

        self.category = tk.StringVar(value=CATEGORIES[0])

        self.is_busy = False
        self.space_pressed = False

        self.last_recording = None

        self.delete_dialog = None
        self.delete_callback = None

        self.build_interface()
        self.update_recording_count()

        self.root.bind_all(
            "<KeyPress-space>",
            self.space_key_pressed
        )

        self.root.bind_all(
            "<KeyRelease-space>",
            self.space_key_released
        )

        self.root.bind_all(
            "<Return>",
            self.enter_pressed
        )

        self.root.bind_all(
            "<Escape>",
            self.escape_pressed
        )

        self.root.after(100, self.check_queue)

        self.check_microphone()

    # --------------------------------------------------------
    # INTERFACE
    # --------------------------------------------------------

    def build_interface(self):

        main = ttk.Frame(self.root, padding=20)
        main.pack(fill="both", expand=True)

        ttk.Label(
            main,
            text="Horn Mute Analyzer",
            font=("Arial", 18, "bold")
        ).pack(pady=(0, 15))

        ttk.Label(
            main,
            text="Select recording category:"
        ).pack()

        self.category_box = ttk.Combobox(
            main,
            textvariable=self.category,
            values=CATEGORIES,
            state="readonly",
            font=("Arial", 12),
            width=18
        )

        self.category_box.pack(pady=8)

        self.record_button = ttk.Button(
            main,
            text="RECORD  [SPACE]",
            command=self.start_recording
        )

        self.record_button.pack(
            fill="x",
            pady=8,
            ipady=8
        )

        self.play_button = ttk.Button(
            main,
            text="Play last recording",
            command=self.play_last_recording
        )

        self.play_button.pack(fill="x", pady=4)

        self.delete_button = ttk.Button(
            main,
            text="Delete last recording  [ENTER]",
            command=self.confirm_delete
        )

        self.delete_button.pack(fill="x", pady=4)

        ttk.Separator(main).pack(fill="x", pady=15)

        self.status_label = ttk.Label(
            main,
            text="Ready",
            font=("Arial", 11, "bold")
        )

        self.status_label.pack(pady=4)

        self.last_label = ttk.Label(
            main,
            text="Last recording: None"
        )

        self.last_label.pack(pady=3)

        self.count_label = ttk.Label(
            main,
            text="Total recordings: 0"
        )

        self.count_label.pack(pady=3)

        ttk.Label(
            main,
            text="Space = Record | Enter = Delete | Esc = Cancel",
            foreground="gray"
        ).pack(pady=(12, 0))

    # --------------------------------------------------------
    # MICROPHONE
    # --------------------------------------------------------

    def check_microphone(self):

        try:
            sd.check_input_settings(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS
            )

            self.status_label.config(text="Microphone ready")

        except Exception as error:

            self.status_label.config(text="Microphone error")

            messagebox.showerror(
                "Microphone error",
                str(error)
            )

    # --------------------------------------------------------
    # RECORDING
    # --------------------------------------------------------

    def start_recording(self):

        if self.is_busy or self.delete_dialog is not None:
            return

        selected_category = self.category.get()

        if selected_category not in CATEGORIES:
            return

        self.is_busy = True

        self.record_button.config(state="disabled")
        self.play_button.config(state="disabled")
        self.delete_button.config(state="disabled")
        self.category_box.config(state="disabled")

        self.status_label.config(text="Recording...")

        thread = threading.Thread(
            target=self.recording_worker,
            args=(selected_category,),
            daemon=True
        )

        thread.start()

    def recording_worker(self, category):

        result = record_audio(category)

        result_queue.put(("recording", result))

    # --------------------------------------------------------
    # PLAYBACK
    # --------------------------------------------------------

    def play_last_recording(self):

        if self.is_busy or self.last_recording is None:
            return

        filename = self.last_recording

        if not (AUDIO_DIR / filename).exists():
            messagebox.showerror(
                "Error",
                "Recording not found."
            )
            return

        self.is_busy = True

        self.status_label.config(text="Playing...")

        self.record_button.config(state="disabled")
        self.play_button.config(state="disabled")
        self.delete_button.config(state="disabled")
        self.category_box.config(state="disabled")

        thread = threading.Thread(
            target=self.playback_worker,
            args=(filename,),
            daemon=True
        )

        thread.start()

    def playback_worker(self, filename):

        try:
            play_audio(filename)
            result_queue.put(("playback", None))

        except Exception as error:
            result_queue.put(("error", str(error)))

    # --------------------------------------------------------
    # DELETE RECORDING
    # --------------------------------------------------------

    def confirm_delete(self):

        if self.is_busy or self.delete_dialog is not None:
            return

        recordings = get_recordings()

        if not recordings:
            self.status_label.config(text="No recordings to delete")
            return

        dialog = tk.Toplevel(self.root)
        self.delete_dialog = dialog

        dialog.title("Confirm deletion")
        dialog.geometry("320x145")
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grab_set()

        ttk.Label(
            dialog,
            text="Delete the last recording?",
            font=("Arial", 11, "bold")
        ).pack(pady=(20, 8))

        ttk.Label(
            dialog,
            text="Press ENTER to confirm or ESC to cancel."
        ).pack(pady=5)

        buttons = ttk.Frame(dialog)
        buttons.pack(pady=12)

        def close_dialog():

            self.delete_callback = None
            self.delete_dialog = None

            dialog.grab_release()
            dialog.destroy()

        def delete():

            close_dialog()

            try:

                success = delete_last_recording()

                if success:

                    self.refresh_last_recording()
                    self.update_recording_count()

                    self.status_label.config(
                        text="Last recording deleted"
                    )

                else:

                    self.status_label.config(
                        text="Nothing to delete"
                    )

            except Exception as error:

                messagebox.showerror(
                    "Deletion error",
                    str(error)
                )

        self.delete_callback = delete

        ttk.Button(
            buttons,
            text="Delete",
            command=delete
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Cancel",
            command=close_dialog
        ).pack(side="left", padx=5)

        dialog.protocol("WM_DELETE_WINDOW", close_dialog)

        dialog.focus_force()

    # --------------------------------------------------------
    # KEYBOARD
    # --------------------------------------------------------

    def space_key_pressed(self, event):

        if self.space_pressed:
            return "break"

        self.space_pressed = True

        if self.delete_dialog is not None:
            return "break"

        if self.root.focus_get() == self.category_box:
            return "break"

        self.start_recording()

        return "break"

    def space_key_released(self, event):

        self.space_pressed = False

        return "break"

    def enter_pressed(self, event):

        if self.delete_dialog is not None:

            if self.delete_callback is not None:
                self.delete_callback()

            return "break"

        self.confirm_delete()

        return "break"

    def escape_pressed(self, event):

        if self.delete_dialog is not None:
            self.delete_dialog.destroy()
            self.delete_dialog = None
            self.delete_callback = None

        return "break"

    # --------------------------------------------------------
    # QUEUE / STATUS UPDATES
    # --------------------------------------------------------

    def check_queue(self):

        try:

            while True:

                task, result = result_queue.get_nowait()

                if task == "recording":

                    success, value, filename = result

                    if success:

                        self.last_recording = filename

                        self.status_label.config(
                            text=f"Saved: {filename}"
                        )

                        self.last_label.config(
                            text=f"Last recording: {filename}"
                        )

                        self.update_recording_count()

                    else:

                        self.status_label.config(
                            text="Recording failed"
                        )

                        messagebox.showerror(
                            "Recording error",
                            value
                        )

                    self.set_ready()

                elif task == "playback":

                    self.status_label.config(
                        text="Playback finished"
                    )

                    self.set_ready()

                elif task == "error":

                    self.status_label.config(
                        text="Playback failed"
                    )

                    messagebox.showerror(
                        "Playback error",
                        result
                    )

                    self.set_ready()

        except queue.Empty:
            pass

        self.root.after(100, self.check_queue)

    def set_ready(self):

        self.is_busy = False

        self.record_button.config(state="normal")
        self.play_button.config(state="normal")
        self.delete_button.config(state="normal")
        self.category_box.config(state="readonly")

    # --------------------------------------------------------
    # RECORDING INFORMATION
    # --------------------------------------------------------

    def update_recording_count(self):

        recordings = get_recordings()

        self.count_label.config(
            text=f"Total recordings: {len(recordings)}"
        )

        self.refresh_last_recording()

    def refresh_last_recording(self):

        recordings = get_recordings()

        if not recordings:

            self.last_recording = None

            self.last_label.config(
                text="Last recording: None"
            )

            return

        last_recording = max(
            recordings,
            key=lambda recording: int(recording["id"])
        )

        self.last_recording = last_recording["filename"]

        self.last_label.config(
            text=f"Last recording: {self.last_recording}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    initialize_storage()

    root = tk.Tk()

    app = RecordingApp(root)

    root.mainloop()


if __name__ == "__main__":
    main()
