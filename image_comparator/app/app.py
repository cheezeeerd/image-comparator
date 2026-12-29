import os
import shutil
import time
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from PIL import Image, ImageTk

from .rules import ANS_NEG, ANS_POS, ANS_UNK
from .utils import read_answers

if TYPE_CHECKING:
    from ..datasets import WildlifeDataset

DATA_CSV = "verification_data.csv"
ANS_CSV = "answers.csv"
NEXT_LABELS = {"encounter1": "Next encounter", "matching_part": "Next body part"}
CANVAS_SIZE = 400


class App:
    def __init__(self, root: tk.Tk, dataset: "WildlifeDataset", name: str) -> None:
        self.root = root
        self.root.title("Image Comparator")
        self.dataset = dataset
        self.name = name
        self.closed = False

        # Load the dataset
        self.dataset.load()
        assert self.dataset.query is not None

        # Select the rules for skipping and navigation
        assert self.dataset.database is not None
        self.rules_cls = self.dataset.rules_cls

        # Only enable the controls once we can resume the review.
        try:
            df = read_answers(DATA_CSV)
            if df.empty or not isinstance(df.index, pd.RangeIndex):
                raise ValueError(f"Expected a list of pairs in {DATA_CSV}.")
            self._initialize_answers(df)
            self._initialize_skipping()
        except (OSError, KeyError, ValueError) as error:
            files = f"{DATA_CSV} and {ANS_CSV}" if os.path.exists(ANS_CSV) else DATA_CSV
            messagebox.showerror("Cannot start review", f"Please check {files}.\n\n{error}")
            self._close()
            return

        # Build UI
        self.idx = 0
        self.idx_shown = None
        self.increase = True
        self._build_ui()
        self._bind_keys()
        self.load_row()
        if self.closed:
            return
        self._reset_i_lr()

        # A messagebox shown earlier runs its own event loop before mainloop() starts and can leave
        # the OS keyboard focus off this window, silently breaking the key bindings. Reclaim it now.
        self.root.lift()
        self.root.focus_force()

    def _initialize_answers(self, df):
        # Load the answer data
        if os.path.exists(ANS_CSV):
            self.answers = read_answers(ANS_CSV)
            self.answers["answer"] = self.answers["answer"].astype(object)
            self.answers["time"] = self.answers["time"].astype(float)
            self._check_answers(df)
        else:
            self.answers = df.copy()
            self.answers["answer"] = None
            self.answers["time"] = 0.0

        # Verify the segmentation data
        self.answers["index1"] = self.answers["image_id1"].apply(self.dataset.get_index_query)
        self.answers["index2"] = self.answers["image_id2"].apply(self.dataset.get_index_database)

        missing = self.answers[["index1", "index2"]].isnull().any(axis=1)
        if missing.any():
            raise ValueError(f"Image not found for pair {missing.idxmax() + 1}. Try running the app with --download.")

    def _check_answers(self, df):
        # Verify the answer data
        columns1 = self.answers.columns.difference({"answer", "time", "index1", "index2"})
        columns2 = df.columns
        if set(columns1) != set(columns2) or not self.answers[columns1].equals(df[columns1]):
            raise ValueError(f"The pairs do not match {DATA_CSV}. If you received new pairs, move your old answers to a separate folder first.")
        if not self.answers["answer"].dropna().isin([ANS_POS, ANS_NEG]).all():
            raise ValueError("Answers must be same, different or empty.")
        if not np.isfinite(self.answers["time"]).all():
            raise ValueError("Missing or invalid times.")

    def _actions(self) -> list[tuple[str, str | None, Callable, int, int]]:
        return [
            ("Same (Q)", "q", self.on_same, 0, 0),
            ("Different (W)", "w", self.on_diff, 0, 1),
            ("Unknown (E)", "e", self.on_unknown, 0, 2),
            ("Previous (A)", "a", self.on_prev, 1, 0),
            ("Next (S)", "s", self.on_next, 1, 1),
            (self._next_label(), None, self.next_group, 1, 2),
            ("Toggle heads left (R)", "r", self.on_toggle_left, 2, 0),
            ("Toggle heads right (F)", "f", self.on_toggle_right, 2, 1),
            ("Reset (V)", "v", self.on_reset, 2, 2),
        ]

    def _next_label(self) -> str:
        if self.dataset.next_column is None:
            return "Next group"
        return NEXT_LABELS[self.dataset.next_column]

    def _build_ui(self) -> None:
        # Main container
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)

        # Image frame
        self.img_frame = ttk.Frame(self.main_frame)
        self.img_frame.pack(pady=(0, 10))

        self.encounter_var_l = tk.StringVar()
        self.encounter_var_r = tk.StringVar()
        self.encounter_label_l = ttk.Entry(self.img_frame, textvariable=self.encounter_var_l, state="readonly", justify="center")
        self.encounter_label_r = ttk.Entry(self.img_frame, textvariable=self.encounter_var_r, state="readonly", justify="center")
        self.encounter_label_l.grid(row=0, column=0, padx=5, sticky="ew")
        self.encounter_label_r.grid(row=0, column=1, padx=5, sticky="ew")

        self.canvas_l = tk.Canvas(self.img_frame, width=CANVAS_SIZE, height=CANVAS_SIZE)
        self.canvas_r = tk.Canvas(self.img_frame, width=CANVAS_SIZE, height=CANVAS_SIZE)
        self.canvas_l.grid(row=1, column=0, padx=5)
        self.canvas_r.grid(row=1, column=1, padx=5)

        # Counter frame
        self.counter_var = tk.StringVar()
        self.counter_label = ttk.Label(self.main_frame, textvariable=self.counter_var, font=("TkDefaultFont", 12, "bold"))
        self.counter_label.pack(pady=(0, 10))

        # Bottom area
        self.bottom_frame = ttk.Frame(self.main_frame)
        self.bottom_frame.pack(fill="both", expand=True)

        # Buttons (left)
        self.btn_frame = ttk.Frame(self.bottom_frame)
        self.btn_frame.grid(row=0, column=0, sticky="nw")

        # Text (right)
        bg = self.root.cget("background")
        self.text_frame = tk.Frame(self.bottom_frame, bg=bg)
        self.text_frame.grid(row=0, column=1, sticky="n", padx=(20, 0))
        self.text_box = tk.Text(
            self.text_frame,
            width=60,
            height=10,
            wrap="word",
            bg=bg,
            relief="flat",
            highlightthickness=0,
            state="disabled",
            takefocus=0,
        )
        self.text_box.pack(fill="both", expand=True)

        for text, _, action, row, col in self._actions():
            button = ttk.Button(self.btn_frame, text=text, command=action)
            button.grid(row=row, column=col)
            if action == self.next_group and self.dataset.next_column is None:
                button.state(["disabled"])

    def _close(self) -> None:
        self.closed = True
        self.root.destroy()

    def _bind_keys(self) -> None:
        for _, key, action, _, _ in self._actions():
            if key is not None:
                self.root.bind(key, lambda e, a=action: a())

    def _elapsed_since_plot(self) -> float:
        return time.perf_counter() - self.plot_time

    def _fit_to_canvas(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = min(CANVAS_SIZE / w, CANVAS_SIZE / h)
        new_size = (int(w * scale), int(h * scale))
        return img.resize(new_size, Image.Resampling.LANCZOS)

    def _save_progress(self, answer: str | None = None) -> bool:
        current = cast(float, self.answers.loc[self.idx, "time"])
        previous = self.answers.at[self.idx, "answer"]
        self.answers.at[self.idx, "time"] = current + self._elapsed_since_plot()
        if answer is not None:
            self._update_answer(answer)
        try:
            self._save_csv()
        except OSError as error:
            self.answers.at[self.idx, "time"] = current
            if answer is not None:
                self.answers.at[self.idx, "answer"] = previous
                # A "same" answer may also have changed the discovery graph.
                self._initialize_skipping()
            messagebox.showerror("Save failed", f"Could not save {ANS_CSV}. Please try again.\n\n{error}")
            return False
        self._reset_time()
        return True

    def _reset_time(self) -> None:
        self.plot_time = time.perf_counter()

    def _save_csv(self) -> None:
        answers_save = self.answers.drop(["index1", "index2"], axis=1)
        target = Path(ANS_CSV).resolve()
        if target.exists() and not os.access(target, os.W_OK):
            raise PermissionError(f"{target} is read-only.")
        # Keep the last complete save until the new file is closed on the same filesystem.
        with TemporaryDirectory(dir=target.parent, prefix=".answers-", ignore_cleanup_errors=True) as directory:
            temporary = Path(directory) / target.name
            answers_save.to_csv(temporary, index=False)
            if target.exists():
                shutil.copymode(target, temporary)
            os.replace(temporary, target)

    def _set_text(self) -> None:
        self.text_box.config(state="normal")
        self.text_box.delete("1.0", "end")
        assert self.dataset.query is not None and self.dataset.database is not None
        for line in self.rules.progress(self.dataset.query.metadata, self.dataset.database.metadata):
            self.text_box.insert("end", f"{line}\n")
        self.text_box.config(state="disabled")

    def on_same(self, event=None) -> None:
        self.answer(ANS_POS)

    def on_diff(self, event=None) -> None:
        self.answer(ANS_NEG)

    def on_unknown(self, event=None) -> None:
        self.answer(ANS_UNK)

    def on_toggle_left(self, event=None) -> None:
        self._toggle("l")

    def on_toggle_right(self, event=None) -> None:
        self._toggle("r")

    def on_prev(self, event=None) -> None:
        if self._save_progress():
            self.prev()

    def on_next(self, event=None) -> None:
        if self._save_progress():
            self.next()

    def on_reset(self, event=None) -> None:
        img1, img2 = self.load_images()
        self._show_image(img1, "l")
        self._show_image(img2, "r")
        self._reset_i_lr()

    def next_group(self) -> None:
        column = self.dataset.next_column
        if column is None or not self._save_progress():
            return
        # Visit groups in first appearance order, wrapping past any already decided groups.
        groups = list(self.answers.groupby(column, sort=False, observed=True, dropna=False).indices.values())
        current = next(i for i, group in enumerate(groups) if self.idx in group)
        self.increase = True
        for group in groups[current + 1 :] + groups[: current + 1]:
            for idx in group:
                if not self._skip_plotting(idx):
                    self.idx = int(idx)
                    self.load_row()
                    return
        self._close()

    def _reset_i_lr(self) -> None:
        self.i_l = 0
        self.i_r = 0

    def _update_i_lr(self, n: int, position: str) -> None:
        if position == "l":
            self.i_l = (self.i_l + 1) % n
        elif position == "r":
            self.i_r = (self.i_r + 1) % n

    def _toggle(self, position):
        if position == "l":
            dataset = self.dataset.query
            i = self.i_l
        elif position == "r":
            dataset = self.dataset.database
            i = self.i_r
        else:
            raise ValueError("Position must be l or r.")
        assert dataset is not None

        column, value = self.rules.toggle_filter(self.idx, position)
        mask1 = dataset.metadata["label"] == "head"
        mask2 = dataset.metadata[column] == value
        metadata_reduced = dataset.metadata[mask1 & mask2]
        metadata_reduced = metadata_reduced.sort_values("score", ascending=False)
        index = dataset.metadata.index.get_indexer(metadata_reduced.index)

        if len(index) > 0:
            img = dataset[index[i]]
            self._show_image(img, position)
            self._update_i_lr(len(index), position)

    def _initialize_skipping(self):
        self.rules = self.rules_cls(self.answers, self.dataset.query, self.dataset.database)

    def _update_answer(self, answer_new: str) -> None:
        answer_old = self.answers.loc[self.idx, "answer"]
        answer, message = self.rules.update(self.idx, answer_old, answer_new)
        self.answers.loc[self.idx, "answer"] = None if answer == ANS_UNK else answer
        if message is not None:
            messagebox.showinfo("Info", message)

    def _skip_plotting(self, idx: int) -> bool:
        # Previous can revisit saved answers for editing. Inferred pairs stay hidden in both directions.
        answer = self.answers.at[idx, "answer"]
        if pd.notna(answer) and answer != "":
            return self.increase
        return self.rules.answer_exists(idx)

    def load_image_database(self, i: int | None = None) -> Image.Image:
        assert self.dataset.database is not None
        if i is None:
            i = self.idx
        row = self.answers.iloc[i]
        img = self.dataset.database[row["index2"]]
        assert isinstance(img, Image.Image)
        return img

    def load_image_query(self, i: int | None = None) -> Image.Image:
        assert self.dataset.query is not None
        if i is None:
            i = self.idx
        row = self.answers.iloc[i]
        img = self.dataset.query[row["index1"]]
        assert isinstance(img, Image.Image)
        return img

    def load_images(self, **kwargs) -> tuple[Image.Image, Image.Image]:
        img1 = self.load_image_query(**kwargs)
        img2 = self.load_image_database(**kwargs)
        return img1, img2

    def _show_image(self, img, position):
        if position == "l":
            self.canvas_l.delete("all")
            self.tk_img_l = ImageTk.PhotoImage(self._fit_to_canvas(img))
            self.canvas_l.create_image(200, 200, image=self.tk_img_l)
        elif position == "r":
            self.canvas_r.delete("all")
            self.tk_img_r = ImageTk.PhotoImage(self._fit_to_canvas(img))
            self.canvas_r.create_image(200, 200, image=self.tk_img_r)
        else:
            raise ValueError("Position must be l or r.")

    def _update_encounter_labels(self) -> None:
        row = self.answers.iloc[self.idx]
        self.encounter_var_l.set(f"Encounter: {row['encounter1']}")
        self.encounter_var_r.set(f"Encounter: {row['encounter2']}")

    def load_row(self) -> None:
        # Tk keeps accepting answers after a callback error, even if the previous pair is still visible.
        while True:
            try:
                self._load_row()
                return
            except (OSError, ValueError) as error:
                message = f"Could not display pair {self.idx + 1}.\n\n{error}\n\nCheck the photos and retry, or cancel to close the review. Your saved answers will be kept."
                if not messagebox.askretrycancel("Cannot display pair", message, parent=self.root):
                    self._close()
                    return
            except Exception:
                self._close()
                raise

    def _load_row(self) -> None:
        # Move to the first row which should be shown. A loop and not recursion, which fails for long skips.
        while True:
            if not (0 <= self.idx < len(self.answers)):
                if self.idx_shown is None:
                    messagebox.showinfo("Info", "There are no pairs left to review.")
                self._close()
                return

            if not self._skip_plotting(self.idx):
                img1, img2 = self.load_images()
                if img1 is not None and img2 is not None:
                    break

            if self.increase:
                self.idx += 1
            elif self.idx > 0:
                self.idx -= 1
            else:
                # Nothing to show before, stay at the displayed row
                self.idx = self.idx_shown
                self._reset_time()
                return

        similarity = self.answers.iloc[self.idx]["similarity_orig"]
        text = f"{self.name} image {self.idx + 1}/{len(self.answers)} - similarity {similarity:.0f}"
        answer = self.answers.iloc[self.idx]["answer"]
        if not pd.isnull(answer):
            text = f"{text} - {answer.upper()}"
        self.counter_var.set(text)

        self._show_image(img1, "l")
        self._show_image(img2, "r")
        self._update_encounter_labels()

        self._set_text()
        self._reset_i_lr()

        self.idx_shown = self.idx
        self._reset_time()

    def answer(self, answer) -> None:
        if self._save_progress(answer):
            self.next()

    def next(self) -> None:
        self.increase = True
        self.idx += 1
        self.load_row()

    def prev(self) -> None:
        if self.idx > 0:
            self.increase = False
            self.idx -= 1
            self.load_row()
