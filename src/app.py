__author__ = "Pinkas Matěj"
__maintainer__ = "Pinkas Matěj"
__email__ = "pinkas.matej@gmail.com"
__created__ = "04/08/2026"
__date__ = "04/08/2026"
__status__ = "Prototype"
__version__ = "0.1.0"
__copyright__ = ""
__license__ = ""
__credits__ = []

"""
Project: Animals_Vehicles_Classifier
Filename: app.py
Directory: src/
"""

import tkinter as tk
from tkinter import filedialog
import customtkinter as ctk
import torch
import torch.nn.functional as F
from torchvision import transforms, datasets
from PIL import Image
from pathlib import Path
import random

from model import CifarConvNet

ctk.set_appearance_mode("dark")


class CifarRecognizerApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # CIFAR-10 Classes
        self.class_names = [
            "Airplane", "Automobile", "Bird", "Cat", "Deer",
            "Dog", "Frog", "Horse", "Ship", "Truck"
        ]

        self.colors = {
            "bg_main": "#0b0f19",
            "bg_card": "#111622",
            "border": "#1f2937",
            "accent_orange": "#f97316",
            "accent_orange_hover": "#ea580c",
            "accent_blue": "#3b82f6",
            "accent_green": "#10b981",
            "accent_red": "#ef4444",
            "text_main": "#f3f4f6",
            "text_muted": "#9ca3af"
        }

        self.title("CIFAR-10 Vision Dashboard")
        self.geometry("720x600")
        self.resizable(False, False)

        self.overrideredirect(True)
        transparent_color = "#000001"
        self.configure(fg_color=transparent_color)
        self.wm_attributes("-transparentcolor", transparent_color)

        self._drag_x = 0
        self._drag_y = 0

        self.preview_size = 280
        self.current_image = None

        self._init_model()
        self._setup_ui()

    def _init_model(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CifarConvNet().to(self.device)

        project_root = Path(__file__).resolve().parent.parent
        model_path = project_root / "data" / "model" / "cifar10_cnn.pth"
        dataset_path = project_root / "data" / "dataset"

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}. Please run training first.")

        self.model.load_state_dict(torch.load(model_path, weights_only=True))
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        self.test_dataset = datasets.CIFAR10(str(dataset_path), train=False, download=True)

    def _setup_ui(self) -> None:
        self.main_container = ctk.CTkFrame(
            self, fg_color=self.colors["bg_main"],
            corner_radius=20, border_width=1, border_color=self.colors["border"]
        )
        self.main_container.pack(fill="both", expand=True)

        self.main_container.grid_columnconfigure(0, weight=1)
        self.main_container.grid_rowconfigure(0, weight=0)
        self.main_container.grid_rowconfigure(1, weight=1)

        self.title_bar = ctk.CTkFrame(self.main_container, fg_color="transparent", height=40)
        self.title_bar.grid(row=0, column=0, sticky="ew", padx=15, pady=(15, 0))

        self.title_bar.bind("<ButtonPress-1>", self._start_move)
        self.title_bar.bind("<B1-Motion>", self._do_move)

        self.header_label = ctk.CTkLabel(
            self.title_bar, text="CIFAR-10 VISION DASHBOARD",
            font=ctk.CTkFont(size=20, weight="bold"), text_color=self.colors["text_muted"]
        )
        self.header_label.pack(side="left", padx=5, pady=0)

        self.header_label.bind("<ButtonPress-1>", self._start_move)
        self.header_label.bind("<B1-Motion>", self._do_move)

        self.btn_close = ctk.CTkButton(
            self.title_bar, text="✕", width=36, height=36,
            fg_color=self.colors["accent_red"], text_color="#ffffff",
            hover_color="#b91c1c", corner_radius=0,
            font=ctk.CTkFont(size=18, weight="bold"), command=self.destroy
        )
        self.btn_close.pack(side="right")

        self.content_area = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.content_area.grid(row=1, column=0, sticky="nsew", padx=35, pady=(20, 35))
        self.content_area.grid_columnconfigure(0, weight=1)
        self.content_area.grid_columnconfigure(1, weight=1)

        # ------ CARD 1: IMAGE INPUT ------
        self.card_upload = ctk.CTkFrame(
            self.content_area, fg_color=self.colors["bg_card"],
            border_color=self.colors["border"], border_width=1, corner_radius=8
        )
        self.card_upload.grid(row=0, column=0, sticky="nsew", padx=(0, 15))

        self.lbl_upload = ctk.CTkLabel(
            self.card_upload, text="IMAGE INPUT",
            font=ctk.CTkFont(size=16, weight="bold"), text_color=self.colors["accent_orange"]
        )
        self.lbl_upload.pack(anchor="w", padx=20, pady=(20, 5))

        self.lbl_upload_sub = ctk.CTkLabel(
            self.card_upload, text="Upload an image or pick a random CIFAR-10 sample.",
            font=ctk.CTkFont(size=12), text_color=self.colors["text_muted"]
        )
        self.lbl_upload_sub.pack(anchor="w", padx=20, pady=(0, 15))

        self.canvas_preview = ctk.CTkLabel(
            self.card_upload, text="No image selected",
            width=self.preview_size, height=self.preview_size,
            fg_color="#000000", corner_radius=6
        )
        self.canvas_preview.pack(padx=20, pady=(0, 20))

        self.btn_frame = ctk.CTkFrame(self.card_upload, fg_color="transparent")
        self.btn_frame.pack(padx=20, pady=(0, 30), fill="x", side="bottom")

        self.btn_upload = ctk.CTkButton(
            self.btn_frame, text="BROWSE FILES",
            font=ctk.CTkFont(size=13, weight="bold"), text_color="#ffffff",
            fg_color=self.colors["border"], hover_color="#374151",
            corner_radius=6, height=40, command=self._upload_image
        )
        self.btn_upload.pack(side="left", expand=True, padx=(0, 5), fill="x")

        self.btn_random = ctk.CTkButton(
            self.btn_frame, text="RANDOM SAMPLE",
            font=ctk.CTkFont(size=13, weight="bold"), text_color="#000000",
            fg_color=self.colors["accent_orange"], hover_color=self.colors["accent_orange_hover"],
            corner_radius=6, height=40, command=self._load_random_sample
        )
        self.btn_random.pack(side="right", expand=True, padx=(5, 0), fill="x")

        # ------ CARD 2: RESULTS ------
        self.card_res = ctk.CTkFrame(
            self.content_area, fg_color=self.colors["bg_card"],
            border_color=self.colors["border"], border_width=1, corner_radius=8
        )
        self.card_res.grid(row=0, column=1, sticky="nsew", padx=(15, 0))

        self.lbl_res = ctk.CTkLabel(
            self.card_res, text="PREDICTION RESULTS",
            font=ctk.CTkFont(size=16, weight="bold"), text_color=self.colors["accent_blue"]
        )
        self.lbl_res.pack(anchor="w", padx=20, pady=(20, 5))

        self.lbl_res_sub = ctk.CTkLabel(
            self.card_res, text="The model evaluates the input instantly.",
            font=ctk.CTkFont(size=12), text_color=self.colors["text_muted"]
        )
        self.lbl_res_sub.pack(anchor="w", padx=20, pady=(0, 20))

        self.pred_label = ctk.CTkLabel(
            self.card_res, text="-",
            font=ctk.CTkFont(size=36, weight="bold"), text_color=self.colors["text_main"]
        )
        self.pred_label.pack(pady=(20, 0))

        self.truth_label = ctk.CTkLabel(
            self.card_res, text="",
            font=ctk.CTkFont(size=14, weight="bold"), text_color=self.colors["text_muted"]
        )
        self.truth_label.pack(pady=(0, 10))

        self.conf_label = ctk.CTkLabel(
            self.card_res, text="Confidence: 0.0 %",
            font=ctk.CTkFont(size=13), text_color=self.colors["text_muted"]
        )
        self.conf_label.pack(pady=(10, 5))

        self.conf_progressbar = ctk.CTkProgressBar(
            self.card_res, width=200, height=8,
            fg_color=self.colors["border"], progress_color=self.colors["accent_blue"]
        )
        self.conf_progressbar.pack(pady=(0, 30))
        self.conf_progressbar.set(0)

    def _start_move(self, event) -> None:
        self._drag_x = event.x_root - self.winfo_x()
        self._drag_y = event.y_root - self.winfo_y()

    def _do_move(self, event) -> None:
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.geometry(f"+{x}+{y}")

    def _upload_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")]
        )

        if not file_path:
            return

        try:
            # CIFAR-10 is RGB, no inversion or grayscale conversion needed
            original_img = Image.open(file_path).convert("RGB")
            display_img = ctk.CTkImage(light_image=original_img, size=(self.preview_size, self.preview_size))
            self.canvas_preview.configure(image=display_img, text="")

            self.current_image = original_img
            self.truth_label.configure(text="")
            self._predict()

        except Exception as e:
            self.pred_label.configure(text="Error", text_color=self.colors["accent_red"])
            print(f"Error loading image: {e}")

    def _load_random_sample(self) -> None:
        try:
            idx = random.randint(0, len(self.test_dataset) - 1)
            img, true_label = self.test_dataset[idx]

            display_img = ctk.CTkImage(light_image=img, size=(self.preview_size, self.preview_size))
            self.canvas_preview.configure(image=display_img, text="")

            self.current_image = img
            true_class_name = self.class_names[true_label]
            self.truth_label.configure(text=f"Ground Truth: {true_class_name}")

            self._predict()

        except Exception as e:
            self.pred_label.configure(text="Error", text_color=self.colors["accent_red"])
            print(f"Error loading sample: {e}")

    def _predict(self) -> None:
        if self.current_image is None:
            return

        input_tensor = self.transform(self.current_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(input_tensor)
            prediction = output.argmax(dim=1).item()
            confidence = F.softmax(output, dim=1)[0][prediction].item()

        self._update_results_ui(prediction, confidence)

    def _update_results_ui(self, prediction: int, confidence: float) -> None:
        predicted_class = self.class_names[prediction]
        self.pred_label.configure(text=predicted_class)
        self.conf_label.configure(text=f"Confidence: {confidence * 100:.1f} %")
        self.conf_progressbar.set(confidence)

        if confidence > 0.8:
            color = self.colors["accent_green"]
        elif confidence > 0.5:
            color = self.colors["accent_orange"]
        else:
            color = self.colors["accent_red"]

        self.pred_label.configure(text_color=color)
        self.conf_progressbar.configure(progress_color=color)

        truth_text = self.truth_label.cget("text")
        if truth_text:
            if predicted_class in truth_text:
                self.truth_label.configure(text_color=self.colors["accent_green"])
            else:
                self.truth_label.configure(text_color=self.colors["accent_red"])


if __name__ == "__main__":
    app = CifarRecognizerApp()
    app.mainloop()
