import os
import io
import base64
import glob
import json
import requests
import numpy as np
from PIL import Image, ImageOps
import cv2
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

# ---------------------------------------------------------------------------
# Optional LLM rephrasing (Section 8.2 of BerryNet notebook)
# Set ANTHROPIC_API_KEY env variable to enable Claude Haiku rephrasing.
# If not set, plain rule-based recommendations are used (nothing breaks).
# ---------------------------------------------------------------------------
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()
USE_LLM_PHRASING = bool(ANTHROPIC_API_KEY)

if USE_LLM_PHRASING:
    print("[BerryIo] Optional Claude Haiku LLM rephrasing: ENABLED")
else:
    print("[BerryIo] Optional Claude Haiku LLM rephrasing: DISABLED (no ANTHROPIC_API_KEY)")


def _phrase_recommendation_naturally(disease_class: str, severity_label: str,
                                     severity_pct: float, recommendations: list) -> dict:
    """
    Optionally rephrases the rule-based recommendations using Claude Haiku.
    Guardrail: LLM is explicitly told NOT to add any new facts, chemical names,
    or dosages -- only rewording is allowed.
    Falls back to plain rule-based text on any error or missing API key.
    """
    if not ANTHROPIC_API_KEY or not recommendations:
        return {"phrasing": "rule_based", "recommendations": recommendations}

    # Build a condensed recommendation string for the LLM
    rec_text = "\n".join(f"- {r}" for r in recommendations)

    system_prompt = (
        "You are rephrasing agricultural advice for a farmer-facing mobile app. "
        "You MUST NOT add any new facts, chemical names, dosages, or recommendations "
        "beyond what is given to you. "
        "Only rephrase the given advice to sound natural, clear, and appropriately "
        "urgent for a farmer with no technical background. "
        "Keep the same number of bullet points. Each point should be 1-2 short sentences. "
        'Respond ONLY as raw JSON: {"recommendations": ["...", "...", "..."]}'
    )

    user_prompt = (
        f"Disease: {disease_class}\n"
        f"Severity: {severity_label} ({severity_pct:.1f}% of leaf area affected)\n"
        f"Recommendations (do not change the meaning, only rephrase):\n{rec_text}\n"
    )

    try:
        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 400,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()
        text = "".join(block.get("text", "") for block in data.get("content", []))
        text_clean = text.strip().strip("`")
        if text_clean.lower().startswith("json"):
            text_clean = text_clean[4:].strip()
        parsed = json.loads(text_clean)
        llm_recs = parsed.get("recommendations", recommendations)
        # Safety: must be a list of strings
        if isinstance(llm_recs, list) and all(isinstance(r, str) for r in llm_recs):
            return {"phrasing": "llm", "recommendations": llm_recs}
    except Exception as e:
        print(f"[BerryIo] LLM rephrasing failed, using rule-based text: {e}")

    return {"phrasing": "rule_based", "recommendations": recommendations}

SEVERITY_THRESHOLDS = [
    (3.0, "Healthy", "Plant exhibits healthy foliage with negligible signs of pathogens."),
    (12.0, "Mild", "Early-stage symptoms detected. Recommend monitoring and preventive organic treatment."),
    (25.0, "Moderate", "Moderate infection detected. Immediate targeted fungicidal or bactericidal intervention advised to avoid yield loss."),
    (100.0, "Severe", "Extensive tissue necrosis. Quarantine affected plants and apply systemic treatment immediately.")
]

RECOMMENDATIONS = {
    "Leaf Rust": [
        "Apply copper-based or triazole fungicide in early morning.",
        "Improve spacing between plants to enhance air circulation and reduce humidity.",
        "Prune and dispose of heavily infected leaves; avoid overhead irrigation."
    ],
    "Leaf spot": [
        "Apply chlorothalonil or Mancozeb fungicide according to label directions.",
        "Remove fallen infected debris from around the base of the plant.",
        "Avoid wetting the foliage during watering to prevent fungal spore dispersal."
    ],
    "Disease Free leaves": [
        "Foliage is healthy! Maintain regular watering and nutrient schedules.",
        "Continue periodic preventative leaf inspections every 7-10 days.",
        "Ensure optimal soil drainage and balanced N-P-K fertilization."
    ],
}

COLAB_3_CLASSES = [
    "Disease Free leaves",
    "Leaf Rust",
    "Leaf spot"
]

# --- Colab Model Architectures for Automatic State Dict Restoration ---
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class NobelBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.branch1 = ConvBlock(in_channels, out_channels, kernel_size=1)
        self.branch2 = nn.Sequential(
            ConvBlock(in_channels, out_channels, kernel_size=1),
            ConvBlock(out_channels, out_channels, kernel_size=3, padding=1),
        )
        self.branch3 = nn.Sequential(
            ConvBlock(in_channels, out_channels, kernel_size=1),
            ConvBlock(out_channels, out_channels, kernel_size=5, padding=2),
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            ConvBlock(in_channels, out_channels, kernel_size=1),
        )
    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], dim=1)

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(self.conv1(x) + self.conv2(x) + self.shortcut(x))

class SqueezeBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )
    def forward(self, x):
        b, c, _, _ = x.size()
        return x * self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)

class DenseLayer(nn.Module):
    def __init__(self, in_channels, growth_rate):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, growth_rate, kernel_size=3, padding=1, bias=False),
        )
    def forward(self, x):
        return torch.cat([x, self.block(x)], dim=1)

class DenseBlock(nn.Module):
    def __init__(self, in_channels, growth_rate, num_layers):
        super().__init__()
        layers = []
        channels = in_channels
        for _ in range(num_layers):
            layers.append(DenseLayer(channels, growth_rate))
            channels += growth_rate
        self.block = nn.Sequential(*layers)
        self.out_channels = channels
    def forward(self, x):
        return self.block(x)

class ColabBerryIo(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBlock(3, 32, kernel_size=3, padding=1),
            ConvBlock(32, 64, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.nobel = NobelBlock(in_channels=64, out_channels=32)
        self.residual = ResidualBlock(in_channels=128, out_channels=128)
        self.squeeze = SqueezeBlock(channels=128)
        self.dense = DenseBlock(in_channels=128, growth_rate=32, num_layers=4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(self.dense.out_channels, num_classes)
    def forward(self, x):
        x = self.stem(x)
        x = self.nobel(x)
        x = self.residual(x)
        x = self.squeeze(x)
        x = self.dense(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)

def build_colab_model(model_type: str, num_classes: int = 3, pretrained: bool = True):
    if model_type == "custom":
        return ColabBerryIo(num_classes=num_classes)
    if model_type == "transfer":
        weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = torchvision.models.efficientnet_b0(weights=weights)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError(f"Unknown model_type: {model_type}")


PREPROCESS = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
MAX_SIDE = 1024


class ModelNotLoadedError(RuntimeError):
    pass


class BerryIoModelRunner:
    def __init__(self, models_dir: str = None):
        self.models_dir = models_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        self.model = None
        self.model_type = "not_loaded"
        self.model_path = None
        self.classes = COLAB_3_CLASSES
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_available_model()

    def _load_available_model(self):
        """Loads the first .pth/.pt state dict in models/ that fits a known architecture."""
        paths = sorted(glob.glob(os.path.join(self.models_dir, "*.pth")) + glob.glob(os.path.join(self.models_dir, "*.pt")))
        for path in paths:
            for kind in ("transfer", "custom"):
                try:
                    # weights_only stops a tampered file from running code
                    state = torch.load(path, map_location=self.device, weights_only=True)
                    model = build_colab_model(kind, len(self.classes), pretrained=False)
                    model.load_state_dict(state)
                except Exception as e:
                    print(f"[BerryIo] {os.path.basename(path)} is not a '{kind}' state dict: {str(e)[:200]}")
                    continue
                self.model = model.to(self.device).eval()
                self.model_type = {"transfer": "EfficientNet-B0", "custom": "BerryNet (custom)"}[kind]
                self.model_path = path
                print(f"[BerryIo] Loaded {self.model_type} from {path}")
                return
        print("[BerryIo] No usable model in models/. Predictions are disabled until one is added.")

    def get_status(self):
        return {
            "model_type": self.model_type,
            "model_path": os.path.basename(self.model_path) if self.model_path else None,
            "classes": self.classes,
            "device": self.device,
            "is_custom_model_loaded": self.model is not None
        }

    def _classify(self, image_pil: Image.Image):
        """Returns class probabilities and the Grad-CAM map (0-1) for the top class."""
        x = PREPROCESS(image_pil).unsqueeze(0).to(self.device)
        m = self.model
        with torch.enable_grad():
            if isinstance(m, ColabBerryIo):
                features = m.dense(m.squeeze(m.residual(m.nobel(m.stem(x)))))
                logits = m.classifier(m.dropout(torch.flatten(m.pool(features), 1)))
            else:
                features = m.features(x)
                logits = m.classifier(torch.flatten(m.avgpool(features), 1))
            top = int(logits.argmax(1))
            grads = torch.autograd.grad(logits[0, top], features)[0]
        cam = torch.relu((grads.mean(dim=(2, 3), keepdim=True) * features).sum(1))[0].detach().cpu().numpy()
        probs = torch.softmax(logits[0], 0).detach().cpu().numpy()
        return probs, cam / (cam.max() + 1e-8)

    def _image_to_base64(self, img_pil: Image.Image, format="PNG") -> str:
        buffered = io.BytesIO()
        img_pil.save(buffered, format=format)
        return f"data:image/{format.lower()};base64," + base64.b64encode(buffered.getvalue()).decode("utf-8")

    def _segment_leaf_and_lesions(self, image_pil: Image.Image):
        """
        Segments the leaf boundary from background, identifies lesion spots,
        and generates the binary lesion mask and affected leaf surface area percentage.
        """
        rgb = np.array(image_pil.convert("RGB"))
        h, w, _ = rgb.shape
        
        # Convert to HSV for color segmentation
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV) if 'cv2' in globals() else None
        
        if hsv is not None:
            # 1. Segment Leaf Body (Green + Yellow/Brown foliage)
            # Green hue: 25-95, Brown/Rust hue: 5-25 or 95-120
            leaf_mask_green = cv2.inRange(hsv, np.array([25, 30, 30]), np.array([90, 255, 255]))
            leaf_mask_brown = cv2.inRange(hsv, np.array([5, 40, 40]), np.array([25, 255, 255]))
            leaf_mask = cv2.bitwise_or(leaf_mask_green, leaf_mask_brown)
            
            # Morphological cleanup on leaf mask
            kernel = np.ones((5, 5), np.uint8)
            leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)
            leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel)
            
            # If leaf mask is too small or blank, fallback to central mask
            leaf_pixel_count = np.count_nonzero(leaf_mask)
            total_pixels = h * w
            if leaf_pixel_count < 0.1 * total_pixels:
                leaf_mask = np.ones((h, w), dtype=np.uint8) * 255
                leaf_pixel_count = total_pixels
            
            # 2. Segment Lesion Areas (Rust/spots/necrosis: High contrast, reddish-brown/dark yellow inside leaf)
            # Lesion colors: H: 5-25 (rust/orange/brown), S: 50-255, V: 40-220
            lesion_color_mask = cv2.inRange(hsv, np.array([4, 45, 35]), np.array([24, 255, 240]))
            
            # Also detect dark necrotic spot lesions (low V inside leaf)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            blur_gray = cv2.GaussianBlur(gray, (5, 5), 0)
            _, dark_spots = cv2.threshold(blur_gray, 70, 255, cv2.THRESH_BINARY_INV)
            
            # Combine lesions that are WITHIN leaf boundary
            combined_lesion = cv2.bitwise_or(lesion_color_mask, dark_spots)
            lesion_mask = cv2.bitwise_and(combined_lesion, combined_lesion, mask=leaf_mask)
            
            # Filter noise
            lesion_mask = cv2.medianBlur(lesion_mask, 3)
            lesion_pixel_count = np.count_nonzero(lesion_mask)
            
            # Calculate affected area %
            affected_pct = (lesion_pixel_count / max(1, leaf_pixel_count)) * 100.0
            
            # Lesion mask visualization: Black background with crisp white lesion spots (as in UI screen 4)
            lesion_pil = Image.fromarray(lesion_mask)
        else:
            # Fallback if cv2 is not available
            gray = rgb.mean(axis=2)
            lesion_mask = (gray < 80).astype(np.uint8) * 255
            lesion_pil = Image.fromarray(lesion_mask)
            affected_pct = 15.0

        return lesion_pil, round(float(affected_pct), 1)

    def _overlay_heatmap(self, image_pil: Image.Image, cam: np.ndarray):
        rgb = np.array(image_pil)
        cam = cv2.resize(cam.astype(np.float32), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
        heatmap = cv2.applyColorMap(np.uint8(np.clip(cam, 0, 1) * 255), cv2.COLORMAP_JET)
        return Image.fromarray(cv2.addWeighted(rgb, 0.55, cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB), 0.45, 0))

    def predict(self, image_bytes: bytes) -> dict:
        """
        Main inference entry point.
        Runs disease classification, class probabilities, Grad-CAM, lesion segmentation, and severity rating.
        """
        if self.model is None:
            raise ModelNotLoadedError("No trained model found in backend/models/.")
        img_pil = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
        img_pil.thumbnail((MAX_SIDE, MAX_SIDE))

        # 1. Classify, then estimate the affected area
        probs, cam = self._classify(img_pil)
        top_idx = int(np.argmax(probs))
        top_class = self.classes[top_idx]
        top_conf = float(probs[top_idx] * 100.0)
        probabilities = [
            {"class_name": c, "probability": round(float(p * 100.0), 2), "is_primary": i == top_idx}
            for i, (c, p) in enumerate(zip(self.classes, probs))
        ]
        lesion_mask_pil, affected_pct = self._segment_leaf_and_lesions(img_pil)

        # Ensure probabilities sort highest first
        probabilities = sorted(probabilities, key=lambda x: x["probability"], reverse=True)

        # 3. Determine Severity Level
        severity_level = "Healthy"
        severity_desc = "Plant is in optimal health."
        for thresh, level, desc in SEVERITY_THRESHOLDS:
            if affected_pct <= thresh or thresh == 100.0:
                severity_level = level
                severity_desc = desc
                break

        # The classifier decides whether the leaf is diseased; colour alone cannot
        if top_class == "Disease Free leaves":
            severity_level, severity_desc = SEVERITY_THRESHOLDS[0][1:]
            affected_pct = 0.0
            lesion_mask_pil = Image.new("L", img_pil.size)
        elif severity_level == "Healthy":
            severity_level, severity_desc = SEVERITY_THRESHOLDS[1][1:]

        # 4. Generate Grad-CAM Heatmap
        gradcam_pil = self._overlay_heatmap(img_pil, cam)

        # 5. Encode images to Base64 URIs
        original_b64 = self._image_to_base64(img_pil)
        gradcam_b64 = self._image_to_base64(gradcam_pil)
        lesion_mask_b64 = self._image_to_base64(lesion_mask_pil)

        # 6. Optional LLM rephrasing (Section 8.2 — Claude Haiku)
        base_recommendations = RECOMMENDATIONS[top_class]
        llm_result = _phrase_recommendation_naturally(
            disease_class=top_class,
            severity_label=severity_level,
            severity_pct=affected_pct,
            recommendations=base_recommendations
        )

        return {
            "prediction": {
                "class_name": top_class,
                "confidence": round(top_conf, 2),
                "is_healthy": (top_class == "Disease Free leaves")
            },
            "class_probabilities": probabilities,
            "severity": {
                "level": severity_level,
                "affected_area_percent": affected_pct,
                "description": severity_desc
            },
            "visualizations": {
                "original": original_b64,
                "gradcam": gradcam_b64,
                "lesion_mask": lesion_mask_b64
            },
            "recommendations": llm_result["recommendations"],
            "model_metadata": {
                "engine": self.model_type,
                "model_name": os.path.basename(self.model_path),
                "device": self.device,
                "recommendation_phrasing": llm_result["phrasing"],
                "llm_enabled": USE_LLM_PHRASING
            }
        }
