import cv2
import numpy as np
import onnxruntime as ort


def softmax(logits: np.ndarray) -> np.ndarray:
    exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


class PoreAnalyzerPipeline:
    def __init__(self, resnet_onnx_path: str):
        self.session = ort.InferenceSession(resnet_onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = next(iter(self.session.get_inputs())).name
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def _prepare_batch(self, patches: list) -> np.ndarray:
        batch = []
        for patch in patches:
            resized = cv2.resize(patch, (224, 224), interpolation=cv2.INTER_LINEAR)
            img = resized.astype(np.float32) / 255.0
            img = (img - self.mean) / self.std
            img = np.transpose(img, (2, 0, 1))
            batch.append(img)
        return np.stack(batch, axis=0)

    def _make_overlay(self, image_rgb: np.ndarray, heatmap: np.ndarray, mode: str = "clogged") -> np.ndarray:
        img_f = image_rgb.astype(np.float32)
        if mode == "clogged":
            # Наложение серого цвета (без фильтра Гаусса)
            color_layer = np.full_like(img_f, 70.0)
            alpha = (heatmap * 0.68)[:, :, None]
        else:
            # Наложение в градациях зелёного: чем увереннее чистая кожа, тем менее прозрачный зелёный
            color_layer = np.zeros_like(img_f)
            color_layer[:, :, 0] = 34.0
            color_layer[:, :, 1] = 197.0
            color_layer[:, :, 2] = 94.0
            alpha = (heatmap * 0.75)[:, :, None]

        blended = img_f * (1.0 - alpha) + color_layer * alpha
        return np.clip(blended, 0, 255).astype(np.uint8)

    def analyze(
        self,
        image_rgb: np.ndarray,
        skin_mask: np.ndarray,
        patch_size: int = 96,
        stride: int = 48,
        min_skin_ratio: float = 1.0,
        prob_threshold: float = 0.90,
        display_mode: str = "clogged",
        clogged_class_idx: int = 1,
        batch_size: int = 32,
    ):
        h, w = image_rgb.shape[:2]
        skin_bin = (skin_mask > 0).astype(np.float32)

        patches, coords = [], []
        ys, xs = np.where(skin_bin > 0)
        if len(ys) == 0:
            return image_rgb.copy(), {"patches_analyzed": 0, "target_percent": 0.0}

        y_start, y_end = max(0, ys.min() - patch_size // 2), min(h, ys.max() + patch_size // 2)
        x_start, x_end = max(0, xs.min() - patch_size // 2), min(w, xs.max() + patch_size // 2)

        for y in range(y_start, y_end - patch_size + 1, stride):
            for x in range(x_start, x_end - patch_size + 1, stride):
                mask_crop = skin_bin[y:y + patch_size, x:x + patch_size]
                if np.mean(mask_crop) >= min_skin_ratio:
                    patches.append(image_rgb[y:y + patch_size, x:x + patch_size])
                    coords.append((y, x))

        if not patches:
            return image_rgb.copy(), {"patches_analyzed": 0, "target_percent": 0.0}

        target_probs_all = []
        for i in range(0, len(patches), batch_size):
            batch_tensor = self._prepare_batch(patches[i:i + batch_size])
            logits, = self.session.run(None, {self.input_name: batch_tensor})
            probs_matrix = softmax(logits)
            p_clogged = probs_matrix[:, clogged_class_idx]
            if display_mode == "clogged":
                target_probs_all.extend(p_clogged.tolist())
            else:
                target_probs_all.extend((1.0 - p_clogged).tolist())

        # Равномерное усреднение перекрывающихся окон (без фильтра Гаусса)
        prob_sum = np.zeros((h, w), dtype=np.float32)
        weight_sum = np.zeros((h, w), dtype=np.float32)
        flat_window = np.ones((patch_size, patch_size), dtype=np.float32)

        for (y, x), prob in zip(coords, target_probs_all):
            effective_prob = prob if prob >= prob_threshold else 0.0
            prob_sum[y:y + patch_size, x:x + patch_size] += effective_prob * flat_window
            weight_sum[y:y + patch_size, x:x + patch_size] += flat_window

        heatmap = np.divide(prob_sum, weight_sum, out=np.zeros_like(prob_sum), where=weight_sum > 0) * skin_bin
        overlay_rgb = self._make_overlay(image_rgb, heatmap, mode=display_mode)

        total_skin_px = np.sum(skin_bin > 0)
        active_px = np.sum((heatmap >= prob_threshold) & (skin_bin > 0))
        target_percent = (active_px / total_skin_px * 100.0) if total_skin_px > 0 else 0.0

        return overlay_rgb, {
            "patches_analyzed": len(patches),
            "target_percent": round(float(target_percent), 1),
        }
