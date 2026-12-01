import cv2
import numpy as np
import onnxruntime as ort


def softmax(logits: np.ndarray) -> np.ndarray:
    exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


class PoreAnalyzerPipeline:
    def __init__(self, resnet_onnx_path: str):
        self.session = ort.InferenceSession(resnet_onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def _prepare_batch(self, patches: list[np.ndarray]) -> np.ndarray:
        batch = []
        for patch in patches:
            resized = cv2.resize(patch, (224, 224), interpolation=cv2.INTER_LINEAR)
            img = resized.astype(np.float32) / 255.0
            img = (img - self.mean) / self.std
            img = np.transpose(img, (2, 0, 1))
            batch.append(img)
        return np.stack(batch, axis=0)

    def analyze(
        self,
        image_rgb: np.ndarray,
        skin_mask: np.ndarray,
        patch_size: int = 96,
        stride: int = 48,
        min_skin_ratio: float = 0.85,
        prob_threshold: float = 0.55,
        clogged_class_idx: int = 1,
        batch_size: int = 32,
    ):
        h, w = image_rgb.shape[:2]
        skin_bin = (skin_mask > 0).astype(np.float32)

        patches, coords = [], []
        ys, xs = np.where(skin_bin > 0)
        if len(ys) == 0:
            empty = np.zeros((h, w), dtype=np.uint8)
            return empty, image_rgb.copy(), {"patches_analyzed": 0, "clogged_percent": 0.0}

        y_start, y_end = max(0, ys.min() - patch_size // 2), min(h, ys.max() + patch_size // 2)
        x_start, x_end = max(0, xs.min() - patch_size // 2), min(w, xs.max() + patch_size // 2)

        for y in range(y_start, y_end - patch_size + 1, stride):
            for x in range(x_start, x_end - patch_size + 1, stride):
                mask_crop = skin_bin[y:y + patch_size, x:x + patch_size]
                if np.mean(mask_crop) >= min_skin_ratio:
                    patches.append(image_rgb[y:y + patch_size, x:x + patch_size])
                    coords.append((y, x))

        if not patches:
            empty = np.zeros((h, w), dtype=np.uint8)
            return empty, image_rgb.copy(), {"patches_analyzed": 0, "clogged_percent": 0.0}

        probs_all = []
        for i in range(0, len(patches), batch_size):
            batch_tensor = self._prepare_batch(patches[i:i + batch_size])
            logits, = self.session.run(None, {self.input_name: batch_tensor})
            probs = softmax(logits)[:, clogged_class_idx]
            probs_all.extend(probs.tolist())

        prob_sum = np.zeros((h, w), dtype=np.float32)
        weight_sum = np.zeros((h, w), dtype=np.float32)

        g1d = cv2.getGaussianKernel(patch_size, patch_size * 0.35)
        gauss_window = (g1d @ g1d.T).astype(np.float32)

        for (y, x), prob in zip(coords, probs_all):
            effective_prob = prob if prob >= prob_threshold else 0.0
            prob_sum[y:y + patch_size, x:x + patch_size] += effective_prob * gauss_window
            weight_sum[y:y + patch_size, x:x + patch_size] += gauss_window

        heatmap = np.divide(prob_sum, weight_sum, out=np.zeros_like(prob_sum), where=weight_sum > 0)
        heatmap = heatmap * skin_bin
        gray_mask = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)

        overlay_rgb = image_rgb.copy()
        red_layer = np.zeros_like(image_rgb, dtype=np.float32)
        red_layer[:, :, 0] = 255.0
        alpha = (heatmap * 0.55)[:, :, None]
        overlay_rgb = (overlay_rgb.astype(np.float32) * (1.0 - alpha) + red_layer * alpha).astype(np.uint8)

        total_skin_px = np.sum(skin_bin > 0)
        clogged_px = np.sum((heatmap >= prob_threshold) & (skin_bin > 0))
        clogged_percent = (clogged_px / total_skin_px * 100.0) if total_skin_px > 0 else 0.0

        return gray_mask, overlay_rgb, {
            "patches_analyzed": len(patches),
            "clogged_percent": round(float(clogged_percent), 1),
        }
