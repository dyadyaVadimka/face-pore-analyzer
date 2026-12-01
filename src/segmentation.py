import cv2
import numpy as np
import onnxruntime as ort


class FaceSkinSegmenter:
    def __init__(self, onnx_path: str):
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs().name
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def _preprocess(self, image_rgb: np.ndarray) -> np.ndarray:
        resized = cv2.resize(image_rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
        img = resized.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = np.transpose(img, (2, 0, 1))
        return np.expand_dims(img, axis=0)

    def _extract_nostrils_mask(
        self, image_rgb: np.ndarray, nose_mask: np.ndarray, nostril_percentile: int = 22
    ) -> np.ndarray:
        nostrils_mask = np.zeros_like(nose_mask, dtype=np.uint8)
        ys, xs = np.where(nose_mask > 0)
        if len(ys) == 0:
            return nostrils_mask

        y_min, y_max = ys.min(), ys.max()
        x_min, x_max = xs.min(), xs.max()
        nose_h = y_max - y_min

        lower_y_start = int(y_min + 0.62 * nose_h)
        lower_nose_zone = np.zeros_like(nose_mask, dtype=np.uint8)
        lower_nose_zone[lower_y_start:y_max + 1, x_min:x_max + 1] = nose_mask[lower_y_start:y_max + 1, x_min:x_max + 1]

        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        zone_pixels = gray[lower_nose_zone > 0]
        if len(zone_pixels) < 20:
            return nostrils_mask

        adaptive_thresh = min(np.percentile(zone_pixels, nostril_percentile), 115)
        raw_nostrils = ((gray <= adaptive_thresh) & (lower_nose_zone > 0)).astype(np.uint8) * 255

        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        raw_nostrils = cv2.morphologyEx(raw_nostrils, cv2.MORPH_CLOSE, kernel_close)
        nostrils_mask = cv2.dilate(raw_nostrils, kernel_dilate, iterations=1)
        return nostrils_mask

    def get_clean_skin_mask(
        self,
        image_rgb: np.ndarray,
        erosion_px: int = 5,
        eye_dilate_ratio: float = 0.045,
        nostril_percentile: int = 22,
    ):
        h, w = image_rgb.shape[:2]
        inp = self._preprocess(image_rgb)
        logits, = self.session.run(None, {self.input_name: inp})
        parsing = np.argmax(logits, axis=0).astype(np.uint8)
        parsing_full = cv2.resize(parsing, (w, h), interpolation=cv2.INTER_NEAREST)

        skin_mask = (parsing_full == 1).astype(np.uint8) * 255
        nose_mask = (parsing_full == 10).astype(np.uint8) * 255

        # Расширяем область глаз (классы 4 и 5), чтобы исключить ресницы
        eyes_mask = ((parsing_full == 4) | (parsing_full == 5)).astype(np.uint8) * 255
        eye_pad = max(9, int(min(h, w) * eye_dilate_ratio))
        if eye_pad % 2 == 0:
            eye_pad += 1
        kernel_eye = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (eye_pad, eye_pad))
        eyes_dilated = cv2.dilate(eyes_mask, kernel_eye, iterations=1)

        # Вырезаем ноздри из маски носа
        nostrils_mask = self._extract_nostrils_mask(image_rgb, nose_mask, nostril_percentile=nostril_percentile)
        nose_without_nostrils = cv2.bitwise_and(nose_mask, cv2.bitwise_not(nostrils_mask))

        combined_skin = cv2.bitwise_or(skin_mask, nose_without_nostrils)
        combined_skin = cv2.bitwise_and(combined_skin, cv2.bitwise_not(eyes_dilated))

        if erosion_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion_px, erosion_px))
            combined_skin = cv2.erode(combined_skin, k, iterations=1)

        return combined_skin, nostrils_mask
