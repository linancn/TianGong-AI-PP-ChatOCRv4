from __future__ import annotations

from collections.abc import Iterable as IterableABC
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from paddleocr import PPChatOCRv4Doc


@dataclass
class SealText:
    """Structured seal text prediction."""

    text: str
    score: float
    polygon: Optional[List[List[float]]]
    bbox: Optional[List[float]]


class SealRecognizer:
    """Lightweight wrapper around PP-ChatOCRv4 for stamp/seal extraction."""

    def __init__(
        self,
        paddlex_config: Optional[Union[str, Path]] = None,
        pipeline_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        kwargs: Dict[str, Any] = {}
        if paddlex_config is not None:
            kwargs["paddlex_config"] = str(Path(paddlex_config).expanduser())
        if pipeline_kwargs:
            kwargs.update(pipeline_kwargs)
        self._pipeline = PPChatOCRv4Doc(**kwargs)

    def recognize(
        self,
        image_path: Union[str, Path],
        *,
        visualize_dir: Optional[Union[str, Path]] = None,
    ) -> List[SealText]:
        """Run seal recognition on a single image."""
        sample_path = str(Path(image_path).expanduser())
        results = self._pipeline.visual_predict(
            input=sample_path,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_common_ocr=False,
            use_seal_recognition=True,
            use_table_recognition=False,
            use_formula_recognition=False,
        )

        predictions: List[SealText] = []
        seen: set[tuple[Any, ...]] = set()

        for result in results:
            seal_entries = self._get_from_mapping(result, "seal_res_list")
            self._extend_with_dedupe(predictions, seen, seal_entries)

            layout_vis = self._get_from_mapping(result, "layout_parsing_result")
            if layout_vis is not None:
                layout_seal_entries = self._get_from_mapping(layout_vis, "seal_res_list")
                self._extend_with_dedupe(predictions, seen, layout_seal_entries)

            if visualize_dir is not None and layout_vis is not None:
                save_dir = Path(visualize_dir).expanduser()
                save_dir.mkdir(parents=True, exist_ok=True)
                if hasattr(layout_vis, "save_to_img"):
                    layout_vis.save_to_img(str(save_dir))
                if hasattr(layout_vis, "save_to_json"):
                    layout_vis.save_to_json(str(save_dir))

        return predictions

    @staticmethod
    def _parse_seal_results(
        seal_res_list: Optional[Iterable[Dict[str, Any]]],
    ) -> List[SealText]:
        if not seal_res_list:
            return []

        predictions: List[SealText] = []
        for seal_res in seal_res_list:
            texts = SealRecognizer._ensure_list(
                SealRecognizer._get_from_mapping(seal_res, "rec_texts")
            )
            scores = SealRecognizer._ensure_list(
                SealRecognizer._get_from_mapping(seal_res, "rec_scores")
            )
            polygons_raw = SealRecognizer._ensure_list(
                SealRecognizer._get_from_mapping(seal_res, "rec_polys")
            )
            boxes_raw = SealRecognizer._ensure_list(
                SealRecognizer._get_from_mapping(seal_res, "rec_boxes")
            )

            polygons = [
                SealRecognizer._to_serializable(poly) for poly in polygons_raw
            ]
            boxes = [SealRecognizer._to_serializable(box) for box in boxes_raw]

            for idx, text in enumerate(texts):
                score = float(scores[idx]) if idx < len(scores) else 0.0
                polygon = polygons[idx] if idx < len(polygons) else None
                bbox = boxes[idx] if idx < len(boxes) else None
                predictions.append(
                    SealText(text=text, score=score, polygon=polygon, bbox=bbox)
                )

        return predictions

    @staticmethod
    def _to_serializable(value: Any) -> Optional[List[Any]]:
        if value is None:
            return None
        if hasattr(value, "tolist"):
            return value.tolist()
        if isinstance(value, (list, tuple)):
            return [SealRecognizer._to_serializable(item) for item in value]
        if isinstance(value, IterableABC) and not isinstance(value, (str, bytes)):
            return [SealRecognizer._to_serializable(item) for item in value]
        return value

    @staticmethod
    def _get_from_mapping(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    @staticmethod
    def _ensure_list(value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
        if isinstance(value, IterableABC) and not isinstance(value, (str, bytes)):
            return list(value)
        return [value]

    def _extend_with_dedupe(
        self,
        predictions: List[SealText],
        seen: set[tuple[Any, ...]],
        seal_res_list: Optional[Iterable[Any]],
    ) -> None:
        for pred in self._parse_seal_results(seal_res_list):
            key = (
                pred.text,
                tuple(pred.bbox) if pred.bbox is not None else None,
                tuple(tuple(point) for point in pred.polygon)
                if pred.polygon is not None
                else None,
            )
            if key in seen:
                continue
            seen.add(key)
            predictions.append(pred)


def recognize_seals(
    image_path: Union[str, Path],
    *,
    paddlex_config: Optional[Union[str, Path]] = None,
    pipeline_kwargs: Optional[Dict[str, Any]] = None,
    visualize_dir: Optional[Union[str, Path]] = None,
) -> List[SealText]:
    """Convenience function for one-off predictions."""
    recognizer = SealRecognizer(
        paddlex_config=paddlex_config,
        pipeline_kwargs=pipeline_kwargs,
    )
    return recognizer.recognize(
        image_path=image_path,
        visualize_dir=visualize_dir,
    )
