"""Label Studio ML backend for MedSAM2: propagate hand-labelled polygons through a video.

MedSAM2 (github.com/bowang-lab/MedSAM2: SAM2.1-tiny fine-tuned on medical images) runs out of the
box. It's SAM2's video predictor: hand-labelled masks and corrective clicks are prompts on their
frames, propagated forwards and backwards through the video. See video.py for the project setup and
the requests.
"""

import logging
import os

from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.response import ModelResponse

import video
from core import CHECKPOINT, MedSam2Handler

logger = logging.getLogger(__name__)


class NewModel(LabelStudioMLBase):
    """MedSAM2: propagates the hand-labelled polygons through the video, steered by corrective clicks."""

    handler: MedSam2Handler | None = None  # created on the first request, then shared

    def setup(self):
        self.set("model_version", f"medsam2-{os.path.splitext(CHECKPOINT)[0]}")

    @classmethod
    def get_handler(cls) -> MedSam2Handler:
        if cls.handler is None:
            cls.handler = MedSam2Handler()
        return cls.handler

    def predict(self, tasks: list[dict], context: dict | None = None, **kwargs) -> ModelResponse:
        if not video.is_video_project(self.label_interface):
            logger.warning("The project has no <VideoVectorLabels> on a <Video>: nothing to do.")
            return ModelResponse(predictions=[])
        return video.predict(self, tasks, context)
