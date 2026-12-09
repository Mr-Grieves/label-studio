"""The model, hand-label roles and stretches, and reading saved labels."""

import logging
import os
import threading
from collections import OrderedDict
from contextlib import nullcontext
from datetime import datetime
from typing import Callable

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from label_studio_sdk import LabelStudio
from sam2.build_sam import build_sam2_video_predictor

logger = logging.getLogger(__name__)

# The checkpoint, from huggingface.co/wanglab/MedSAM2: MedSAM2_US_Heart.pt is fine-tuned on
# echocardiography, and rounds off thin, sharp-edged shapes; MedSAM2_latest.pt is the general model.
CHECKPOINT = os.getenv("MEDSAM2_CHECKPOINT", "MedSAM2_US_Heart.pt")
MODEL_CONFIG = os.getenv("MEDSAM2_CONFIG", "configs/sam2.1_hiera_t512.yaml")  # inside MedSAM2's sam2 package
DEVICE = os.getenv("DEVICE") or None  # None: CUDA, else Apple MPS, else CPU
STATE_CACHE_SIZE = int(os.getenv("STATE_CACHE_SIZE", 2))  # videos kept loaded on the device
CORRECTIONS_CACHE_SIZE = 256  # (task, label) pairs whose corrective clicks are remembered
KEEP_LARGEST = os.getenv("KEEP_LARGEST", "true").lower() == "true"  # one piece per frame

OBJ_ID = 1  # one object per propagation: the clicked label's


def base_label(label: str) -> str:
    """A label without its bracketed suffix: "Effusion [SAM]" -> "Effusion"."""
    return label.rsplit(" [", 1)[0] if label.endswith("]") else label


FIRST, MIDDLE, LAST, SAM = "[First]", "[Middle]", "[Last]", "[SAM]"


def role(label: str) -> str:
    """A hand label's role from its suffix: "LV [First]" -> "[First]"; any other suffix -> "[Middle]"."""
    suffix = label[len(base_label(label)):].strip()
    return suffix if suffix in (FIRST, LAST) else MIDDLE


def stretches(roles: dict, n_frames: int) -> tuple[list[tuple[int, int]], list[str]]:
    """The stretches of frames where the structure is visible, as (first, last) pairs, from the hand
    labels' roles ({frame: {"[First]", "[Middle]", "[Last]"}}), plus warnings about inconsistencies.

    Walking through the frames: a stretch starts at a [First] -- or at frame 0 if the first hand label
    is a [Middle] or [Last] -- and ends at a [Last], or at the end of the cine. So only [Middle] labels
    give the whole cine; [Last] then [First] gives the start to [Last], then [First] to the end.
    A [First] inside a stretch is treated as a [Middle]; a [Middle] or [Last] after a stretch has ended
    starts a new one just after that end.
    """
    order = {FIRST: 0, MIDDLE: 1, LAST: 2}  # on one frame: a stretch that starts and ends there
    events = sorted((f, order[r], r) for f, rs in roles.items() for r in rs)
    result, warnings = [], []
    start, last_end = None, -1
    for i, (frame, _, r) in enumerate(events):
        if start is None:
            if r == FIRST:
                start = frame
            else:
                # The stretch began before this label: at the start of the cine, or after the last end
                start = last_end + 1
                if i:  # not the first label: the structure came back without a [First]
                    warnings.append(f"{r} on frame {frame} after the [Last] on frame {last_end}: assuming it reappears on frame {start}")
        elif r == FIRST:
            warnings.append(f"[First] on frame {frame} while already visible since frame {start}: treated as [Middle]")
        if r == LAST:
            result.append((start, frame))
            start, last_end = None, frame
    if start is not None:
        result.append((start, n_frames - 1))
    return result, warnings


def largest_component(mask: np.ndarray) -> np.ndarray:
    """The largest 8-connected component of a binary mask, as a bool mask (all False if empty)."""
    n, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    return components == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


class LRUCache:
    """A small least-recently-used cache. Not thread-safe: used under MedSam2Handler's lock."""

    def __init__(self, size: int):
        self.size = size
        self.items = OrderedDict()

    def get(self, key):
        if key not in self.items:
            return None
        self.items.move_to_end(key)
        return self.items[key]

    def put(self, key, value):
        self.items[key] = value
        self.items.move_to_end(key)
        while len(self.items) > self.size:
            self.items.popitem(last=False)


class MedSam2Handler:
    """The model and the loaded cines, shared by every request (label-studio-ml makes a NewModel per request).

    The predictor and its inference states aren't thread-safe, so whoever runs the model holds `lock`.
    """

    def __init__(self):
        checkpoint = hf_hub_download(repo_id="wanglab/MedSAM2", filename=CHECKPOINT)
        self.predictor = build_sam2_video_predictor(
            MODEL_CONFIG,
            checkpoint,
            device=DEVICE,
            # A frame given corrective clicks becomes a conditioning frame, kept in memory for every frame
            # like a hand label, as MedSAM2 was fine-tuned (sam2.1_hiera_tiny_finetune512.yaml). SAM2's
            # inference default only keeps it among the last few frames tracked.
            hydra_overrides_extra=["++model.add_all_frames_to_correct_as_cond=true"],
        )
        self.device = self.predictor.device
        logger.info(f"MedSAM2 {CHECKPOINT} loaded on {self.device}")
        self.record_confidence()
        self.states = LRUCache(STATE_CACHE_SIZE)  # task id -> its video.Video
        # (task id, label) -> (the hand labels' fingerprint, corrections): the corrective clicks so far.
        self.corrections = LRUCache(CORRECTIONS_CACHE_SIZE)
        self.lock = threading.Lock()

    def record_confidence(self):
        """Keeps the mask decoder's confidence on each frame it runs on, one value per object: its
        predicted IoU in `ious` ({frame: [IoU]}), and its object score (a logit: above 0, the object
        is there) in `object_scores` ({frame: [logit]}).

        SAM2's video predictor discards the IoU estimate, so the two model calls involved are wrapped:
        one tells which frame is running, the other gives both numbers (for the best candidate mask,
        the one SAM2 keeps). Hand-labelled frames get neither: SAM2 takes their mask as it is.
        """
        self.ious, self.object_scores = {}, {}
        model, running = self.predictor, {}
        run_frame, sam_heads = model._run_single_frame_inference, model._forward_sam_heads

        def run_frame_recorded(*args, **kwargs):
            running["frame"] = kwargs.get("frame_idx")
            return run_frame(*args, **kwargs)

        def sam_heads_recorded(*args, **kwargs):
            outputs = sam_heads(*args, **kwargs)
            frame = running.get("frame")
            self.ious[frame] = outputs[2].max(-1).values.float().tolist()  # outputs[2]: the IoU estimates
            self.object_scores[frame] = outputs[6][:, 0].float().tolist()  # outputs[6]: the object score logits
            return outputs

        model._run_single_frame_inference = run_frame_recorded
        model._forward_sam_heads = sam_heads_recorded

    def init_state(self, frame_folder: str) -> dict:
        """A SAM2 inference state for a folder of "<frame index>.jpg" files: the frames, resized and
        normalized (on the device on CUDA, else kept in CPU memory)."""
        return self.predictor.init_state(video_path=frame_folder, offload_video_to_cpu=self.device.type != "cuda")

    def autocast(self):
        """bfloat16 on CUDA, as MedSAM2's own inference scripts run; full precision elsewhere."""
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.device.type == "cuda" else nullcontext()

    def propagate(self, state: dict, seeds: list[dict], track: tuple = (None, None)) -> list[dict]:
        """Masks for the tracked frames, from scratch, for several objects in one pass (the image
        encoder runs once per frame for all of them): per object, {frame: (H, W) bool mask}.

        seeds: per object, {frame: (H, W) bool mask}, its hand labels. Every object needs a mask on
        the same frames: in this SAM2, a frame with a mask for one object is a conditioning frame for
        all of them. An empty mask tells SAM2 the object is absent on that frame.
        track: (first, last) frames to track, None for the start/end of the video.
        """
        with torch.inference_mode(), self.autocast():
            self.predictor.reset_state(state)
            for obj, obj_seeds in enumerate(seeds):
                for frame, mask in obj_seeds.items():
                    self.predictor.add_new_mask(state, frame_idx=frame, obj_id=OBJ_ID + obj, mask=mask)
            self.ious.clear()
            self.object_scores.clear()
            masks = self.propagate_both_ways(state, min(seeds[0]), *track)
            return [{frame: m[obj] for frame, m in masks.items()} for obj in range(len(seeds))]

    def propagate_both_ways(
        self,
        state: dict,
        start: int,
        first: int | None = None,
        last: int | None = None,
        on_frame: Callable[[int, np.ndarray], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
        stop_after_lost: int | None = None,
    ) -> dict:
        """One continuous forward pass from `start` (the first prompted frame), and a backward pass
        from it for the frames before it. Call under `lock`, in inference mode.

        Every prompted frame -- hand-labelled or clicked -- is a conditioning frame, and SAM2 attends to
        all of them (before and after) on every frame it tracks, so one forward pass already uses every
        prompt at once. The two passes only meet on a prompted frame, so masks don't jump where one pass
        hands over to the other.

        on_frame(frame, mask) is called once per frame as soon as it's tracked; `cancelled()` stops both
        passes; stop_after_lost stops a pass after that many empty masks in a row. Both use the first
        object's mask. Returns {frame: (objects, H, W) bool masks}.
        """
        masks = {}
        for reverse in (False, True):
            # Stop at `last` going forwards and `first` going backwards (None: the end of the cine)
            end = first if reverse else last
            lost = 0
            for frame, _, logits in self.predictor.propagate_in_video(
                state,
                start_frame_idx=start,
                max_frame_num_to_track=None if end is None else abs(start - end),
                reverse=reverse,
            ):
                if cancelled and cancelled():
                    return masks
                if frame in masks:
                    continue  # `start`, already tracked by the forward pass
                masks[frame] = (logits[:, 0] > 0).cpu().numpy()
                mask = masks[frame][0]
                if on_frame:
                    on_frame(frame, mask)
                lost = 0 if mask.any() else lost + 1
                if stop_after_lost and lost >= stop_after_lost:
                    break
        return masks


def saved_result(task_id: int) -> list[dict]:
    """The result of the task's most recently updated annotation or draft."""
    saved = saved_results(task_id)
    return (max(saved, key=lambda s: s[0])[1] or []) if saved else []


def saved_results(task_id: int) -> list[tuple]:
    """(updated at, result) for each of the task's annotations and drafts.

    Drafts count, so a cine can be propagated and corrected before the annotation is submitted.
    Label Studio autosaves the draft as you label; the backend can't tell who's clicking, so with
    several people on one task it uses whoever saved last.
    """
    client = LabelStudio(base_url=os.environ["LABEL_STUDIO_URL"], api_key=os.environ["LABEL_STUDIO_API_KEY"])
    saved = [(a.updated_at, a.result) for a in client.annotations.list(id=task_id) if not a.was_cancelled]
    # The SDK has no call for a task's drafts (and the task's own `drafts` field leaves them out),
    # so they're fetched with its authenticated HTTP client.
    drafts = client._client_wrapper.httpx_client.request(f"api/tasks/{task_id}/drafts", method="GET")
    drafts.raise_for_status()
    saved += [(datetime.fromisoformat(d["updated_at"]), d.get("result")) for d in drafts.json()]
    return saved
