"""Video mode: MedSAM2 on a <Video> with <VideoVectorLabels> polygons.

    <Video name="video" value="$video" frameRate="10"/>
    <VideoVectorLabels name="polygon-labels" toName="video" closable="true">
      <Label value="Fluid"/>
    </VideoVectorLabels>

A VideoVectorLabels region is one shape through time: a `sequence` of keyframes, each
{frame, enabled, closed, vertices}. Label Studio numbers frames from 1 and draws a region from a
keyframe up to the next one (moving the vertices linearly in between), until a keyframe with
`enabled: false`, which is the last frame of that stretch.

Hand labels are the polygons you draw: the keyframes of every region of the label, from the task's
most recent saved annotation or draft, except MedSAM2's own regions -- a "<label> [SAM]" label, or
any tracked region (an enabled keyframe followed by a keyframe on the very next frame). The
"[First]", "[Middle]" and "[Last]" suffixes split the video into stretches (core.stretches); a plain
label is a "[Middle]".

Two ways to run it:

1. Batch: "Batch Predictions" in the Data Manager, with the connection not interactive. The predictions
   are made in the background and saved through Label Studio's API. The prediction has one region
   per label, with a polygon keyframe on every complete frame: one where the labels MedSAM2 finds
   (each label above its own threshold, set per task) are exactly those of the nearest hand-labelled
   frame (the hand-drawn polygon itself on hand-labelled frames).
   All labels are tracked together, in one pass. On a frame with hand labels, a label without one
   counts as absent, so draw every visible structure on every frame you label.

2. Interactive: Label Studio's own ML tool on the video (Auto-Annotation on). It asks this backend
   what it supports (event "capabilities"), loads the video (event "prewarm"), sends clicks on the
   current frame for a preview mask (no event), and on Track Forward / Backward / Both starts
   tracking (event "track") and collects each frame's mask (event "track_progress"), which it
   turns into the keyframes of one new region.
   - With hand labels, the clicks are corrections: the preview is that frame refined from MedSAM2's
     propagation of the hand labels, and Track propagates the hand labels plus every correction
     tracked so far (they're remembered until the hand labels change, or you click a hand-labelled
     frame), over the stretch the clicked frame is in.
   - Without hand labels (or clicks far from them), it's plain click-to-segment, and Track follows the
     structure from the clicked frame until it's lost.
   Label Studio doesn't send the selected label, so the hand labels used are the label's whose
   nearest hand label is close to the positive clicks (any distance if the control has one label).
"""

import base64
import json
import logging
import os
import tempfile
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from uuid import uuid4

import cv2
import numpy as np
import torch
from label_studio_ml.response import ModelResponse
from label_studio_sdk import LabelStudio

from chart import save_chart
from core import (
    CHECKPOINT,
    KEEP_LARGEST,
    OBJ_ID,
    SAM,
    MedSam2Handler,
    base_label,
    largest_component,
    role,
    saved_result,
    stretches,
)

logger = logging.getLogger(__name__)

POLYGON_TOLERANCE = float(os.getenv("POLYGON_TOLERANCE", 6))  # px a predicted polygon may stray from the mask
LOST_FRAMES = int(os.getenv("LOST_FRAMES", 3))  # without hand labels, tracking stops after this many empty frames
DEBUG_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug")  # batch charts, <task id>.png
NEAR_HAND = 3  # batch: frames this near a hand-labelled frame set each label's object score threshold
LABEL_MATCH_MARGIN = float(os.getenv("LABEL_MATCH_MARGIN", 0.15))  # x the video's size: clicks this near a hand label use it
DEFAULT_FRAME_RATE = 24.0  # Label Studio's, for a <Video> without frameRate

TRACK_WAIT_SECONDS = 5.0  # a track_progress request waits this long for the first new frame
TRACK_BATCH_SECONDS = 0.25  # ... then this long for more, to send them together
TRACK_MAX_BATCH = 32
TRACK_SESSION_TTL = 600.0


# --- the project and the video -------------------------------------------------------------------


@dataclass
class VideoConfig:
    from_name: str  # the VideoVectorLabels control
    to_name: str  # the Video object
    value: str  # the task data key holding the video URL
    frame_rate: str  # the Video's frameRate attribute: a number, "$<data key>", or ""
    labels: list[str]


def video_config(label_interface) -> VideoConfig | None:
    """The project's VideoVectorLabels control on a Video, if it has one."""
    for control in label_interface.controls:
        if control.tag != "VideoVectorLabels" or not control.to_name:
            continue
        obj = label_interface.get_object(control.to_name[0])
        if obj.tag == "Video":
            return VideoConfig(
                control.name, obj.name, obj.value_name,
                obj.attr.get("frameRate") or obj.attr.get("framerate") or "", list(control.labels or []),
            )
    return None


def is_video_project(label_interface) -> bool:
    return video_config(label_interface) is not None


@dataclass
class Video:
    """A loaded video, and what its SAM2 inference state holds."""

    state: dict
    fps: float  # the file's frame rate
    n: int
    width: int
    height: int
    # What the state was last propagated from: (label, hand labels' fingerprint, stretch, corrections)
    prepared: tuple | None = None
    # A preview's clicks on top of that, not yet tracked: (frame, Prompt)
    preview: tuple | None = None


def load_video(handler: MedSam2Handler, task_id: int, path: str) -> Video:
    """The task's video, decoded and loaded into a SAM2 inference state, cached. Call under handler.lock."""
    video = handler.states.get(task_id)
    if video is None:
        capture = cv2.VideoCapture(path)
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        # SAM2 reads a video from a folder of "<frame index>.jpg" files.
        with tempfile.TemporaryDirectory() as folder:
            n = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                cv2.imwrite(os.path.join(folder, f"{n:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                n += 1
            capture.release()
            if not n:
                raise RuntimeError(f"Couldn't decode any frame of task {task_id}'s video")
            state = handler.init_state(folder)
        video = Video(state, fps, n, state["video_width"], state["video_height"])
        handler.states.put(task_id, video)
        logger.info(f"Task {task_id}: loaded {n} frames, {video.width}x{video.height} at {fps:g} fps")
    return video


class Frames:
    """Label Studio's frame numbers (from 1, at the <Video>'s frameRate) <-> the file's frame indices."""

    def __init__(self, video: Video, config: VideoConfig, task: dict):
        rate = config.frame_rate
        if rate.startswith("$"):
            rate = str(task["data"].get(rate[1:], ""))
        try:
            self.ls_fps = float(rate)
        except ValueError:
            self.ls_fps = DEFAULT_FRAME_RATE
        self.fps = video.fps or self.ls_fps
        self.n = video.n
        if abs(self.fps - self.ls_fps) > 0.01 * self.fps:
            logger.warning(
                f"The video runs at {self.fps:g} fps but the <Video> tag's frameRate is {self.ls_fps:g}: "
                "Label Studio's frame numbers won't match the video's frames one to one."
            )

    def index(self, ls_frame: int) -> int:
        return min(self.n - 1, max(0, round((ls_frame - 1) / self.ls_fps * self.fps)))

    def ls_frame(self, index: int) -> int:
        return round(index / self.fps * self.ls_fps) + 1

    def time_ms(self, index: int) -> float:
        return index / self.fps * 1000

    def from_context(self, context: dict) -> int:
        """The frame the user is on: from the player's time (exact whatever the frame rates), else its frame number."""
        if context.get("time_ms") is not None:
            return min(self.n - 1, max(0, round(context["time_ms"] / 1000 * self.fps)))
        return self.index(int(context.get("frame") or 1))

    @property
    def ls_count(self) -> int:
        return round(self.n / self.fps * self.ls_fps)


# --- hand labels -----------------------------------------------------------------------------------


@dataclass
class HandLabel:
    frame: int  # the video frame index
    label: str
    vertices: list[dict]  # as saved: {x, y} in % of the video's size
    mask: np.ndarray


def polygon_mask(vertices: list[dict], width: int, height: int) -> np.ndarray:
    points = np.array([[v["x"], v["y"]] for v in vertices], dtype=np.float32) / 100 * [width, height]
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
    return mask.astype(bool)


def tracked(keyframes: list[dict]) -> bool:
    """Whether a region is MedSAM2's: one of its keyframes stays shown up to a keyframe on the very next frame.
    A tracked region has one per frame; a drawn one has keyframes only where you edited it."""
    keyframes = sorted(keyframes, key=lambda k: k["frame"])
    return any(a.get("enabled") and b["frame"] == a["frame"] + 1 for a, b in zip(keyframes, keyframes[1:]))


def region_labels(result: dict) -> list[str]:
    value = result.get("value", {})
    return value.get("videovectorlabels") or value.get("labels") or []


def hand_labels(saved: list[dict], config: VideoConfig, frames: Frames, video: Video) -> dict[str, list[HandLabel]]:
    """The hand-drawn polygons in a saved result, by label without suffix."""
    by_label = {}
    for result in saved:
        if result.get("type") != "videovectorlabels" or result.get("from_name") != config.from_name:
            continue
        labels = region_labels(result)
        if not labels or labels[0].endswith(SAM):
            continue
        keyframes = [k for k in result["value"].get("sequence", []) if len(k.get("vertices") or []) >= 3]
        if tracked(keyframes):
            continue
        for keyframe in keyframes:
            by_label.setdefault(base_label(labels[0]), []).append(HandLabel(
                frames.index(keyframe["frame"]), labels[0], keyframe["vertices"],
                polygon_mask(keyframe["vertices"], video.width, video.height),
            ))
    return by_label


@dataclass
class Target:
    """What a propagation is about: one label's hand labels, and the stretch of frames to cover."""

    label: str | None  # without suffix; None: no hand labels, clicks only
    seeds: dict = field(default_factory=dict)  # {frame: mask}, in the stretch
    stretch: tuple = (0, 0)
    fingerprint: str = ""


def targets(labels: list[HandLabel], n: int, base: str) -> list[Target]:
    """One Target per stretch the label's hand labels make (see core.stretches)."""
    seeds, roles = {}, {}
    for h in labels:
        seeds[h.frame] = seeds[h.frame] | h.mask if h.frame in seeds else h.mask
        roles.setdefault(h.frame, set()).add(role(h.label))
    visible, warnings = stretches(roles, n)
    for warning in warnings:
        logger.warning(f"{base!r}: {warning}")
    fingerprint = json.dumps(sorted(
        (h.frame, h.label, [(round(v["x"], 3), round(v["y"], 3)) for v in h.vertices]) for h in labels
    ))
    return [
        Target(base, {f: m for f, m in seeds.items() if first <= f <= last}, (first, last), fingerprint)
        for first, last in visible
    ]


# --- prompts and masks -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Prompt:
    """Clicks and/or a box on one frame, in pixels. Hashable, so it can be part of a cache key."""

    points: tuple = ()  # ((x, y), ...)
    labels: tuple = ()  # 1 foreground, 0 background
    box: tuple | None = None  # (x0, y0, x1, y1)

    def __bool__(self):
        return bool(self.points) or self.box is not None

    def positives(self) -> list[tuple]:
        points = [p for p, label in zip(self.points, self.labels) if label]
        if self.box:
            points.append(((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2))
        return points


def prompt_from(result: list[dict], width: int, height: int) -> Prompt:
    """Label Studio's interactive prompts -> a Prompt: keypoints {x, y, positive} and rectangles, in %."""
    points, labels, box = [], [], None
    for item in result or []:
        v = item.get("value", {})
        if item.get("type") == "rectanglelabels" or "width" in v:
            box = (v["x"] * width / 100, v["y"] * height / 100,
                   (v["x"] + v["width"]) * width / 100, (v["y"] + v["height"]) * height / 100)
        elif "x" in v and "y" in v:
            points.append((v["x"] * width / 100, v["y"] * height / 100))
            labels.append(1 if v.get("positive", item.get("is_positive", True)) else 0)
    return Prompt(tuple(points), tuple(labels), box)


def add_prompt(handler: MedSam2Handler, state: dict, frame: int, prompt: Prompt) -> np.ndarray:
    """Adds a frame's clicks (replacing any there) and returns its mask. Call under the lock, in inference mode."""
    _, _, logits = handler.predictor.add_new_points_or_box(
        state, frame_idx=frame, obj_id=OBJ_ID,
        points=np.array(prompt.points, np.float32).reshape(-1, 2) if prompt.points else None,
        labels=np.array(prompt.labels, np.int32) if prompt.points else None,
        box=np.array(prompt.box, np.float32) if prompt.box else None,
    )
    return (logits[0, 0] > 0).cpu().numpy()


def clean(mask: np.ndarray) -> np.ndarray:
    return largest_component(mask) if KEEP_LARGEST else mask


def mask_png(mask: np.ndarray) -> str:
    """A mask as a PNG data URL: white on black, as Label Studio's ML tool reads it."""
    ok, png = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()


def mask_to_polygon(mask: np.ndarray) -> list[tuple] | None:
    """The outline of a mask's largest piece, simplified to within POLYGON_TOLERANCE px, in % of its size."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = cv2.approxPolyDP(max(contours, key=cv2.contourArea), POLYGON_TOLERANCE, True)[:, 0]
    if len(contour) < 3:
        return None
    height, width = mask.shape
    return [(x / width * 100, y / height * 100) for x, y in contour.tolist()]


# --- propagation -----------------------------------------------------------------------------------


def corrections_for(handler: MedSam2Handler, task_id: int, target: Target) -> dict:
    """The corrections remembered for the task and label: {frame: Prompt}, dropped if the hand labels changed."""
    remembered = handler.corrections.get((task_id, target.label))
    return dict(remembered[1]) if remembered and remembered[0] == target.fingerprint else {}


def prepare(handler: MedSam2Handler, video: Video, target: Target, corrections: dict):
    """Gets the state to the target's hand labels and corrections, propagated over its stretch (unless it
    already is). Call under the lock, in inference mode."""
    first, last = target.stretch
    corrections = {f: p for f, p in corrections.items() if first <= f <= last and f not in target.seeds}
    key = (target.label, target.fingerprint, target.stretch, tuple(sorted(corrections.items())))
    if video.prepared == key:
        return
    handler.predictor.reset_state(video.state)
    video.prepared = video.preview = None
    if target.seeds:
        for frame, mask in target.seeds.items():
            handler.predictor.add_new_mask(video.state, frame_idx=frame, obj_id=OBJ_ID, mask=mask)
        start = min(target.seeds)
        handler.propagate_both_ways(video.state, start, first, last)
        if corrections:
            # After a first propagation, so SAM2 refines each corrected frame from its tracked mask
            for frame, prompt in corrections.items():
                add_prompt(handler, video.state, frame, prompt)
            handler.propagate_both_ways(video.state, start, first, last)
    video.prepared = key


def drop_preview(handler: MedSam2Handler, video: Video, keep_frame: int | None = None):
    """Takes a preview's clicks back out of the state (unless they're on keep_frame). Call under the lock,
    before prepare()."""
    if video.preview is None or video.preview[0] == keep_frame:
        return
    frame = video.preview[0]
    if video.prepared and any(f == frame for f, _ in video.prepared[3]):
        video.prepared = None  # the preview replaced a correction there: prepare() rebuilds from scratch
    else:
        handler.predictor.clear_all_prompts_in_frame(video.state, frame, OBJ_ID, need_output=False)
    video.preview = None


# --- requests --------------------------------------------------------------------------------------


def predict(model, tasks: list[dict], context: dict | None) -> ModelResponse:
    config = video_config(model.label_interface)
    context = context or {}
    event = context.get("event")
    if event == "capabilities":
        return respond(model, config, "capabilities", {
            "prompts": ["point", "box"],
            "targets": [{"tag": "VideoVectorLabels", "output": "polygon", "features": ["track"]}],
            "model_info": {"name": "MedSAM2", "version": CHECKPOINT},
        })
    task = tasks[0]
    if event == "track_progress":
        return track_progress(model, config, task, context)
    if event == "track_cancel":
        session = TRACKS.get(context.get("session_id"))
        if session and session.task_id == task["id"]:
            session.cancelled = True
        return respond(model, config, "track_cancel_ack", {"status": "cancelled" if session else "not_found"})
    if event == "release":
        return respond(model, config, "release_ack", {"status": "released"})

    handler = model.get_handler()
    if not event and not context.get("result"):
        # Batch predictions take longer than Label Studio waits (100 s), so they're made in the
        # background and saved through the API; Label Studio gets none back, and saves none itself.
        threading.Thread(target=batch_in_background, args=(model, config, handler, tasks), daemon=True).start()
        logger.info(f"Batch: predicting {len(tasks)} tasks in the background")
        return ModelResponse(predictions=[])
    path = download_video(model, task, config)
    if event == "prewarm":
        return prewarm(model, config, handler, task, path, context)
    if event == "track":
        return start_track(model, config, handler, task, path, context)
    if context.get("result"):
        return preview(model, config, handler, task, path, context)
    logger.warning(f"Unknown event {event!r}")
    return ModelResponse(predictions=[])


def download_video(model, task: dict, config: VideoConfig) -> str:
    """The task's video as a local file (downloaded once, then cached by label-studio-ml)."""
    url = task["data"][config.value]
    if url.startswith("/"):
        # A Label Studio path, e.g. /tasks/<id>/resolve/?fileuri=... for a file in cloud storage
        url = os.environ["LABEL_STUDIO_URL"].rstrip("/") + url
    return model.get_local_path(url, task_id=task["id"])


def respond(model, config: VideoConfig, kind: str, value: dict) -> ModelResponse:
    """An answer to one of Label Studio's interactive events, shaped as a one-region prediction."""
    return ModelResponse(predictions=[{
        "result": [{
            "id": uuid4().hex[:10], "from_name": config.from_name, "to_name": config.to_name,
            "type": kind, "origin": "manual", "value": value,
        }],
        "model_version": model.get("model_version"),
    }])


def choose_target(handler, task: dict, config: VideoConfig, video: Video, frames: Frames, frame: int,
                  prompt: Prompt | None) -> Target:
    """The hand labels (and stretch) clicks on `frame` are about: see the module docstring."""
    by_label = hand_labels(saved_result(task["id"]), config, frames, video)
    everything = Target(None, {}, (0, video.n - 1))
    if not by_label:
        return everything
    one_label = len({base_label(l) for l in config.labels}) == 1
    positives = prompt.positives() if prompt else []
    best, best_distance = None, None
    for base, labels in by_label.items():
        nearest = min(labels, key=lambda h: abs(h.frame - frame))
        if positives:
            # Distance from the clicks to the nearest (in time) hand label of this label
            distances = cv2.distanceTransform((~nearest.mask).astype(np.uint8), cv2.DIST_L2, 3)
            distance = min(float(distances[min(int(y), video.height - 1), min(int(x), video.width - 1)])
                           for x, y in positives)
        else:
            distance = 0.0
        if best_distance is None or distance < best_distance:
            best, best_distance = base, distance
    if len(by_label) > 1 or not one_label:
        if best_distance > LABEL_MATCH_MARGIN * max(video.width, video.height):
            logger.info(f"Clicks on frame {frame} are {best_distance:.0f} px from the nearest hand label: using no hand labels")
            return everything
    for target in targets(by_label[best], video.n, best):
        if target.stretch[0] <= frame <= target.stretch[1]:
            return target
    logger.info(f"Frame {frame} is outside every stretch of {best!r}'s hand labels: using no hand labels")
    return everything


def prewarm(model, config, handler, task, path, context) -> ModelResponse:
    """Loads the video, and propagates the hand labels if there's only one label to choose."""
    with handler.lock:
        video = load_video(handler, task["id"], path)
        frames = Frames(video, config, task)
        try:
            target = choose_target(handler, task, config, video, frames, frames.from_context(context), None)
            if target.label is not None:
                with torch.inference_mode(), handler.autocast():
                    prepare(handler, video, target, corrections_for(handler, task["id"], target))
        except Exception:
            logger.exception("Prewarm: couldn't propagate the hand labels")
    return respond(model, config, "prewarm_ack", {"status": "ok", "frame_count": video.n})


def preview(model, config, handler, task, path, context) -> ModelResponse:
    """The mask on the current frame from the clicks there (refining the hand labels' propagation, if any)."""
    with handler.lock:
        video = load_video(handler, task["id"], path)
        frames = Frames(video, config, task)
        frame = frames.from_context(context)
        prompt = prompt_from(context["result"], video.width, video.height)
        if not prompt:
            return ModelResponse(predictions=[])
        target = choose_target(handler, task, config, video, frames, frame, prompt)
        with torch.inference_mode(), handler.autocast():
            if frame in target.seeds:
                # Clicking a hand-labelled frame starts over: its hand label, without corrections
                handler.corrections.put((task["id"], target.label), (target.fingerprint, {}))
                prepare(handler, video, target, {})
                mask = target.seeds[frame]
            else:
                drop_preview(handler, video, keep_frame=frame)
                prepare(handler, video, target, corrections_for(handler, task["id"], target))
                mask = add_prompt(handler, video.state, frame, prompt)
                video.preview = (frame, prompt)
    logger.info(
        f"Preview on frame {frame} ({frames.ls_frame(frame)} in Label Studio): "
        f"{'hand labels of ' + repr(target.label) if target.label else 'no hand labels'}, "
        f"{len(prompt.points)} clicks{', a box' if prompt.box else ''}"
    )
    return respond(model, config, "bitmask", {
        "imageDataURL": mask_png(clean(mask)), "width": video.width, "height": video.height,
    })


@dataclass
class TrackSession:
    id: str
    task_id: int
    total: int
    frames: list = field(default_factory=list)  # produced, not yet sent
    produced: int = 0
    done: bool = False
    error: str | None = None
    cancelled: bool = False
    updated: float = field(default_factory=time.monotonic)
    changed: threading.Condition = field(default_factory=threading.Condition)

    def add(self, frame: dict):
        with self.changed:
            self.frames.append(frame)
            self.produced += 1
            self.updated = time.monotonic()
            self.changed.notify_all()

    def finish(self, error: str | None = None):
        with self.changed:
            self.done, self.error = True, error
            self.updated = time.monotonic()
            self.changed.notify_all()

    def take(self, limit: int = TRACK_MAX_BATCH) -> list:
        with self.changed:
            taken, self.frames = self.frames[:limit], self.frames[limit:]
            return taken


TRACKS: dict[str, TrackSession] = {}


def start_track(model, config, handler, task, path, context) -> ModelResponse:
    """Starts propagating in the background; Label Studio collects the masks with track_progress."""
    for session_id, session in list(TRACKS.items()):
        if session.done and time.monotonic() - session.updated > TRACK_SESSION_TTL:
            TRACKS.pop(session_id, None)

    with handler.lock:
        video = load_video(handler, task["id"], path)
    frames = Frames(video, config, task)
    frame = frames.from_context(context)
    prompt = prompt_from(context.get("result"), video.width, video.height)
    target = choose_target(handler, task, config, video, frames, frame, prompt)
    direction = context.get("direction", "forward")
    first, last = target.stretch
    if direction == "forward":
        window = (frame, last)
    elif direction == "backward":
        window = (first, frame)
    else:
        window = (first, last)
    session = TrackSession(uuid4().hex[:12], task["id"], window[1] - window[0] + 1)
    TRACKS[session.id] = session
    threading.Thread(
        target=track, args=(handler, video, frames, task["id"], target, frame, prompt, window, session), daemon=True
    ).start()
    logger.info(
        f"Tracking {direction} from frame {frame} over {window[0]}-{window[1]}: "
        f"{'hand labels of ' + repr(target.label) + f' (stretch {first}-{last})' if target.label else 'no hand labels'}"
    )
    return respond(model, config, "track_started", {
        "session_id": session.id, "total_frames": session.total,
        "fps": frames.fps, "duration_ms": frames.time_ms(video.n),
    })


def track(handler, video: Video, frames: Frames, task_id, target: Target, frame: int, prompt: Prompt,
          window: tuple, session: TrackSession):
    """The tracking itself, in its own thread: masks go into the session as each frame is tracked."""

    def on_frame(index: int, mask: np.ndarray):
        if window[0] <= index <= window[1]:
            mask = clean(mask)
            if mask.any():
                session.add({
                    "frame": index, "time_ms": frames.time_ms(index),
                    "imageDataURL": mask_png(mask), "width": video.width, "height": video.height,
                })

    try:
        with handler.lock, torch.inference_mode(), handler.autocast():
            corrections = corrections_for(handler, task_id, target)
            if frame in target.seeds:
                corrections = {}  # a hand-labelled frame: start over from the hand labels
                prepare(handler, video, target, corrections)
            else:
                # The clicks on this frame: the preview's (normally still in the state), else the request's
                # (a box around the previewed mask)
                clicks = video.preview[1] if video.preview and video.preview[0] == frame else prompt
                if not clicks:
                    raise ValueError("Nothing to track: no clicks on this frame")
                corrections.pop(frame, None)
                drop_preview(handler, video, keep_frame=frame)
                prepare(handler, video, target, corrections)
                if video.preview is None:
                    add_prompt(handler, video.state, frame, clicks)
                corrections[frame] = clicks
            if target.seeds:
                start = min(target.seeds)
                first, last = target.stretch
                stop_after_lost = None
            else:
                # Clicks only: track from the clicked frame, in the asked direction, until the structure is lost
                start, (first, last), stop_after_lost = frame, window, LOST_FRAMES
            handler.propagate_both_ways(
                video.state, start, first, last, on_frame=on_frame,
                cancelled=lambda: session.cancelled, stop_after_lost=stop_after_lost,
            )
            video.preview = None
            if target.seeds and not session.cancelled:
                handler.corrections.put((task_id, target.label), (target.fingerprint, corrections))
                video.prepared = (target.label, target.fingerprint, target.stretch, tuple(sorted(
                    (f, p) for f, p in corrections.items() if first <= f <= last and f not in target.seeds
                )))
            else:
                video.prepared = None  # start from scratch next time
        if session.cancelled:
            logger.info(f"Tracking cancelled after {session.produced} frames")
        else:
            logger.info(f"Tracked {session.produced} frames; corrections on frames {sorted(corrections) if target.seeds else '-'}")
        session.finish()
    except Exception as e:
        logger.exception("Tracking failed")
        video.prepared = video.preview = None
        session.finish(str(e))


def track_progress(model, config, task, context) -> ModelResponse:
    """The frames tracked since the last call. Waits a little for new ones, so Label Studio isn't polling
    in a tight loop."""
    session = TRACKS.get(context.get("session_id"))
    if session is None or session.task_id != task["id"]:
        return respond(model, config, "track_progress", {"error": "session not found", "done": True})
    with session.changed:
        if not session.frames and not session.done:
            session.changed.wait(TRACK_WAIT_SECONDS)
    deadline = time.monotonic() + TRACK_BATCH_SECONDS
    with session.changed:
        while session.frames and not session.done and len(session.frames) < TRACK_MAX_BATCH:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not session.changed.wait(remaining):
                break
    new = session.take()
    done = session.done and not session.frames
    if done:
        TRACKS.pop(session.id, None)
    return respond(model, config, "track_progress", {
        "frames": new, "produced": session.produced, "total": session.total, "done": done, "error": session.error,
    })


# --- batch -----------------------------------------------------------------------------------------


def batch_in_background(model, config: VideoConfig, handler: MedSam2Handler, tasks: list[dict]):
    """Predicts each task and saves the prediction in Label Studio, one task after another."""
    client = LabelStudio(base_url=os.environ["LABEL_STUDIO_URL"], api_key=os.environ["LABEL_STUDIO_API_KEY"])
    for i, task in enumerate(tasks, 1):
        try:
            result = batch(config, handler, task, download_video(model, task, config))
            if result:
                client.predictions.create(task=task["id"], result=result, model_version=model.get("model_version"))
            logger.info(f"Batch: task {task['id']} done ({i} of {len(tasks)}), {'saved' if result else 'nothing to save'}")
        except Exception:
            logger.exception(f"Batch: task {task['id']} failed ({i} of {len(tasks)})")


def batch(config: VideoConfig, handler: MedSam2Handler, task: dict, path: str) -> list[dict]:
    """Every label's hand labels propagated through the video, as one prediction's regions (see the
    module docstring)."""
    saved = saved_result(task["id"])
    with handler.lock:
        video = load_video(handler, task["id"], path)
        frames = Frames(video, config, task)
        by_label = hand_labels(saved, config, frames, video)
        if not by_label:
            logger.info(f"Task {task['id']} has no hand-drawn polygons to propagate.")
            return []
        # Every label is one object, and all are tracked through the video in one pass. On a frame
        # with hand labels, a label without one is absent: an empty mask (see MedSam2Handler.propagate).
        all_targets = {base: targets(labels, video.n, base) for base, labels in by_label.items()}
        drawn_frames = {h.frame for labels in by_label.values() for h in labels}
        empty = np.zeros((video.height, video.width), bool)
        seeds = []
        for stretch_targets in all_targets.values():
            label_seeds = {f: m for t in stretch_targets for f, m in t.seeds.items()}
            seeds.append({f: label_seeds.get(f, empty) for f in drawn_frames})
        tracked = handler.propagate(video.state, seeds)
        video.prepared = video.preview = None

        bases = list(by_label)
        drawn = {base: {h.frame for h in by_label[base]} for base in bases}
        masks, scores, ious = {}, {}, {}
        for obj, base in enumerate(bases):
            # Only the frames in the label's stretches
            inside = lambda f: any(t.stretch[0] <= f <= t.stretch[1] for t in all_targets[base])
            masks[base] = {f: m for f, m in tracked[obj].items() if inside(f)}
            scores[base] = {f: v[obj] for f, v in handler.object_scores.items() if inside(f)}
            ious[base] = {f: v[obj] for f, v in handler.ious.items() if inside(f)}
        thresholds = {base: label_threshold(scores[base], drawn[base], drawn_frames) for base in bases}

        # No overlaps: where tracked masks overlap, the pixels go to the label whose object score is
        # furthest above its threshold. Hand-labelled frames stay as drawn.
        for f in set(range(video.n)) - drawn_frames:
            margin = lambda b: scores[b].get(f, -np.inf) - thresholds[b][0]
            taken = np.zeros((video.height, video.width), bool)
            for b in sorted((b for b in bases if f in masks[b]), key=margin, reverse=True):
                masks[b][f] = masks[b][f] & ~taken
                taken |= masks[b][f]

        shapes = {}  # {label: {frame: polygon}}: the hand polygon itself on hand-labelled frames
        for obj, base in enumerate(bases):
            shapes[base] = {}
            for f, mask in masks[base].items():
                drawn_here = [h for h in by_label[base] if h.frame == f]
                if not (drawn_here or mask.any()):
                    continue
                if len(drawn_here) == 1:
                    shapes[base][f] = [(v["x"], v["y"]) for v in drawn_here[0].vertices]
                elif polygon := mask_to_polygon(clean(seeds[obj][f] if drawn_here else mask)):
                    shapes[base][f] = polygon

        # A frame gets polygons only if it is complete. Of the labels MedSAM2 finds there (each at or
        # above its threshold), those on both hand-labelled frames around it (or on the only one, before
        # the first and after the last) must be there, those on one of the two may be, and no others.
        # From each hand-labelled frame, the polygons go forwards and backwards up to the first
        # incomplete frame.
        def complete(f):
            around = [max((h for h in drawn_frames if h <= f), default=None),
                      min((h for h in drawn_frames if h >= f), default=None)]
            sets = [{b for b in bases if h in drawn[b]} for h in around if h is not None]
            required, allowed = set.intersection(*sets), set.union(*sets)
            return required <= found(f) <= allowed

        def found(f):
            return {b for b in bases if f in shapes[b] and (f in drawn[b] or scores[b].get(f, -np.inf) >= thresholds[b][0])}

        kept = set()
        for h in drawn_frames:
            for step in (1, -1):
                f = h
                while 0 <= f < video.n and (f == h or complete(f)):
                    kept.add(f)
                    f += step
        ls = lambda indices: runs([frames.ls_frame(i) for i in sorted(indices)])
        logger.info(f"Task {task['id']}: polygons on Label Studio frames {ls(kept)} of 1-{frames.ls_frame(video.n - 1)}")

        results = []
        for base in bases:
            label = output_label(config, base, by_label[base])
            shown = {f: shapes[base][f] for f in sorted(kept) if base in found(f)}
            if shown:
                results.append(video_region(config, label, shown, frames))
            threshold, how = thresholds[base]
            logger.info(f"Task {task['id']}: {base!r} as {label!r}, hand labels on {ls(drawn[base])}; "
                        f"object score threshold {threshold:.2f} ({how}); polygons on {ls(shown) or '-'}")
            chart_rows = {
                frames.ls_frame(f): {"hand": f in drawn[base], "iou": ious[base].get(f),
                                     "object_score": scores[base].get(f), "left_out": f not in shown}
                for f in ious[base].keys() | scores[base].keys() | drawn[base]
            }
            write_chart(task["id"], base, len(bases) > 1, chart_rows, ls(shown) or "-", threshold)
    return results


def label_threshold(scores: dict, drawn: set, drawn_frames: set) -> tuple[float, str]:
    """A label's object score threshold for one task, and how it was set.

    The scores within NEAR_HAND frames of hand-labelled frames where the label is drawn (present) and
    of those where it is left out (absent): the threshold that separates the two best. If the label is
    no absent scores, the 5th percentile of the present scores.
    """
    groups = {True: [], False: []}
    for f, score in scores.items():
        near = {h in drawn for h in drawn_frames if abs(f - h) <= NEAR_HAND}
        if f not in drawn_frames and len(near) == 1:  # near hand frames that agree about the label
            groups[near.pop()].append(score)
    present, absent = np.array(groups[True]), np.array(groups[False])
    if not len(present):
        return np.inf, "no scored frames near its hand labels: only the hand labels"
    if not len(absent):
        return float(np.percentile(present, 5)), "no frames near only hand labels without it: 5th percentile"
    values = np.unique(np.concatenate([present, absent]))
    candidates = np.concatenate([[values[0] - 1], (values[1:] + values[:-1]) / 2, [values[-1] + 1]])
    accuracy = np.array([((present >= t).mean() + (absent < t).mean()) / 2 for t in candidates])
    best = candidates[accuracy == accuracy.max()]
    return float((best.min() + best.max()) / 2), f"separates {accuracy.max():.0%} of the frames near hand labels"


def runs(numbers: list[int]) -> str:
    """[1, 2, 3, 7] -> "1-3, 7"."""
    spans = []
    for n in numbers:
        if spans and n == spans[-1][1] + 1:
            spans[-1][1] = n
        else:
            spans.append([n, n])
    return ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in spans)


def write_chart(task_id: int, base: str, several_labels: bool, rows: dict, shown: str, threshold: float):
    """The debug chart of a task's prediction, debug/<task id>.png (with the label, if the task has
    several), replaced on every run. A failure is logged, and doesn't stop the prediction."""
    try:
        os.makedirs(DEBUG_FOLDER, exist_ok=True)
        name = f"{task_id}_{base}" if several_labels else str(task_id)
        save_chart(
            os.path.join(DEBUG_FOLDER, f"{name}.png"),
            f"Task {task_id}, {base}: MedSAM2 confidence per frame (polygons on {shown}), {CHECKPOINT}",
            rows, threshold,
        )
    except Exception:
        logger.exception(f"Task {task_id}: couldn't write the debug chart")


def output_label(config: VideoConfig, base: str, labels: list[HandLabel]) -> str:
    """The label for predicted regions: "<label> [SAM]" if the control has it, else the plain label,
    else the hand labels' most common."""
    for candidate in (f"{base} {SAM}", base):
        if candidate in config.labels:
            return candidate
    return Counter(h.label for h in labels).most_common(1)[0][0]


def video_region(config: VideoConfig, label: str, shapes: dict, frames: Frames) -> dict:
    """A VideoVectorLabels region with a keyframe per frame in `shapes` ({frame index: [(x %, y %)]}):
    each run of consecutive frames is one stretch of the region's lifespan."""
    region_id = uuid4().hex[:10]
    sequence = []
    indices = sorted(shapes)
    for i, index in enumerate(indices):
        ids = [f"{region_id}-{index}-{k}" for k in range(len(shapes[index]))]
        sequence.append({
            "frame": frames.ls_frame(index),
            # Shown up to the next keyframe if the next frame has one; else the stretch ends here
            "enabled": i + 1 < len(indices) and indices[i + 1] == index + 1,
            "closed": True,
            "vertices": [
                {"id": ids[k], "x": x, "y": y, **({"prevPointId": ids[k - 1]} if k else {})}
                for k, (x, y) in enumerate(shapes[index])
            ],
        })
    return {
        "id": region_id,
        "from_name": config.from_name,
        "to_name": config.to_name,
        "type": "videovectorlabels",
        "value": {
            "sequence": sequence,
            "videovectorlabels": [label],
            "framesCount": frames.ls_count,
            "duration": frames.n / frames.fps,
        },
    }
