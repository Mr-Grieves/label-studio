# medsam2: propagate hand labels through a video

You label some frames of a video by hand. [MedSAM2](https://github.com/bowang-lab/MedSAM2) then
propagates the labels to the other frames. MedSAM2 is SAM2.1-tiny, fine-tuned on medical images,
and the backend uses it without more training. Corrective clicks on any frame steer it.

## Project setup

A task holds one video file, for example an mp4 in S3. Label Studio Enterprise draws
polygons on a video with `<VideoVectorLabels closable="true">`. A polygon region is one shape
through time. It has a keyframe on each frame where you drew it, and Label Studio moves the shape in
a straight line between keyframes. A keyframe with `enabled` off is the last frame of a stretch.

```xml
<Video name="video" value="$video" frameRate="10"/>
<VideoVectorLabels name="polygon-labels" toName="video" closable="true">
  <Label value="Fluid"/>
  <!-- Optional: where the structure is visible. See "Structures that come and go" -->
  <Label value="Fluid [First]"/>
  <Label value="Fluid [Last]"/>
  <!-- Optional: a separate label for MedSAM2's regions -->
  <Label value="Fluid [SAM]"/>
</VideoVectorLabels>
```

The `frameRate` value must be the frame rate of the video file. If you leave it out, Label Studio
uses 24. Label Studio numbers the frames from 1 with this value. If the value is wrong, the frame
numbers do not match the frames of the video, and the backend logs a warning.

Hand labels are the polygons that you drew: every keyframe of every region with the label. These
regions are not hand labels:

- a region with a `[SAM]` label
- a tracked region: a region where a keyframe stays shown up to a keyframe on the next frame. A
  tracked region has a keyframe on every frame. A drawn region has keyframes only on the frames
  that you edited.
- a region with a different label

So you can keep MedSAM2's regions in the annotation without a `[SAM]` label. To fix a frame by hand,
draw a new polygon on it as a new region.

Connect the backend once, on the project's Model page (Project → Settings → Model). You can use it
in two ways. The Interactive preannotations setting of the connection selects the way:

- For batch predictions, set Interactive preannotations off. Label Studio never sends batch requests
  to an interactive connection.
- For clicks, set Interactive preannotations on. The click tool uses only interactive connections.

### Batch: fill in every frame

To propagate the hand labels of many tasks, select the tasks in the Data Manager. Then run
Actions → Retrieve Predictions. For each task, the backend reads the submitted annotation or draft
with the most hand-labelled frames. If two have the same number, it reads the most recently updated
one. It returns one region for each label, with a polygon keyframe on each complete frame (see
below). The prediction has no keyframes on the hand-labelled frames, because they are in the
annotation. To get only the predicted frames, export the prediction.

MedSAM2 tracks all labels together, in one pass through the video. On each frame that you label,
draw every structure that is visible. On a frame with hand labels, MedSAM2 takes a label without a
polygon there as absent from that frame. In this SAM2 version, a frame with a hand label for one
object is a conditioning frame for all objects, so a structure that you leave out is taught as absent.

One prediction takes about 35 seconds for a 300-frame video on an Apple M-series Mac. This time
includes the download, the decoding and the propagation. Label Studio waits only 100 seconds for an
answer, so the backend answers at once and makes the predictions in the background. After each task,
it saves the prediction in Label Studio through the API. To see the new predictions,
refresh the Data Manager. The backend log shows the progress and any task that failed.

The backend gives polygons only to complete frames, so that a frame never shows some of the
anatomy and misses the rest. MedSAM2 gives an object score on each frame for each label: its logit
for "the object is on this frame". A label is found on a frame if its object score is at or above
the label's threshold. The backend compares the labels found with the hand-labelled frames before and
after the frame:

- A label on both hand-labelled frames must be found.
- A label on only one of the two can be found or not. A structure can appear or go between the two.
- A label on neither must not be found.

Before the first hand-labelled frame and after the last, only one hand-labelled frame is near. All of
its labels must be found, and no others. A frame is complete when it follows these rules.

The backend keeps every complete frame. Other frames get no polygon for any label. A frame without polygons is
not labelled. Do not use it as a frame without anatomy.

The backend sets each label's threshold again for each task. It takes the object scores of the
frames that are 3 frames or less from a hand-labelled frame:

- Present: frames near a hand-labelled frame with the label.
- Absent: frames near a hand-labelled frame without the label.

The threshold is the score that separates the present frames from the absent frames best. If no
frame is near only hand-labelled frames without the label, the threshold is the 5th percentile of
the present scores.

Predicted labels do not overlap. Where the masks of two labels overlap on a frame, the pixels go to
the label whose object score is furthest above its threshold.

For each task, the backend also writes a chart to `backends/medsam2/debug/<task id>.png`, and
replaces it on each run. The chart shows MedSAM2's predicted IoU and object score on each frame, and the label's threshold. Orange points mark the frames without a polygon. Git ignores the folder.

Label Studio skips a task that already has a prediction from the same model version. While a batch
runs, the tasks that are not done yet have no prediction. If you start a second batch with those
tasks, they get two predictions.

### Interactive: click, preview and track

Label Studio Enterprise has its own ML tool for videos. When a connected backend supports
`VideoVectorLabels`, Label Studio shows the tool.

1. Turn on Auto-Annotation, and select a label.
2. Click on the structure on the current frame. Alt-click marks background.
3. Examine the preview mask that Label Studio shows for that frame.
4. Click Track Forward, Track Backward or Track Both.

On a new task, the first click can take 30 seconds. In that time, the backend loads the video and
propagates the hand labels. The next clicks take about one second. When you track, the backend
propagates, and Label Studio puts each mask into one new region as a keyframe.

If the task has hand labels near your clicks, the clicks are corrections:

- The preview is the propagated mask of that frame, refined by the clicks.
- Track propagates the hand labels and every correction that you tracked before. It covers the
  stretch that contains the frame.
- Each Track makes a new region, so delete the region from the previous run.

When the hand labels change, or when you click on a hand-labelled frame, the backend forgets the
corrections.

If the task has no hand labels, or your clicks are far from them, the tool segments from the clicks
only. Track then follows the structure from that frame. It stops after `LOST_FRAMES` (3) frames
without the structure.

Label Studio does not send the selected label to the backend. The backend uses the label whose
nearest hand label is within `LABEL_MATCH_MARGIN` (15% of the video size) of the positive clicks. If
the control has only one label, the backend always uses that label.

### Structures that come and go

In a sweep, a structure can come into view and go out of view. The suffix of a hand label tells
where the structure is visible:

- `[First]` marks the first frame that shows the structure. Use it for a structure that comes into
  view partway through.
- `[Last]` marks the last frame that shows the structure. Use it for a structure that goes out of
  view partway through.
- `[Middle]`, no suffix, or any other suffix marks any other hand label.

| Hand labels | Polygons on |
|---|---|
| only `[Middle]` | the whole video |
| `[First]` ... `[Last]` | that range |
| `[Last]` ... `[First]` (a gap) | the start to `[Last]`, then `[First]` to the end |
| `[First]` ... `[Middle]` | `[First]` to the end |

The backend propagates each stretch separately, over its frames only, from the hand labels in it.
Thus the frames at the ends of a stretch are always prompts. Frames outside all stretches get no
polygon.

MedSAM2 seldom loses a structure by itself. Far from the hand labels, it can keep a mask on frames
that do not show the structure. If the structure is visible on only part of the video, mark that
part with `[First]` and `[Last]`.

Some labels do not fit these rules, for example a second `[First]` before a `[Last]`. Another
example is a `[Middle]` after a `[Last]`, without a `[First]` between them. For such labels, the
backend makes a guess and logs a warning. On each run, the log lists the stretches.

## Running it

On a Mac with Apple silicon, the backend runs on the GPU through MPS. Create the venv once:

```bash
cd backends/medsam2
```
```bash
python3.12 -m venv .venv && .venv/bin/pip install torch torchvision -r requirements-base.txt -r requirements.txt
```
```bash
curl -L https://codeload.github.com/bowang-lab/MedSAM2/tar.gz/332f30d420f1d1b08e2a79b3ae6a602458808383 | tar xz && mv MedSAM2-332f30d420f1d1b08e2a79b3ae6a602458808383 MedSAM2
```
```bash
SAM2_BUILD_CUDA=0 .venv/bin/pip install --no-build-isolation -e ./MedSAM2
```

Then start MedSAM2 backend (debug) in VS Code, on port 9095. On the GPU server, run
`docker compose up -d medsam2-backend`, which uses port 9094.

On the first request, the backend downloads the checkpoint from Hugging Face. These environment
variables change its behavior:

| Variable | Default | Effect |
|---|---|---|
| `MEDSAM2_CHECKPOINT` | `MedSAM2_US_Heart.pt` | The checkpoint from `wanglab/MedSAM2`, fine-tuned on echocardiography. `MedSAM2_latest.pt` is the general model. |
| `DEVICE` | CUDA, else MPS, else CPU | |
| `KEEP_LARGEST` | `true` | Keep only the largest piece of each mask. |
| `STATE_CACHE_SIZE` | `2` | The number of videos that stay loaded on the device. |
| `POLYGON_TOLERANCE` | `6` | Video: the largest distance in pixels between a predicted polygon and its mask. A larger value gives fewer vertices: on an 800-pixel video, 6 gives about 15 vertices and 1.5 gives about 70. |
| `LOST_FRAMES` | `3` | Video without hand labels: tracking stops after this number of empty frames. |
| `LABEL_MATCH_MARGIN` | `0.15` | Video: clicks this near a hand label use its label. The value is a fraction of the video size. |
