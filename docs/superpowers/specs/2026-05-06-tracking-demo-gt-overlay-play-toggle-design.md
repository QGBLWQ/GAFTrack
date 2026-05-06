# Tracking Demo GT Overlay and Play Toggle Design

Date: 2026-05-06

## Summary

This spec defines a focused UI and replay enhancement for the local PyQt tracking demo under `demo/`.

The work adds two user-visible improvements:

1. the current pause control becomes a real `播放 / 暂停` toggle that reflects the actual playback state
2. `dataset_init` runs render and display GT comparison information directly in the UI, including:
   - GT boxes overlaid on both video panels
   - per-model IoU values in the information panels

The existing replay cache, buffered playback, timeline preview, and GT-driven red/green marker logic remain in place.

## Context

The current demo already supports:

- responsive `VideoPanel` resizing
- cached replay for frames already rendered in the current sequence
- timeline preview and seek inside the cached frame range
- timeline difference markers driven by IoU deltas between `full_gafm` and `baseline`
- explicit startup modes:
  - `dataset_init`
  - `manual_roi`

However, two usability gaps remain:

- after timeline seeking, playback pauses correctly but the control still reads as a one-way pause button, so the recovery action is unclear
- in `dataset_init` mode, GT drives timeline markers internally but the UI does not show the GT box itself or the actual IoU values that explain those markers

That leaves the comparison logic partially hidden even though the GT-based marker system is already active.

## User-Approved Requirements

The following requirements were confirmed:

- The current pause control should become a real play/pause toggle.
- After timeline dragging and seek commit, the demo must remain paused until the user explicitly resumes playback.
- In `dataset_init` mode, the demo should overlay the GT box on both the `full_gafm` and `baseline` video panels.
- In `dataset_init` mode, the UI should display per-model IoU values against GT.
- GT overlay and IoU display are enabled only for `dataset_init` mode.
- `manual_roi` mode must continue to suppress GT comparison, GT overlays, IoU display, and timeline GT markers.
- The GT box should use the same data source that already powers the timeline marker computation.

## Recommended Approach

Use the existing render and replay pipeline, but make GT comparison state explicit and reusable throughout the UI.

The design keeps the current architecture intact:

- `DemoWindow` remains the owner of playback state and GT-comparison eligibility
- `PlaybackCache` remains the source of replayed rendered frames and replay metadata
- `PlaybackTimeline` remains mode-agnostic

The only structural changes are:

- centralizing GT comparison results into one reusable snapshot
- extending the info-panel payload to carry IoU
- rendering GT overlays before frames are cached, so live playback and timeline replay stay visually identical

This is preferred over adding ad hoc GT drawing only in live rendering because replay consistency is part of the feature goal.

## Scope

### In Scope

- Replace the current one-way pause control with a dynamic play/pause toggle
- Show GT overlays on both model panels in `dataset_init` mode
- Show IoU values for `full_gafm` and `baseline` in the existing information panels
- Preserve GT overlay and IoU during cached replay and timeline preview
- Keep GT UI completely disabled in `manual_roi` mode
- Add regression tests for playback-toggle state, GT overlay data flow, and IoU display

### Out of Scope

- Any server-side API change
- Any new GT file-discovery rule
- A separate dedicated GT panel
- Any new evaluation metric beyond IoU
- Automatic resume after timeline seek

## Architecture

The design introduces one additional conceptual layer between raw sequence GT and rendered frames:

1. `GT comparison snapshot`
   - a per-frame comparison bundle built in `DemoWindow`
   - includes:
     - `gt_bbox`
     - `iou_full`
     - `iou_baseline`
     - `delta_iou`
     - `marker`

2. `rendered frame payload`
   - the rendered full/baseline frames already stored in `PlaybackCache`
   - now enriched so cached metadata can replay the same IoU values shown during live rendering

This keeps all GT-derived behavior consistent across:

- live playback
- paused preview
- cached replay after timeline seek

## Component Design

### 1. Playback control state in `DemoWindow`

`DemoWindow` in `demo/demo_app.py` should stop treating the pause button as a static label.

Add a small UI-state helper:

- `_sync_play_pause_button()`

This helper derives the button text from the real runtime state:

- active playback -> `暂停`
- paused / preview / finished -> `播放`

The helper should be called whenever playback state changes, including:

- initial startup-ready state
- `pause_demo()`
- timeline scrub start
- timeline preview
- timeline seek commit
- playback end
- reset

This keeps the control truthful without changing the rest of the playback-state machine.

### 2. GT comparison snapshot helper

`DemoWindow` should build GT comparison data in one place instead of scattering the logic across render paths.

Helper:

- `_build_gt_compare_snapshot(full_output, baseline_output)`

Output fields:

- `gt_bbox`
- `iou_full`
- `iou_baseline`
- `delta_iou`
- `marker`

Rules:

- If `gt_compare_enabled=False`, return a marker-free and IoU-empty snapshot
- If GT is unavailable for the current frame, return:
  - `gt_bbox=None`
  - `iou_* = None`
  - `marker = TimelineMarker.NEUTRAL`
- If only `full_gafm` is available, compute only `iou_full`
- If both outputs are available, compute:
  - `iou_full`
  - `iou_baseline`
  - `delta_iou`
  - red/green marker by threshold

This snapshot becomes the single source of truth for:

- timeline markers
- GT overlays
- info-panel IoU text

### 3. GT overlay rendering

The current `draw_bbox()` helper in `demo/widgets.py` supports one bbox per call and is not sufficient for GT + prediction layering.

Change:

- add a small multi-overlay drawing helper in `demo/widgets.py`

The renderer should draw overlays in a stable order:

1. GT
2. model prediction

For `dataset_init` mode:

- left panel draws:
  - GT
  - `full_gafm`
- right panel draws:
  - GT
  - `baseline`

For `manual_roi` mode:

- keep the existing model-only rendering

Overlay labels should remain ASCII to avoid OpenCV non-ASCII rendering issues:

- `GT`
- `Full`
- `Base`

Color roles:

- `full_gafm`: green
- `baseline`: orange
- `GT`: cyan

### 4. Replay consistency through `PlaybackCache`

The rendered frames stored in `PlaybackCache` must already contain the GT overlays when GT comparison is enabled.

That means:

- live rendering draws GT before storing the rendered frame
- cached replay simply reuses the stored image

This avoids recomputing or redrawing GT during `_show_cached_frame()` and guarantees that timeline preview matches live playback exactly.

The cache metadata should also carry IoU values by storing them inside the `full_info` / `baseline_info` dictionaries that are already replayed by `_show_cached_frame()`.

### 5. `InfoPanel` IoU display

Extend `InfoPanel` in `demo/widgets.py` with one additional display row:

- `IoU：-`

`update_info(...)` should accept an additional IoU value:

- `float | None`

Display rules:

- valid value -> format to a compact decimal string, e.g. `IoU：0.742`
- unavailable -> `IoU：-`

The existing gate-weight area remains unchanged.

### 6. GT enablement boundary

The runtime rule approved earlier still governs this feature:

- `dataset_init` enables GT UI and GT marker logic
- `manual_roi` disables GT UI and GT marker logic

This rule must apply uniformly to:

- timeline markers
- GT overlays
- IoU text

No widget should infer the mode by itself. `DemoWindow` remains the only place that decides whether GT UI is active.

## Rendering and Replay Flow

For `dataset_init` mode:

1. `render_current_frame()` builds or receives model outputs
2. `DemoWindow` builds the GT comparison snapshot
3. rendered full and baseline frames are drawn with:
   - GT overlay
   - model overlay
4. info panels receive:
   - status
   - score
   - IoU
5. `_cache_rendered_frame()` stores:
   - rendered frames
   - info payloads including IoU
   - marker data
6. timeline preview and replay read back the cached frames and cached IoU text with no divergence

For `manual_roi` mode:

1. `render_current_frame()` skips GT overlay and GT IoU
2. cached frames remain model-only
3. timeline marker map remains empty

## Edge Cases

### Missing GT for the current frame

If the sequence does not provide a usable GT box for the current frame:

- do not draw GT
- show `IoU：-`
- keep marker `neutral`

### Single-model execution

If compare mode is off:

- still draw GT and show `full_gafm` IoU on the left in `dataset_init` mode
- do not force any right-side GT visualization if the baseline panel is hidden

### Baseline initialization failure

If compare mode was requested but baseline startup fails:

- left panel still shows GT and `full_gafm` IoU
- baseline panel keeps its existing failure-state behavior
- timeline does not emit red/green advantage markers because a valid `delta_iou` cannot be computed

### Timeline seek and replay resume

After a timeline seek:

- the frame preview remains paused
- the play/pause button text becomes `播放`
- if the user resumes playback and cached frames remain after the seek target:
  - replay those cached frames first
  - then naturally fall back to live playback

### Playback finished

At sequence end:

- stop the timer
- mark playback as finished/paused
- set the button text to `播放`

## Error Handling

This feature does not add any new fatal startup condition.

The only new requirement is graceful degradation:

- if GT UI is enabled but GT is unavailable for a frame, the UI must stay stable and simply show no GT / no IoU
- if baseline output is unavailable, the UI must still present `full_gafm` GT comparison cleanly

## Testing Strategy

Add regression coverage in `tests/test_demo_playback.py` for four groups of behavior.

### 1. Playback-toggle state

- active timer -> button text `暂停`
- paused state after timeline seek -> button text `播放`
- resuming playback updates the text back to `暂停`
- reset and playback-finished states expose `播放`

### 2. GT snapshot behavior

- `dataset_init` + valid GT computes:
  - `gt_bbox`
  - `iou_full`
  - `iou_baseline`
  - `delta_iou`
  - marker classification
- GT missing / out of range stays neutral
- `manual_roi` disables GT snapshot output

### 3. Replay consistency

- live rendering stores GT-overlaid frames in cache
- `_show_cached_frame()` replays the same IoU values shown during live rendering
- timeline preview after seek preserves GT-driven visuals and IoU text

### 4. Info-panel display

- `InfoPanel.update_info()` shows formatted IoU when present
- `InfoPanel.update_info()` shows `IoU：-` when absent

## Implementation Notes

- Keep OpenCV overlay text ASCII-only
- Reuse the existing `PlaybackCache` contract instead of inventing a second replay path
- Prefer small helper methods in `DemoWindow` over expanding `render_current_frame()` inline
- Do not move GT mode decisions into `PlaybackTimeline`

## Acceptance Criteria

The feature is complete when all of the following are true:

- the pause control behaves as a truthful `播放 / 暂停` toggle
- `dataset_init` mode visibly shows GT on both model panels
- `dataset_init` mode visibly shows per-model IoU values
- timeline preview and cached replay show the same GT overlays and IoU as live playback
- `manual_roi` mode still shows no GT overlays, no GT IoU, and no GT markers
- existing demo playback tests remain green after the new coverage is added
