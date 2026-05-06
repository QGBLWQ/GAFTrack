# Tracking Demo UI Adaptation and Cached Playback Design

Date: 2026-05-06

## Summary

This spec defines the next round of improvements for the local PyQt tracking demo under `demo/`. The work has three primary goals:

1. Make the UI scale correctly when the window is resized or switched to fullscreen.
2. Add cached playback with a timeline that only operates on frames already rendered during the current sequence.
3. Keep playback and buffering parameters centralized in `demo/config/client.yaml`, adding only the fields that are still missing.

The existing client and server runtime architecture stays intact. The server will continue to provide batched tracking results, and the client will continue to drive playback from local buffers. The new design adds a second client-side layer for cached replay, timeline preview, and GT-based difference marking.

## Context

The current demo already has:

- A local PyQt client in `demo/demo_app.py`
- Remote initialization and batch fetch workers in `demo/workers.py`
- Client buffering parameters in `demo/config/client.yaml`
- Compare-mode rendering for `full_gafm` and `baseline`

The current problems are:

- `VideoPanel` only scales the pixmap when a frame is set, so images do not grow with the window after resize or fullscreen changes.
- There is no replay mechanism for already viewed frames.
- There is no timeline control for finding frames where `full_gafm` and `baseline` differ significantly.
- Playback configuration is partly clear already, but the design needs to formalize which fields are authoritative and which new fields must be added.

## User-Approved Requirements

The following requirements were confirmed during brainstorming:

- UI scaling is a first-priority goal.
- Replay only needs to work within the current sequence and only for frames that have already been loaded and displayed.
- Replay should cache rendered display frames, not just raw tracker outputs.
- The rendered replay cache should remain available until `reset` or sequence switch.
- Dragging the timeline should pause playback immediately.
- Timeline dragging must support live preview while the slider is moving.
- Releasing the slider should jump to the target frame and remain paused until the user manually resumes playback.
- The timeline range should cover only the currently cached frame span and grow as playback progresses.
- The timeline should highlight large differences using GT IoU deltas:
  - Green when `full_gafm` is better than `baseline` by at least the threshold
  - Red when `baseline` is better than `full_gafm` by at least the threshold
- The default difference threshold should be configurable, with `0.2` as the starting value.

## Recommended Approach

Use a client-only extension of the current demo architecture:

- Keep server APIs and batch fetch flow unchanged.
- Enhance display widgets so they rescale correctly on resize.
- Add a dedicated cached playback layer for frames that have already been displayed.
- Add a dedicated timeline widget for preview, replay navigation, and difference marking.
- Compute per-frame GT IoU deltas on the client after both model outputs for a displayed frame are available.

This is preferred over stuffing all replay logic directly into `DemoWindow`, because the new functionality adds a second playback mode and a new local data model. Keeping replay and timeline behavior in their own units reduces future coupling.

## Scope

### In Scope

- Responsive scaling for both main video panels
- Cached replay of already displayed frames
- Timeline preview and seek within cached frames only
- GT-backed difference coloring on the timeline
- Client config cleanup and extension
- Client-side tests for replay, scaling, and GT parsing rules

### Out of Scope

- Arbitrary seek into frames that have never been rendered
- Server-side replay support
- Export tools for selected frames
- Automatic "jump to next large-difference frame" navigation
- Larger visual redesign of the full demo layout

## Architecture

The design keeps two separate client-side frame stores:

1. `future result buffers`
   - Existing `result_buffer_full` and `result_buffer_baseline`
   - Hold tracking results that have been fetched but not yet displayed
   - Continue to support live playback and refill logic

2. `rendered replay cache`
   - New cache for frames that have already been displayed
   - Stores rendered display frames plus metadata needed for preview and replay
   - Used only by the timeline and replay path

This split is important:

- The future buffers solve "what can be displayed next"
- The replay cache solves "what has already been shown and can be reviewed again"

## Component Design

### 1. `VideoPanel` resizing behavior

`VideoPanel` will stop treating the current scaled pixmap as the source of truth. Instead it will:

- Keep the current rendered frame in a source representation
- Rescale that source frame whenever the label size changes
- Refresh automatically on resize and fullscreen changes

This allows the same frame to be displayed crisply at different panel sizes without rerunning tracking or rereading cached replay data.

### 2. `PlaybackCache`

Add a new module, likely `demo/playback_cache.py`, that owns cached replay entries for the active sequence.

Each cached entry will contain:

- `frame_idx`
- Rendered frame for the `full_gafm` panel
- Rendered frame for the `baseline` panel when compare mode is available
- Display metadata for both panels
  - score
  - gate weights where applicable
  - status text
- GT comparison metadata
  - `iou_full`
  - `iou_baseline`
  - `delta_iou`
  - timeline marker classification

The cache is logically "full retention for the current sequence", but the stored frame format must be compressed rather than raw RGB arrays. The sampled sequence `10runone` is roughly `576 x 960` with 304 frames; storing two raw rendered RGB frames per index would be too memory-heavy. The cache will therefore store compressed rendered image bytes and decode them only when a frame is previewed or replayed.

This preserves the user-approved semantics of caching rendered frames while keeping memory usage reasonable.

### 3. `PlaybackTimeline`

Add a custom timeline widget, likely in `demo/widgets.py`, that supports:

- A movable current-frame indicator
- A cached-range indicator that grows as frames are displayed
- Preview while dragging
- Per-frame difference coloring rendered as narrow colored subsegments across the cached range
- Disabled regions outside the cached range

The widget will not fetch data and will not know about remote sessions. It will only interact with cached replay state exposed by `DemoWindow` or a lightweight controller.

### 4. `SequenceResolver` GT support

`SequenceResolver` currently returns visible and infrared frame paths only. It will be extended to expose an optional GT source for the current sequence.

GT loading priority must be:

1. `visible.txt`
2. `init.txt`
3. `infrared.txt`

Rationale:

- Local dataset inspection shows mixed naming patterns across sequences
- Some sequences contain all three files
- Some contain only `init.txt`
- The timeline needs one authoritative bbox stream for IoU comparison

If none of the supported GT files exist, the sequence still plays normally but timeline difference coloring is disabled.

## Playback and Interaction Flow

### Live playback

Normal startup and playback stay close to the current behavior:

- Startup creates sessions and primes batch fetch workers
- Batch workers fill future result buffers
- Timer-driven playback consumes future buffers in order
- Each displayed frame is rendered once and written into the replay cache

### Timeline drag preview

When the user starts dragging the timeline:

- Timer playback pauses immediately
- The UI enters a preview state
- No new remote requests are initiated because of dragging
- The preview frame is drawn entirely from the replay cache

While dragging:

- The current preview frame updates from cached rendered frames only
- Metadata panels update to the selected cached frame
- The timeline highlights the preview position

When the user releases the slider:

- The selected frame becomes the current displayed frame
- The playback state becomes paused
- Playback does not resume automatically

### Resume after preview

When the user presses play after previewing an older cached frame:

- Playback resumes from cached frames first
- Once the replay head catches the end of the cached region, control returns to live playback if future result buffers already contain newer frames
- If future results are not yet available, the existing buffering/refill behavior takes over

### Pause policy during preview

Already-running batch requests are allowed to finish, but preview mode does not trigger new refill requests. Refill decisions resume when the user returns to playback. This avoids mixing timeline browsing with aggressive live refill behavior.

## Difference Marking Rules

For each displayed frame where GT and both model outputs are available:

- `iou_full = IoU(full_gafm_bbox, gt_bbox)`
- `iou_base = IoU(baseline_bbox, gt_bbox)`
- `delta = iou_full - iou_base`

Timeline classification:

- `delta >= difference_iou_threshold`: green
- `delta <= -difference_iou_threshold`: red
- otherwise: neutral

If GT is missing, baseline is unavailable, or a bbox is invalid, the frame stays neutral.

The design compares each model against one GT source rather than comparing models directly to each other. This matches the stated goal of finding frames where one model meaningfully outperforms the other relative to the ground truth.

## Playback State Model

To reduce brittle boolean combinations, the client should use explicit playback states:

- `live_playing`
- `live_paused`
- `timeline_preview`
- `cached_playing`
- `buffering`

The UI and timer behavior should derive from these states rather than ad hoc flags.

## Configuration Changes

`demo/config/client.yaml` already contains the core buffering parameters:

- `display_fps`
- `initial_buffer_seconds`
- `batch_size`
- `buffer_low_watermark`
- `buffer_high_watermark`
- `health_check_interval_ms`

This spec adds:

- `difference_iou_threshold: 0.2`

The design also formalizes one playback timing rule:

- `display_fps` is the authoritative playback cadence source

`playback_interval_ms` currently exists in config, but playback timing in the code is already effectively driven by `display_fps`. The implementation should stop using `playback_interval_ms` for active timing decisions and treat it as compatibility-only input during this change, avoiding two competing definitions of playback speed.

## File-Level Design

Expected file changes:

- `demo/demo_app.py`
  - Integrate explicit playback states
  - Connect the replay cache and timeline
  - Route preview, replay, and return-to-live behavior
- `demo/widgets.py`
  - Update `VideoPanel` resize behavior
  - Add `PlaybackTimeline`
- `demo/sequence_loader.py`
  - Add GT source discovery and loading
- `demo/config_loader.py`
  - Validate any new client config fields
- `demo/config/client.yaml`
  - Add `difference_iou_threshold`
  - Clarify timing fields
- `demo/playback_cache.py`
  - New replay cache and GT delta helpers
- `tests/test_demo_runtime.py` or `tests/test_demo_playback.py`
  - Add replay, resize, GT parsing, and timeline behavior tests

## Error Handling and Fallbacks

The implementation must degrade cleanly in these cases:

- No GT file found:
  - Replay still works
  - Timeline stays neutral
- Baseline initialization failed:
  - Single-model playback still works
  - Timeline difference coloring is disabled
- GT length differs from image sequence length:
  - Use the aligned minimum valid span
  - Out-of-range frames remain replayable but neutral
- Missing cached frame during drag:
  - Clamp preview to the nearest valid cached frame
- Resize/fullscreen changes during replay:
  - Redraw from cached rendered frame source only
  - Do not re-track or rebuild cache entries

## Testing Requirements

The implementation plan must include automated tests for the following:

- `VideoPanel` rescales a retained frame after resize
- Timeline cached range grows only with cached frames
- Timeline drag preview reads from replay cache only
- Slider release leaves playback paused
- Replay resumes from cached frames before returning to live playback
- GT source priority is `visible.txt -> init.txt -> infrared.txt`
- Difference classification matches the configured threshold
- Baseline-disabled and GT-missing sequences remain playable without colored markers

## Success Criteria

The work is successful when:

- Fullscreen or window resize visibly enlarges the video panels instead of leaving them fixed-size
- A user can drag across already-viewed frames and preview them instantly without contacting the server
- Releasing the timeline keeps playback paused at the selected frame
- The timeline visibly marks large IoU deltas between `full_gafm` and `baseline`
- Playback and buffering configuration remains centralized in `demo/config/client.yaml`
- The new behavior is covered by focused tests and does not regress the existing batch-playback flow
