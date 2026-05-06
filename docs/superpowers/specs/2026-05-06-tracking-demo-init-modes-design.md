# Tracking Demo Init Modes and GT Gating Design

Date: 2026-05-06

## Summary

This spec defines a focused extension to the local PyQt tracking demo under `demo/` so the startup flow can support two explicit initialization modes:

1. `init.txt`-driven initialization from dataset metadata
2. Manual ROI initialization from a user-drawn box

The existing responsive UI and cached replay architecture remain in place. The new work adds a clear separation between:

- how a sequence is initialized
- whether GT comparison is semantically valid

The key behavioral rule is user-approved and absolute:

- Only `init.txt` initialization enables GT comparison and timeline difference markers.
- Manual ROI initialization must not perform GT comparison and must not show timeline markers, even if GT files are present for the sequence.

## Context

The current demo already supports:

- responsive `VideoPanel` resizing
- cached replay for frames already rendered in the current sequence
- timeline preview and seek within cached frames
- GT-driven red/green timeline markers based on IoU deltas between `full_gafm` and `baseline`

However, the current implementation still assumes a single startup path and does not distinguish between:

- initialization data coming from the dataset
- initialization data coming from the user

That creates a semantic gap:

- `init.txt` initialization is valid for GT-relative comparison
- manual ROI initialization is not valid for GT-relative comparison because the user-selected first box does not represent dataset GT semantics

This spec closes that gap without changing the server API or the client replay model.

## User-Approved Requirements

The following requirements were confirmed:

- The demo must expose two explicit initialization modes in the UI.
- The user chooses the mode directly; the application must not infer it automatically.
- `init.txt` mode should use the first bbox from `init.txt` directly and skip manual ROI selection.
- Manual ROI mode should preserve the current first-frame ROI drawing flow.
- Only `init.txt` mode may enable GT comparison.
- In manual ROI mode, the timeline must not show red/green GT difference markers.
- In manual ROI mode, replay, cached preview, and timeline seeking must still work normally.
- GT source priority for per-frame comparison remains:
  - `visible.txt`
  - `init.txt`
  - `infrared.txt`
- `init.txt` is used only as the initialization source for frame 0 and as a fallback GT source when higher-priority GT files do not exist.

## Recommended Approach

Use explicit runtime state to separate initialization mode from GT comparison eligibility.

Add:

- a UI control for selecting initialization mode
- sequence metadata that separately exposes `initial_bbox` and `ground_truth_boxes`
- runtime flags in `DemoWindow` for `init_mode` and `gt_compare_enabled`

This is preferred over only adding ad hoc conditionals in `_cache_rendered_frame()` because the current ambiguity is not only about replay markers. It is fundamentally about startup semantics and whether GT-relative evaluation is valid for the current run.

## Scope

### In Scope

- Explicit UI selection between dataset init and manual ROI init
- Separate sequence metadata for startup bbox versus GT sequence
- GT comparison gating based on initialization mode
- Timeline marker suppression in manual ROI mode
- Tests for startup branching and GT gating

### Out of Scope

- Any server-side API change
- Automatic fallback from `init.txt` mode to manual ROI
- New GT files or alternate GT naming conventions beyond the existing priority set
- Any change to replay cache storage format or remote batch tracking protocol

## Architecture

The design introduces a clean split between two concepts that are currently conflated:

1. `initialization bbox`
   - one bbox used to initialize the tracker at startup
   - in dataset-init mode, this comes from the first row of `init.txt`
   - in manual mode, this comes from the ROI selector

2. `ground-truth bbox stream`
   - an optional sequence-length list of GT boxes used only for evaluation-style comparison
   - loaded from `visible.txt`, falling back to `init.txt`, then `infrared.txt`

This separation keeps startup semantics and replay-marker semantics aligned with user intent.

## Component Design

### 1. `SequenceResolver` metadata split

`SequencePaths` in `demo/sequence_loader.py` should expose:

- `initial_bbox: list[float] | None`
- `initial_bbox_source: str | None`
- `ground_truth_boxes: list[list[float]] | None`
- `ground_truth_source: str | None`

Rules:

- `initial_bbox` is read only from the first valid row of `init.txt`
- `ground_truth_boxes` are still resolved by priority:
  - `visible.txt`
  - `init.txt`
  - `infrared.txt`

This means a sequence can have:

- valid `initial_bbox` and valid GT
- valid `initial_bbox` but missing GT
- GT but missing `initial_bbox`

Those cases must remain distinguishable because startup and evaluation are now governed by different rules.

### 2. `DemoWindow` runtime state

`DemoWindow` in `demo/demo_app.py` should introduce explicit runtime state:

- `init_mode`
  - `dataset_init`
  - `manual_roi`
- `gt_compare_enabled`
  - `True`
  - `False`

The mapping is fixed:

- `dataset_init -> gt_compare_enabled=True`
- `manual_roi -> gt_compare_enabled=False`

No other code path should turn GT comparison back on for manual mode.

### 3. Startup UI

Add an initialization-mode selector to the existing control row in `demo/demo_app.py`.

Recommended UI:

- label: initialization mode
- option 1: dataset init from `init.txt`
- option 2: manual ROI

Default:

- dataset init from `init.txt`

Rationale:

- this is the canonical dataset demo path
- it keeps GT comparison enabled by default
- it makes manual ROI an intentional choice rather than an invisible fallback

### 4. Startup branching behavior

`start_demo()` should split into two explicit branches.

#### dataset init from `init.txt`

- Resolve the sequence
- Read `sequence.initial_bbox`
- Do not open `RoiSelectorDialog`
- Set:
  - `init_mode="dataset_init"`
  - `gt_compare_enabled=True`
- Start the existing session-init flow with the dataset bbox

#### manual ROI

- Resolve the sequence
- Render the combined first frame
- Open `RoiSelectorDialog`
- If the user confirms a bbox:
  - set `init_mode="manual_roi"`
  - set `gt_compare_enabled=False`
  - continue with the existing startup flow using the user bbox
- If the user cancels:
  - return to idle without starting sessions

## Replay, Cache, and Timeline Rules

The cached replay design stays intact, but GT-derived metadata becomes mode-gated.

### Cached replay behavior shared by both modes

In both startup modes:

- rendered full-model frames are cached
- rendered baseline frames are cached when compare mode is active and baseline is available
- metadata panels continue to replay from the cache
- cached-range growth, preview, seek, and replay remain enabled

This preserves the existing replay value in manual ROI mode.

### GT comparison in `dataset_init` mode

If `gt_compare_enabled=True`, `_cache_rendered_frame()` may compute:

- `iou_full`
- `iou_baseline`
- `delta_iou`
- `TimelineMarker`

The marker map is then published to the timeline as usual.

### GT comparison in `manual_roi` mode

If `gt_compare_enabled=False`, `_cache_rendered_frame()` must not compute GT comparison state even if:

- `ground_truth_boxes` exist
- both model outputs exist
- the delta threshold is configured

Instead:

- cached entries should store GT-related values as `None` or `TimelineMarker.NEUTRAL`
- the timeline should receive an empty marker map, or an equivalent marker-free state

Result:

- manual ROI mode still supports replay and preview
- the timeline still reflects cached range and current position
- the timeline never displays red/green GT-difference segments

### Timeline ownership boundary

`PlaybackTimeline` in `demo/widgets.py` should remain mode-agnostic.

It should continue to consume only:

- `set_cached_range(...)`
- `set_marker_map(...)`

All mode decisions must stay in `DemoWindow`. This keeps the widget reusable and avoids smearing business logic into painting code.

## Error Handling

The design uses explicit failure rather than automatic downgrade.

### `init.txt` mode failures

If the user selects dataset init from `init.txt` and:

- `init.txt` is missing
- the first bbox row is malformed
- the first bbox row is incomplete

Then the client must:

- show an error
- abort startup
- keep the application out of running state
- not automatically fall back to manual ROI

### Missing GT stream

If `dataset_init` mode has a valid `initial_bbox` but the GT stream is missing:

- startup may still proceed
- tracking and replay still work
- GT markers stay disabled because the data required to compute them is unavailable

### Manual ROI cancellation

If the user cancels ROI selection in manual mode:

- return to idle
- do not create sessions
- do not mutate active playback state for a new run

## Testing Strategy

### 1. Sequence metadata tests

Add tests for `SequenceResolver` so it can independently prove:

- `initial_bbox` is read from `init.txt`
- `initial_bbox_source` points to `init.txt`
- `ground_truth_boxes` still follow `visible.txt -> init.txt -> infrared.txt`
- malformed `init.txt` is reported clearly
- missing `init.txt` is distinguishable from missing GT

### 2. Startup mode branching tests

Add tests for `DemoWindow.start_demo()` behavior:

- `dataset_init` mode does not invoke `RoiSelectorDialog`
- `manual_roi` mode still invokes `RoiSelectorDialog`
- dataset-init startup sets:
  - `init_mode="dataset_init"`
  - `gt_compare_enabled=True`
  - `current_bbox` from `sequence.initial_bbox`
- manual startup sets:
  - `init_mode="manual_roi"`
  - `gt_compare_enabled=False`
  - `current_bbox` from the user-selected ROI

### 3. GT gating tests

Add tests for `_cache_rendered_frame()`:

- when `gt_compare_enabled=True`, GT-based IoU and marker classification still work
- when `gt_compare_enabled=False`, GT-based fields remain neutral even if GT exists
- manual mode publishes an empty marker map to the timeline

### 4. Replay regression tests

Add regression coverage to ensure manual mode does not break replay:

- timeline cached range still updates
- preview still renders cached frames
- seek still commits and remains paused
- marker painting remains absent because the marker map is empty

## File-Level Design

- `demo/sequence_loader.py`
  - add `initial_bbox` and `initial_bbox_source`
  - keep GT resolution separate from initialization-bbox resolution

- `demo/demo_app.py`
  - add initialization-mode control
  - branch startup flow by mode
  - add `init_mode` and `gt_compare_enabled`
  - gate GT comparison and marker publication in `_cache_rendered_frame()`

- `demo/widgets.py`
  - no mode-specific behavior required
  - continue to render markers only when `set_marker_map(...)` receives them

- `tests/test_demo_playback.py`
  - extend sequence-loader tests
  - add startup branching tests
  - add GT gating tests
  - add replay regression tests for marker-free manual mode

## Implementation Notes

- This change should not alter remote worker contracts or server request payloads.
- `current_bbox` remains the startup bbox used to initialize both full and baseline sessions.
- GT comparison remains a client-only concern layered on top of rendered replay caching.
- Existing difference-threshold config remains authoritative, but it becomes inactive in manual mode because GT comparison is disabled there.

## Acceptance Criteria

The feature is complete when all of the following are true:

- The UI exposes explicit dataset-init and manual-ROI startup modes.
- `init.txt` mode starts without opening the ROI dialog.
- Manual mode still uses the ROI dialog.
- Only `init.txt` mode can produce GT-based timeline markers.
- Manual mode still supports replay, preview, and seek but shows no red/green marker segments.
- Missing or malformed `init.txt` in dataset-init mode causes explicit startup failure.
- Existing replay and timeline behavior in dataset-init mode does not regress.
