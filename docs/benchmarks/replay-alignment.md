# Event-to-video replay alignment

## Purpose

Control Room must not imply that an event alert is visible in a video clip
unless both sources describe the same match and their clocks have been
validated. The alignment contract creates that trust boundary while preserving
the current independent SoccerNet video and StatsBomb event demonstrations.

## Validation contract

A `replay-alignment.json` artifact is published only when:

- the video validation run and event replay both contain a non-empty match ID;
- both match IDs are identical;
- at least three named moments are identified in both sources;
- anchor times increase in both sources;
- the anchors span at least 60 video seconds;
- the fitted video-to-event clock rate remains between `0.98` and `1.02`;
- no anchor is more than `0.75` seconds from the fitted clock.

The artifact stores source anchors, source identities, validation time, method,
and limitations. Rate, offset, and residual are recomputed by every reader
instead of being trusted as editable input values.

The validated mapping is affine inside one continuous anchored segment:

```text
event time = video time × fitted rate + fitted offset
```

Events outside the first and final anchors are not mapped.

## Reproduction

First, process the professional video with the event provider's match ID:

```bash
make vision-cli ARGS="validate \
  --video data/raw/video/licensed/match.mp4 \
  --match-id MATCH_ID \
  --output artifacts/real-video/match \
  --player-model models/players.pt \
  --pitch-model models/pitch.pt \
  --ball-model models/ball.pt \
  --device auto"
```

Then identify at least three verifiable moments in both sources and create the
alignment:

```bash
make vision-cli ARGS="align-replay \
  --video-manifest artifacts/real-video/match/validation-run.json \
  --replay-manifest artifacts/intelligence/match/intelligence-run.json \
  --anchor kick-off=VIDEO_SECONDS=EVENT_SECONDS \
  --anchor first-restart=VIDEO_SECONDS=EVENT_SECONDS \
  --anchor late-half=VIDEO_SECONDS=EVENT_SECONDS \
  --output artifacts/alignments/match/replay-alignment.json"
```

An invalid match identity, clock rate, ordering, or residual fails the command
and no validated artifact is written.

## Coach View behavior

The replay disclosure has three plain-language states:

- **Separate evidence sources:** no validated alignment exists, so event
  playback never moves the video.
- **Synchronized historical evidence:** the current event lies inside a
  validated anchored segment, so the source video seeks to the fitted time.
- **Outside synchronized segment:** a valid alignment exists, but the current
  event is outside its anchors, so the video is not moved.

All states explicitly say that historical synchronization is not a live match
feed. State is named in text and is not communicated by color alone.

## Current local result

The current SoccerNet Game State validation clip has professional tracking and
pitch labels but no verified StatsBomb match identity. The Arsenal-Liverpool
event replay therefore returns `status: unavailable`, and the Coach View shows
`Separate evidence sources`. This is the intended result.

The next evidence gate is a rights-cleared or licensed professional video for
the same match as a replayable event source, followed by three or more reviewed
clock anchors.

