"""Validated time alignment between one video run and one event replay."""

import json
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


class AlignmentModel(BaseModel):
    """Strict immutable alignment boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class AlignmentAnchor(AlignmentModel):
    """One human-verifiable moment present in both evidence sources."""

    label: str = Field(min_length=1)
    video_timestamp_s: float = Field(ge=0)
    event_timestamp_s: float = Field(ge=0)


class ReplayAlignment(AlignmentModel):
    """A bounded affine time fit for compatible video and event evidence."""

    schema_version: Literal["1.0"] = "1.0"
    status: Literal["validated"] = "validated"
    alignment_id: str = Field(min_length=1)
    video_run_id: str = Field(min_length=1)
    replay_run_id: str = Field(min_length=1)
    video_match_id: str = Field(min_length=1)
    event_match_id: str = Field(min_length=1)
    method: Literal["manual_anchor_fit", "provider_clock_fit"]
    anchors: tuple[AlignmentAnchor, ...] = Field(min_length=3)
    validated_at: datetime
    limitations: tuple[str, ...] = Field(min_length=1)

    def _fit(self) -> tuple[float, float, float]:
        video = [anchor.video_timestamp_s for anchor in self.anchors]
        event = [anchor.event_timestamp_s for anchor in self.anchors]
        mean_video = sum(video) / len(video)
        mean_event = sum(event) / len(event)
        denominator = sum((value - mean_video) ** 2 for value in video)
        if denominator <= 0:
            raise ValueError("alignment anchors must span video time")
        rate = (
            sum(
                (video_value - mean_video) * (event_value - mean_event)
                for video_value, event_value in zip(video, event, strict=True)
            )
            / denominator
        )
        offset = mean_event - rate * mean_video
        maximum_residual = max(
            abs(event_value - (rate * video_value + offset))
            for video_value, event_value in zip(video, event, strict=True)
        )
        return rate, offset, maximum_residual

    @model_validator(mode="after")
    def validate_alignment(self) -> Self:
        if self.video_match_id != self.event_match_id:
            raise ValueError("video and event evidence must identify the same match")
        video_times = [anchor.video_timestamp_s for anchor in self.anchors]
        event_times = [anchor.event_timestamp_s for anchor in self.anchors]
        if any(
            later <= earlier
            for earlier, later in zip(video_times, video_times[1:], strict=False)
        ):
            raise ValueError("video anchor times must be strictly increasing")
        if any(
            later <= earlier
            for earlier, later in zip(event_times, event_times[1:], strict=False)
        ):
            raise ValueError("event anchor times must be strictly increasing")
        if video_times[-1] - video_times[0] < 60:
            raise ValueError("alignment anchors must span at least 60 video seconds")
        if len({anchor.label for anchor in self.anchors}) != len(self.anchors):
            raise ValueError("alignment anchor labels must be unique")
        rate, _, maximum_residual = self._fit()
        if not 0.98 <= rate <= 1.02:
            raise ValueError("alignment clock rate is outside the validated range")
        if maximum_residual > 0.75:
            raise ValueError("alignment residual exceeds 0.75 seconds")
        return self

    @computed_field
    @property
    def video_to_event_rate(self) -> float:
        return self._fit()[0]

    @computed_field
    @property
    def event_offset_s(self) -> float:
        return self._fit()[1]

    @computed_field
    @property
    def maximum_residual_s(self) -> float:
        return self._fit()[2]

    @computed_field
    @property
    def event_start_s(self) -> float:
        return self.anchors[0].event_timestamp_s

    @computed_field
    @property
    def event_end_s(self) -> float:
        return self.anchors[-1].event_timestamp_s

    def video_timestamp(self, event_timestamp_s: float) -> float | None:
        """Map event time inside the validated segment to source-video time."""

        if not self.event_start_s <= event_timestamp_s <= self.event_end_s:
            return None
        return (event_timestamp_s - self.event_offset_s) / self.video_to_event_rate


def write_replay_alignment(alignment: ReplayAlignment, path: Path) -> None:
    """Persist source anchors while forcing every reader to recompute the fit."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            alignment.model_dump(
                mode="json",
                exclude_computed_fields=True,
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
