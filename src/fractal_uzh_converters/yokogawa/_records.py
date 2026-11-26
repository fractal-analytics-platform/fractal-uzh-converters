"""Pydantic models for the Yokogawa `.mlf` and `.mrf` metadata files.

Shared by the CQ3K and the CellVoyager converters: the two instruments write the
same BTS schema, and CQ3K is a strict superset. The fields only a CQ3K `.mrf`
carries are optional here, so the same models parse a CellVoyager `.mrf` — none
of them is read anywhere.

Adapted from https://github.com/fmi-faim/cellvoyager-types
"""

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
)
from pydantic.alias_generators import to_pascal


class Base(BaseModel):
    """Base model with common configuration."""

    model_config = ConfigDict(
        alias_generator=to_pascal,
        # `ignore`, not `forbid`: a firmware update adding one `bts:` attribute
        # would otherwise be a hard parse failure.
        extra="ignore",
    )


class ImageMeasurementRecord(Base):
    """Image measurement record (`bts:Type="IMG"`), validated strictly.

    The fields below `z_index` are written by CQ3K and absent from a CellVoyager
    `.mlf`, except `z_image_processing`: both instruments tag a projection with
    it, and both converters split the acquisition on it.
    """

    type: Literal["IMG"]
    time: str
    column: int
    row: int
    time_point: int
    timeline_index: int
    value: str
    x: float
    y: float
    field_index: int
    tile_x_index: int | None = None
    tile_y_index: int | None = None
    z_index: int
    z_image_processing: str | None = None
    z_top: float | None = None
    z_bottom: float | None = None
    action_index: int
    action: str
    z: float
    ch: int
    partial_tile_index: int | None = None


def _int_or_none(value: Any) -> int | None:
    """An integer attribute, or `None` when it is absent or not a number."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


_LenientInt = Annotated[int | None, BeforeValidator(_int_or_none)]


class NonImageMeasurementRecord(Base):
    """Any record that is not an image: `bts:Type="ERR"`, or a type never seen.

    It describes no image, so it is only skipped and reported, never converted.
    Hence every field is optional: the ERR records seen so far already disagree
    on which attributes they carry (an autofocus failure has no
    `bts:FieldIndex` (#41), an "Acquisition Point Error" no `bts:X`/`bts:Y`), and
    one record outside what we have seen must not make the whole `.mlf`
    unparsable.
    """

    type: str | None = None
    time: str | None = None
    column: _LenientInt = None
    row: _LenientInt = None
    time_point: _LenientInt = None
    timeline_index: _LenientInt = None
    value: str = ""


def _record_kind(record: Any) -> str:
    """Route `IMG` records to the strict model and everything else to the lenient."""
    if isinstance(record, dict):
        record_type = record.get("Type")
    else:
        record_type = getattr(record, "type", None)
    return "IMG" if record_type == "IMG" else "other"


#: Dispatch on `bts:Type`, so a malformed image record reports its own errors
#: only, and a record that is not an image is never checked as one.
MeasurementRecord = Annotated[
    Annotated[ImageMeasurementRecord, Tag("IMG")]
    | Annotated[NonImageMeasurementRecord, Tag("other")],
    Discriminator(_record_kind),
]


class MeasurementData(Base):
    """Measurement data: image records, and records that are not images."""

    xmlns: Annotated[dict, Field(alias="xmlns")]
    version: Literal["1.0"]
    # `xmltodict` collapses a lone `<bts:MeasurementRecord>` to a bare dict, so a
    # single-record acquisition has to be accepted here and normalised by the caller.
    measurement_record: list[MeasurementRecord] | MeasurementRecord | None = None


class MeasurementSamplePlate(Base):
    """Measurement sample plate details."""

    name: str
    well_plate_file_name: str
    well_plate_product_file_name: str


class MeasurementChannel(Base):
    """Measurement channel details.

    The last three fields are CQ3K-only and optional so that a CellVoyager
    `.mrf`, which declares none of them, still validates.
    """

    ch: int
    horizontal_pixel_dimension: float
    vertical_pixel_dimension: float
    camera_number: int
    input_bit_depth: int
    input_level: int
    horizontal_pixels: int
    vertical_pixels: int
    filter_wheel_position: int
    filter_position: int
    shading_correction_source: str
    objective_magnification_ratio: float | None = None
    original_horizontal_pixels: int | None = None
    original_vertical_pixels: int | None = None


class MeasurementDetail(Base):
    """Measurement detail metadata.

    `status` is CQ3K-only, hence optional — see `MeasurementChannel`.
    """

    xmlns: Annotated[dict, Field(alias="xmlns")]
    version: Literal["1.0"]
    operator_name: str
    title: str
    application: str
    begin_time: str
    end_time: str
    measurement_setting_file_name: str
    column_count: int
    row_count: int
    time_point_count: int
    field_count: int
    z_count: int
    target_system: str
    release_number: str
    status: str | None = None
    measurement_sample_plate: MeasurementSamplePlate
    measurement_channel: list[MeasurementChannel] | MeasurementChannel
