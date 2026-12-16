"""
Tests for the OME-Zarr (v0.4 and v0.5) to Precomputed raster converter.

The OME-Zarr stores are tiny and written by hand with zarr-python, so the expected
metadata (axes, scale, translation, version) is exactly what each test states.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import zarr
from cloudvolume import CloudVolume

from tissue_map_tools.converters import (
    from_ome_zarr_raster_to_precomputed_raster,
    get_ome_zarr_version,
)

# z, y, x voxel size in microns
SCALE_ZYX = [2.0, 0.5, 0.25]


def _labels() -> np.ndarray:
    labels = np.zeros((6, 16, 20), dtype=np.uint32)
    labels[1:4, 2:9, 3:12] = 5
    labels[4, 10:14, 14:18] = 9
    return labels


def _image() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(2, 6, 16, 20), dtype=np.uint8)


def _write_ome_zarr(
    path: Path,
    data: np.ndarray,
    axes: list[str],
    scale: list[float],
    version: str,
    translation: list[float] | None = None,
) -> Path:
    """Write a single-scale OME-Zarr image (v0.4 -> Zarr v2, v0.5 -> Zarr v3)."""
    zarr_format = 2 if version == "0.4" else 3
    group = zarr.open_group(str(path), mode="w", zarr_format=zarr_format)
    group.create_array("0", data=data, chunks=data.shape)

    axis_types = {"c": "channel", "t": "time"}
    transformations: list[dict] = [{"type": "scale", "scale": scale}]
    if translation is not None:
        transformations.append({"type": "translation", "translation": translation})
    multiscale = {
        "axes": [
            {"name": ax, "type": axis_types.get(ax, "space")}
            | ({} if ax in axis_types else {"unit": "micrometer"})
            for ax in axes
        ],
        "datasets": [{"path": "0", "coordinateTransformations": transformations}],
    }
    if zarr_format == 2:
        group.attrs["multiscales"] = [multiscale | {"version": version}]
    else:
        group.attrs["ome"] = {"version": version, "multiscales": [multiscale]}
    return path


def _expected_resolution_nm(axes: list[str], scale: list[float]) -> list[int]:
    scale_by_axis = dict(zip(axes, scale))
    return [round(1000 * scale_by_axis[ax]) for ax in ["x", "y", "z"]]


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_labels_round_trip(tmp_path: Path, version: str) -> None:
    labels = _labels()
    ome_zarr_path = _write_ome_zarr(
        tmp_path / "labels.zarr", labels, ["z", "y", "x"], SCALE_ZYX, version
    )
    assert get_ome_zarr_version(ome_zarr_path) == version

    precomputed_path = tmp_path / "precomputed"
    from_ome_zarr_raster_to_precomputed_raster(ome_zarr_path, precomputed_path)

    info = json.loads((precomputed_path / "info").read_text())
    assert info["type"] == "segmentation"
    assert info["data_type"] == "uint32"
    assert info["num_channels"] == 1
    assert info["scales"][0]["size"] == [20, 16, 6]  # x, y, z
    assert info["scales"][0]["resolution"] == _expected_resolution_nm(
        ["z", "y", "x"], SCALE_ZYX
    )

    cv = CloudVolume(f"file://{precomputed_path}", mip=0)
    xyz = np.asarray(cv[:, :, :])[..., 0]
    np.testing.assert_array_equal(xyz, labels.transpose(2, 1, 0))


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_image_round_trip(tmp_path: Path, version: str) -> None:
    image = _image()
    axes = ["c", "z", "y", "x"]
    scale = [1.0, *SCALE_ZYX]
    ome_zarr_path = _write_ome_zarr(
        tmp_path / "image.zarr", image, axes, scale, version
    )

    precomputed_path = tmp_path / "precomputed"
    from_ome_zarr_raster_to_precomputed_raster(ome_zarr_path, precomputed_path)

    info = json.loads((precomputed_path / "info").read_text())
    assert info["type"] == "image"
    assert info["num_channels"] == 2
    assert info["scales"][0]["resolution"] == _expected_resolution_nm(axes, scale)

    cv = CloudVolume(f"file://{precomputed_path}", mip=0)
    xyzc = np.asarray(cv[:, :, :])
    np.testing.assert_array_equal(xyzc, image.transpose(3, 2, 1, 0))


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_zero_translation_is_accepted(tmp_path: Path, version: str) -> None:
    # ome-zarr-py >= 0.12 always writes a (zero) translation after the scale
    ome_zarr_path = _write_ome_zarr(
        tmp_path / "labels.zarr",
        _labels(),
        ["z", "y", "x"],
        SCALE_ZYX,
        version,
        translation=[0.0, 0.0, 0.0],
    )
    from_ome_zarr_raster_to_precomputed_raster(ome_zarr_path, tmp_path / "out")
    assert (tmp_path / "out" / "info").exists()


def test_non_zero_translation_is_rejected(tmp_path: Path) -> None:
    ome_zarr_path = _write_ome_zarr(
        tmp_path / "labels.zarr",
        _labels(),
        ["z", "y", "x"],
        SCALE_ZYX,
        "0.5",
        translation=[0.0, 1.0, 0.0],
    )
    with pytest.raises(ValueError, match="Non-zero translations"):
        from_ome_zarr_raster_to_precomputed_raster(ome_zarr_path, tmp_path / "out")


@pytest.mark.parametrize("version", ["0.3", "0.5-dev-spatialdata", "0.6"])
def test_unsupported_version_is_rejected(tmp_path: Path, version: str) -> None:
    ome_zarr_path = _write_ome_zarr(
        tmp_path / "labels.zarr", _labels(), ["z", "y", "x"], SCALE_ZYX, version
    )
    with pytest.raises(ValueError, match="is not supported"):
        from_ome_zarr_raster_to_precomputed_raster(ome_zarr_path, tmp_path / "out")


def test_not_an_ome_zarr_image(tmp_path: Path) -> None:
    # a plain Zarr v3 array without OME metadata
    zarr.create_array(str(tmp_path / "plain.zarr"), data=_labels())
    with pytest.raises(ValueError):
        from_ome_zarr_raster_to_precomputed_raster(
            tmp_path / "plain.zarr", tmp_path / "out"
        )

