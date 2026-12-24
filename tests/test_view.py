from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from cloudvolume import CloudVolume

pytest.importorskip("napari")
pytest.importorskip("igneous")

from tissue_map_tools.igneous_converters import (
    from_precomputed_raster_to_precomputed_meshes,
)
from tissue_map_tools.view import view_precomputed_in_napari


@pytest.mark.parametrize(
    "object_ids",
    [
        [1, 2, 3],  # the first mesh must not be dropped
        [1, 2, 40],  # gaps in the IDs must not raise an error
    ],
)
def test_view_precomputed_in_napari_shows_all_meshes(
    tmp_path: Path, object_ids: list[int]
) -> None:
    # one 8x8x8 cube per object, next to each other along x
    labels = np.zeros((64, 32, 32), dtype=np.uint32)
    for position, object_id in enumerate(object_ids):
        x = 8 + 16 * position
        labels[x : x + 8, 8:16, 8:16] = object_id
    CloudVolume.from_numpy(
        labels,
        vol_path=f"file://{tmp_path}",
        resolution=(1000, 1000, 1000),
        layer_type="segmentation",
    )
    from_precomputed_raster_to_precomputed_meshes(
        data_path=str(tmp_path),
        mesh_name="mesh",
        shape=(64, 32, 32),
        min_chunk_size=(16, 16, 16),
        parallel=1,
    )

    # stand-in for napari.Viewer, so that the test does not need a display
    shown_meshes = []
    viewer = SimpleNamespace(
        add_surface=lambda data, name, **kwargs: shown_meshes.append(name),
        add_vectors=lambda *args, **kwargs: None,
    )
    view_precomputed_in_napari(data_path=str(tmp_path), viewer=viewer, open=False)

    assert shown_meshes == [f"mesh_{object_id}" for object_id in object_ids]