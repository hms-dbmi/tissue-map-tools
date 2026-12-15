import dask.array
import numpy as np
from pathlib import Path

from typing import Any
from cloudvolume.dask import to_cloudvolume
from ome_zarr.io import parse_url
from ome_zarr.reader import Reader
from xarray import DataArray, DataTree
from dask.dataframe import DataFrame as DaskDataFrame
from numpy.random import default_rng
import pandas as pd
import json
import zarr
import warnings

from tissue_map_tools.utils import docstring_parameter
from tissue_map_tools.data_model.annotations import (
    AnnotationInfo,
    AnnotationProperty,
    compute_spatial_index,
    write_annotation_id_index,
    write_related_object_id_index,
    write_spatial_index,
    get_coordinates_and_kd_tree,
    AnnotationRelationship,
)
from tissue_map_tools.data_model.annotations_utils import (
    from_pandas_column_to_annotation_property,
    validate_points_dataframe,
)
from tissue_map_tools.data_model.shard_utils import (
    compute_annotation_shard_params,
)

RNG = default_rng(42)

# behavior around this should be improved and made consistent across all the functions
# that convert to precomputed format
DEFAULT_UNITS_FACTOR = 1000

UNITS_FACTOR_DOCS = """\
    The factor to convert the pixel sizes to nanometers. For example, if the pixel
        sizes is in microns, use 1000 (default).
"""


# OME-Zarr (OME-NGFF) versions supported by `from_ome_zarr_raster_to_precomputed_raster`.
# 0.4 is stored in Zarr v2 (`.zattrs`), 0.5 in Zarr v3 (`zarr.json`, under "ome").
SUPPORTED_OME_ZARR_VERSIONS = ("0.4", "0.5")


def get_ome_zarr_version(ome_zarr_path: str | Path) -> str:
    """
    Return the OME-Zarr version of an image (multiscales) group.

    OME-Zarr 0.5 (Zarr v3) stores it in `attributes["ome"]["version"]`; OME-Zarr 0.4
    (Zarr v2) stores it in `multiscales[0]["version"]`.
    """
    group = zarr.open_group(str(ome_zarr_path), mode="r")
    attrs = group.attrs.asdict()
    if "ome" in attrs:
        version = attrs["ome"].get("version")
    elif "multiscales" in attrs:
        version = attrs["multiscales"][0].get("version")
    else:
        raise ValueError(
            f"{ome_zarr_path} is not an OME-Zarr image: no 'ome' or 'multiscales' "
            "metadata found. If you used bioformats2raw you may need to pass the path "
            "to the subdirectory '0'."
        )
    if version is None:
        raise ValueError(f"Could not determine the OME-Zarr version of {ome_zarr_path}.")
    return str(version)

@docstring_parameter(units_factor_docs=UNITS_FACTOR_DOCS)
def from_ome_zarr_raster_to_precomputed_raster(
    ome_zarr_path: str | Path,
    precomputed_path: str | Path,
    is_labels: bool | None = None,
    units_factor: int = DEFAULT_UNITS_FACTOR,
) -> None:
    """
    Converts an OME-Zarr image (v0.4 or v0.5) to Neuroglancer Precomputed format. 
    Only scale 0 is converted; scale 0 may have a scale transformation and an all-zero translation.

    Parameters
    ----------
    ome_zarr_path
        Path to the OME-Zarr directory.
    precomputed_path
        Path to save the Precomputed data.
    is_labels
        If True, the data is treated as labels (i.e., the precomputed format will not have
        the "c" axis, which is used for channels). If False, the data is treated as an image.
        If None, the function will try to infer it from the data.
    units_factor
    {units_factor_docs}
    """
    # read raster data
    ome_zarr_path = Path(ome_zarr_path)
    if not ome_zarr_path.exists():
        raise FileNotFoundError(f"OME-Zarr path {ome_zarr_path} does not exist.")
    version = get_ome_zarr_version(ome_zarr_path)
    if version not in SUPPORTED_OME_ZARR_VERSIONS:
        raise ValueError(
            f"OME-Zarr version {version!r} is not supported (supported: "
            f"{', '.join(SUPPORTED_OME_ZARR_VERSIONS)}). For SpatialData stores use "
            "`from_spatialdata_raster_to_precomputed_raster`."
    )

    reader = Reader(parse_url(ome_zarr_path))
    nodes = list(reader())
    if not nodes:
        raise ValueError(
            "No nodes found in the OME-Zarr directory. If you used "
            "bioformats2raw you may need to pass the path to the "
            "subdirectory '0'"
        )
    found = -1
    for i, node in enumerate(nodes):
        node_path = Path(node.zarr.path).resolve()
        if node_path == ome_zarr_path.resolve():
            found = i
            break
    if found == -1:
        raise ValueError(
            f"OME-Zarr path {ome_zarr_path} does not match any node in the OME-Zarr "
            f"reader. Available nodes: {[str(node.zarr.path) for node in nodes]}"
        )
    dask_data_multiscale = node.data
    dask_data_scale0 = dask_data_multiscale[0]
    print(
        f"Found OME-Zarr node: {node.zarr.path}, with {len(dask_data_multiscale)} "
        f"scales."
        f" Scale 0 has shape {dask_data_scale0.shape} and dtype {dask_data_scale0.dtype}"
    )

    axes = [ax["name"] for ax in node.metadata["axes"]]
    axes_index = {ax: i for i, ax in enumerate(axes)}

    # doesn't validate; bug in bioformats2raw, ome-zarr-models-py, or both
    # import ome_zarr_models
    # import json
    # with open(Path(node.zarr.path) / '.zattrs') as f:
    #     zattrs = f.read()
    #     zattrs = json.loads(zattrs)
    #     del zattrs['multiscales'][0]['metadata']
    #     del zattrs['omero']
    #     ome_zarr_models.v04.Image.model_validate_json(json.dumps(zattrs))

    # TODO: if the validation with ome-zarr-models-py worked, the code below would
    #  not be needed (and we could deal with the general case)
    transformations = node.metadata["coordinateTransformations"]
    # scale 0 is a scale, optionally followed by a translation; ome-zarr-py >= 0.12
    # always writes a (zero) translation, which we accept since the precomputed raster
    # has no offset
    scale0 = {t["type"]: t for t in transformations[0]}
    if any(scale0.get("translation", {}).get("translation", [])):
        raise ValueError(
            "Non-zero translations are not currently supported, got "
            f"{scale0['translation']['translation']}."
        )
    scale_factors = dict(zip(axes, scale0["scale"]["scale"]))

    if "t" in axes:
        if dask_data_scale0.shape[axes_index["t"]] == 1:
            dask_data_scale0 = dask_data_scale0.squeeze(axis=axes_index["t"])
            axes.remove("t")
            axes_index = {ax: i for i, ax in enumerate(axes)}
        else:
            raise ValueError(
                "The OME-Zarr data contains a time dimension, which is not supported by "
                "the Precomputed format. Please convert the data to a single time point."
            )

    # remove c
    if is_labels is not None:
        remove_c = is_labels
        if remove_c and "c" not in axes:
            # nothing to do
            remove_c = False
        if remove_c and dask_data_scale0.shape[axes_index["c"]] > 1:
            raise ValueError(
                "The OME-Zarr data contains multiple channels, but is_labels is True."
            )
        if remove_c and not np.isdtype(dask_data_scale0.dtype, "integral"):
            raise ValueError(
                "The OME-Zarr data is not of integral type, but is_labels is True."
            )
    else:
        is_labels = (
            "c" in axes
            and dask_data_scale0.shape[axes_index["c"]] == 1
            or "c" not in axes
        ) and np.isdtype(dask_data_scale0.dtype, "integral")
        remove_c = is_labels and "c" in axes

    if remove_c:
        dask_data_scale0 = dask_data_scale0.squeeze(axis=axes_index["c"])
        axes.remove("c")
        # not used
        # axes_index = {ax: i for i, ax in enumerate(axes)}

    transposed = _transpose_dask_data_for_cloudvolume(dask_data_scale0, axes=axes)
    if is_labels:
        transposed = ensure_segmentation_dtype_supported_by_neuroglancer(transposed)
 

    pixel_sizes = {
        axis: round(units_factor * scale_factors[axis]) for axis in ["x", "y", "z"]
    }

    layer_type = "segmentation" if is_labels else "image"
    to_cloudvolume(
        arr=transposed,
        layer_type=layer_type,
        cloudpath=str(precomputed_path),
        resolution=[pixel_sizes["x"], pixel_sizes["y"], pixel_sizes["z"]],
    )
    print(
        f"Converted OME-Zarr data from {ome_zarr_path} to the Precomputed format ("
        f"{layer_type}) at {precomputed_path} with pixel sizes {pixel_sizes} and axes {_get_axes_cloudvolume(axes)}."
    )

def ensure_segmentation_dtype_supported_by_neuroglancer(
    arr: dask.array.Array,
) -> dask.array.Array:
    """
    Make sure a label array has a dtype that Neuroglancer can display.

    Neuroglancer's precomputed segmentation layers read unsigned integer labels; a
    signed `int64` volume is written to the info file without error but then does not
    show up in the viewer (`int64` is not in Neuroglancer's data type enum). Signed
    integer labels are therefore cast to the unsigned type of the same width (`int64`
    -> `uint64`, `int32` -> `uint32`; `int16` and `int8` -> `uint32`), after checking
    that no label is negative. Unsigned integer labels are returned unchanged.

    Raises
    ------
    ValueError
        If the labels are not integers, or if a signed array contains negative values.
    """
    dtype = arr.dtype
    if not np.issubdtype(dtype, np.integer):
        raise ValueError(
            f"Labels must have an integer dtype to be displayed as a Neuroglancer "
            f"segmentation, got {dtype}."
        )
    if np.issubdtype(dtype, np.unsignedinteger):
        return arr
    min_value = int(arr.min().compute())
    if min_value < 0:
        raise ValueError(
            f"Labels have dtype {dtype} and contain negative values (min = "
            f"{min_value}), which cannot be represented in Neuroglancer's unsigned "
            "segmentation labels. Please remap the labels first."
        )
    target = np.uint64 if dtype.itemsize == 8 else np.uint32
    warnings.warn(
        f"Casting labels from {dtype} to {np.dtype(target)}: Neuroglancer does not "
        f"support signed integer segmentation data.",
        stacklevel=3,
    )
    return arr.astype(target)



def _get_axes_cloudvolume(
    axes: list[str],
) -> list[str]:
    return [ax for ax in ["x", "y", "z", "c"] if ax in axes]


def _transpose_dask_data_for_cloudvolume(
    dask_data: dask.array.Array, axes: list[str]
) -> dask.array.Array:
    # cloud volume wants x, y, z(, c) axes order
    axes_index = {ax: i for i, ax in enumerate(axes)}
    axes_cloudvolume = _get_axes_cloudvolume(axes)
    return dask_data.transpose(*[axes_index[ax] for ax in axes_cloudvolume])


@docstring_parameter(units_factor_docs=UNITS_FACTOR_DOCS)
def from_spatialdata_raster_to_precomputed_raster(
    raster: DataArray | DataTree,
    precomputed_path: str | Path,
    units_factor: int = DEFAULT_UNITS_FACTOR,
) -> None:
    """

    Parameters
    ----------
    raster
    precomputed_path
    units_factor
    {units_factor_docs}

    Returns
    -------

    """
    import spatialdata as sd

    model = sd.models.get_model(raster)
    if model not in (sd.models.Labels3DModel, sd.models.Image3DModel):
        raise ValueError(
            f"Unsupported model {model}. Only Labels3DModel and Image3DModel are supported."
        )
    transformation = sd.transformations.get_transformation(raster)
    axes = sd.models.get_axes_names(raster)

    transposed = _transpose_dask_data_for_cloudvolume(
        dask_data=raster.data,
        axes=axes,
    )

    layer_type = "segmentation" if model == sd.models.Labels3DModel else "image"
    if layer_type == "segmentation":
        transposed = ensure_segmentation_dtype_supported_by_neuroglancer(transposed)
 

    affine = transformation.to_affine_matrix(
        input_axes=("x", "y", "z"), output_axes=("x", "y", "z")
    )
    if not np.allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3]))):
        raise ValueError(
            "The transformation is not diagonal. Only diagonal transformations are "
            "currently supported."
        )
    pixel_sizes = dict(zip(["x", "y", "z"], np.diag(affine[:3, :3])))
    # the pixel sizes should be in nanometers. This code works for microns and will need
    # to be adapted for general units
    pixel_sizes = {k: round(units_factor * v) for k, v in pixel_sizes.items()}
    # voxel offset doesn't seem to work. We need to discuss this in a bug to cloudvolume
    # we want to be able to translate the volume (after a cropping in SpatialData), using
    # the voxel_offset parameter
    # voxel_offset = tuple([round(t) for t in affine[:3, 3]])

    ##
    to_cloudvolume(
        arr=transposed,
        layer_type=layer_type,
        cloudpath=str(precomputed_path),
        resolution=(pixel_sizes["x"], pixel_sizes["y"], pixel_sizes["z"]),
        # voxel_offset=voxel_offset,
    )
    ##
    print(
        f"Converted OME-Zarr data to the Precomputed format ("
        f"{layer_type}) at {precomputed_path} with pixel sizes {pixel_sizes} and axes {_get_axes_cloudvolume(axes)}."
    )


# specs: https://github.com/google/neuroglancer/blob/master/src/datasource/precomputed/annotations.md
def from_spatialdata_points_to_precomputed_points(
    points: DaskDataFrame | pd.DataFrame,
    precomputed_path: str | Path,
    points_name: str | None = None,
    limit: int = 50000,
    starting_grid_shape: tuple[int, ...] | None = None,
    sharded: bool = False,
) -> None:
    """

    Parameters
    ----------
    points
    precomputed_path
    points_name
    limit
    starting_grid_shape

    Returns
    -------

    Notes
    -----
    Only unshared points supported at the moment.
    """

    if isinstance(points, DaskDataFrame):
        points = points.compute()
    validate_points_dataframe(points)
    spatial_columns = ["x", "y", "z"]
    xyz, kd_tree = get_coordinates_and_kd_tree(points)
    ##
    properties: list[AnnotationProperty] = [
        from_pandas_column_to_annotation_property(df=points, column=col)
        for col in points.columns
        if col not in spatial_columns
    ]
    relationships: list[AnnotationRelationship] = []

    ##
    # compute annotations_by_index_id, used in write_annotation_id_index()
    # TODO: actually, we should probably have the id of the points equal to the index,
    #  instead of resetting it to a contiguous range
    prop_columns = [col for col in points.columns if col not in spatial_columns]
    prop_df = points[prop_columns].copy()
    for col in prop_columns:
        if points[col].dtype == "category":
            prop_df[col] = points[col].cat.codes
    prop_records: list[dict[str, Any]] = prop_df.to_dict("records")
    coords_list: list[list[float]] = points[spatial_columns].to_numpy().tolist()
    annotations_by_index_id: dict[
        int, tuple[list[float], dict[str, Any], dict[str, list[int]]]
    ] = {i: (coords_list[i], prop_records[i], {}) for i in range(len(points))}

    ##
    # compute annotations_by_relationship_id, used in write_related_object_id_index()
    annotations_by_object_id: dict[
        str,
        dict[int, list[tuple[int, list[float], dict[str, Any]]]],
    ] = {}
    ##
    grid = compute_spatial_index(
        xyz=xyz,
        kd_tree=kd_tree,
        limit=limit,
        starting_grid_shape=starting_grid_shape,
    )
    ##
    # TODO: ensure that the data is anisotropic by looking at the coordinate
    #  transformation
    # TODO: the dimensions belows need to be adjusted, here we are assuming the units
    #  to be nanometers
    by_id_sharding = None
    if sharded:
        by_id_spec = compute_annotation_shard_params(len(annotations_by_index_id))
        by_id_sharding = by_id_spec.model_dump(by_alias=True, exclude_none=True)

    spatial: list[dict[str, Any]] = []
    kw = {
        "@type": "neuroglancer_annotations_v1",
        "dimensions": {"x": [1.0, "nm"], "y": [1.0, "nm"], "z": [1.0, "nm"]},
        "lower_bound": grid[0].mins,
        "upper_bound": grid[0].maxs,
        "annotation_type": "POINT",
        "properties": properties,
        "relationships": relationships,
        "by_id": {"key": "by_id", "sharding": by_id_sharding},
        "spatial": spatial,
    }
    for grid_level in grid.values():
        spatial_sharding = None
        if sharded:
            import math as _math

            total_grid_cells = _math.prod(grid_level.grid_shape)
            spatial_spec = compute_annotation_shard_params(total_grid_cells)
            spatial_sharding = spatial_spec.model_dump(by_alias=True, exclude_none=True)
        spatial_item = {
            "key": f"spatial{grid_level.level}",
            "sharding": spatial_sharding,
            "grid_shape": grid_level.grid_shape,
            "chunk_size": grid_level.chunk_size.tolist(),
            "limit": grid_level.limit,
        }
        spatial.append(spatial_item)
    annotation_info = AnnotationInfo(**kw)
    print(annotation_info.model_dump_json(indent=4))

    precomputed_path = Path(precomputed_path)
    if points_name is None:
        points_name = f"points_{limit}"

    root_info_file = precomputed_path / "info"
    if not root_info_file.exists():
        # create empty precomputed volume, since points require a root object to exist
        to_cloudvolume(
            cloudpath=str(precomputed_path), arr=dask.array.from_array(np.array([[[]]]))
        )

    with open(precomputed_path / "info") as infile:
        info = json.loads(infile.read())
        info["annotations"] = points_name
    with open(precomputed_path / "info", "w") as outfile:
        outfile.write(json.dumps(info, indent=4))

    points_path = precomputed_path / points_name
    if points_path.exists():
        raise FileExistsError(
            f"Precomputed path {points_path} already exists. "
            "Please remove it or choose a different path."
        )
    points_path.mkdir(exist_ok=True)
    with open(points_path / "info", "w") as outfile:
        outfile.write(
            annotation_info.model_dump_json(
                indent=4, by_alias=True, exclude_unset=True, exclude_none=True
            )
        )

    write_annotation_id_index(
        info=annotation_info,
        root_path=points_path,
        annotations=annotations_by_index_id,
    )

    write_related_object_id_index(
        info=annotation_info,
        root_path=points_path,
        annotations_by_object_id=annotations_by_object_id,
    )

    ##
    # for each spatial index, compute annotations_by_spatial_chunk, used in
    # write_spatial_index()
    # TODO: we should not use enumerate here because the i is already present in the
    #  key of "AnnotationSpatialLevel". In doing so, one need to check if both start
    #  from 0
    for i, annotation_spatial_level in enumerate(annotation_info.spatial):
        annotations_by_spatial_chunk: dict[
            str, list[tuple[int, list[float], dict[str, Any]]]
        ] = {}
        spatial_key = annotation_spatial_level.key
        grid_level = grid[i]
        for cell, indices in grid_level.populated_cells.items():
            cell_name = "_".join(map(str, cell))
            annotations_by_spatial_chunk[cell_name] = []

            for index in indices:
                coords_index, properties_values, _ = annotations_by_index_id[index]
                annotations_by_spatial_chunk[cell_name].append(
                    (index, coords_index, properties_values)
                )

        write_spatial_index(
            info=annotation_info,
            root_path=points_path,
            spatial_key=spatial_key,
            annotations_by_spatial_chunk=annotations_by_spatial_chunk,
        )
    ##


if __name__ == "__main__":
    import shutil

    # CREATE = True
    CREATE = False
    # SHOW = True
    SHOW = True

    precomputed_path = Path("/Users/macbook/Desktop/test_precomputed_points")
    if CREATE:
        # from_ome_zarr_raster_to_precomputed_raster(
        #     ome_zarr_path="../../out/20_1_gloms/0",
        #     precomputed_path="../../out/20_1_gloms_precomputed",
        #     # is_labels=False,
        # )
        #
        # from_ome_zarr_raster_to_precomputed_raster(
        #     ome_zarr_path="../../out/20_1_gloms/0",
        #     precomputed_path="../../out/20_1_gloms_precomputed",
        #     # is_labels=False,
        # )
        #
        # N_POINTS = 100_000_000
        N_POINTS = 10_000
        # N_POINTS = 101
        df = pd.DataFrame(
            {
                "x": RNG.random(N_POINTS, dtype=np.float32),
                "y": RNG.random(N_POINTS, dtype=np.float32) * 1.5,
                "z": RNG.random(N_POINTS, dtype=np.float32),
                "intensity": RNG.integers(0, 255, N_POINTS, dtype=np.uint32),
                "categorical": RNG.choice(["a", "b", "c"], N_POINTS),
            }
        )
        df["categorical"] = df["categorical"].astype("category")

        if precomputed_path.exists():
            shutil.rmtree(precomputed_path)
        from_spatialdata_points_to_precomputed_points(
            points=df,
            precomputed_path=precomputed_path,
            limit=1000,
        )
    if SHOW:
        import neuroglancer
        import webbrowser

        viewer = neuroglancer.Viewer()

        url = "precomputed://http://localhost:8912"
        with viewer.txn() as s:
            s.layers["points"] = neuroglancer.AnnotationLayer(source=url)

        webbrowser.open(url=viewer.get_viewer_url(), new=2)
        pass
