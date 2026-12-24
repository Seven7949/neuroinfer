"""Loading electrophysiology recordings from the DANDI Archive.

DANDI distributes neurophysiology data as NWB files, either downloadable or
streamable over HTTP. Two entry points are provided:

* :func:`load_nwb_recording` - open a local NWB file as a SpikeInterface
  recording. Use this when the file is already on disk.
* :func:`load_dandi_recording` - resolve an asset inside a Dandiset through the
  DANDI API and open it, optionally by streaming rather than downloading.

Both return a plain SpikeInterface ``BaseRecording``, so everything downstream
is identical whether the data came from the archive, from a local file, or from
the synthetic generator.

.. note::
   These functions require network access to ``api.dandiarchive.org`` and the
   archive's S3 bucket. In a sandboxed environment without that access they
   raise :class:`DandiAccessError` with an explanation rather than failing
   obscurely deep inside an HTTP library.
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "DandiAccessError",
    "describe_recording",
    "list_dandiset_assets",
    "load_dandi_recording",
    "load_nwb_recording",
]


class DandiAccessError(RuntimeError):
    """Raised when the DANDI Archive cannot be reached or an asset is missing."""


def load_nwb_recording(
    path: str | Path,
    electrical_series_path: str | None = None,
    load_time_vector: bool = False,
):
    """Open a local NWB file as a SpikeInterface recording.

    Parameters
    ----------
    path
        Path to the ``.nwb`` file.
    electrical_series_path
        Internal path of the electrical series to read, e.g.
        ``"acquisition/ElectricalSeriesAp"``. When ``None``, SpikeInterface
        picks the only series present and raises if the file holds several.
    """
    import spikeinterface.extractors as se

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"NWB file not found: {path}")

    kwargs: dict = {"load_time_vector": load_time_vector}
    if electrical_series_path is not None:
        kwargs["electrical_series_path"] = electrical_series_path
    return se.NwbRecordingExtractor(file_path=str(path), **kwargs)


def list_dandiset_assets(dandiset_id: str, version: str = "draft", limit: int = 50) -> list[dict]:
    """List NWB assets in a Dandiset.

    Returns
    -------
    list of dict
        One entry per asset with ``path``, ``size`` and ``asset_id``.
    """
    try:
        from dandi.dandiapi import DandiAPIClient
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise DandiAccessError(
            "the 'dandi' package is required; install with: pip install neuroinfer[sorting]"
        ) from exc

    try:
        with DandiAPIClient() as client:
            dandiset = client.get_dandiset(dandiset_id, version)
            out = []
            for asset in dandiset.get_assets():
                if asset.path.endswith(".nwb"):
                    out.append(
                        {"path": asset.path, "size": asset.size, "asset_id": asset.identifier}
                    )
                if len(out) >= limit:
                    break
            return out
    except Exception as exc:
        raise DandiAccessError(
            f"could not reach the DANDI Archive for Dandiset {dandiset_id}: {exc}"
        ) from exc


def load_dandi_recording(
    dandiset_id: str,
    asset_path: str,
    version: str = "draft",
    stream: bool = True,
    download_dir: str | Path | None = None,
    electrical_series_path: str | None = None,
):
    """Open an NWB asset from a Dandiset as a SpikeInterface recording.

    Parameters
    ----------
    dandiset_id
        Six-digit Dandiset identifier, e.g. ``"000409"``.
    asset_path
        Path of the asset inside the Dandiset.
    stream
        When ``True`` the file is read remotely over HTTP (fsspec-backed) and
        nothing is written to disk; when ``False`` it is downloaded first to
        ``download_dir``. Streaming is convenient for inspection, but a full
        sorting run reads the whole file repeatedly and is usually faster from
        a local copy.
    """
    try:
        from dandi.dandiapi import DandiAPIClient
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise DandiAccessError(
            "the 'dandi' package is required; install with: pip install neuroinfer[sorting]"
        ) from exc

    try:
        with DandiAPIClient() as client:
            asset = client.get_dandiset(dandiset_id, version).get_asset_by_path(asset_path)
            url = asset.get_content_url(follow_redirects=1, strip_query=True)
    except Exception as exc:
        raise DandiAccessError(
            f"could not resolve asset '{asset_path}' in Dandiset {dandiset_id}: {exc}"
        ) from exc

    import spikeinterface.extractors as se

    if stream:
        kwargs: dict = {"stream_mode": "fsspec", "file_path": url}
        if electrical_series_path is not None:
            kwargs["electrical_series_path"] = electrical_series_path
        try:
            return se.NwbRecordingExtractor(**kwargs)
        except Exception as exc:
            raise DandiAccessError(f"streaming read failed for {asset_path}: {exc}") from exc

    target = Path(download_dir or ".") / Path(asset_path).name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            asset.download(target)
        except Exception as exc:
            raise DandiAccessError(f"download failed for {asset_path}: {exc}") from exc
    return load_nwb_recording(target, electrical_series_path=electrical_series_path)


def describe_recording(recording) -> dict:
    """Summarise a recording for provenance reporting."""
    return {
        "num_channels": int(recording.get_num_channels()),
        "sampling_frequency_hz": float(recording.get_sampling_frequency()),
        "duration_s": float(recording.get_total_duration()),
        "num_segments": int(recording.get_num_segments()),
        "dtype": str(recording.get_dtype()),
        "has_probe": recording.get_probe() is not None if hasattr(recording, "get_probe") else False,
    }
