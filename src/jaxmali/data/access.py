"""Where a product lives, and how it is opened there: never copied first.

A product is read in place: a local path, an object in S3 (the instance role's credentials), or a
public object store (an S3-compatible endpoint read anonymously). A region of a product touches only
the bytes its chunks occupy, so a local copy buys nothing a read does not, and the archive stays
the one copy.

**The format decides the engine, read off the first bytes, never off the name**:

* HDF5's signature (the byte 0x89, then ``HDF``): netCDF-4 / HDF5, xarray's ``h5netcdf`` engine over
  the seekable object. The core ``netcdf4`` wheel cannot: its netCDF-C has no S3 support
  (``s3://…#mode=bytes`` -> "Protocol s3 not supported") and its URL parser refuses a presigned
  query string ("Malformed URL").
* ``CDF`` and a version byte of 1, 2 or 5: netCDF-3 classic, 64-bit offset and 64-bit data, which is
  what MALI's mesh files are: :class:`NetCDF3File`, a lazy reader over byte ranges. xarray's
  ``scipy`` engine reads every variable at open when it is handed a file object rather than a path,
  and a forcing file runs to tens of GB.

The S3 stack (``s3fs``, ``h5netcdf``, ``h5py``, ``tifffile``) is the ``data`` extra and is imported
lazily, so the readers of local files need none of it.
"""

from __future__ import annotations

import dataclasses
import struct
from typing import IO, TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt
    import xarray as xr
    from fsspec import AbstractFileSystem


@dataclasses.dataclass(frozen=True)
class Location:
    """Where one object lives.

    ``uri`` is a local path, ``s3://bucket/key`` or ``https://…``; ``endpoint_url`` and ``anon``
    select a public S3-compatible store.
    """

    uri: str
    endpoint_url: str | None = None
    anon: bool = False

    @property
    def is_remote(self) -> bool:
        """Whether the object is in S3 or behind a URL rather than on a path."""
        return self.uri.startswith(("s3://", "https://", "http://"))

    def join(self, name: str) -> Location:
        """The object ``name`` beside this one (a prefix ending in ``/``, or a key's directory).

        Args:
            name: The object's name.

        Returns:
            Its location, in this one's store.
        """
        base = self.uri if self.uri.endswith("/") else self.uri.rsplit("/", 1)[0] + "/"
        return dataclasses.replace(self, uri=base + name)


def _filesystem(loc: Location) -> AbstractFileSystem:
    if loc.uri.startswith("s3://"):
        import s3fs

        kw: dict = {"anon": loc.anon}
        if loc.endpoint_url:
            kw["client_kwargs"] = {"endpoint_url": loc.endpoint_url}
        return s3fs.S3FileSystem(**kw)
    import fsspec

    return fsspec.filesystem("https")


def _open_binary(loc: Location, block_size: int = 8 * 2**20) -> IO[bytes]:
    """A seekable binary handle on ``loc``: a range read per access, no local copy.

    Args:
        loc: The object.
        block_size: The bytes a remote read fetches at once.

    Returns:
        The handle.
    """
    if not loc.is_remote:
        return open(loc.uri, "rb")
    return _filesystem(loc).open(loc.uri, "rb", block_size=block_size, cache_type="readahead")


def list_objects(prefix: Location) -> list[str]:
    """The object names under ``prefix`` (a directory or S3 prefix), sorted.

    Args:
        prefix: The directory or prefix.

    Returns:
        The names, without the prefix.
    """
    if not prefix.is_remote:
        import os

        return sorted(os.listdir(prefix.uri))
    fs = _filesystem(prefix)
    return sorted(p.rsplit("/", 1)[-1] for p in fs.ls(prefix.uri.rstrip("/") + "/", detail=False))


def object_identity(loc: Location) -> str:
    """A content identity for provenance, without reading a remote object.

    S3's ETag (a multipart ETag is still content-derived), or a local file's sha256 (read once,
    streamed); an object behind a URL is named by its URL.

    Args:
        loc: The object.

    Returns:
        ``etag:…``, ``sha256:…`` or ``url:…``.
    """
    if loc.uri.startswith("s3://"):
        info = _filesystem(loc).info(loc.uri)
        return f"etag:{str(info.get('ETag', '')).strip(chr(34))}"
    if not loc.is_remote:
        import hashlib

        h = hashlib.sha256()
        with open(loc.uri, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        return f"sha256:{h.hexdigest()}"
    return f"url:{loc.uri}"


def signature(handle: IO[bytes]) -> bytes:
    """The first 8 bytes, the handle rewound.

    Args:
        handle: A seekable binary handle.

    Returns:
        The bytes.
    """
    sig = handle.read(8)
    handle.seek(0)
    return sig


def open_dataset(loc: Location, group: str | None = None) -> xr.Dataset | NetCDF3File:
    """An object as a dataset read in place, by its signature.

    An ``xarray.Dataset`` (netCDF-4/HDF5, lazy) or a :class:`NetCDF3File` (netCDF-3, lazy).

    Args:
        loc: The object.
        group: One netCDF-4 group to open; netCDF-3 has none.

    Returns:
        The dataset.

    Raises:
        ValueError: A group is asked of a file that is not HDF5, or the signature is neither HDF5's
            nor netCDF-3's.
    """
    f = _open_binary(loc)
    sig = signature(f)
    if sig.startswith(b"\x89HDF"):
        import xarray as xr

        if not loc.is_remote:
            # a local file through the core `netcdf4` engine (no extra needed); xarray's CF
            # decoding (``_FillValue`` -> NaN) is the engine-independent half, so the values are
            # the remote h5netcdf read's
            f.close()
            return xr.open_dataset(
                loc.uri, engine="netcdf4", group=group, decode_times=False, mask_and_scale=True
            )
        return xr.open_dataset(
            f, engine="h5netcdf", group=group, decode_times=False, mask_and_scale=True
        )
    if group is not None:
        raise ValueError(f"{loc.uri}: a group ({group!r}) needs netCDF-4; this is not HDF5")
    if sig[:3] == b"CDF" and sig[3] in (1, 2, 5):
        return NetCDF3File(f)
    raise ValueError(f"{loc.uri}: signature {sig!r} is neither HDF5 nor netCDF-3")


# ---- netCDF-3, lazily, over byte ranges (the classic format spec, big-endian throughout) -------
_NC_DIMENSION, _NC_VARIABLE, _NC_ATTRIBUTE = 0x0A, 0x0B, 0x0C
_NC_TYPES = {
    1: ">i1",
    2: "S1",
    3: ">i2",
    4: ">i4",
    5: ">f4",
    6: ">f8",
    7: ">u1",
    8: ">u2",
    9: ">u4",
    10: ">i8",
    11: ">u8",
}


@dataclasses.dataclass(frozen=True)
class NetCDF3Variable:
    """One variable's header: its dimensions, dtype, attributes and where its bytes start."""

    name: str
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: np.dtype
    attrs: dict
    begin: int
    vsize: int
    is_record: bool


class NetCDF3File:
    """A netCDF-3 file whose header is parsed at open and whose data is read on request.

    The formats are classic ``CDF1``, 64-bit offset ``CDF2`` and 64-bit data ``CDF5``. Data is read
    by byte range: a record variable's record ``k`` is one contiguous slab at
    ``begin + k * recsize``, so reading a subset of records touches only those, and a cell subset is
    taken from each slab read. Values come back as stored (big-endian decoded to native);
    ``_FillValue`` / ``missing_value`` are the caller's to apply, as the product's convention is.
    """

    def __init__(self, handle: IO[bytes]) -> None:
        """Parse the header.

        Args:
            handle: A seekable binary handle at the file's start.

        Raises:
            ValueError: The file is not netCDF-3, or its header is malformed.
        """
        self._f = handle
        magic = handle.read(4)
        if magic[:3] != b"CDF" or magic[3] not in (1, 2, 5):
            raise ValueError(f"not a netCDF-3 file: {magic!r}")
        self.version = magic[3]
        self._isz = 8 if self.version == 5 else 4  # ``NON_NEG`` (counts, lengths)
        self._osz = 4 if self.version == 1 else 8  # ``OFFSET`` (begin)
        self.numrecs = self._nonneg()
        self.dimensions: dict[str, int | None] = {}
        dim_order: list[str] = []
        for name, length in self._list(_NC_DIMENSION, self._dim):
            self.dimensions[name] = length or None  # 0 = the ``UNLIMITED`` (record) dimension
            dim_order.append(name)
        self.attrs = dict(self._list(_NC_ATTRIBUTE, self._attr))
        raw = list(self._list(_NC_VARIABLE, lambda: self._var(dim_order)))
        recvars = [v for v in raw if v.is_record]
        # the record size: every record variable's vsize, except the spec's one special case — a
        # single record variable of a byte/char/short type is not padded to 4 bytes
        self.recsize = sum(v.vsize for v in recvars)
        if len(recvars) == 1:
            v = recvars[0]
            self.recsize = int(np.prod(v.shape[1:], dtype=np.int64)) * v.dtype.itemsize
        self.variables = {v.name: v for v in raw}

    # -- header primitives --
    def _nonneg(self) -> int:
        fmt = ">q" if self._isz == 8 else ">i"
        return struct.unpack(fmt, self._f.read(self._isz))[0]

    def _name(self) -> str:
        n = self._nonneg()
        s = self._f.read(n)
        self._f.read((4 - n % 4) % 4)
        return s.decode("utf-8")

    def _list(self, tag: int, item: Callable[[], object]) -> list:
        t = struct.unpack(">i", self._f.read(4))[0]
        n = self._nonneg()
        if t == 0 and n == 0:
            return []  # ``ABSENT``
        if t != tag:
            raise ValueError(f"netCDF-3 header: tag {t:#x} where {tag:#x} was expected")
        return [item() for _ in range(n)]

    def _dim(self) -> tuple[str, int]:
        return self._name(), self._nonneg()

    def _values(self, nc_type: int, n: int) -> str | np.ndarray | np.generic:
        dt = np.dtype(_NC_TYPES[nc_type])
        b = self._f.read(n * dt.itemsize)
        self._f.read((4 - (n * dt.itemsize) % 4) % 4)
        if nc_type == 2:
            return b.decode("utf-8", "replace").rstrip("\x00")
        a = np.frombuffer(b, dt).astype(dt.newbyteorder("="))
        return a[0] if a.size == 1 else a

    def _attr(self) -> tuple[str, str | np.ndarray | np.generic]:
        name = self._name()
        nc_type = struct.unpack(">i", self._f.read(4))[0]
        return name, self._values(nc_type, self._nonneg())

    def _var(self, dim_order: list[str]) -> NetCDF3Variable:
        name = self._name()
        ndims = self._nonneg()
        ids = [self._nonneg() for _ in range(ndims)]
        attrs = dict(self._list(_NC_ATTRIBUTE, self._attr))
        nc_type = struct.unpack(">i", self._f.read(4))[0]
        vsize = self._nonneg()
        fmt = ">q" if self._osz == 8 else ">i"
        begin = struct.unpack(fmt, self._f.read(self._osz))[0]
        dims = tuple(dim_order[i] for i in ids)
        is_record = bool(dims) and self.dimensions[dims[0]] is None
        shape = cast(
            "tuple[int, ...]",
            tuple(self.numrecs if self.dimensions[d] is None else self.dimensions[d] for d in dims),
        )
        return NetCDF3Variable(
            name, dims, shape, np.dtype(_NC_TYPES[nc_type]), attrs, begin, vsize, is_record
        )

    # -- data --
    def _read(self, offset: int, nbytes: int) -> bytes:
        self._f.seek(offset)
        return self._f.read(nbytes)

    def read(
        self,
        name: str,
        records: "int | slice | Sequence[int] | npt.NDArray[np.integer] | None" = None,
        rows: "slice | Sequence[int] | npt.NDArray[np.integer] | None" = None,
    ) -> np.ndarray:
        """``name``'s values.

        For a record variable, ``records`` selects records (an int, a slice or an index array; all
        by default) and the result keeps a leading record axis unless ``records`` is an int;
        ``rows`` selects along the first non-record dimension (an index array or slice; all by
        default). For a fixed variable ``records`` must be None and ``rows`` indexes its first
        dimension.

        Args:
            name: The variable.
            records: The records to read, of a record variable.
            rows: The rows to read along the first non-record dimension.

        Returns:
            The values, in native byte order.

        Raises:
            ValueError: ``records`` is given for a fixed variable.
        """
        v = self.variables[name]
        native = v.dtype.newbyteorder("=")
        if not v.is_record:
            if records is not None:
                raise ValueError(f"{name} is not a record variable")
            n = int(np.prod(v.shape, dtype=np.int64)) * v.dtype.itemsize
            a = np.frombuffer(self._read(v.begin, n), v.dtype).reshape(v.shape).astype(native)
            return a if rows is None else a[rows]
        recs = np.arange(self.numrecs)[records if records is not None else slice(None)]
        scalar = np.ndim(recs) == 0
        recs = np.atleast_1d(recs)
        inner = v.shape[1:]
        n = int(np.prod(inner, dtype=np.int64)) * v.dtype.itemsize
        out = []
        for k in recs:
            a = np.frombuffer(self._read(v.begin + int(k) * self.recsize, n), v.dtype)
            a = a.reshape(inner).astype(native)
            out.append(a if rows is None else a[rows])
        stacked = np.stack(out) if out else np.empty((0, *inner), native)
        return stacked[0] if scalar else stacked

    def close(self) -> None:
        """Close the file's handle."""
        self._f.close()

    def __enter__(self) -> NetCDF3File:
        """The file, for a ``with`` block.

        Returns:
            The file itself.
        """
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the file on leaving a ``with`` block.

        Args:
            *exc: The exception that ends the block, if any.
        """
        self.close()
