import os
import re
from functools import wraps
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from clinicadl.io.maps import Maps
from clinicadl.utils.dictionary.suffixes import TSV
from clinicadl.utils.exceptions import add_note


def setup_ddp(rank: int, world_size: int, port: int) -> None:
    """
    Sets up DDP. Expects of course GPUs.
    """
    assert torch.cuda.device_count() >= world_size
    torch.cuda.set_device(rank)
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    backend = "nccl"
    dist.init_process_group(backend, rank=rank, world_size=world_size)


def ddp_cleanup() -> None:
    """
    Stops DDP.
    """
    dist.destroy_process_group()


def ddp_wrapper(func: callable) -> callable:
    """
    Turns a function into a function compatible
    with DDP multiprocessing.
    """

    @wraps(func)
    def wrapped(rank, world_size, port, *args, **kwargs):
        try:
            setup_ddp(rank, world_size, port)
            func(rank, *args, **kwargs)
        finally:
            ddp_cleanup()

    return wrapped


def ddp_test(func: callable, world_size: int) -> None:
    """
    Selects and random port and launch parallelism.
    """
    port = np.random.randint(10000, 20000)
    mp.spawn(func, args=(world_size, port), nprocs=world_size, join=True)


def compare_maps_dir(
    out_dir: Path, ref_dir: Path, except_: Optional[list[str | Path]] = None
) -> None:
    """
    Compare any directory of two MAPS.

    `except_` may contain exact paths or glob patterns, relative to `ref_dir`.
    Examples:
        - "foo.txt"
        - "subdir/*.json"
        - "**/tmp_*"
        - Path("logs/**")
    """
    import os

    if except_ is None:
        except_ = []
    
    except_patterns = [str(p) for p in except_]

    assert len(list(Path(out_dir).iterdir())) > 0
    assert len(list(Path(ref_dir).iterdir())) > 0

    def should_skip(rel_path: Path) -> bool:
        rel = rel_path.as_posix()
        return any(rel_path.match(p) or rel == p for p in except_patterns)

    for (root, dirs, files), (ref_root, ref_dirs, ref_files) in zip(
        os.walk(out_dir), os.walk(ref_dir)
    ):
        dirs.sort()
        ref_dirs.sort()

        root_path = Path(root)
        ref_root_path = Path(ref_root)

        for dir_ in dirs[:]:
            rel = (ref_root_path / dir_).relative_to(ref_dir)
            if should_skip(rel):
                dirs.remove(dir_)
                if dir_ in ref_dirs:
                    ref_dirs.remove(dir_)

        for f in files[:]:
            rel = (ref_root_path / f).relative_to(ref_dir)
            if should_skip(rel):
                files.remove(f)
                if f in ref_files:
                    ref_files.remove(f)

        for file, ref_file in zip(sorted(files), sorted(ref_files)):
            assert file == ref_file, f"Comparing {file} and {ref_file}"
            try:
                _compare_any_file(
                    file := root_path / file,
                    ref_file := ref_root_path / ref_file,
                )
            except AssertionError as e:
                add_note(e, f"Error raised when comparing {file} and {ref_file}")
                raise

def _compare_any_file(file: Path, ref_file: Path) -> None:
    """
    To compare any files that can be found in a MAPS.
    """
    content = Maps.open_file(file)
    ref_content = Maps.open_file(ref_file)

    if file.name.startswith("environment"):
        return

    elif file.name == "computational.tsv":
        _soft_compare_df(content, ref_content)

    elif file.suffix == TSV:
        pd.testing.assert_frame_equal(content, ref_content)
    else:
        _compare_anything(content, ref_content)


def _compare_anything(content: Any, ref_content: Any) -> None:
    """
    To compare any information that can be found in a MAPS.
    """
    if isinstance(content, dict) and isinstance(ref_content, dict):
        assert set(content.keys()) == set(
            ref_content.keys()
        ), f"OUT: {content.keys()}, REF: {ref_content.keys()}"
        for key in content:
            try:
                _compare_anything(content[key], ref_content[key])
            except AssertionError as e:
                add_note(e, f"Error raised when comparing '{key}'")
                raise
    elif isinstance(content, list) and isinstance(ref_content, list):
        assert len(content) == len(ref_content)
        try:
            content = sorted(content)
            ref_content = sorted(ref_content)
        except TypeError:
            pass
        for c, ref_c in zip(content, ref_content):
            _compare_anything(c, ref_c)
    elif isinstance(content, torch.Tensor) and isinstance(ref_content, torch.Tensor):
        torch.testing.assert_close(content, ref_content)
    else:
        if isinstance(content, str) and isinstance(ref_content, str):
            content = _normalize_str(content)
            ref_content = _normalize_str(ref_content)

        assert content == ref_content, f"\nOUT:\n {content}\n" + f"REF:\n {ref_content}"


def _soft_compare_df(df1: pd.DataFrame, df2: pd.DataFrame) -> None:
    """
    To compare only the number of values of each columns.
    """
    assert (df1.columns == df2.columns).all()
    for column in df1.columns:
        assert len(df1[column].dropna()) == len(df2[column].dropna())


PATH_PATTERN = r'(?:[A-Za-z]:\\[^ \n\r\t]*)|(?:/[^\s"\']+)'
OBJECT_ADRESS_PATTERN = r"\s+at 0x[0-9A-Fa-f]+"
DATE_PATTERN = r"^(\s*Date:\s*).*$|\b\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\b"
THROUGHPUT_PATTERN = r"^(\s*Throughput:\s*).*$"
NUMBER_PATTERN = r"\b\d*\.\d+(?:[eE][+-]?\d+)?\b|\b\d+[eE][+-]?\d+\b"
TRACE_BACK_PATTERN = r"Traceback[\s\S]*?(?=torch\.OutOfMemoryError)"


def _normalize_str(text: str) -> str:
    """
    To remove dates and numerical values in a file.
    """
    normalized = []
    for line in text.splitlines():
        line = re.sub(THROUGHPUT_PATTERN, r"\1<throughput>", line)
        line = re.sub(DATE_PATTERN, r"\1<date>", line)
        line = re.sub(OBJECT_ADRESS_PATTERN, "<hash>", line)
        line = re.sub(
            NUMBER_PATTERN,
            lambda m: _replace_with_same_length(m, "x"),
            line,
        )
        line = re.sub(PATH_PATTERN, "<path>", line)

        normalized.append(line)

    file = "\n".join(normalized)
    file = re.sub(TRACE_BACK_PATTERN, "<traceback>", file)

    return file


def _replace_with_same_length(match, char="x"):
    """
    Return a replacement string with the same length as the match.
    """
    return char * len(match.group(0))
