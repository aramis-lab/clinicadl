import multiprocessing
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from tests import utils


@utils.ddp_wrapper
def sum(rank):
    value = torch.tensor([rank + 1])
    dist.all_reduce(value)
    assert value.item() == 3


@utils.ddp_wrapper
def sum_gpu(rank):
    value = torch.tensor([rank + 1], device=f"cuda:{rank}")
    dist.all_reduce(value)
    assert value.item() == 3


@utils.ddp_wrapper
def fail(rank):
    if rank == 0:
        raise RuntimeError("intentional worker failure")
    time.sleep(60)


def wait_forever(rank, world_size, port, use_cuda):
    time.sleep(60)


@pytest.mark.parametrize("use_cuda", [False, True])
def test_setup_ddp_selects_backend(monkeypatch, use_cuda):
    initialize = Mock()
    set_device = Mock()
    monkeypatch.setattr(dist, "init_process_group", initialize)
    monkeypatch.setattr(torch.cuda, "device_count", Mock(return_value=2))
    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    utils.setup_ddp(1, 2, 12345, use_cuda=use_cuda, rdv_path=Path("/abs_path/rdv"))
    kwargs = {}
    if not use_cuda:
        kwargs["init_method"] = "file:///abs_path/rdv"
    initialize.assert_called_once_with(
        "nccl" if use_cuda else "gloo",
        rank=1,
        world_size=2,
        timeout=timedelta(seconds=30),
        **kwargs,
    )
    if use_cuda:
        set_device.assert_called_once_with(1)
    else:
        set_device.assert_not_called()
        torch.cuda.device_count.assert_not_called()


@pytest.mark.parametrize("initialized", [False, True])
def test_cleanup_only_destroys_initialized_group(monkeypatch, initialized):
    destroy = Mock()
    monkeypatch.setattr(dist, "is_initialized", lambda: initialized)
    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    utils.ddp_cleanup()
    assert destroy.call_count == int(initialized)


def test_wrapper_preserves_setup_error(monkeypatch):
    monkeypatch.setattr(
        utils, "setup_ddp", Mock(side_effect=RuntimeError("setup failed"))
    )
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="setup failed"):
        sum(0, 2, 12345, False)


@pytest.mark.parametrize(
    "worker,use_cuda",
    [
        pytest.param(
            sum,
            False,
            marks=pytest.mark.skipif(
                not dist.is_gloo_available(), reason="PyTorch Gloo unavailable"
            ),
        ),
        pytest.param(
            fail,
            False,
            marks=pytest.mark.skipif(
                not dist.is_gloo_available(), reason="PyTorch Gloo unavailable"
            ),
        ),
        pytest.param(
            sum_gpu,
            True,
            marks=pytest.mark.skipif(
                torch.cuda.device_count() < 2, reason="No more than 1 GPU available"
            ),
        ),
        pytest.param(
            fail,
            True,
            marks=pytest.mark.skipif(
                torch.cuda.device_count() < 2, reason="No more than 1 GPU available"
            ),
        ),
    ],
)
def test_real_workers_finish_and_cleanup(worker, use_cuda):
    previous = {p.pid for p in multiprocessing.active_children()}
    if worker is fail:
        with pytest.raises(
            torch.multiprocessing.ProcessRaisedException,
            match="intentional worker failure",
        ):
            utils.ddp_test(worker, 2, use_cuda=use_cuda)
    else:
        utils.ddp_test(worker, 2, use_cuda=use_cuda)
    assert {p.pid for p in multiprocessing.active_children()} <= previous


@pytest.mark.parametrize(
    "use_cuda",
    [
        pytest.param(
            False,
            marks=pytest.mark.skipif(
                not dist.is_gloo_available(), reason="PyTorch Gloo unavailable"
            ),
        ),
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                torch.cuda.device_count() < 2, reason="No more than 1 GPU available"
            ),
        ),
    ],
)
def test_timeout_stops_workers(use_cuda):
    previous = {p.pid for p in multiprocessing.active_children()}
    with pytest.raises(TimeoutError, match="did not finish"):
        utils.ddp_test(wait_forever, 2, use_cuda=use_cuda, timeout=1)
    assert {p.pid for p in multiprocessing.active_children()} <= previous
