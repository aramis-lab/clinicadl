from copy import deepcopy
from unittest.mock import MagicMock, Mock, patch

import pytest
from torch.profiler import ProfilerAction, ProfilerActivity

from clinicadl.callbacks import ProfilerCallback


@pytest.fixture
def trainer_state():
    return Mock(split_idx=0)


@pytest.fixture
def maps(trainer_state, tmp_path):
    maps = MagicMock()
    maps.training.splits[trainer_state.split_idx].logs.profiler = tmp_path / "profiler"
    maps.test.groups["X"].results.splits[0].models["best-mse"].logs.profiler = (
        tmp_path / "profiler_test"
    )
    maps.training.read_checkpoint_name.return_value = (0, "best-mse")
    return maps


@pytest.fixture
def computational_config():
    return Mock(gpu=True)


@patch("torch.profiler.profile")
@patch("torch.profiler.schedule")
@patch("torch.profiler.tensorboard_trace_handler")
@pytest.mark.parametrize("gpu,with_stack", [(True, True), (False, False)])
def test_init_profiler(trace_handler, sched, prof, gpu, with_stack):
    profiler = ProfilerCallback(
        with_stack=with_stack,
        warmup_iterations=41,
        num_measurements=101,
    )
    profiler._init_profiler(Mock(gpu=gpu), traces_path=(path := Mock()))

    assert profiler.prof == prof.return_value

    activities = [ProfilerActivity.CPU]
    if gpu:
        activities.append(ProfilerActivity.CUDA)

    args = prof.call_args.kwargs
    assert args["activities"] == activities
    assert not args["record_shapes"]
    assert not args["with_modules"]
    assert not args["with_flops"]
    assert args["with_stack"] == with_stack
    assert args["profile_memory"]
    assert args["schedule"] == sched.return_value
    assert args["on_trace_ready"] == trace_handler.return_value

    args = sched.call_args.kwargs
    assert args["wait"] == 1
    assert args["warmup"] == 41
    assert args["active"] == 101
    assert args["repeat"] == 1
    assert args["skip_first"] == 0
    assert args["skip_first_wait"] == 0

    trace_handler.assert_called_once_with(path)


@patch("clinicadl.callbacks.ProfilerCallback._init_profiler")
def test_on_train_start(mock, maps, trainer_state, computational_config, tmp_path):
    profiler = ProfilerCallback()
    profiler.on_train_start(
        maps=maps, state=trainer_state, computational=computational_config
    )
    mock.assert_called_once_with(
        computational_config, traces_path=tmp_path / "profiler" / "training"
    )


@patch("clinicadl.callbacks.ProfilerCallback.on_train_start")
def test_on_resume(mock, maps, trainer_state, computational_config, tmp_path):
    profiler = ProfilerCallback()
    profiler.on_resume(
        maps=maps, state=trainer_state, computational=computational_config
    )
    mock.assert_called_once_with(
        maps=maps, state=trainer_state, computational=computational_config
    )


@patch("torch.profiler.profile")
def test_on_epoch(prof, maps, trainer_state, computational_config):
    profiler = ProfilerCallback(epoch_idx=3)
    profiler.on_train_start(
        maps=maps, state=trainer_state, computational=computational_config
    )

    trainer_state.current_epoch = 2
    profiler.on_epoch_start(state=trainer_state)
    assert not profiler.profile
    prof.return_value.start.assert_not_called()

    trainer_state.current_epoch = 3
    profiler.on_epoch_start(state=trainer_state)
    assert profiler.profile
    prof.return_value.start.assert_called_once()
    profiler.on_epoch_end()
    prof.return_value.stop.assert_called_once()

    trainer_state.current_epoch = 4
    profiler.on_epoch_start(state=trainer_state)
    assert not profiler.profile


@patch("torch.profiler.profile")
def test_on_epoch_withou_epoch_idx(maps, trainer_state, computational_config):
    profiler = ProfilerCallback()
    profiler.on_train_start(
        maps=maps, state=trainer_state, computational=computational_config
    )
    trainer_state.current_epoch = 2
    profiler.on_epoch_start(state=trainer_state)
    assert profiler.profile


def _mock_init_profiler(self, *args, **kwargs):
    self.prof = Mock()


@patch(
    "clinicadl.callbacks.ProfilerCallback._init_profiler",
    side_effect=_mock_init_profiler,
    autospec=True,
)
def test_on_test(mock, maps, trainer_state, computational_config, tmp_path):
    profiler = ProfilerCallback()
    profiler.on_test_start(
        maps=maps,
        state=trainer_state,
        model_checkpoint="split-0_best-mse",
        group_name="X",
        computational=computational_config,
    )
    mock.assert_called_once_with(
        profiler, computational_config, traces_path=tmp_path / "profiler_test" / "test"
    )

    assert profiler.profile
    profiler.prof.start.assert_called_once()

    profiler.on_test_end()
    assert not profiler.profile
    profiler.prof.stop.assert_called_once()


@patch(
    "clinicadl.callbacks.ProfilerCallback._init_profiler",
    side_effect=_mock_init_profiler,
    autospec=True,
)
def test_on_validate(mock, maps, trainer_state, computational_config, tmp_path):
    profiler = ProfilerCallback()
    profiler.on_validate_start(
        maps=maps,
        state=trainer_state,
        computational=computational_config,
    )
    mock.assert_called_once_with(
        profiler, computational_config, traces_path=tmp_path / "profiler" / "validation"
    )

    assert profiler.profile
    profiler.prof.start.assert_called_once()

    profiler.on_validate_end()
    assert not profiler.profile
    profiler.prof.stop.assert_called_once()


@patch("clinicadl.callbacks.ProfilerCallback._init_profiler")
def test_on_validation(mock, maps, trainer_state, computational_config):
    profiler = ProfilerCallback()
    profiler.prof = Mock()
    profiler.profile = False
    profiler._computational = computational_config

    profiler.on_validation_start(maps=maps, state=trainer_state)
    mock.assert_not_called()
    assert not profiler.profile

    profiler.profile = True
    profiler.on_validation_start(maps=maps, state=trainer_state)
    profiler.prof.stop.assert_called_once()
    mock.assert_called_once()
    assert profiler.profile
    profiler.prof.start.assert_called_once()


def test_step():
    profiler = ProfilerCallback()
    profiler.prof = Mock()
    for _ in range(3):
        profiler.on_batch_end()
    profiler.prof.step.call_count == 3


def test_functional(computational_config, tmp_path):
    profiler = ProfilerCallback(num_measurements=5, warmup_iterations=3)
    profiler._init_profiler(computational_config, traces_path=tmp_path / "profiler")

    profiler._start()
    assert profiler.prof.current_action == ProfilerAction.NONE
    profiler.on_batch_end()
    for _ in range(3):
        assert profiler.prof.current_action == ProfilerAction.WARMUP
        profiler.on_batch_end()
    for _ in range(4):
        assert profiler.prof.current_action == ProfilerAction.RECORD
        profiler.on_batch_end()
    assert profiler.prof.current_action == ProfilerAction.RECORD_AND_SAVE
    profiler.on_batch_end()
    for _ in range(10):
        assert profiler.prof.current_action == ProfilerAction.NONE
        profiler.on_batch_end()

    profiler._stop()
    assert profiler.prof.step_num == 19

    assert len(list((tmp_path / "profiler").rglob("*"))) == 1
    assert str(list((tmp_path / "profiler").rglob("*"))[0]).endswith("pt.trace.json")


def test_functional_training(maps, trainer_state, computational_config, tmp_path):
    profiler = ProfilerCallback(num_measurements=3, warmup_iterations=2, epoch_idx=2)
    profiler.on_train_start(
        maps=maps, state=trainer_state, computational=computational_config
    )

    for k in [2, 3]:
        trainer_state.current_epoch = k
        profiler.on_epoch_start(state=trainer_state)
        for _ in range(10):
            profiler.on_batch_end()

        profiler.on_validation_start(maps=maps, state=trainer_state)
        for _ in range(3):
            profiler.on_batch_end()

        profiler.on_epoch_end()

    assert len(list((tmp_path / "profiler" / "training").rglob("*"))) == 1
    assert len(list((tmp_path / "profiler" / "validation").rglob("*"))) == 1


def test_finish_before_end(computational_config, tmp_path):
    profiler = ProfilerCallback(num_measurements=5, warmup_iterations=3)
    profiler._init_profiler(computational_config, traces_path=tmp_path / "profiler")
    profiler._start()
    for _ in range(5):
        profiler.on_batch_end()
    profiler._stop()
    assert profiler.prof.step_num == 5

    assert len(list((tmp_path / "profiler").rglob("*"))) == 1


def test_from_to_dict():
    profiler = ProfilerCallback(
        num_measurements=7, warmup_iterations=2, epoch_idx=5, with_stack=True
    )
    new_profiler = ProfilerCallback.from_dict(profiler.to_dict())
    assert new_profiler.config.num_measurements == 7
    assert new_profiler.config.warmup_iterations == 2
    assert new_profiler.config.epoch_idx == 5
    assert new_profiler.config.with_stack


def test_deepcopy(computational_config, tmp_path):
    profiler = ProfilerCallback(num_measurements=42)
    profiler._init_profiler(computational_config, traces_path=tmp_path / "profiler")
    profiler._start()
    profiler.on_batch_end()
    copy_ = deepcopy(profiler)
    assert copy_.config.num_measurements == 42
