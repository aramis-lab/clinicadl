import os
import re
import shutil
from ast import Call
from contextlib import nullcontext
from gc import callbacks
from pathlib import Path
from unittest.mock import ANY, MagicMock, Mock, call, patch

import pandas as pd
import pytest
import torch
import torch.nn as nn
import torchio as tio

from clinicadl.callbacks import Callback, CallbacksHandler
from clinicadl.data.dataloader import Batch, CollateFn, DataLoader
from clinicadl.data.datasets import BidsDataset
from clinicadl.io.bids import T1Linear
from clinicadl.io.maps import Maps
from clinicadl.metrics import MetricsHandler
from clinicadl.metrics.config import MetricConfig, MSEMetricConfig
from clinicadl.train import ComputationalConfig, Trainer
from clinicadl.transforms import TransformsHandler
from clinicadl.utils.exceptions import CannotReadJsonError

MAPS_PATH = Path(__file__).parents[1] / "resources" / "maps_example"
CAPS_PATH = Path(__file__).parents[1] / "resources" / "bids" / "derivatives" / "caps"


def _add_maps_to_trainer(trainer: Trainer, tmp_path: Path) -> Maps:
    shutil.copytree(MAPS_PATH, tmp_path, dirs_exist_ok=True)
    maps = Maps(tmp_path)
    maps.read()
    trainer._maps = maps

    return maps


def _setup_dataloader():
    from clinicadl.data.dataloader import Batch
    from clinicadl.data.structures import DataPoint

    batch = Batch(
        [
            DataPoint(
                image=tio.ScalarImage(tensor=torch.randn(1, 3, 3, 3)),
                participant_id=f"sub-{str(i)}",
                session_id=f"ses-{str(i)}",
                label=i,
            )
            for i in range(2)
        ]
    )

    loader = MagicMock()
    loader.__len__.return_value = 2
    loader.__iter__.return_value = [batch, batch]

    return loader


def _setup_real_model():
    from clinicadl.models import SupervisedModel
    from clinicadl.optim.optimizers.config import AdamConfig

    model = SupervisedModel(
        network=nn.Sequential(nn.Conv3d(1, 2, 3), nn.Flatten(), nn.Linear(2, 1)),
        loss=nn.MSELoss(),
        optimizer=AdamConfig(),
    )

    return model


@pytest.fixture()
def callbacks_handler() -> CallbacksHandler:
    cb_handler = CallbacksHandler(
        mock=(mock := Mock(spec=Callback)), mock_2=Mock(spec=Callback)
    )
    cb_handler._first_and_last = []
    cb_handler._ordered = [mock]

    return cb_handler


@pytest.fixture()
def trainer(tmp_path, callbacks_handler) -> Trainer:
    optim = Mock()
    optim.num_epochs = 5
    cb = Callback()
    cb.on_exception = Mock()
    trainer = Trainer(
        maps=tmp_path / "maps",
        model=Mock(),
        metrics={},
        optimization=optim,
        callbacks=callbacks_handler,
    )

    return trainer


@pytest.fixture()
def custom_metric() -> MetricConfig:
    class CustomMetricConfig(MetricConfig):
        @staticmethod
        def optimum():
            return "max"

        @classmethod
        def _get_class(cls):
            return Mock()

    return CustomMetricConfig()


class CustomCollate(CollateFn):
    def __call__(self, samples):
        return super().__call__(samples)


def _simulate_workflow(*args, **kwargs):
    assert torch.initial_seed() == 7
    assert os.environ.get("CLINICADL_DETERMINISTIC") == "true"
    raise ValueError()


class TestSideMethods:
    def test_init(self, tmp_path, custom_metric):
        model = Mock()
        model.cpu.return_value = model
        model.state_dict = Mock(return_value="state_dict")
        optimization = Mock()
        optimization.reset_model = True
        cb = Callback()
        cb.on_trainer_init = Mock()

        trainer = Trainer(
            maps=tmp_path / "maps",
            model=model,
            metrics={"my_metric": custom_metric},
            optimization=optimization,
            callbacks={"cb": cb},
        )
        assert trainer.maps.path == tmp_path / "maps"
        assert trainer.model is model
        assert list(trainer.metrics.metrics.keys()) == ["my_metric"]
        assert trainer.optimization is optimization
        assert trainer.callbacks.user_callbacks["cb"] is cb
        trainer.callbacks.user_callbacks["cb"].on_trainer_init.assert_called_once_with(
            model=model,
            maps=trainer.maps,
            state=trainer.state,
            metrics=trainer.metrics,
            optimization=optimization,
            callbacks=trainer.callbacks,
        )
        assert trainer.state.split_idx is None
        assert trainer._initial_state_dict is None

        metrics = MetricsHandler(my_metric=custom_metric)
        callbacks = CallbacksHandler(cb=cb)
        optimization.reset_model = False
        trainer = Trainer(
            maps=Maps(tmp_path / "maps"),
            model=model,
            metrics=metrics,
            callbacks=callbacks,
            optimization=optimization,
            overwrite=True,
        )
        assert trainer.maps.path == tmp_path / "maps"
        assert trainer.callbacks is callbacks
        assert trainer.metrics is metrics
        model.cpu.assert_called_once()
        assert trainer._initial_state_dict == "state_dict"

        with pytest.raises(FileExistsError):
            Trainer(tmp_path / "maps", model=model)

        loss = Mock()
        loss.reduction = "mean"
        model.get_loss_functions.return_value = {"loss": loss}
        trainer = Trainer(tmp_path / "maps", model=model, overwrite=True)
        model.get_loss_functions.assert_called_once()
        assert trainer.optimization.num_epochs == 10
        assert len(trainer.callbacks.config.callbacks) == 0
        assert list(trainer.metrics.metrics.keys()) == ["loss"]

        # legacy
        trainer = Trainer(
            tmp_path / "maps", model=model, overwrite=True, callbacks=[cb]
        )
        assert trainer.callbacks.user_callbacks["Callback"] is cb

    def test_add_metrics(self, trainer: Trainer, tmp_path, custom_metric):
        maps = _add_maps_to_trainer(trainer, tmp_path)
        trainer.add_metrics(my_metric=custom_metric)
        assert "my_metric" in trainer.metrics.metrics
        f = maps.open_file(maps.metrics_json)
        assert f["metrics"]["my_metric"]["name_"] == "CustomMetric"

    def test_add_callbacks(self, trainer: Trainer, tmp_path):
        class CustomCallback(Callback):
            pass

        maps = _add_maps_to_trainer(trainer, tmp_path)

        trainer.add_callbacks(new_custom=CustomCallback())
        assert isinstance(
            trainer.callbacks.user_callbacks["new_custom"], CustomCallback
        )
        f = maps.open_file(maps.callbacks_json)
        assert len(f["callbacks"]) == 3

    def test_reset_train(self, trainer: Trainer):
        split = Mock()
        split.index = 1
        metrics = Mock()
        optimizers = {"opt": Mock()}
        trainer._reset_model = Mock()

        trainer._reset_train(split, metrics, optimizers)

        assert trainer.state.split_idx == 1
        assert trainer.state.num_epochs == 5
        assert trainer.state.called == "train"
        trainer._reset_model.assert_called_once()
        split.train_dataset.train.assert_called_once()
        split.val_dataset.eval.assert_called_once()
        metrics.reset.assert_called_once_with(reset_df=True)
        optimizers["opt"].zero_grad.assert_called_once()

    def test_reset_model(self, trainer: Trainer):
        trainer.optimization.reset_model = True
        trainer._reset_model()
        trainer.model.reset.assert_called_once()
        trainer.model.reset.reset_mock()
        trainer.optimization.reset_model = False
        trainer._reset_model()
        trainer.model.load_state_dict.assert_called_once_with(
            trainer._initial_state_dict
        )
        trainer.model.reset.assert_not_called()

    def test_reset_epoch(self, trainer: Trainer):
        train_loader = MagicMock()
        train_loader.__len__.return_value = 10

        trainer._reset_epoch(2, train_loader)

        assert trainer.state.current_epoch == 2
        assert trainer.state.num_train_batches == 10
        trainer.model.train.assert_called_once()
        train_loader.set_epoch.assert_called_once_with(2)

    def test_reset_validation(self, trainer: Trainer):
        val_loader = MagicMock()
        val_loader.__len__.return_value = 9
        metrics = Mock()
        trainer.state.split_idx = 1
        trainer.state.called = "train"

        trainer._reset_validation(val_loader, metrics)

        assert trainer.state.split_idx == 1
        assert trainer.state.num_val_batches == 9
        assert trainer.state.called == "train"
        trainer.model.eval.assert_called_once()
        metrics.reset.assert_called_once_with(reset_df=False)

    def test_reset_validate(self, trainer: Trainer):
        val_loader = MagicMock()
        val_loader.__len__.return_value = 6
        metrics = Mock()

        trainer._reset_validate(1, val_loader, metrics)

        assert trainer.state.split_idx == 1
        assert trainer.state.num_val_batches == 6
        assert trainer.state.called == "validate"
        trainer.model.eval.assert_called_once()
        val_loader.dataset.eval.assert_called_once()
        metrics.reset.assert_called_once_with(reset_df=True)

    def test_reset_test(self, trainer: Trainer):
        test_loader = MagicMock()
        test_loader.__len__.return_value = 4
        metrics = Mock()

        trainer._reset_test(test_loader, metrics)

        assert trainer.state.num_test_batches == 4
        assert trainer.state.called == "test"
        trainer.model.eval.assert_called_once()
        test_loader.dataset.eval.assert_called_once()
        metrics.reset.assert_called_once_with(reset_df=True)

    def test_seed_context(self, trainer: Trainer):
        with trainer._seed_context(seed=None, deterministic=False):
            assert not os.environ.get("CLINICADL_GLOBAL_SEED")

        with trainer._seed_context(seed=1, deterministic=True):
            assert os.environ.get("CLINICADL_GLOBAL_SEED") == "1"
            assert os.environ.get("CLINICADL_DETERMINISTIC") == "true"

        assert not os.environ.get("CLINICADL_GLOBAL_SEED")
        assert not os.environ.get("CLINICADL_DETERMINISTIC")

    def test_exception_context(self, trainer: Trainer):
        with pytest.raises(ValueError), trainer._exception_context(
            callbacks_handler=CallbacksHandler(cb=(mock := Mock(spec=Callback)))
        ):
            raise (e := ValueError())
        mock.on_exception.assert_called_once_with(
            model=ANY, maps=ANY, state=ANY, exception=e
        )

    def test_model_to(self, trainer: Trainer):
        comp_config = Mock()
        comp_config.device = torch.device("cpu")
        comp_config.non_blocking = True
        comp_config.channels_last = False

        trainer._model_to(comp_config)

        comp_config.check_device.assert_called()
        trainer.model.to.assert_called_once_with(
            device=torch.device("cpu"), non_blocking=True
        )

        trainer._model = torch.nn.Conv3d(2, 1, 1)
        assert next(iter(trainer._model.parameters())).stride() == (2, 1, 1, 1, 1)
        comp_config.channels_last = True
        trainer._model_to(comp_config)
        assert next(iter(trainer._model.parameters())).stride() == (2, 1, 2, 2, 2)

    def test_batch_to(self, trainer: Trainer):
        comp_config = Mock()
        comp_config.device = torch.device("cpu")
        comp_config.non_blocking = True
        comp_config.channels_last = True

        batch = MagicMock()
        batch.__class__ = Batch
        trainer._batch_to(batch, comp_config)
        batch.to.assert_called_once_with(
            device=torch.device("cpu"), non_blocking=True, channels_last=True
        )

        batch.reset_mock()
        trainer._batch_to((batch, batch), comp_config)
        batch.to.assert_has_calls(
            [
                call(device=torch.device("cpu"), non_blocking=True, channels_last=True),
                call(device=torch.device("cpu"), non_blocking=True, channels_last=True),
            ]
        )

        batch.reset_mock()
        trainer._batch_to({"b1": batch, "b2": batch}, comp_config)
        batch.to.assert_has_calls(
            [
                call(device=torch.device("cpu"), non_blocking=True, channels_last=True),
                call(device=torch.device("cpu"), non_blocking=True, channels_last=True),
            ]
        )

    def test_load_model_checkpoint(self, trainer: Trainer, tmp_path):
        intial_model = nn.Linear(1, 1)
        torch.save(intial_model.state_dict(), tmp_path / "model.pt")

        trainer._load_model_checkpoint(tmp_path / "model.pt")
        trainer.model.to.assert_called_once_with("cpu")

        trainer._model = nn.Linear(1, 1)
        with pytest.raises(AssertionError):
            torch.testing.assert_close(
                next(iter(intial_model.parameters())),
                next(iter(trainer._model.parameters())),
            )
        trainer._load_model_checkpoint(tmp_path / "model.pt")
        torch.testing.assert_close(
            next(iter(intial_model.parameters())),
            next(iter(trainer._model.parameters())),
        )

    @patch("torch.nn.utils.clip_grad_norm_", Mock())
    @patch("torch.nn.utils.clip_grad_value_", Mock())
    def test_clip_gradients(self, trainer: Trainer):
        trainer.model.parameters = Mock(return_value="parameters")
        trainer.optimization.clip_grad_norm = 1.7
        trainer.optimization.grad_norm_type = -1.5
        trainer.optimization.clip_grad_value = None

        trainer._clip_gradients()

        torch.nn.utils.clip_grad_norm_.assert_called_once_with(
            "parameters", max_norm=1.7, norm_type=-1.5
        )
        torch.nn.utils.clip_grad_value_.assert_not_called()
        torch.nn.utils.clip_grad_norm_.reset_mock()
        trainer.optimization.clip_grad_norm = None
        trainer.optimization.clip_grad_value = 0.7

        trainer._clip_gradients()

        torch.nn.utils.clip_grad_norm_.assert_not_called()
        torch.nn.utils.clip_grad_value_.assert_called_once_with(
            "parameters", clip_value=0.7
        )
        torch.nn.utils.clip_grad_value_.reset_mock()
        trainer.optimization.clip_grad_norm = 1.7

        trainer._clip_gradients()

        torch.nn.utils.clip_grad_norm_.assert_called_once()
        torch.nn.utils.clip_grad_norm_.assert_called_once()

    def test_call_event(self, trainer: Trainer):
        e = ValueError()
        trainer._call_event(
            "on_exception",
            callbacks_handler=(mock := Mock()),
            exception=e,
        )
        mock.call_event.assert_called_once_with(
            "on_exception",
            model=trainer.model,
            maps=trainer.maps,
            state=trainer.state,
            exception=e,
        )

    def test_get_split(self, trainer: Trainer, tmp_path):
        maps = _add_maps_to_trainer(trainer, tmp_path)

        bids = BidsDataset(
            bids=CAPS_PATH,
            file_type=T1Linear(
                use_uncropped_image=True,
            ),
            data=pd.DataFrame(
                {
                    "participant_id": ["sub-000", "sub-000", "sub-010", "sub-010"],
                    "session_id": ["ses-M000", "ses-M003", "ses-M003", "ses-M012"],
                }
            ),
        )
        bids.to_json(maps.training.data.train.splits[0].dataset_json, overwrite=True)
        bids.to_json(
            maps.training.data.validation.splits[0].dataset_json, overwrite=True
        )
        DataLoader(bids, batch_size=3).to_json(
            maps.training.data.train.splits[0].dataloader_json, overwrite=True
        )
        DataLoader(bids, batch_size=2).to_json(
            maps.training.data.validation.splits[0].dataloader_json, overwrite=True
        )

        split = trainer._get_split(split_idx=0)
        assert split.split_dir is None
        assert split.index == 0
        assert split.train_dataset.get_participant_session_couples() == {
            ("sub-000", "ses-M000")
        }
        assert split.val_dataset.get_participant_session_couples() == {
            ("sub-010", "ses-M003")
        }
        assert split.train_loader.batch_size == 3
        assert split.val_loader.batch_size == 2

        # errors
        DataLoader(bids, collate_fn=CustomCollate()).to_json(
            maps.training.data.validation.splits[0].dataloader_json, overwrite=True
        )
        with pytest.raises(
            CannotReadJsonError,
            match=f"ClinicaDL could not read the dataloader in {maps.training.data.validation.splits[0].dataloader_json}.\n"
            "Please pass directly the split via 'split'.",
        ):
            trainer._get_split(split_idx=0)

        bids = BidsDataset(
            bids=CAPS_PATH,
            file_type=T1Linear(
                use_uncropped_image=True,
            ),
            data=pd.DataFrame(
                {
                    "participant_id": ["sub-000"],
                    "session_id": ["ses-M000"],
                    "age": [0.0],
                }
            ),
            transforms=TransformsHandler(image_transforms=[tio.RescaleIntensity()]),
        )
        bids.to_json(maps.training.data.train.splits[0].dataset_json, overwrite=True)
        with pytest.raises(
            CannotReadJsonError,
            match=f"ClinicaDL could not read the dataset in {maps.training.data.train.splits[0].dataset_json}.\n"
            "Please pass directly the split via 'split'.",
        ):
            trainer._get_split(split_idx=0)

    def test_get_old_computational_config(self, trainer: Trainer, tmp_path):
        maps = _add_maps_to_trainer(trainer, tmp_path)

        ComputationalConfig(seed=7, deterministic=True).to_json(
            maps.training.splits[0].computational_json, overwrite=True
        )
        comp = trainer._get_old_computational_config(split_idx=0)
        assert comp.seed == 7
        assert comp.deterministic

    def test_get_models_in_split(self, trainer: Trainer):
        maps = Maps(MAPS_PATH)
        maps.read()
        trainer._maps = maps
        iter_ = iter(trainer._get_models_in_split(0, model_checkpoint=None))
        assert next(iter_) == (
            "best-loss",
            maps.training.splits[0].models.best_models.metrics["loss"].model_pt,
        )
        assert next(iter_) == (
            "epoch-3",
            maps.training.splits[0].models.checkpoints.epochs[3].model_pt,
        )
        assert next(iter_) == ("final", maps.training.splits[0].models.final.model_pt)
        with pytest.raises(StopIteration):
            next(iter_)

        iter_ = iter(trainer._get_models_in_split(0, model_checkpoint="epoch-3"))
        assert next(iter_) == (
            "epoch-3",
            maps.training.splits[0].models.checkpoints.epochs[3].model_pt,
        )
        with pytest.raises(StopIteration):
            next(iter_)

    def test_get_dataloader(self, trainer: Trainer, tmp_path):
        maps = _add_maps_to_trainer(trainer, tmp_path)

        caps = BidsDataset(
            bids=CAPS_PATH,
            file_type=T1Linear(
                use_uncropped_image=True,
            ),
            data=pd.DataFrame(
                {"participant_id": ["sub-000"], "session_id": ["ses-M000"]}
            ),
        )
        caps.to_json(maps.training.data.train.splits[0].dataset_json, overwrite=True)
        DataLoader(caps, batch_size=2).to_json(
            maps.training.data.train.splits[0].dataloader_json, overwrite=True
        )
        dataloader = trainer._get_dataloader(maps.training.data.train.splits[0])
        assert isinstance(dataloader.dataset, BidsDataset)
        assert dataloader.batch_size == 2

        DataLoader(caps, collate_fn=CustomCollate()).to_json(
            maps.training.data.train.splits[0].dataloader_json, overwrite=True
        )
        with pytest.raises(
            CannotReadJsonError,
            match=f"ClinicaDL could not read the dataloader in {maps.training.data.train.splits[0].dataloader_json}.\n"
            "Please pass directly the dataloader via 'dataloader'.",
        ):
            trainer._get_dataloader(maps.training.data.train.splits[0])

        caps = BidsDataset(
            bids=CAPS_PATH,
            file_type=T1Linear(
                use_uncropped_image=True,
            ),
            data=pd.DataFrame(
                {
                    "participant_id": ["sub-000"],
                    "session_id": ["ses-M000"],
                    "age": [0.0],
                }
            ),
            transforms=TransformsHandler(image_transforms=[tio.RescaleIntensity()]),
        )
        caps.to_json(maps.training.data.train.splits[0].dataset_json, overwrite=True)
        with pytest.raises(
            CannotReadJsonError,
            match=f"ClinicaDL could not read the dataset in {maps.training.data.train.splits[0].dataset_json}.\n"
            "Please pass directly the dataloader via 'dataloader'.",
        ):
            trainer._get_dataloader(maps.training.data.train.splits[0])

    def test_create_split(self, trainer: Trainer, tmp_path):
        maps = _add_maps_to_trainer(trainer, tmp_path)

        with pytest.raises(
            ValueError, match="Training on split 0 has already been performed."
        ):
            trainer._create_split(split_idx=0)
        trainer._create_split(split_idx=2)
        assert maps.training.splits[2].path.exists()

    def test_create_results_dir(self, trainer: Trainer, tmp_path):
        maps = _add_maps_to_trainer(trainer, tmp_path)

        with pytest.raises(
            FileExistsError,
            match=f"There are already some results for checkpoint 'best-loss' in {maps.test.groups['X'].results.splits[0].models['best-loss'].path}. "
            f"If you want to continue, please first delete the folder.",
        ):
            trainer._create_results_dir(
                maps.test, group_name="X", model_checkpoint="split-0_best-loss"
            )
        trainer._create_results_dir(
            maps.test, group_name="Z", model_checkpoint="split-0_best-loss"
        )
        assert maps.test.groups["Z"].results.splits[0].models["best-loss"].path.exists()

    def test_check_split_exists(self, trainer: Trainer):
        trainer._maps = Maps(MAPS_PATH)
        trainer._maps.read()
        with pytest.raises(KeyError, match="No training performed on split 2."):
            trainer._check_split_exists(2)
        trainer._check_split_exists(0)

    def test_check_group_exists(self, trainer: Trainer):
        trainer._maps = Maps(MAPS_PATH)
        trainer._maps.read()
        with pytest.raises(
            KeyError, match=re.escape("The group you passed ('abc') does not exist yet")
        ):
            trainer._check_group_exists("abc")
        trainer._check_group_exists("X")


class TestTrain:
    @patch(
        "clinicadl.train.trainer.warnings",
        side_effect=lambda *args, **kwargs: nullcontext(),
    )
    def test_train(self, warnings, trainer: Trainer, tmp_path):
        _add_maps_to_trainer(trainer, tmp_path)

        trainer._train = Mock()
        trainer._call_event = Mock()
        split = Mock()
        split.index = 2

        trainer._train.side_effect = _simulate_workflow
        with pytest.raises(ValueError):
            trainer.train(
                split,
                computational=(comp := ComputationalConfig(seed=7, deterministic=True)),
                metrics=["loss"],
                callbacks=["mock"],
            )
        warnings.catch_warnings.assert_called_once()
        warnings.simplefilter.assert_called_once()
        train_args = trainer._train.call_args.kwargs
        assert train_args["split"] is split
        assert train_args["computational"] is comp
        assert train_args["metrics"] == ["loss"]
        assert train_args["resume"] is False
        assert list(train_args["callbacks_handler"].user_callbacks.keys()) == ["mock"]
        assert isinstance(trainer._call_event.call_args.kwargs["exception"], ValueError)
        assert trainer._call_event.call_args.args[0] == "on_exception"
        assert trainer.maps.training.splits[2].path.exists()
        assert torch.initial_seed() != 7
        assert not os.environ.get("CLINICADL_DETERMINISTIC")

    def test__train(self, trainer: Trainer, custom_metric, callbacks_handler):
        trainer._metrics = MetricsHandler(loss=custom_metric, my_metric=custom_metric)
        trainer._metrics.init_metrics()
        trainer._model.build_optimizers.return_value = (optimizers := {"optim": Mock()})
        split = Mock()
        split.index = 0
        comp = Mock()
        comp.get_scaler.return_value = (scaler := Mock())
        trainer._reset_train = Mock()
        trainer._model_to = Mock()
        trainer._train_loop = Mock()

        trainer._train(
            split,
            computational=comp,
            metrics=["loss"],
            resume=False,
            callbacks_handler=callbacks_handler,
        )

        metrics = trainer._train_loop.call_args.kwargs["metrics"]
        assert list(metrics.metrics.keys()) == ["loss"]

        trainer._reset_train.assert_called_once_with(
            split=split, metrics=metrics, optimizers=optimizers
        )
        trainer._model_to.assert_called_once_with(comp)
        callbacks_handler.user_callbacks["mock"].on_train_start.assert_called_once_with(
            model=trainer.model,
            maps=trainer.maps,
            state=trainer.state,
            split=split,
            optimizers=optimizers,
            grad_scaler=scaler,
            optimization=trainer.optimization,
            metrics=metrics,
            callbacks=trainer.callbacks,
            computational=comp,
        )
        trainer._train_loop.assert_called_once_with(
            split=split,
            optimizers=optimizers,
            grad_scaler=scaler,
            metrics=metrics,
            computational=comp,
            callbacks_handler=callbacks_handler,
        )
        callbacks_handler.user_callbacks["mock"].on_train_end.assert_called_once_with(
            model=trainer.model,
            maps=trainer.maps,
            state=trainer.state,
        )

        # resume and metrics=None
        trainer._train_loop.reset_mock()
        callbacks_handler.user_callbacks["mock"].reset_mock()

        trainer._train(
            split,
            computational=comp,
            metrics=None,
            resume=True,
            callbacks_handler=callbacks_handler,
        )

        callbacks_handler.user_callbacks["mock"].on_resume.assert_called_once_with(
            model=trainer.model,
            maps=trainer.maps,
            state=trainer.state,
            split=split,
            optimizers=optimizers,
            grad_scaler=scaler,
            optimization=trainer.optimization,
            metrics=trainer.metrics,
            callbacks=trainer.callbacks,
            computational=comp,
        )
        trainer._train_loop.assert_called_once_with(
            split=split,
            optimizers=optimizers,
            grad_scaler=scaler,
            metrics=trainer.metrics,
            computational=comp,
            callbacks_handler=callbacks_handler,
        )
        callbacks_handler.user_callbacks["mock"].on_train_end.assert_called_once_with(
            model=trainer.model,
            maps=trainer.maps,
            state=trainer.state,
        )

    @patch(
        "clinicadl.train.trainer.autocast",
        side_effect=lambda *args, **kwargs: nullcontext(),
    )
    def test_train_loop(self, autocast, trainer: Trainer, callbacks_handler):
        split = Mock()
        split.train_loader = MagicMock()
        split.train_loader.__len__.return_value = 3
        split.train_loader.__iter__.return_value = (batches := ["a", "b", "c"])
        split.val_loader = Mock()
        optimizers = {"opt1": Mock(), "opt2": Mock()}
        grad_scaler = Mock()
        metrics = Mock()
        comp = ComputationalConfig(amp=True)

        def early_stop(*, state, **kwargs):
            state.should_stop = state.current_epoch == 4

        callbacks_handler.user_callbacks["mock"].on_epoch_end.side_effect = early_stop
        trainer.state.current_epoch = 0
        trainer.optimization.num_epochs = 5
        trainer.optimization.accumulation_steps = 2
        trainer.optimization.evaluation_interval = 3

        trainer.model.forward_step.return_value = "loss"
        reset_epoch = trainer._reset_epoch
        trainer._clip_gradients = Mock()
        trainer._reset_epoch = Mock()
        trainer._reset_epoch.side_effect = reset_epoch
        trainer._batch_to = Mock()
        trainer._validation = Mock()

        trainer._train_loop(
            split, optimizers, grad_scaler, metrics, comp, callbacks_handler
        )

        assert trainer.state.should_stop
        assert trainer.state.current_epoch == 4
        assert trainer.state.current_train_batch == 3
        assert trainer.state.optim_step == 4
        # epoch level
        trainer._reset_epoch.assert_has_calls(
            [
                call(1, train_loader=split.train_loader),
                call(2, train_loader=split.train_loader),
                call(3, train_loader=split.train_loader),
                call(4, train_loader=split.train_loader),
            ]
        )
        callbacks_handler.user_callbacks["mock"].on_epoch_start.assert_has_calls(
            [call(model=trainer.model, maps=trainer.maps, state=trainer.state)] * 4
        )
        callbacks_handler.user_callbacks["mock"].on_epoch_end.assert_has_calls(
            [call(model=trainer.model, maps=trainer.maps, state=trainer.state)] * 4
        )
        trainer._validation.assert_called_once_with(
            split.val_loader,
            metrics=metrics,
            computational=comp,
            callbacks_handler=callbacks_handler,
        )
        # batch level
        callbacks_handler.user_callbacks["mock"].on_batch_start.assert_has_calls(
            [
                call(
                    model=trainer.model, maps=trainer.maps, state=trainer.state, batch=x
                )
                for x in batches * 4
            ]
        )
        trainer._batch_to.assert_has_calls(
            [
                call(
                    x,
                    computational=comp,
                )
                for x in batches * 4
            ]
        )
        callbacks_handler.user_callbacks["mock"].on_batch_end.assert_has_calls(
            [call(model=trainer.model, maps=trainer.maps, state=trainer.state)]
            * len(batches)
            * 4
        )
        # forward
        callbacks_handler.user_callbacks["mock"].on_forward_step_start.assert_has_calls(
            [
                call(
                    model=trainer.model, maps=trainer.maps, state=trainer.state, batch=x
                )
                for x in batches * 4
            ]
        )
        assert autocast.call_count == 12
        autocast.assert_called_with(device_type="cuda", enabled=True)
        trainer.model.forward_step.assert_has_calls(map(lambda x: call(x), batches * 4))
        # backward
        callbacks_handler.user_callbacks[
            "mock"
        ].on_backward_step_start.assert_has_calls(
            [
                call(
                    model=trainer.model,
                    maps=trainer.maps,
                    state=trainer.state,
                    loss="loss",
                    grad_scaler=grad_scaler,
                )
            ]
            * len(batches)
            * 4
        )
        trainer.model.backward_step.assert_has_calls(
            [call("loss", grad_scaler=grad_scaler)] * len(batches) * 4
        )
        callbacks_handler.user_callbacks["mock"].on_backward_step_end.assert_has_calls(
            [call(model=trainer.model, maps=trainer.maps, state=trainer.state)]
            * len(batches)
            * 4
        )
        # optimization
        assert trainer._clip_gradients.call_count == 4
        callbacks_handler.user_callbacks[
            "mock"
        ].on_optimization_step_start.assert_has_calls(
            [
                call(
                    model=trainer.model,
                    maps=trainer.maps,
                    state=trainer.state,
                    optimizers=optimizers,
                    grad_scaler=grad_scaler,
                )
            ]
            * 4
        )
        trainer.model.optimization_step.assert_has_calls(
            [call(optimizers=optimizers, grad_scaler=grad_scaler)] * 4
        )
        assert trainer.model.optimization_step.call_count == 4
        assert optimizers["opt1"].zero_grad.call_count == 4
        assert optimizers["opt2"].zero_grad.call_count == 4
        callbacks_handler.user_callbacks[
            "mock"
        ].on_optimization_step_end.assert_has_calls(
            [
                call(
                    model=trainer.model,
                    maps=trainer.maps,
                    state=trainer.state,
                    optimizers=optimizers,
                    grad_scaler=grad_scaler,
                )
            ]
            * 4
        )

    @patch(
        "clinicadl.train.trainer.autocast",
        side_effect=lambda *args, **kwargs: nullcontext(),
    )
    def test_train_loop_resume(self, autocast, trainer: Trainer, callbacks_handler):
        split = Mock()
        split.train_loader = MagicMock()
        split.train_loader.__len__.return_value = 3
        split.train_loader.__iter__.return_value = ["a", "b", "c"]
        optimizers = {"optimizer": Mock()}
        grad_scaler = Mock()
        metrics = Mock()
        comp = Mock()

        trainer.optimization.accumulation_steps = 1
        trainer.optimization.evaluation_interval = 1

        reset_epoch = trainer._reset_epoch
        trainer._clip_gradients = Mock()
        trainer._reset_epoch = Mock()
        trainer._reset_epoch.side_effect = reset_epoch
        trainer._batch_to = Mock()
        trainer._validation = Mock()

        trainer._train_loop(
            split, optimizers, grad_scaler, metrics, comp, callbacks_handler
        )

        assert not trainer.state.should_stop
        assert trainer.state.current_epoch == 5
        assert trainer.state.current_train_batch == 3
        assert trainer.state.optim_step == 5 * 3
        trainer._validation.call_count == 5

    def test_train_loop_real(self, trainer: Trainer, callbacks_handler):
        computational = ComputationalConfig(amp=False, channels_last=False, gpu=False)
        self._real_test(trainer, computational, callbacks_handler)

    @pytest.mark.gpu
    def test_train_loop_real_gpu(self, trainer: Trainer, callbacks_handler):
        computational = ComputationalConfig(amp=True, channels_last=True, gpu=True)
        self._real_test(trainer, computational, callbacks_handler)

    def _real_test(
        self,
        trainer: Trainer,
        computational: ComputationalConfig,
        callbacks_handler: CallbacksHandler,
    ):
        from clinicadl.optim import OptimizationConfig

        loader = _setup_dataloader()
        split = Mock()
        split.index = 0
        split.train_loader = loader

        trainer._validation = Mock()
        trainer._optim_config = OptimizationConfig(num_epochs=1)
        trainer._model = _setup_real_model()
        trainer._reset_train(split, metrics=Mock(), optimizers={"opt": Mock()})
        trainer._model_to(computational)
        trainer.state.current_epoch = 0

        optimizers = trainer._model.build_optimizers()
        scaler = computational.get_scaler()

        trainer._train_loop(
            split,
            optimizers,
            scaler,
            metrics=Mock(),
            computational=computational,
            callbacks_handler=callbacks_handler,
        )


@patch(
    "clinicadl.train.trainer.warnings",
    side_effect=lambda *args, **kwargs: nullcontext(),
)
def test_resume(warnings, trainer: Trainer):
    trainer._maps = Mock()

    split_1 = Mock()
    split_1.index = 1
    split_2 = Mock()
    split_2.index = 2

    trainer._check_split_exists = Mock()
    trainer._get_split = Mock()
    trainer._get_split.return_value = split_1
    trainer._get_old_computational_config = Mock()
    trainer._get_old_computational_config.return_value = (
        comp := ComputationalConfig(seed=7, deterministic=True)
    )

    trainer._train = Mock()
    trainer._train.side_effect = _simulate_workflow
    with pytest.raises(ValueError):
        trainer.resume(split_idx=1)
    warnings.catch_warnings.assert_called_once()
    warnings.simplefilter.assert_called_once()
    trainer._train.assert_called_once_with(
        split=split_1,
        computational=comp,
        metrics=None,
        resume=True,
        callbacks_handler=trainer.callbacks,
    )
    trainer.callbacks.user_callbacks["mock"].on_exception.assert_called()
    assert torch.initial_seed() != 7
    assert not os.environ.get("CLINICADL_DETERMINISTIC")
    trainer._check_split_exists.assert_called_once_with(1)

    trainer._train.reset_mock()
    with pytest.raises(
        AssertionError, match="split_idx does not match split.index. Got 1 and 2"
    ):
        trainer.resume(split_idx=1, split=split_2)
    with pytest.raises(ValueError):
        trainer.resume(split_idx=2, split=split_2)
    trainer._train.assert_called_once_with(
        split=split_2,
        computational=comp,
        metrics=None,
        resume=True,
        callbacks_handler=trainer.callbacks,
    )


class TestValidation:
    @patch(
        "clinicadl.train.trainer.warnings",
        side_effect=lambda *args, **kwargs: nullcontext(),
    )
    def test_validate(self, warnings, trainer: Trainer):
        trainer._maps = Mock()

        trainer._validate = Mock()
        trainer._check_split_exists = Mock()
        trainer._get_old_computational_config = Mock()
        trainer._get_old_computational_config.return_value = (
            comp := ComputationalConfig(seed=7, deterministic=True)
        )
        trainer._call_event = Mock()

        trainer._validate.side_effect = _simulate_workflow
        with pytest.raises(ValueError):
            trainer.validate(
                split_idx=0,
                metrics=["loss"],
                dataloader=(loader := Mock()),
                model_checkpoint="x",
                callbacks=["mock"],
            )
        trainer.maps.read.assert_called_once()
        warnings.catch_warnings.assert_called_once()
        warnings.simplefilter.assert_called_once()
        trainer._check_split_exists.assert_called_once_with(0)
        validate_args = trainer._validate.call_args.kwargs
        assert validate_args["split_idx"] == 0
        assert validate_args["metrics"] == ["loss"]
        assert validate_args["dataloader"] is loader
        assert validate_args["model_checkpoint"] == "x"
        assert validate_args["computational"] is comp
        assert list(validate_args["callbacks_handler"].user_callbacks.keys()) == [
            "mock"
        ]
        assert trainer._call_event.call_args.args[0] == "on_exception"
        assert torch.initial_seed() != 7
        assert not os.environ.get("CLINICADL_DETERMINISTIC")

        # no callbacks
        trainer._callbacks = MagicMock()
        trainer.callbacks.callbacks.__len__.return_value = 5
        trainer._validate.side_effect = Mock()
        trainer.validate(
            split_idx=0,
            metrics=["loss"],
        )
        assert (
            len(trainer._validate.call_args.kwargs["callbacks_handler"].callbacks) == 4
        )  # default callbacks

    def test__validate(self, custom_metric, trainer: Trainer, callbacks_handler):
        trainer._maps = Maps(MAPS_PATH)
        trainer.maps.read()
        trainer._metrics = MetricsHandler(loss=custom_metric, my_metric=custom_metric)
        trainer.metrics.init_metrics()

        trainer._evaluation_loop = Mock()
        trainer._check_split_exists = Mock()
        trainer._get_dataloader = Mock()
        trainer._get_dataloader.return_value = (loader := Mock())
        trainer._reset_validate = Mock()
        trainer._load_model_checkpoint = Mock()
        trainer._model_to = Mock()

        trainer._validate(
            split_idx=0,
            metrics=["loss"],
            dataloader=None,
            model_checkpoint="best-loss",
            computational=(comp := Mock()),
            callbacks_handler=callbacks_handler,
        )
        metrics = trainer._evaluation_loop.call_args.kwargs["metrics"]
        assert list(metrics.metrics.keys()) == ["loss"]

        trainer._get_dataloader.assert_called_once_with(
            trainer.maps.training.data.validation.splits[0]
        )
        trainer._reset_validate.assert_called_once_with(0, loader, metrics)
        trainer._load_model_checkpoint.assert_called_once_with(
            trainer.maps.training.splits[0].models.best_models.metrics["loss"].model_pt
        )
        trainer._model_to.assert_called_once_with(comp)
        trainer._evaluation_loop.assert_called_once_with(
            loader,
            metrics=metrics,
            computational=comp,
            callbacks_handler=callbacks_handler,
        )
        callbacks_handler.user_callbacks[
            "mock"
        ].on_validate_start.assert_called_once_with(
            model=trainer.model,
            maps=trainer.maps,
            state=trainer.state,
            dataloader=loader,
            model_checkpoint="best-loss",
            metrics=metrics,
            callbacks=trainer.callbacks,
            computational=comp,
        )
        callbacks_handler.user_callbacks[
            "mock"
        ].on_validate_end.assert_called_once_with(
            model=trainer.model,
            maps=trainer.maps,
            state=trainer.state,
            metrics=metrics,
        )

        # multiple checkpoints and dataloder
        trainer._get_dataloader.reset_mock()
        trainer._load_model_checkpoint.reset_mock()

        trainer._validate(
            split_idx=0,
            metrics=["loss"],
            dataloader=(loader := Mock()),
            model_checkpoint=None,
            computational=ComputationalConfig(),
            callbacks_handler=callbacks_handler,
        )

        trainer._get_dataloader.assert_not_called()
        trainer._load_model_checkpoint.assert_has_calls(
            [
                call(
                    trainer.maps.training.splits[0]
                    .models.best_models.metrics["loss"]
                    .model_pt
                ),
                call(
                    trainer.maps.training.splits[0]
                    .models.checkpoints.epochs[3]
                    .model_pt
                ),
                call(trainer.maps.training.splits[0].models.final.model_pt),
            ]
        )
        trainer._evaluation_loop.assert_has_calls(
            [call(loader, metrics=ANY, computational=ANY, callbacks_handler=ANY)] * 3
        )

    def test_validation(self, trainer: Trainer, callbacks_handler):
        trainer._reset_validation = Mock()
        trainer._evaluation_loop = Mock()

        trainer.state.current_epoch = 2
        trainer._validation(
            (loader := Mock()),
            metrics=(metrics := Mock()),
            computational=(comp := Mock()),
            callbacks_handler=callbacks_handler,
        )

        trainer._reset_validation.assert_called_once_with(loader, metrics)
        trainer._evaluation_loop.assert_called_once_with(
            loader,
            metrics=metrics,
            epoch=2,
            computational=comp,
            callbacks_handler=callbacks_handler,
        )
        callbacks_handler.user_callbacks[
            "mock"
        ].on_validation_start.assert_called_once_with(
            model=trainer.model,
            maps=trainer.maps,
            state=trainer.state,
            dataloader=loader,
            metrics=metrics,
        )
        callbacks_handler.user_callbacks[
            "mock"
        ].on_validation_end.assert_called_once_with(
            model=trainer.model,
            maps=trainer.maps,
            state=trainer.state,
            metrics=metrics,
        )


class TestTest:
    @patch(
        "clinicadl.train.trainer.warnings",
        side_effect=lambda *args, **kwargs: nullcontext(),
    )
    def test_test(self, warnings, trainer: Trainer):
        trainer._test = Mock()
        trainer._test.side_effect = _simulate_workflow
        trainer._call_event = Mock()
        with pytest.raises(ValueError):
            trainer.test(
                model_checkpoint="x",
                metrics=["loss"],
                group_name="y",
                dataloader=(loader := Mock()),
                computational=(comp := ComputationalConfig(deterministic=True, seed=7)),
                callbacks=["mock"],
            )
        test_args = trainer._test.call_args.kwargs
        assert test_args["model_checkpoint"] == "x"
        assert test_args["metrics"] == ["loss"]
        assert test_args["group_name"] == "y"
        assert test_args["dataloader"] is loader
        assert test_args["computational"] is comp
        assert list(test_args["callbacks_handler"].user_callbacks.keys()) == ["mock"]
        assert trainer._call_event.call_args.args[0] == "on_exception"
        warnings.catch_warnings.assert_called_once()
        warnings.simplefilter.assert_called_once()
        assert torch.initial_seed() != 7
        assert not os.environ.get("CLINICADL_DETERMINISTIC")

        # no callbacks
        trainer._callbacks = MagicMock()
        trainer.callbacks.callbacks.__len__.return_value = 5
        trainer._test.side_effect = Mock()
        trainer.test(
            model_checkpoint="x",
            group_name="y",
        )
        assert (
            len(trainer._test.call_args.kwargs["callbacks_handler"].callbacks) == 4
        )  # default callbacks

    def test__test(self, custom_metric, trainer: Trainer, callbacks_handler):
        trainer._maps = Maps(MAPS_PATH)
        trainer.maps.read()
        trainer._metrics = MetricsHandler(loss=custom_metric, my_metric=custom_metric)
        trainer.metrics.init_metrics()

        trainer._evaluation_loop = Mock()
        trainer._get_dataloader = Mock()
        trainer._get_dataloader.return_value = (loader := Mock())
        trainer._create_results_dir = Mock()
        trainer._reset_test = Mock()
        trainer._load_model_checkpoint = Mock()
        trainer._model_to = Mock()

        trainer._test(
            model_checkpoint="split-0_best-loss",
            metrics=["loss"],
            group_name="X",
            dataloader=None,
            computational=(comp := Mock()),
            callbacks_handler=callbacks_handler,
        )

        metrics = trainer._evaluation_loop.call_args.kwargs["metrics"]
        assert list(metrics.metrics.keys()) == ["loss"]

        trainer._get_dataloader.assert_called_once_with(trainer.maps.test.groups["X"])
        trainer._create_results_dir.assert_called_once_with(
            trainer.maps.test, group_name="X", model_checkpoint="split-0_best-loss"
        )
        trainer._reset_test.assert_called_once_with(loader, metrics)
        trainer._load_model_checkpoint.assert_called_once_with(
            trainer.maps.training.splits[0].models.best_models.metrics["loss"].model_pt
        )
        trainer._model_to.assert_called_once_with(comp)
        trainer._evaluation_loop.assert_called_once_with(
            loader,
            metrics=metrics,
            computational=comp,
            callbacks_handler=callbacks_handler,
        )
        callbacks_handler.user_callbacks["mock"].on_test_start.assert_called_once_with(
            model=trainer.model,
            maps=trainer.maps,
            state=trainer.state,
            dataloader=loader,
            model_checkpoint="split-0_best-loss",
            metrics=metrics,
            group_name="X",
            callbacks=trainer.callbacks,
            computational=comp,
        )
        callbacks_handler.user_callbacks["mock"].on_test_end.assert_called_once_with(
            model=trainer.model,
            maps=trainer.maps,
            state=trainer.state,
            metrics=metrics,
        )

        # dataloder and metrics=None
        trainer._get_dataloader.reset_mock()
        trainer._evaluation_loop.reset_mock()

        trainer._test(
            model_checkpoint="split-0_best-loss",
            metrics=None,
            group_name="X",
            dataloader=(loader := Mock()),
            computational=ComputationalConfig(),
            callbacks_handler=callbacks_handler,
        )

        trainer._get_dataloader.assert_not_called()
        trainer._evaluation_loop.assert_called_once_with(
            ANY, metrics=trainer.metrics, computational=ANY, callbacks_handler=ANY
        )


class TestEvaluationLoop:
    @patch(
        "clinicadl.train.trainer.autocast",
        side_effect=lambda *args, **kwargs: nullcontext(),
    )
    def test_evaluation_loop(self, autocast, trainer: Trainer, callbacks_handler):
        def _simulate_evaluation(*args, **kwargs):
            assert not torch.is_grad_enabled()
            return "out"

        loader = MagicMock()
        loader.__len__.return_value = 3
        loader.__iter__.return_value = (batches := ["a", "b", "c"])

        trainer._batch_to = Mock()
        trainer.model.evaluation_step.side_effect = _simulate_evaluation
        metrics = Mock()
        metrics.return_value = "metrics"

        trainer._evaluation_loop(
            dataloader=loader,
            metrics=metrics,
            computational=(comp := ComputationalConfig(amp=True)),
            epoch=None,
            callbacks_handler=callbacks_handler,
        )

        trainer.state.current_val_batch == 3
        trainer._batch_to.assert_has_calls(
            [call(batch, computational=comp) for batch in batches]
        )
        trainer.model.evaluation_step.assert_has_calls(
            [call(batch) for batch in batches]
        )
        assert autocast.call_count == 3
        autocast.assert_called_with(device_type="cuda", enabled=True)
        metrics.assert_has_calls([call("out", epoch=None)] * len(batches))
        metrics.aggregate.assert_called_once_with(epoch=None)
        callbacks_handler.user_callbacks["mock"].on_batch_start.assert_has_calls(
            [
                call(
                    model=trainer.model,
                    maps=trainer.maps,
                    state=trainer.state,
                    batch=batch,
                )
                for batch in batches
            ]
        )
        callbacks_handler.user_callbacks[
            "mock"
        ].on_evaluation_step_start.assert_has_calls(
            [
                call(
                    model=trainer.model,
                    maps=trainer.maps,
                    state=trainer.state,
                    batch=batch,
                )
                for batch in batches
            ]
        )
        callbacks_handler.user_callbacks[
            "mock"
        ].on_metrics_computation_start.assert_has_calls(
            [
                call(
                    model=trainer.model,
                    maps=trainer.maps,
                    state=trainer.state,
                    output="out",
                    metrics=metrics,
                )
            ]
            * len(batches)
        )
        callbacks_handler.user_callbacks[
            "mock"
        ].on_metrics_computation_end.assert_has_calls(
            [
                call(
                    model=trainer.model,
                    maps=trainer.maps,
                    state=trainer.state,
                    detailed_metrics_df="metrics",
                )
            ]
            * len(batches)
        )
        callbacks_handler.user_callbacks["mock"].on_batch_end.assert_has_calls(
            [call(model=trainer.model, maps=trainer.maps, state=trainer.state)]
            * len(batches)
        )

        # with epoch
        metrics.reset_mock()
        trainer.state.called = "test"
        trainer._evaluation_loop(
            dataloader=loader,
            metrics=metrics,
            computational=(comp := ComputationalConfig(amp=True)),
            epoch=None,
            callbacks_handler=callbacks_handler,
        )
        trainer.state.current_test_batch == 3
        metrics.assert_has_calls([call("out", epoch=None)] * len(batches))
        metrics.aggregate.assert_called_once_with(epoch=None)

    def test_evaluation_loop_real(self, trainer: Trainer, callbacks_handler):
        computational = ComputationalConfig(amp=False, channels_last=False, gpu=False)
        self._real_test(trainer, computational, callbacks_handler)

    @pytest.mark.gpu
    def test_evaluation_loop_real_gpu(self, trainer: Trainer, callbacks_handler):
        computational = ComputationalConfig(amp=True, channels_last=True, gpu=True)
        self._real_test(trainer, computational, callbacks_handler)

    def _real_test(
        self,
        trainer: Trainer,
        computational: ComputationalConfig,
        callbacks_handler: CallbacksHandler,
    ):
        loader = _setup_dataloader()

        trainer._model = _setup_real_model()
        trainer._model_to(computational)
        metrics = MetricsHandler(metric=MSEMetricConfig())
        metrics.init_metrics()

        trainer._evaluation_loop(
            loader,
            metrics,
            computational=computational,
            callbacks_handler=callbacks_handler,
        )


def test_from_maps(tmp_path, custom_metric):
    from clinicadl.callbacks import LoggerCallback
    from clinicadl.losses.config import MSELossConfig
    from clinicadl.metrics.config import MSEMetricConfig
    from clinicadl.models import SupervisedModel
    from clinicadl.networks.config import MLPConfig
    from clinicadl.optim import OptimizationConfig
    from clinicadl.optim.optimizers.config import AdamConfig

    model_with_config = SupervisedModel(
        network=MLPConfig(num_inputs=1, num_outputs=1, hidden_dims=[1]),
        loss=MSELossConfig(),
        optimizer=AdamConfig(),
    )

    Trainer(
        maps=tmp_path,
        model=model_with_config,
        overwrite=True,
    )
    trainer = Trainer.from_maps(tmp_path)
    assert trainer.maps.path == tmp_path
    assert trainer.model.config.network.value.num_inputs == 1
    assert trainer.model.config.network.value.num_inputs == 1
    assert trainer.metrics.config.metric_names == ["loss"]
    assert trainer.optimization.num_epochs == 10
    assert len(trainer.callbacks.config.callbacks) == 0

    Trainer(
        maps=tmp_path,
        model=model_with_config,
        optimization=OptimizationConfig(num_epochs=7),
        metrics={"mse": MSEMetricConfig()},
        callbacks={"logger": LoggerCallback(save_logs=False)},
        overwrite=True,
    )
    trainer = Trainer.from_maps(tmp_path)
    assert trainer.metrics.config.metric_names == ["mse"]
    assert trainer.optimization.num_epochs == 7
    assert not trainer.callbacks.config.callbacks["logger"].config.save_logs

    # kwargs
    Trainer(
        maps=tmp_path,
        model=(model := _setup_real_model()),
        metrics=(metrics := {"mse": custom_metric}),
        callbacks=CallbacksHandler(cb=Callback()),
        overwrite=True,
    )
    with pytest.raises(
        CannotReadJsonError,
        match=re.escape(
            f"Cannot read the model (in {Maps(tmp_path).model_json}). Please pass it to from_maps via a keyword argument (e.g. Trainer.from_maps(..., model=...))."
        ),
    ):
        Trainer.from_maps(tmp_path)
    with pytest.raises(
        CannotReadJsonError,
        match="Cannot read the metrics",
    ):
        Trainer.from_maps(tmp_path, model=Mock())
    with pytest.raises(
        CannotReadJsonError,
        match="Cannot read the callbacks",
    ):
        Trainer.from_maps(tmp_path, model=Mock(), metrics=Mock())
    trainer = Trainer.from_maps(
        tmp_path,
        model=model,
        metrics=metrics,
        callbacks=CallbacksHandler(cb=(cb := Callback())),
    )
    assert trainer.model is model
    assert trainer.metrics.config.metrics.values["mse"].value is metrics["mse"]
    assert trainer.callbacks.config.callbacks["cb"] is cb
