# Copyright 2023–2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for grain data processing."""

import functools
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock
import json
import numpy as np

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import grain.python as grain
import pytest
from unittest.mock import patch
from jax.sharding import Mesh
from jax.experimental import mesh_utils

from maxtext.configs import pyconfig
from maxtext.input_pipeline import data_processing_utils
from maxtext.input_pipeline import grain_data_processing
from maxtext.input_pipeline import input_pipeline_utils
from maxtext.input_pipeline import input_pipeline_interface
from maxtext.input_pipeline import multihost_dataloading
from maxtext.utils import elastic_utils
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT
from maxtext.common.gcloud_stub import is_decoupled
from tests.utils.test_helpers import get_test_base_output_directory, get_test_config_path, get_test_dataset_path
from tests.utils.test_helpers import get_test_local_output_directory


# Every grain worker is a subprocess that re-imports the whole stack, so the setup mixins load in-process by
# default; GrainArrayRecordMultiprocessingTest keeps explicit worker-subprocess coverage.
_TEST_GRAIN_WORKER_COUNT = 0
# Tests only check batch shapes/determinism; shorter sequences pack (and tokenize) fewer documents per batch.
_TEST_MAX_TARGET_LENGTH = 64


class TestTfdsTfrecordPathFallback:
  """Tests TFrecord path construction without reading a dataset."""

  def test_construct_tfds_tfrecord_path(self):
    with patch.object(grain_data_processing.max_logging, "log") as log:
      assert (
          grain_data_processing.construct_tfds_tfrecord_path("  gs://maxtext-dataset/  ", "c4/en:3.0.1", "train")
          == "gs://maxtext-dataset/c4/en/3.0.1/*-train.tfrecord-*"
      )
      log.assert_called_once_with(
          "Automatically constructed Grain TFRecord path from TFDS configuration: "
          "gs://maxtext-dataset/c4/en/3.0.1/*-train.tfrecord-*"
      )

  def test_missing_derived_path_reports_pattern(self, tmp_path):
    pattern = str(tmp_path / "c4/en/3.0.1/*-train.tfrecord-*")

    with pytest.raises(FileNotFoundError, match=r"No files found matching pattern: .*\*-train\.tfrecord-\*"):
      grain_data_processing.find_data_files(pattern)


class MakeElasticIteratorLogicalBatchSizeTest(unittest.TestCase):
  """Tests logical-to-physical batch padding and state checkpointing in `_make_elastic_iterator`."""

  def _dataset(self):
    return (
        grain.MapDataset.range(1000)
        .map(lambda i: {"inputs": np.full((4,), i + 1, np.int32), "inputs_segmentation": np.ones((4,), np.int32)})
        .repeat(None)
    )

  @staticmethod
  def _cfg(physical, logical):
    return SimpleNamespace(
        global_batch_size_to_load=physical,
        logical_global_batch_size_to_load=logical,
        grain_num_threads=1,
        grain_prefetch_buffer_size=1,
    )

  @staticmethod
  def _read_step(shards):
    """Reads one batch from each shard and separates real from zero-segmentation rows."""
    batches = [next(it) for it in shards]
    rows = [(int(r[0]), bool(np.any(s != 0))) for b in batches for r, s in zip(b["inputs"], b["inputs_segmentation"])]
    return batches, sorted(val for val, is_real in rows if is_real), sum(not is_real for _, is_real in rows)

  def test_non_divisible_colocated_shards_and_resize_state_round_trip(self):
    # Simulates 4 x v5e-32 (32 hosts, L=P=128) <-> 3 x v5e-32 (24 hosts, L=128, P=192; 128 % 24 == 8 != 0).
    def make_shards(physical, count):
      make_it = functools.partial(
          grain_data_processing._make_elastic_iterator,  # pylint: disable=protected-access
          self._dataset(),
          self._cfg(physical, 128),
          lambda dataset: dataset,
          shard_count=count,
      )
      return [iter(make_it(shard_index=h)) for h in range(count)]

    shards_24, shards_32 = make_shards(192, 24), make_shards(128, 32)
    self.addCleanup(lambda: [it.close() for it in shards_24 + shards_32])

    for step in range(2):
      batches, real_ids, zero_rows = self._read_step(shards_24)
      self.assertTrue(all(b["inputs"].shape == (8, 4) for b in batches))
      self.assertEqual((real_ids, zero_rows), (list(range(step * 128 + 1, (step + 1) * 128 + 1)), 64))
      self.assertTrue(all(it.get_state() == {"global_next_index": (step + 1) * 128} for it in shards_24))

    # Scale up to 32 hosts (plain `ElasticIterator` fast path), then scale down to 24 hosts + non-multiple offset.
    for it in shards_32:
      it.set_state(shards_24[0].get_state())
    _, real_ids_32, zero_rows_32 = self._read_step(shards_32)
    self.assertEqual((real_ids_32, zero_rows_32), (list(range(257, 385)), 0))
    self.assertEqual(shards_32[0].get_state(), {"global_next_index": 384})

    for start_index in (384, 10):
      for it in shards_24:
        it.set_state({"global_next_index": start_index})
      _, real_ids, zero_rows = self._read_step(shards_24)
      self.assertEqual((real_ids, zero_rows), (list(range(start_index + 1, start_index + 129)), 64))
      self.assertEqual(shards_24[0].get_state(), {"global_next_index": start_index + 128})

  def test_remote_iterator_with_non_divisible_colocated_shards(self):
    preprocessing_fn = functools.partial(
        grain_data_processing._make_elastic_iterator,  # pylint: disable=protected-access
        config=self._cfg(18, 16),
        preprocessing_fn=lambda dataset: dataset,
    )
    devices = [mock.Mock(process_index=p) for p in (1, 2, 3, 1, 2, 3)]
    remote_iterators = []
    for local_process in (1, 2, 3):
      remote_it = multihost_dataloading.RemoteIterator(
          get_ds_fn=lambda dataloading_host_index, dataloading_host_count: self._dataset(),
          preprocessing_fn=preprocessing_fn,
          global_shape=(18, 4),
          checkpoint_path="",
          elastic=True,
      )
      sharding = SimpleNamespace(
          device_set=set(devices), addressable_devices={d for d in devices if d.process_index == local_process}
      )
      remote_it.build(SimpleNamespace(sharding=sharding))
      remote_iterators.append(remote_it)
    self.addCleanup(lambda: [it.close() for it in remote_iterators])

    batches, real_ids, zero_rows = self._read_step([it.iterator for it in remote_iterators])
    self.assertTrue(all(b["inputs"].shape == (6, 4) for b in batches))
    self.assertEqual((real_ids, zero_rows), (list(range(1, 17)), 2))
    self.assertTrue(all(it.iterator.get_state() == {"global_next_index": 16} for it in remote_iterators))

  def test_make_grain_train_iterator_end_to_end_constant_padded_mode(self):
    live_devices = list(jax.devices())
    num_live = len(live_devices)
    if num_live < 2:
      if not sys.executable:
        self.skipTest("Needs >= 2 devices.")
      self.assertNotEqual(os.environ.get("_MAXTEXT_CONSTANT_PADDED_SUBPROC"), "1")
      env = {
          **os.environ,
          "_MAXTEXT_CONSTANT_PADDED_SUBPROC": "1",
          "JAX_PLATFORMS": "cpu",
          "XLA_FLAGS": f"{os.environ.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count=2".strip(),
          "PYTHONPATH": os.pathsep.join(filter(None, [*sys.path, os.environ.get("PYTHONPATH", "")])),
      }
      cmd = [sys.executable, os.path.abspath(__file__), f"{type(self).__name__}.{self._testMethodName}"]
      res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
      self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
      return

    ar_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "assets/local_datasets/c4_en_dataset_minimal/c4/en/3.0.1/c4-train.array_record-00000-of-00008",
    )
    all_devices = live_devices + [mock.MagicMock(slice_index=99)]
    with (
        mock.patch("jax.devices", return_value=all_devices),
        mock.patch.object(elastic_utils, "ensure_elastic_manager_initialized"),
        mock.patch.object(elastic_utils, "live_devices", return_value=live_devices),
    ):
      config = pyconfig.initialize(
          [sys.argv[0], get_test_config_path()],
          run_name="test_constant_padded_grain",
          base_output_directory=get_test_local_output_directory(),
          enable_checkpointing=False,
          enable_single_controller=True,
          elastic_enabled=True,
          elastic_global_batch_size_mode="constant_padded",
          per_device_batch_size=1.0,
          dataset_type="grain",
          grain_file_type="arrayrecord",
          grain_train_files=ar_path,
          grain_use_elastic_iterator=True,
          grain_worker_count=0,
          enable_data_shuffling=False,
          packing=False,
          tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
          max_target_length=16,
          mesh_axes=["data"],
          logical_axis_rules=[["batch", "data"]],
          data_sharding=["data"],
      )

    self.assertGreater(config.global_batch_size_to_load, config.logical_global_batch_size_to_load)
    mesh = Mesh(mesh_utils.create_device_mesh((num_live,), live_devices), config.mesh_axes)
    process_indices = input_pipeline_interface.get_process_loading_real_data(
        config.data_sharding,
        config.global_batch_size_to_load,
        config.global_batch_size_to_train_on,
        config.max_target_length,
        mesh,
    )
    with mock.patch.object(elastic_utils, "live_devices", return_value=live_devices):
      train_iter = grain_data_processing.make_grain_train_iterator(config, mesh, process_indices)
    self.addCleanup(train_iter.close)

    batch = next(train_iter)
    self.assertEqual(batch["inputs"].shape, (config.global_batch_size_to_load, config.max_target_length))
    in_zero = jnp.all(batch["inputs_segmentation"] == 0, axis=-1)
    tgt_zero = jnp.all(batch["targets_segmentation"] == 0, axis=-1)
    self.assertEqual(int(jnp.sum(~in_zero)), config.logical_global_batch_size_to_load)
    self.assertEqual(int(jnp.sum(in_zero)), config.global_batch_size_to_load - config.logical_global_batch_size_to_load)
    self.assertTrue(bool(jnp.array_equal(in_zero, tgt_zero)))
    self.assertEqual(
        train_iter.local_iterator.get_state(), {"global_next_index": config.logical_global_batch_size_to_load}
    )


class GrainBaseProcessingTest:
  """Base mixin with test_train_ds for all grain data processing tests.

  Does not inherit from unittest.TestCase to prevent the test runner from
  discovering and executing it directly. Concrete subclasses must also inherit
  from unittest.TestCase (or a subclass thereof).
  """

  @property
  def train_iter(self):
    cache_key = f"_cached_train_iter_{self.__class__.__name__}"
    if not hasattr(self.__class__, cache_key):
      setattr(
          self.__class__,
          cache_key,
          grain_data_processing.make_grain_train_iterator(self.config, self.mesh, self.process_indices),
      )
    return getattr(self.__class__, cache_key)

  def test_train_ds(self):
    expected_shape = [jax.device_count(), self.config.max_target_length]
    # For training we pack multiple short examples in one example.
    # *_position and *_segmentation indicate the boundaries.
    batch = next(self.train_iter)
    self.assertEqual(
        {k: list(v.shape) for k, v in batch.items()},
        {
            "inputs": expected_shape,
            "inputs_position": expected_shape,
            "inputs_segmentation": expected_shape,
            "targets": expected_shape,
            "targets_position": expected_shape,
            "targets_segmentation": expected_shape,
        },
    )


class GrainDeterminismMixin:
  """Mixin with determinism tests. Mix into format base classes, not variant subclasses.

  Variant subclasses should inherit only from the setup mixin and GrainBaseProcessingTest
  so that they pick up test_train_ds but not these determinism tests.
  """

  def test_batch_determinism(self):
    batch1 = next(self.train_iter)
    train_iter = grain_data_processing.make_grain_train_iterator(self.config, self.mesh, self.process_indices)
    batch2 = next(train_iter)
    self.assertTrue((batch1["inputs"] == batch2["inputs"]).all())
    self.assertTrue((batch1["targets"] == batch2["targets"]).all())
    self.assertTrue((batch1["inputs_segmentation"] == batch2["inputs_segmentation"]).all())
    self.assertTrue((batch1["targets_segmentation"] == batch2["targets_segmentation"]).all())
    self.assertTrue((batch1["inputs_position"] == batch2["inputs_position"]).all())
    self.assertTrue((batch1["targets_position"] == batch2["targets_position"]).all())

  def test_for_loop_repeatable(self):
    def get_first_batch(iterator):
      batch = None
      for batch in iterator:
        break
      return batch

    train_batch1 = get_first_batch(self.train_iter)
    train_batch2 = get_first_batch(self.train_iter)
    self.assertTrue((train_batch1["inputs"] == train_batch2["inputs"]).all())  # pytype: disable=unsupported-operands
    self.assertTrue((train_batch1["targets"] == train_batch2["targets"]).all())  # pytype: disable=unsupported-operands


class _GrainArrayRecordSetup:
  """Private setup mixin for ArrayRecord tests: provides setUp and _make_config.

  No test methods here — inherit this alongside GrainBaseProcessingTest (and
  optionally GrainDeterminismMixin) to compose the desired test surface.
  """

  @classmethod
  def setUpClass(cls):
    """Common setup for ArrayRecord format

    Runs once per class: the cached train iterator in GrainBaseProcessingTest is class-level, so per-test config/mesh
    rebuilds were pure overhead.
    """
    super().setUpClass()
    temp_dir = tempfile.gettempdir()
    decoupled = is_decoupled()

    if decoupled:
      dataset_root = get_test_dataset_path()
      grain_train_files = os.path.join(
          dataset_root,
          "c4",
          "en",
          "3.0.1",
          "c4-train.array_record-00000-of-00008",
      )
      base_output_directory = get_test_base_output_directory()
    else:
      grain_train_files = os.path.join(
          temp_dir,
          "gcsfuse",
          "array-record",
          "c4",
          "en",
          "3.0.1",
          "c4-train.array_record-00000-of-01024",
      )
      base_output_directory = "gs://max-experiments/"

    config_file = get_test_config_path()
    cls.config = pyconfig.initialize(
        [sys.argv[0], config_file],
        per_device_batch_size=1,
        run_name="test",
        mesh_axes=["data"],
        logical_axis_rules=[["batch", "data"]],
        data_sharding=["data"],
        base_output_directory=base_output_directory,
        dataset_type="grain",
        grain_train_files=grain_train_files,
        grain_worker_count=_TEST_GRAIN_WORKER_COUNT,
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        enable_checkpointing=False,
        max_target_length=_TEST_MAX_TARGET_LENGTH,
    )
    cls.mesh_shape_1d = (len(jax.devices()),)
    cls.mesh = Mesh(mesh_utils.create_device_mesh(cls.mesh_shape_1d), cls.config.mesh_axes)
    cls.process_indices = input_pipeline_interface.get_process_loading_real_data(
        cls.config.data_sharding,
        cls.config.global_batch_size_to_load,
        cls.config.global_batch_size_to_train_on,
        cls.config.max_target_length,
        cls.mesh,
    )

  @classmethod
  def _make_config(cls, **overrides):
    """Re-initialize config with base params, applying any overrides."""
    kwargs = {
        "per_device_batch_size": 1,
        "run_name": "test",
        "mesh_axes": ["data"],
        "logical_axis_rules": [["batch", "data"]],
        "data_sharding": ["data"],
        "base_output_directory": cls.config.base_output_directory,
        "dataset_type": "grain",
        "grain_train_files": cls.config.grain_train_files,
        "grain_worker_count": _TEST_GRAIN_WORKER_COUNT,
        "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        "enable_checkpointing": False,
        "max_target_length": _TEST_MAX_TARGET_LENGTH,
        **overrides,
    }
    return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)


class TestGrainArrayRecordDataSource:
  """Tests ArrayRecord data source construction."""

  @pytest.mark.parametrize(
      ("grain_index_storage_option", "expected_reader_options"),
      [
          (None, None),
          ("in_memory", {"index_storage_option": "in_memory"}),
          ("offloaded", {"index_storage_option": "offloaded"}),
      ],
  )
  def test_index_storage_option_passed_to_arrayrecord_reader(self, grain_index_storage_option, expected_reader_options):
    map_dataset = mock.MagicMock()
    with (
        mock.patch.object(grain_data_processing, "find_data_files", return_value=["data.arrayrecord"]),
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource") as data_source,
        mock.patch.object(grain_data_processing.grain.MapDataset, "source", return_value=map_dataset),
    ):
      grain_data_processing.get_datasets(
          "data.arrayrecord",
          "arrayrecord",
          shuffle=False,
          shuffle_seed=0,
          shuffle_buffer_size=1,
          num_epoch=1,
          dataloading_host_index=0,
          dataloading_host_count=1,
          grain_worker_count=0,
          grain_num_threads=1,
          grain_prefetch_buffer_size=1,
          grain_data_source_max_workers=1,
          grain_index_storage_option=grain_index_storage_option,
          elastic=True,
      )

    data_source.assert_called_once_with(["data.arrayrecord"], reader_options=expected_reader_options)


def _extract_file_instructions(**kwargs):
  return kwargs["file_instructions"]


class ArrayRecordFileInstructionsTest(parameterized.TestCase):
  """Tests colocated-host-sharded ArrayRecord metadata resolution and caching."""

  # pylint: disable=protected-access

  def setUp(self):
    super().setUp()
    grain_data_processing._clear_arrayrecord_metadata_cache()
    self.addCleanup(grain_data_processing._clear_arrayrecord_metadata_cache)

  @staticmethod
  def _resolve_on_hosts(
      data_file_pattern,
      shard_count=1,
      mixture_config_path=None,
      hf_access_token=None,
      max_workers=2,
  ):
    """Simulates colocated hosts counting and exchanging shard counts."""
    controller_loader = grain_data_processing._ColocatedArrayRecordDatasetLoader(
        _extract_file_instructions,
        data_file_pattern,
        mixture_config_path=mixture_config_path,
        hf_access_token=hf_access_token,
        max_workers=max_workers,
    )
    host_loaders = [pickle.loads(pickle.dumps(controller_loader)) for _ in range(shard_count)]
    per_host = [loader.count_local_shards(i, shard_count) for i, loader in enumerate(host_loaders)]
    num_files, _, digest, _ = per_host[0]
    if any((nf, dg) != (num_files, digest) for nf, _, dg, _ in per_host):
      raise ValueError(f"Mismatched shard metadata across hosts: {per_host}")
    combined = [0] * num_files
    for host, (_, _, _, local_counts) in enumerate(per_host):
      combined[host::shard_count] = local_counts
    for loader in host_loaders:
      loader.set_shard_counts(combined)
    return [loader(dataloading_host_index=i, dataloading_host_count=shard_count) for i, loader in enumerate(host_loaders)]

  def test_datasource_uses_file_instructions_without_opening_files(self):
    instructions = [
        grain_data_processing._FileInstruction("/no/such/file-0", 0, 3, 3),
        grain_data_processing._FileInstruction("/no/such/file-1", 0, 5, 5),
    ]
    self.assertLen(grain.ArrayRecordDataSource(instructions), 8)

  def test_caches_counts_and_matches_direct_read_across_shards(self):
    pattern = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "assets/local_datasets/c4_en_dataset_minimal/c4/en/3.0.1/c4-train.array_record-0000[01]-of-00008",
    )
    shard_paths = sorted(grain_data_processing.find_data_files(pattern))
    self.assertLen(shard_paths, 2)
    shard0_len = len(grain.ArrayRecordDataSource(shard_paths[0]))
    shard1_len = len(grain.ArrayRecordDataSource(shard_paths[1]))
    self.assertGreater(shard0_len, 0)
    self.assertGreater(shard1_len, 0)

    with (
        mock.patch.object(
            grain_data_processing, "find_data_files", wraps=grain_data_processing.find_data_files
        ) as find_files,
        mock.patch.object(
            grain_data_processing.grain, "ArrayRecordDataSource", wraps=grain.ArrayRecordDataSource
        ) as data_source,
    ):
      (first,) = self._resolve_on_hosts(pattern, shard_count=1)
      (second,) = self._resolve_on_hosts(pattern, shard_count=1)

    self.assertEqual(second, first)
    find_files.assert_called_once_with(pattern, hf_access_token=None)
    # Each of the two shards is opened once across both resolutions; removing `_ARRAYRECORD_RECORD_COUNTS` fails here.
    self.assertCountEqual([call.args[0] for call in data_source.call_args_list], shard_paths)

    ds_kwargs = {
        "shuffle": False,
        "shuffle_seed": 0,
        "shuffle_buffer_size": 1,
        "num_epoch": 1,
        "dataloading_host_index": 0,
        "dataloading_host_count": 1,
        "grain_worker_count": 0,
        "grain_num_threads": 1,
        "grain_prefetch_buffer_size": 1,
        "grain_data_source_max_workers": 1,
        "elastic": True,
    }
    direct_ds = grain_data_processing.get_datasets(pattern, "arrayrecord", **ds_kwargs)
    instructed_ds = grain_data_processing.get_datasets(pattern, "arrayrecord", file_instructions=first, **ds_kwargs)
    self.assertLen(instructed_ds, shard0_len + shard1_len)
    self.assertLen(direct_ds, shard0_len + shard1_len)
    # Compare every record across both shards, explicitly crossing `shard0_len - 1 -> shard0_len`.
    self.assertEqual([instructed_ds[i] for i in range(len(direct_ds))], [direct_ds[i] for i in range(len(direct_ds))])

  def test_sharded_counting_across_hosts_and_resize_cache_reuse(self):
    counts_by_file = {"s0": 2, "s1": 3, "s2": 5, "s3": 7, "s4": 11}
    opened = []

    def fake_datasource(arg, **_kwargs):
      opened.append(arg)
      return [None] * counts_by_file[arg]

    with (
        mock.patch.object(
            grain_data_processing, "find_data_files", return_value=["s4", "s1", "s3", "s0", "s2"]
        ) as find_files,
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", side_effect=fake_datasource),
    ):
      per_host = self._resolve_on_hosts("pat", shard_count=3)
      # Each of the 5 shards was opened once in total across the 3 hosts (2 + 2 + 1).
      self.assertCountEqual(opened, list(counts_by_file))
      expected = {
          "pat": tuple(
              grain_data_processing._FileInstruction(f, 0, counts_by_file[f], counts_by_file[f])
              for f in sorted(counts_by_file)
          )
      }
      self.assertEqual(per_host, [expected, expected, expected])

      # Simulate an elastic resize to 2 surviving hosts in the same sidecar process: 0 additional opens or globs!
      opened.clear()
      find_files.reset_mock()
      resized = self._resolve_on_hosts("pat", shard_count=2)
      self.assertEqual(opened, [])
      find_files.assert_not_called()
      self.assertEqual(resized, [expected, expected])

    with self.assertRaisesRegex(ValueError, "Expected pattern and weight pairs"):
      grain_data_processing._parse_arrayrecord_patterns("a,0.3;malformed")

  def test_reuses_grain_data_source_max_workers(self):
    with (
        mock.patch.object(
            grain_data_processing, "find_data_files", side_effect=lambda p, hf_access_token=None: [f"{p}0", f"{p}1"]
        ),
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", return_value=[None] * 4),
        mock.patch.object(
            grain_data_processing.futures,
            "ThreadPoolExecutor",
            wraps=grain_data_processing.futures.ThreadPoolExecutor,
        ) as executor_cls,
    ):
      (resolved,) = self._resolve_on_hosts("a,0.3;b,0.7", shard_count=1, max_workers=7)

    executor_cls.assert_called_once_with(max_workers=7)
    self.assertEqual(
        resolved,
        {
            "a": (
                grain_data_processing._FileInstruction("a0", 0, 4, 4),
                grain_data_processing._FileInstruction("a1", 0, 4, 4),
            ),
            "b": (
                grain_data_processing._FileInstruction("b0", 0, 4, 4),
                grain_data_processing._FileInstruction("b1", 0, 4, 4),
            ),
        },
    )

  def test_controller_does_not_access_files_or_mixture_json(self):
    base_cfg = {
        "global_batch_size_to_load": 4,
        "global_batch_size_to_load_eval": 4,
        "max_target_length": 16,
        "grain_file_type": "arrayrecord",
        "grain_train_files": "",
        "grain_eval_files": "/worker/only/eval.array_record*",
        "grain_train_mixture_config_path": "/worker/only/mixture.json",
        "enable_data_shuffling": False,
        "data_shuffle_seed": 0,
        "grain_shuffle_buffer_size": 1,
        "num_epoch": 1,
        "grain_worker_count": 0,
        "grain_worker_count_eval": 0,
        "grain_num_threads": 1,
        "grain_num_threads_eval": 1,
        "grain_prefetch_buffer_size": 1,
        "grain_prefetch_buffer_size_eval": 1,
        "grain_per_worker_buffer_size": 1,
        "grain_per_worker_buffer_size_eval": 1,
        "grain_data_source_max_workers": 6,
        "grain_use_elastic_iterator": False,
        "hf_access_token": "hf_tok",
        "mmap_npy_split": "",
        "train_data_columns": ("text",),
        "eval_data_columns": ("text",),
        "tokenize_train_data": False,
        "tokenize_eval_data": False,
        "use_sft": False,
        "use_multimodal": False,
        "colocated_python_data_input": True,
        "checkpoint_dir": "",
    }
    mesh = SimpleNamespace(size=4)
    with (
        mock.patch.object(grain_data_processing, "_get_pipeline_fn", return_value=lambda **_kw: object()),
        mock.patch.object(grain_data_processing, "find_data_files", side_effect=AssertionError("Controller globbed")),
        mock.patch.object(
            grain_data_processing.grain, "ArrayRecordDataSource", side_effect=AssertionError("Controller opened shard")
        ),
        mock.patch("builtins.open", side_effect=AssertionError("Controller read worker mixture JSON")),
        mock.patch.object(grain_data_processing.multihost_dataloading, "RemoteIteratorWrapper") as wrapper_cls,
    ):
      grain_data_processing.make_grain_train_iterator(SimpleNamespace(**base_cfg), mesh, [0])
      grain_data_processing.make_grain_eval_iterator(SimpleNamespace(**base_cfg), mesh, [0])
      parquet_cfg = {**base_cfg, "grain_file_type": "parquet", "hf_path": ""}
      grain_data_processing.make_grain_train_iterator(SimpleNamespace(**parquet_cfg), mesh, [0])

    self.assertEqual(wrapper_cls.call_count, 3)
    train_call, eval_call, parquet_call = wrapper_cls.call_args_list
    self.assertIsInstance(
        pickle.loads(pickle.dumps(train_call.args[0])),
        grain_data_processing._ColocatedArrayRecordDatasetLoader,
    )
    self.assertTrue(train_call.kwargs["count_shards"])
    self.assertIsInstance(
        pickle.loads(pickle.dumps(eval_call.args[0])),
        grain_data_processing._ColocatedArrayRecordDatasetLoader,
    )
    self.assertTrue(eval_call.kwargs["count_shards"])
    self.assertNotIsInstance(parquet_call.args[0], grain_data_processing._ColocatedArrayRecordDatasetLoader)
    self.assertFalse(parquet_call.kwargs["count_shards"])

  def test_get_datasets_uses_file_instructions_without_listing_files(self):
    with (
        mock.patch.object(
            grain_data_processing, "find_data_files", side_effect=lambda p, hf_access_token=None: [f"{p}0"]
        ),
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", return_value=[None] * 4),
    ):
      (file_instructions,) = self._resolve_on_hosts("a,0.3;b,0.7", shard_count=1)

    with (
        mock.patch.object(grain_data_processing, "find_data_files", side_effect=AssertionError("Unexpected glob")),
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource") as data_source,
        mock.patch.object(grain_data_processing.grain.MapDataset, "source"),
        mock.patch.object(grain_data_processing.grain.IterDataset, "mix"),
    ):
      grain_data_processing.get_datasets(
          "a,0.3;b,0.7",
          "arrayrecord",
          shuffle=False,
          shuffle_seed=0,
          shuffle_buffer_size=1,
          num_epoch=1,
          dataloading_host_index=0,
          dataloading_host_count=1,
          grain_worker_count=0,
          grain_num_threads=1,
          grain_prefetch_buffer_size=1,
          grain_data_source_max_workers=1,
          file_instructions=file_instructions,
      )

    data_source.assert_has_calls(
        [
            mock.call(file_instructions["a"], reader_options=None),
            mock.call(file_instructions["b"], reader_options=None),
        ],
        any_order=True,
    )

  def test_get_datasets_raises_key_error_on_missing_file_instruction_pattern(self):
    with (
        mock.patch.object(grain_data_processing, "find_data_files", side_effect=AssertionError("Unexpected glob")),
        self.assertRaises(KeyError),
    ):
      grain_data_processing.get_datasets(
          "missing_pattern",
          "arrayrecord",
          shuffle=False,
          shuffle_seed=0,
          shuffle_buffer_size=1,
          num_epoch=1,
          dataloading_host_index=0,
          dataloading_host_count=1,
          grain_worker_count=0,
          grain_num_threads=1,
          grain_prefetch_buffer_size=1,
          grain_data_source_max_workers=1,
          file_instructions={"other_pattern": ()},
      )

  @parameterized.named_parameters(
      ("fewer_files_than_hosts", "a", 4, {"a": (grain_data_processing._FileInstruction("a0", 0, 3, 3),)}),
      ("empty_pattern", "", 2, None),
      ("none_pattern", None, 2, None),
  )
  def test_fewer_files_than_hosts_and_empty_pattern(self, pattern, shard_count, expected):
    with (
        mock.patch.object(
            grain_data_processing, "find_data_files", side_effect=lambda p, hf_access_token=None: [f"{p}0"]
        ),
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", return_value=[None] * 3),
    ):
      resolved = self._resolve_on_hosts(pattern, shard_count=shard_count)
    self.assertEqual(resolved, [expected] * shard_count)

  @parameterized.named_parameters(
      ("single_pattern", "a", None, ["a"]),
      ("semicolon_mixture_with_token", "a,0.3;b,0.7", "hf_test_token", ["a", "b"]),
  )
  def test_resolves_patterns_with_token(self, pattern, hf_token, expected_keys):
    with (
        mock.patch.object(
            grain_data_processing, "find_data_files", side_effect=lambda p, hf_access_token=None: [f"{p}0"]
        ) as find_files,
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", return_value=[None] * 3),
    ):
      (resolved,) = self._resolve_on_hosts(pattern, shard_count=1, hf_access_token=hf_token)

    self.assertEqual(
        resolved,
        {key: (grain_data_processing._FileInstruction(f"{key}0", 0, 3, 3),) for key in expected_keys},
    )
    find_files.assert_has_calls([mock.call(key, hf_access_token=hf_token) for key in expected_keys], any_order=True)

  def test_resolves_mixture_json_on_hosts(self):
    with tempfile.TemporaryDirectory() as directory:
      mixture_config_path = os.path.join(directory, "mixture.json")
      with open(mixture_config_path, "w", encoding="utf-8") as f:
        json.dump({"x": {"path": "c", "weight": 1}, "y": {"path": "d", "weight": 2}}, f)
      with (
          mock.patch.object(
              grain_data_processing, "find_data_files", side_effect=lambda p, hf_access_token=None: [f"{p}0"]
          ),
          mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", return_value=[None] * 2),
      ):
        resolved_per_host = self._resolve_on_hosts("", shard_count=2, mixture_config_path=mixture_config_path)

      resolved = resolved_per_host[0]
      self.assertEqual(
          resolved,
          {
              "c": (grain_data_processing._FileInstruction("c0", 0, 2, 2),),
              "d": (grain_data_processing._FileInstruction("d0", 0, 2, 2),),
          },
      )
      with (
          mock.patch.object(grain_data_processing, "find_data_files", side_effect=AssertionError("Unexpected glob")),
          mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource") as data_source,
          mock.patch.object(grain_data_processing.grain.MapDataset, "source"),
          mock.patch.object(grain_data_processing.grain.IterDataset, "mix"),
      ):
        grain_data_processing.get_datasets(
            "",
            "arrayrecord",
            shuffle=False,
            shuffle_seed=0,
            shuffle_buffer_size=1,
            num_epoch=1,
            dataloading_host_index=0,
            dataloading_host_count=1,
            grain_worker_count=0,
            grain_num_threads=1,
            grain_prefetch_buffer_size=1,
            grain_data_source_max_workers=1,
            mixture_config_path=mixture_config_path,
            file_instructions=resolved,
        )
      data_source.assert_has_calls(
          [mock.call(resolved["c"], reader_options=None), mock.call(resolved["d"], reader_options=None)],
          any_order=True,
      )


class GrainArrayRecordProcessingTest(
    _GrainArrayRecordSetup, GrainDeterminismMixin, GrainBaseProcessingTest, unittest.TestCase
):
  """Test grain data processing with ArrayRecord format.

  In decoupled mode, reads directly from GCS. Otherwise, reads from GCSFUSE mounted path.
  Inherits test_train_ds, test_batch_determinism, and test_for_loop_repeatable.
  Variant subclasses should inherit _GrainArrayRecordSetup + GrainBaseProcessingTest
  directly to get only test_train_ds.
  """

  @pytest.mark.external_serving  # Skipped in decoupled mode due to rocBLAS scratch buffer TF issues on GPU
  def test_batch_determinism(self):
    super().test_batch_determinism()


class GrainArrayRecordMultiprocessingTest(_GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Keeps grain worker-subprocess coverage now that the setup mixins load in-process (grain_worker_count=0)."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = cls._make_config(grain_worker_count=1, grain_per_worker_buffer_size=1)

  @pytest.mark.external_serving  # Same decoupled-GPU caveat as GrainArrayRecordProcessingTest.test_batch_determinism.
  def test_batch_determinism(self):
    GrainDeterminismMixin.test_batch_determinism(self)


class GrainArrayRecordProcessingWithMultiSourceBlendingTest(
    _GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase
):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    train_files_weighted = ";".join([f"{cls.config.grain_train_files},0.3", f"{cls.config.grain_train_files},0.7"])
    cls.config = cls._make_config(grain_train_files=train_files_weighted)


class GrainArrayRecordProcessingWithMixtureConfigTest(_GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    """Builds a temporary mixture config JSON and initializes the test config."""
    super().setUpClass()
    temp_dir = tempfile.gettempdir()
    decoupled = is_decoupled()

    if decoupled:
      dataset_root = get_test_dataset_path()
      mixture_config = {
          "ds1": {
              "path": os.path.join(
                  dataset_root,
                  "c4",
                  "en",
                  "3.0.1",
                  "c4-train.array_record-*",
              ),
              "weight": 0.3,
          },
          "ds2": {
              "path": os.path.join(
                  dataset_root,
                  "c4",
                  "en",
                  "3.0.1",
                  "c4-train.array_record-*",
              ),
              "weight": 0.7,
          },
      }
    else:
      mixture_config = {
          "ds1": {
              "path": f"{temp_dir}/gcsfuse/array-record/c4/en/3.0.1/c4-train.array_record-0000*",
              "weight": 0.3,
          },
          "ds2": {
              "path": f"{temp_dir}/gcsfuse/array-record/c4/en/3.0.1/c4-train.array_record-0001*",
              "weight": 0.7,
          },
      }
    cls._mixture_temp_dir = tempfile.mkdtemp(prefix="grain_mixture_")
    cls.addClassCleanup(shutil.rmtree, cls._mixture_temp_dir, ignore_errors=True)
    cls.mixture_config_path = os.path.join(cls._mixture_temp_dir, "mixture_config.json")
    with open(cls.mixture_config_path, "w", encoding="utf-8") as f:
      json.dump(mixture_config, f)

    cls.config = cls._make_config(grain_train_mixture_config_path=cls.mixture_config_path)


# TODO(aireenmei): Migrate this test to XLML
@pytest.mark.skip(reason="Flaky test")
class GrainArrayRecordAutoTuneTest(_GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with auto-tuning enabled (grain_worker_count=-1)."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = cls._make_config(grain_ram_budget_mb=512, grain_worker_count=-1)  # Enable auto-tuning


class GrainArrayRecordTiktokenTest(_GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with tiktoken tokenizer."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = cls._make_config(
        tokenizer_type="tiktoken",
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer_llama3.tiktoken"),
    )


class GrainArrayRecordHFTokenizerTest(_GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with HuggingFace tokenizer."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = cls._make_config(
        tokenizer_type="huggingface",
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "qwen3-tokenizer"),
    )


class GrainArrayRecordBestFitPackingTest(_GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with best_fit packing strategy."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = cls._make_config(grain_packing_type="best_fit")


class _GrainParquetSetup:
  """Private setup mixin for Parquet tests.

  No test methods here — inherit this alongside GrainBaseProcessingTest (and
  optionally GrainDeterminismMixin) to compose the desired test surface.
  """

  @classmethod
  def setUpClass(cls):
    """Common setup for Parquet format.

    Runs once per class: the cached train iterator in GrainBaseProcessingTest is class-level, so per-test config/mesh
    rebuilds were pure overhead.
    """
    super().setUpClass()
    temp_dir = tempfile.gettempdir()
    decoupled = is_decoupled()

    if decoupled:
      dataset_root = get_test_dataset_path()
      grain_train_file = os.path.join(
          dataset_root,
          "hf",
          "c4",
          "c4-train-00000-of-01637.parquet",
      )
      base_output_directory = get_test_base_output_directory()
    else:
      grain_train_file = os.path.join(
          temp_dir,
          "gcsfuse",
          "hf",
          "c4",
          "c4-train-00000-of-01637.parquet",
      )
      base_output_directory = "gs://max-experiments/"

    cls.config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        per_device_batch_size=1,
        run_name="test",
        mesh_axes=["data"],
        logical_axis_rules=[["batch", "data"]],
        data_sharding=["data"],
        base_output_directory=base_output_directory,
        dataset_type="grain",
        grain_file_type="parquet",
        grain_train_files=grain_train_file,
        grain_worker_count=_TEST_GRAIN_WORKER_COUNT,
        grain_per_worker_buffer_size=1,
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        enable_checkpointing=False,
        max_target_length=_TEST_MAX_TARGET_LENGTH,
    )
    cls.mesh_shape_1d = (len(jax.devices()),)
    cls.mesh = Mesh(mesh_utils.create_device_mesh(cls.mesh_shape_1d), cls.config.mesh_axes)
    cls.process_indices = input_pipeline_interface.get_process_loading_real_data(
        cls.config.data_sharding,
        cls.config.global_batch_size_to_load,
        cls.config.global_batch_size_to_train_on,
        cls.config.max_target_length,
        cls.mesh,
    )

  @classmethod
  def _make_config(cls, **overrides):
    """Re-initialize config with base params, applying any overrides."""
    kwargs = {
        "per_device_batch_size": 1,
        "run_name": "test",
        "mesh_axes": ["data"],
        "logical_axis_rules": [["batch", "data"]],
        "data_sharding": ["data"],
        "base_output_directory": cls.config.base_output_directory,
        "dataset_type": "grain",
        "grain_file_type": "parquet",
        "grain_train_files": cls.config.grain_train_files,
        "grain_worker_count": _TEST_GRAIN_WORKER_COUNT,
        "grain_per_worker_buffer_size": 1,
        "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        "enable_checkpointing": False,
        "max_target_length": _TEST_MAX_TARGET_LENGTH,
        **overrides,
    }
    return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)


class GrainParquetProcessingTest(_GrainParquetSetup, GrainDeterminismMixin, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with Parquet format.

  In decoupled mode, reads directly from GCS. Otherwise, reads from GCSFUSE mounted path.
  Inherits test_train_ds, test_batch_determinism, and test_for_loop_repeatable.
  Variant subclasses should inherit _GrainParquetSetup + GrainBaseProcessingTest
  directly to get only test_train_ds.
  """


@pytest.mark.external_training
class GrainSFTParquetProcessingTest(_GrainParquetSetup, unittest.TestCase):
  """Tests the SFT pipeline end-to-end using the real ultrachat_200k parquet dataset."""

  @classmethod
  def setUpClass(cls):
    """Initializes the SFT Parquet config and class-level train iterator."""
    super().setUpClass()
    cls.config = cls._make_config(
        grain_train_files="gs://maxtext-dataset/hf/ultrachat_200k/train_sft-*.parquet",
        base_output_directory="gs://max-experiments/",
        use_sft=True,
        sft_train_on_completion_only=True,
        train_data_columns=["messages"],
        tokenizer_type="huggingface",
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "qwen3-tokenizer"),
        packing=True,
        # Keep the pre-existing length: chat prompts are trimmed to this length before prompt masking is checked.
        max_target_length=128,
    )
    cls.train_iter = grain_data_processing.make_grain_train_iterator(cls.config, cls.mesh, cls.process_indices)

  def test_train_ds(self):
    expected_shape = [jax.device_count(), self.config.max_target_length]
    batch = next(self.train_iter)

    # Assert all the required packing and target tensors were generated
    self.assertEqual(
        {k: list(v.shape) for k, v in batch.items()},
        {
            "inputs": expected_shape,
            "inputs_position": expected_shape,
            "inputs_segmentation": expected_shape,
            "targets": expected_shape,
            "targets_position": expected_shape,
            "targets_segmentation": expected_shape,
        },
    )

    # check to see that if prompts are masked, targets will differ from inputs
    has_masked_tokens = np.any(batch["inputs"] != batch["targets"])
    self.assertTrue(bool(has_masked_tokens), "Targets array should differ from inputs array due to prompt masking.")


class _GrainTFRecordSetup:
  """Private setup mixin for TFRecord tests.

  No test methods here — inherit this alongside GrainBaseProcessingTest (and
  optionally GrainDeterminismMixin) to compose the desired test surface.
  """

  @classmethod
  def setUpClass(cls):
    """Common setup for TFRecord format

    Runs once per class: the cached train iterator in GrainBaseProcessingTest is class-level, so per-test config/mesh
    rebuilds were pure overhead.
    """
    super().setUpClass()
    temp_dir = tempfile.gettempdir()
    decoupled = is_decoupled()

    if decoupled:
      dataset_root = get_test_dataset_path()
      grain_train_file = os.path.join(
          dataset_root,
          "c4",
          "en",
          "3.0.1",
          "__local_c4_builder-train.tfrecord-00000-of-00008",
      )
      base_output_directory = get_test_base_output_directory()
    else:
      grain_train_file = os.path.join(
          temp_dir,
          "gcsfuse",
          "c4",
          "en",
          "3.0.1",
          "c4-train.tfrecord-00000-of-01024",
      )
      base_output_directory = "gs://max-experiments/"

    config_file = get_test_config_path()
    cls.config = pyconfig.initialize(
        [sys.argv[0], config_file],
        per_device_batch_size=1,
        run_name="test",
        mesh_axes=["data"],
        logical_axis_rules=[["batch", "data"]],
        data_sharding=["data"],
        base_output_directory=base_output_directory,
        dataset_type="grain",
        grain_file_type="tfrecord",
        grain_train_files=grain_train_file,
        grain_worker_count=_TEST_GRAIN_WORKER_COUNT,
        grain_per_worker_buffer_size=1,
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        enable_checkpointing=False,
        max_target_length=_TEST_MAX_TARGET_LENGTH,
    )
    cls.mesh_shape_1d = (len(jax.devices()),)
    cls.mesh = Mesh(mesh_utils.create_device_mesh(cls.mesh_shape_1d), cls.config.mesh_axes)
    cls.process_indices = input_pipeline_interface.get_process_loading_real_data(
        cls.config.data_sharding,
        cls.config.global_batch_size_to_load,
        cls.config.global_batch_size_to_train_on,
        cls.config.max_target_length,
        cls.mesh,
    )

  @classmethod
  def _make_config(cls, **overrides):
    """Re-initialize config with base params, applying any overrides."""
    kwargs = {
        "per_device_batch_size": 1,
        "run_name": "test",
        "mesh_axes": ["data"],
        "logical_axis_rules": [["batch", "data"]],
        "data_sharding": ["data"],
        "base_output_directory": cls.config.base_output_directory,
        "dataset_type": "grain",
        "grain_file_type": "tfrecord",
        "grain_train_files": cls.config.grain_train_files,
        "grain_worker_count": _TEST_GRAIN_WORKER_COUNT,
        "grain_per_worker_buffer_size": 1,
        "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        "enable_checkpointing": False,
        "max_target_length": _TEST_MAX_TARGET_LENGTH,
        **overrides,
    }
    return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)


class GrainTFRecordProcessingTest(_GrainTFRecordSetup, GrainDeterminismMixin, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with TFRecord format.

  In decoupled mode, reads directly from GCS. Otherwise, reads from GCSFUSE mounted path.
  Inherits test_train_ds, test_batch_determinism, and test_for_loop_repeatable.
  Variant subclasses should inherit _GrainTFRecordSetup + GrainBaseProcessingTest
  directly to get only test_train_ds.
  """

  def test_config_accepts_tfds_tfrecord_fallback(self):
    config = self._make_config(
        grain_train_files="",
        dataset_path="gs://maxtext-dataset",
        dataset_name="c4/en:3.0.1",
        train_split="train",
        eval_interval=0,
    )
    self.assertEqual(config.grain_train_files, "")


class GrainTFRecordPreTokenizedProcessingTest(_GrainTFRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with a pre-tokenized TFRecord dataset (tokenize_train_data=False).

  Uses c4/en/3.0.5 validation_tokenized_5662seqs split, which stores token IDs
  in an 'ids' int64 column rather than raw text.
  """

  @classmethod
  def setUpClass(cls):
    """Initializes the pre-tokenized TFRecord config."""
    super().setUpClass()
    base = get_test_dataset_path() if is_decoupled() else os.path.join(tempfile.gettempdir(), "gcsfuse")
    grain_train_file = os.path.join(base, "c4", "en", "3.0.5", "c4-validation_tokenized_5662seqs.tfrecord-00000-of-00001")
    cls.config = cls._make_config(
        grain_train_files=grain_train_file,
        tokenize_train_data=False,
        train_data_columns=["ids"],
        packing=False,
    )


class GrainFewerFilesThanHostsTest(_GrainTFRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Tests data loading when file count < dataloading_host_count.

  _GrainTFRecordSetup provides a single TFRecord file. Overriding process_indices
  to [0, 1] makes make_grain_train_iterator use dataloading_host_count=2, simulating
  the undersized scenario without a real multi-host runner. The inherited test_train_ds
  then validates the full batch shape through this code path.
  """

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # Simulate 2 dataloading hosts with only 1 file to trigger the
    # fewer-files-than-hosts path in get_datasets via make_grain_train_iterator.
    cls.process_indices = [0, 1]

  def test_raises_when_grain_worker_count_exceeds_files_per_host(self):
    # 1 file, 2 hosts (via process_indices=[0,1]) → files_per_host=1;
    # grain_worker_count=2 must raise.
    config = self._make_config(grain_worker_count=2)
    with self.assertRaises(ValueError):
      grain_data_processing.make_grain_train_iterator(config, self.mesh, self.process_indices)

  def test_allows_grain_worker_count_equal_to_files_per_host(self):
    # Positive control for the raise above (the class setup loads with 0 workers, so it cannot serve as one): 1 worker
    # for 1 file per host is the largest allowed count. get_datasets only builds the lazy dataset, so no worker
    # subprocess is started.
    grain_data_processing.get_datasets(
        self.config.grain_train_files,
        "tfrecord",
        shuffle=False,
        shuffle_seed=0,
        shuffle_buffer_size=1,
        num_epoch=1,
        dataloading_host_index=0,
        dataloading_host_count=len(self.process_indices),
        grain_worker_count=1,
        grain_num_threads=1,
        grain_prefetch_buffer_size=1,
        grain_data_source_max_workers=1,
    )


class _PadEqualsEosTokenizer:
  """Hugging Face tokenizer stand-in with DeepSeek's pad == eos == 1 and `<｜▁pad▁｜>` at id 2."""

  _VOCAB = {"<｜begin▁of▁sentence｜>": 0, "<｜end▁of▁sentence｜>": 1, "<｜▁pad▁｜>": 2}

  def __init__(self):
    self.chat_template = None
    self.bos_token_id = 0
    self.eos_token_id = 1
    self.unk_token_id = None
    self.pad_token = "<｜end▁of▁sentence｜>"

  @property
  def pad_token_id(self):
    return self._VOCAB[self.pad_token]

  def get_vocab(self):
    return dict(self._VOCAB)


class GrainSftPadIdTest(unittest.TestCase):
  """The grain SFT pipeline uses the remapped pad id for prompt masking, padding and the tokenizer."""

  def test_sft_pipeline_uses_remapped_pad_id(self):
    dataset = mock.MagicMock()
    dataset.map.return_value = dataset
    base_tokenizer = SimpleNamespace(tokenizer=_PadEqualsEosTokenizer(), pad_id=1)
    config = SimpleNamespace(sft_train_on_completion_only=True, max_target_length=8, chat_template=None)

    with (
        mock.patch.object(grain_data_processing.data_processing_utils, "parse_and_keep_features", return_value=dataset),
        mock.patch.object(
            grain_data_processing.data_processing_utils, "get_tokenizer_and_pad_id", return_value=(base_tokenizer, 1)
        ),
        mock.patch.object(grain_data_processing.data_processing_utils, "validate_and_configure_sft_columns"),
        mock.patch.object(grain_data_processing.data_processing_utils, "get_local_batch_size", return_value=1),
        mock.patch.object(grain_data_processing.data_processing_utils, "format_and_batch", return_value=dataset) as fmt,
        mock.patch.object(
            grain_data_processing.data_processing_utils, "apply_multiprocessing_and_prefetch", return_value=dataset
        ),
    ):
      grain_data_processing.sft_preprocessing_pipeline(
          dataset, config, ["messages"], tokenize=True, grain_worker_count=0, grain_per_worker_buffer_size=1
      )

    masking = [
        c.args[0] for c in dataset.map.call_args_list if isinstance(c.args[0], input_pipeline_utils.SFTPromptMasking)
    ]
    self.assertEqual(len(masking), 1)
    self.assertEqual(masking[0].unk_id, 2)
    self.assertEqual(fmt.call_args.args[3], 2)
    self.assertEqual(base_tokenizer.pad_id, 2)


class GrainElasticDataReplicaTest(unittest.TestCase):
  """ElasticIterator with several data replicas per process (num_data_replicas_per_process > 1)."""

  def test_each_replica_gets_its_own_batch(self):
    num_replicas, replica_batch, steps = 2, 4, 3
    batches = {}
    for replica in range(num_replicas):
      config = SimpleNamespace(
          global_batch_size_to_load=replica_batch,
          logical_global_batch_size_to_load=None,
          num_data_replicas_per_process=num_replicas,
          data_replica_index=replica,
          grain_num_threads=1,
          grain_prefetch_buffer_size=1,
      )
      # The shard arguments make_grain_train_iterator passes on one loading process.
      with mock.patch.object(input_pipeline_utils.jax, "process_index", return_value=0):
        shard_index, shard_count = input_pipeline_utils.get_dataloading_shard(config, [0])
      iterator = iter(
          grain_data_processing._make_elastic_iterator(  # pylint: disable=protected-access
              grain.MapDataset.range(64),
              config,
              lambda dataset: dataset,
              shard_index=shard_index,
              shard_count=shard_count,
          )
      )
      batches[replica] = [next(iterator).tolist() for _ in range(steps)]
    for replica in range(num_replicas):
      self.assertEqual([len(b) for b in batches[replica]], [replica_batch] * steps)
    # Together the replicas read each step's global batch of all replicas, without overlap.
    for step in range(steps):
      rows = batches[0][step] + batches[1][step]
      self.assertEqual(sorted(rows), list(range(step * 8, (step + 1) * 8)))


def _write_arrayrecord(path: str, prefix: str, count: int = 50) -> None:
  """Writes a temporary ArrayRecord shard with sequential UTF-8 records."""
  from array_record.python import array_record_module  # pylint: disable=import-outside-toplevel

  writer = array_record_module.ArrayRecordWriter(path, "group_size:1")
  for i in range(count):
    writer.write(f"{prefix}_{i}".encode("utf-8"))
  writer.close()


class GrainMixtureCheckpointUpdateTest(unittest.TestCase):
  """Tests mid-training mixture weight and component updates when restoring from a checkpoint."""

  def test_checkpoint_restore_with_updated_mixture_config(self):
    """Restoring a mixture checkpoint preserves existing component offsets and starts new components at 0."""
    with tempfile.TemporaryDirectory() as tmpdir:
      ds1_path = os.path.join(tmpdir, "ds1.array_record")
      ds2_path = os.path.join(tmpdir, "ds2.array_record")
      ds3_path = os.path.join(tmpdir, "ds3.array_record")
      _write_arrayrecord(ds1_path, "ds1")
      _write_arrayrecord(ds2_path, "ds2")
      _write_arrayrecord(ds3_path, "ds3")

      mix_v1_path = os.path.join(tmpdir, "mixture_v1.json")
      with open(mix_v1_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "ds1": {"path": ds1_path, "weight": 0.4},
                "ds2": {"path": ds2_path, "weight": 0.6},
            },
            f,
        )

      ds_v1 = grain_data_processing.get_datasets(
          "",
          "arrayrecord",
          shuffle=False,
          shuffle_seed=0,
          shuffle_buffer_size=1,
          num_epoch=1,
          dataloading_host_index=0,
          dataloading_host_count=1,
          grain_worker_count=0,
          grain_num_threads=4,
          grain_prefetch_buffer_size=16,
          grain_data_source_max_workers=2,
          mixture_config_path=mix_v1_path,
      )
      it_v1 = iter(ds_v1)
      before_ckpt = [next(it_v1).decode("utf-8") for _ in range(10)]
      ds2_seen_before = [x for x in before_ckpt if x.startswith("ds2_")]
      self.assertTrue(ds2_seen_before)
      self.assertEqual(ds2_seen_before, [f"ds2_{i}" for i in range(len(ds2_seen_before))])
      ckpt_state = it_v1.get_state()
      if hasattr(it_v1, "close"):
        it_v1.close()

      # Update mixture mid-training: drop ds1, change ds2 weight, and add new ds3.
      mix_v2_path = os.path.join(tmpdir, "mixture_v2.json")
      with open(mix_v2_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "ds2": {"path": ds2_path, "weight": 0.5},
                "ds3": {"path": ds3_path, "weight": 0.5},
            },
            f,
        )

      ds_v2 = grain_data_processing.get_datasets(
          "",
          "arrayrecord",
          shuffle=False,
          shuffle_seed=0,
          shuffle_buffer_size=1,
          num_epoch=1,
          dataloading_host_index=0,
          dataloading_host_count=1,
          grain_worker_count=0,
          grain_num_threads=4,
          grain_prefetch_buffer_size=16,
          grain_data_source_max_workers=2,
          mixture_config_path=mix_v2_path,
      )
      it_v2 = iter(ds_v2)
      it_v2.set_state(ckpt_state)
      after_ckpt = [next(it_v2).decode("utf-8") for _ in range(10)]
      if hasattr(it_v2, "close"):
        it_v2.close()

      self.assertFalse(any(x.startswith("ds1_") for x in after_ckpt))
      ds2_seen_after = [x for x in after_ckpt if x.startswith("ds2_")]
      ds3_seen_after = [x for x in after_ckpt if x.startswith("ds3_")]
      self.assertTrue(ds2_seen_after)
      self.assertTrue(ds3_seen_after)
      # Existing ds2 resumes from its exact next index without repeating or skipping records.
      start_idx = len(ds2_seen_before)
      self.assertEqual(ds2_seen_after, [f"ds2_{start_idx + i}" for i in range(len(ds2_seen_after))])
      # Newly added ds3 starts cleanly from index 0.
      self.assertEqual(ds3_seen_after, [f"ds3_{i}" for i in range(len(ds3_seen_after))])


class GrainMixtureReadOptionsBudgetTest(parameterized.TestCase):
  """Tests per-component ReadOptions budgeting and weight validation for ArrayRecord mixtures."""

  @parameterized.named_parameters(
      ("ceil_budget", "a,0.05;b,0.25;c,0.70", 16, 500, [(1, 25), (4, 125), (12, 350)]),
      ("avoids_float_overshoot", "a,0.07;b,0.93", 16, 100, [(2, 7), (15, 93)]),
      ("caps_threads_at_buffer", "a,0.25;b,0.75", 16, 4, [(1, 1), (3, 3)]),
      ("zero_disables_prefetch", "a,3;b,7", 0, 0, [(0, 0), (0, 0)]),
  )
  def test_mixture_budgets_read_options(self, pattern, num_threads, buffer_size, expected):
    recorded = []

    def make_mock_ds(_source):
      ds = mock.MagicMock()
      ds.repeat.return_value = ds
      ds.__getitem__.return_value = ds
      ds.to_iter_dataset.side_effect = (
          lambda read_options: recorded.append((read_options.num_threads, read_options.prefetch_buffer_size)) or ds
      )
      return ds

    with (
        mock.patch.object(grain_data_processing, "find_data_files", side_effect=lambda p, **_: [f"{p}_0"]),
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource"),
        mock.patch.object(grain_data_processing.grain.MapDataset, "source", side_effect=make_mock_ds),
        mock.patch.object(grain_data_processing.grain.IterDataset, "mix", return_value=mock.MagicMock()),
    ):
      grain_data_processing.get_datasets(pattern, "arrayrecord", False, 0, 1, 1, 0, 1, 0, num_threads, buffer_size, 3)
    self.assertEqual(recorded, expected)

  def test_rejects_non_positive_mixture_weights(self):
    for bad in ("a,0;b,1", "a,-0.1;b,1.1"):
      with self.assertRaisesRegex(ValueError, "must be > 0"):
        grain_data_processing._parse_arrayrecord_patterns(bad)  # pylint: disable=protected-access


def _elastic_cfg(global_batch, **overrides):
  """A duck-typed config with the fields `_make_elastic_iterator` and `format_and_batch` read."""
  fields = {
      "global_batch_size_to_load": global_batch,
      "logical_global_batch_size_to_load": None,
      "grain_num_threads": 2,
      "grain_prefetch_buffer_size": 4,
      "packing": False,
      "grain_use_elastic_iterator": True,
  }
  fields.update(overrides)
  return SimpleNamespace(**fields)


def _identity_preprocessing(dataset):
  return dataset


class GrainElasticVirtualShardTest(parameterized.TestCase):
  """ElasticIterator over IterDatasets built from virtual shards (dataset mixtures and packing)."""

  def _write_mixture(self, tmpdir, weights, count=60):
    """Writes one ArrayRecord file per mixture component and a mixture JSON; returns its path."""
    mixture = {}
    for name, weight in weights.items():
      path = os.path.join(tmpdir, f"{name}.array_record")
      if not os.path.exists(path):
        _write_arrayrecord(path, name, count)
      mixture[name] = {"path": path, "weight": weight}
    mixture_path = os.path.join(tmpdir, f"mixture_{'_'.join(f'{k}{v}' for k, v in weights.items())}.json")
    with open(mixture_path, "w", encoding="utf-8") as f:
      json.dump(mixture, f)
    return mixture_path

  def _get_mixture(self, mixture_path, num_shards, shard_count, num_epoch=1, **kwargs):
    return grain_data_processing.get_datasets(
        "",
        "arrayrecord",
        shuffle=True,
        shuffle_seed=3,
        shuffle_buffer_size=1,
        num_epoch=num_epoch,
        dataloading_host_index=0,
        dataloading_host_count=shard_count,
        grain_worker_count=0,
        grain_num_threads=kwargs.pop("grain_num_threads", 4),
        grain_prefetch_buffer_size=kwargs.pop("grain_prefetch_buffer_size", 16),
        grain_data_source_max_workers=2,
        mixture_config_path=mixture_path,
        elastic=True,
        elastic_num_shards=num_shards,
        **kwargs,
    )

  def _make_hosts(self, ds, shard_count, global_batch, preprocessing_fn=_identity_preprocessing, cfg=None):
    cfg = cfg or _elastic_cfg(global_batch)
    hosts = [
        grain_data_processing._make_elastic_iterator(  # pylint: disable=protected-access
            ds, cfg, preprocessing_fn, shard_index=h, shard_count=shard_count
        )
        for h in range(shard_count)
    ]
    self.addCleanup(lambda: [it.close() for it in hosts])
    return hosts

  @staticmethod
  def _read(hosts, steps):
    return [x.decode("utf-8") for _ in range(steps) for it in hosts for x in next(it).tolist()]

  def test_every_mixture_component_gets_the_same_virtual_shards(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      ds = self._get_mixture(self._write_mixture(tmpdir, {"a": 0.25, "b": 0.75}), num_shards=6, shard_count=2)
    self.assertIsInstance(ds, grain.IterDataset)
    components = ds._parents_structure  # pylint: disable=protected-access
    self.assertEqual(sorted(components), ["a", "b"])
    for component in components.values():
      self.assertIsInstance(component, grain.experimental.InterleaveIterDataset)
      self.assertLen(component._datasets, 6)  # pylint: disable=protected-access

  def test_mixture_reads_every_record_once_across_hosts(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      mixture_path = self._write_mixture(tmpdir, {"a": 0.5, "b": 0.5}, count=40)
      ds = self._get_mixture(mixture_path, num_shards=4, shard_count=2)
      hosts = self._make_hosts(ds, shard_count=2, global_batch=8)
      self.assertTrue(all(isinstance(it, grain_data_processing.ElasticIterator) for it in hosts))
      seen = self._read(hosts, steps=8)
    self.assertLen(seen, 64)
    self.assertLen(set(seen), 64)
    self.assertEqual({x.split("_")[0] for x in seen}, {"a", "b"})
    # Host h holds the virtual shards h, h + 2, ...: the shard states are keyed by global shard index.
    self.assertEqual(sorted(hosts[0].get_shard_states()), [0, 2])
    self.assertEqual(sorted(hosts[1].get_shard_states()), [1, 3])

  @parameterized.named_parameters(("scale_up", 2, 4), ("scale_down", 4, 2))
  def test_mixture_shard_states_restore_with_another_host_count(self, before, after):
    with tempfile.TemporaryDirectory() as tmpdir:
      mixture_path = self._write_mixture(tmpdir, {"a": 0.5, "b": 0.5}, count=200)
      old_hosts = self._make_hosts(self._get_mixture(mixture_path, 8, before), before, global_batch=8)
      seen_before = self._read(old_hosts, steps=3)
      shard_states = {}
      for it in old_hosts:
        shard_states.update(it.get_shard_states())
      self.assertEqual(sorted(shard_states), list(range(8)))
      # Restore with weights changed as well, as a mid-training mixture update would.
      new_path = self._write_mixture(tmpdir, {"a": 0.25, "b": 0.75}, count=200)
      new_hosts = self._make_hosts(self._get_mixture(new_path, 8, after), after, global_batch=8)
      for h, it in enumerate(new_hosts):
        it.set_shard_states({k: v for k, v in shard_states.items() if k % after == h})
      seen_after = self._read(new_hosts, steps=6)
    self.assertLen(set(seen_before + seen_after), len(seen_before) + len(seen_after))
    # The new weights apply after the restore: about a quarter of the records come from "a".
    share_a = sum(x.startswith("a_") for x in seen_after) / len(seen_after)
    self.assertBetween(share_a, 0.15, 0.35)

  def test_mixture_keeps_per_component_read_budgets(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      mixture_path = self._write_mixture(tmpdir, {"a": 0.05, "b": 0.25, "c": 0.70}, count=8)
      ds = self._get_mixture(mixture_path, 8, 2, grain_num_threads=16, grain_prefetch_buffer_size=500)
    budgets = {}
    for name, interleave in ds._parents_structure.items():  # pylint: disable=protected-access
      # pylint: disable=protected-access
      options = interleave._datasets[0]._read_options
      # 8 virtual shards on 2 hosts: each host reads its 4 shards round-robin, creating iterators inline.
      self.assertEqual((interleave._cycle_length, interleave._num_make_iter_threads), (4, 0))
      threads = 4 * (1 + options.num_threads)
      buffer = 4 * (options.prefetch_buffer_size + interleave._iter_buffer_size)
      # pylint: enable=protected-access
      budgets[name] = (threads, buffer)
    # Without virtual shards the budgets are (1, 25), (4, 125) and (12, 350). "a" and "b" have fewer than two reader
    # threads per shard, so the interleave's one thread per shard reads it and holds its buffer; "c" also gets 2
    # readers per shard, which with the interleave's thread makes its 12.
    self.assertEqual(budgets, {"a": (4, 28), "b": (4, 128), "c": (12, 352)})

  @parameterized.named_parameters(
      ("finite_one_shard_per_host", 3, 32),
      ("finite_four_shards_per_host", 3, 8),
      ("infinite_one_shard_per_host", None, 32),
      ("infinite_four_shards_per_host", None, 8),
  )
  def test_thirty_component_mixture_runs_one_thread_per_component_shard(self, num_epoch, hosts):
    # 30 components, 32 virtual shards: a host holds s = 32 / hosts shards of each component, and each component's
    # reader budget (ceil(16 / 30) = 1 thread) is below that, so the host runs 30 x s threads.
    shards_per_host = 32 // hosts
    names = [f"c{i}" for i in range(30)]
    ds = grain_data_processing._mix_iter_datasets(  # pylint: disable=protected-access
        [grain.MapDataset.range(i * 1000, (i + 1) * 1000) for i in range(30)],
        [1.0] * 30,
        names,
        False,
        0,
        num_epoch,
        0,
        hosts,
        16,
        500,
        32,
    )
    it = grain_data_processing._make_elastic_iterator(  # pylint: disable=protected-access
        ds, _elastic_cfg(hosts), _identity_preprocessing, shard_index=0, shard_count=hosts
    )
    self.addCleanup(it.close)
    before = threading.active_count()
    seen = [int(next(it)[0]) for _ in range(2 * 30 * shards_per_host)]
    self.assertLen(set(seen), len(seen))
    self.assertBetween(threading.active_count() - before, 30, 30 * shards_per_host)

  def test_warns_when_interleaves_need_many_threads(self):
    with mock.patch.object(grain_data_processing.max_logging, "warning") as warning:
      grain_data_processing._warn_if_many_interleave_threads(30, 32, 8)  # pylint: disable=protected-access
      warning.assert_not_called()
      grain_data_processing._warn_if_many_interleave_threads(30, 32, 2)  # pylint: disable=protected-access
      warning.assert_called_once()
      self.assertIn("480 interleave threads", warning.call_args.args[0])

  def test_virtual_shards_reject_fewer_shards_than_hosts(self):
    with self.assertRaisesRegex(ValueError, "grain_elastic_num_shards"):
      grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
          grain.MapDataset.range(10), 2, 4, 1, 1
      )

  def test_elastic_mixture_requires_virtual_shards(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      mixture_path = self._write_mixture(tmpdir, {"a": 0.5, "b": 0.5}, count=4)
      with self.assertRaisesRegex(ValueError, "grain_elastic_num_shards > 0"):
        self._get_mixture(mixture_path, num_shards=0, shard_count=1)

  def test_single_source_without_virtual_shards_stays_a_map_dataset(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      path = os.path.join(tmpdir, "a.array_record")
      _write_arrayrecord(path, "a", 8)
      kwargs = {
          "shuffle": False,
          "shuffle_seed": 0,
          "shuffle_buffer_size": 1,
          "num_epoch": 1,
          "dataloading_host_index": 0,
          "dataloading_host_count": 2,
          "grain_worker_count": 0,
          "grain_num_threads": 1,
          "grain_prefetch_buffer_size": 1,
          "grain_data_source_max_workers": 1,
          "elastic": True,
      }
      map_ds = grain_data_processing.get_datasets(path, "arrayrecord", **kwargs)
      sharded = grain_data_processing.get_datasets(path, "arrayrecord", elastic_num_shards=4, **kwargs)
    self.assertIsInstance(map_ds, grain.MapDataset)
    self.assertLen(map_ds, 8)
    self.assertIsInstance(sharded, grain.experimental.InterleaveIterDataset)
    self.assertLen(sharded._datasets, 4)  # pylint: disable=protected-access

  def test_finite_restore_after_unequal_reads_reads_every_record_once(self):
    # Hosts read unequal amounts, as packers do. Each host reads its virtual shards round-robin, so none has run out
    # while another is half read, and a restore with fewer hosts reads every record once.
    def make(shard_count):
      ds = grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
          grain.MapDataset.range(40), 4, shard_count, 1, 1
      )
      return self._make_hosts(ds, shard_count, global_batch=shard_count)

    old_hosts = make(2)
    seen = [int(next(old_hosts[0])[0]) for _ in range(5)] + [int(next(old_hosts[1])[0]) for _ in range(15)]
    shard_states = {}
    for it in old_hosts:
      shard_states.update(it.get_shard_states())
    (new_host,) = make(1)
    new_host.set_shard_states(shard_states)
    seen += [int(b[0]) for b in new_host]
    self.assertCountEqual(seen, range(40))

  def test_short_last_batch_ends_the_iterator(self):
    # 10 records in 2 virtual shards read by one host in batches of 4: two full batches, then a short one is dropped.
    ds = grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
        grain.MapDataset.range(10), 2, 1, 1, 1
    )
    (it,) = self._make_hosts(ds, shard_count=1, global_batch=4)
    batches = list(it)
    self.assertEqual([len(b) for b in batches], [4, 4])
    values = np.concatenate(batches).tolist()
    self.assertLen(set(values), 8)
    self.assertTrue(set(values) <= set(range(10)))
    with self.assertRaises(StopIteration):
      next(it)

  def test_iter_dataset_rejects_workers_and_padded_logical_batch(self):
    ds = grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
        grain.MapDataset.range(16), 2, 1, 1, 1
    )
    with self.assertRaisesRegex(ValueError, "grain_worker_count=0"):
      grain_data_processing._make_elastic_iterator(  # pylint: disable=protected-access
          ds, _elastic_cfg(4), _identity_preprocessing, 0, 1, mp_opts=grain.MultiprocessingOptions(num_workers=1)
      )
    with self.assertRaisesRegex(ValueError, "constant_padded"):
      grain_data_processing._make_elastic_iterator(  # pylint: disable=protected-access
          ds, _elastic_cfg(4, logical_global_batch_size_to_load=2), _identity_preprocessing, 0, 1
      )

  @staticmethod
  def _packing_cfg(global_batch):
    return _elastic_cfg(
        global_batch,
        packing=True,
        grain_packing_type="first_fit",
        max_target_length=8,
        max_segments_per_seq=None,
    )

  @staticmethod
  def _packing_pipeline(dataset, config, local_batch_size=None):
    """Packs variable-length token sequences the way the pretrain pipeline does under the elastic iterator."""
    dataset = dataset.map(lambda i: {"inputs": np.arange(1, 2 + i % 5, dtype=np.int32)})
    dataset = dataset.map(lambda x: {"inputs": x["inputs"], "targets": x["inputs"]})
    return data_processing_utils.format_and_batch(dataset, config, local_batch_size, 0, ("inputs", "targets"), None)

  def test_packed_single_source_batches_and_uses_host_batch_bins(self):
    cfg = self._packing_cfg(global_batch=8)
    ds = grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
        grain.MapDataset.range(1000).repeat(None), 4, 2, 2, 4
    )
    pack = grain.experimental.FirstFitPackIterDataset
    with mock.patch.object(data_processing_utils.grain.experimental, "FirstFitPackIterDataset", wraps=pack) as packer:
      hosts = self._make_hosts(ds, 2, 8, functools.partial(self._packing_pipeline, config=cfg), cfg)
    self.assertEqual({c.kwargs["num_packing_bins"] for c in packer.call_args_list}, {4})
    for it in hosts:
      batch = next(it)
      self.assertEqual({k: v.shape for k, v in batch.items()}, {k: (4, 8) for k in batch})
      self.assertIn("inputs_segmentation", batch)
    self.assertEqual(sorted(hosts[0].get_shard_states()), [0, 2])

  def test_packed_colocated_hosts_use_their_mesh_host_count(self):
    # Three colocated hosts with two devices each, global batch 12: each packs into 4 bins and splits 4 rows over
    # 2 devices, regardless of `jax.process_count()` in the colocated process.
    cfg = self._packing_cfg(global_batch=12)
    preprocessing_fn = functools.partial(
        grain_data_processing._make_elastic_iterator,  # pylint: disable=protected-access
        config=cfg,
        preprocessing_fn=functools.partial(self._packing_pipeline, config=cfg),
    )

    def get_ds_fn(dataloading_host_index, dataloading_host_count):
      del dataloading_host_index
      return grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
          grain.MapDataset.range(1000).repeat(None), 6, dataloading_host_count, 2, 4
      )

    devices = [mock.Mock(process_index=p) for p in (1, 2, 3, 1, 2, 3)]
    remote_iterators = []
    pack = grain.experimental.FirstFitPackIterDataset
    with mock.patch.object(data_processing_utils.grain.experimental, "FirstFitPackIterDataset", wraps=pack) as packer:
      for local_process in (1, 2, 3):
        remote_it = multihost_dataloading.RemoteIterator(
            get_ds_fn=get_ds_fn,
            preprocessing_fn=preprocessing_fn,
            global_shape=(12, 8),
            checkpoint_path="",
            elastic=True,
        )
        sharding = SimpleNamespace(
            device_set=set(devices), addressable_devices={d for d in devices if d.process_index == local_process}
        )
        remote_it.build(SimpleNamespace(sharding=sharding))
        remote_iterators.append(remote_it)
    self.addCleanup(lambda: [it.close() for it in remote_iterators])
    self.assertEqual({c.kwargs["num_packing_bins"] for c in packer.call_args_list}, {4})
    for remote_it in remote_iterators:
      batch = next(remote_it.iterator)
      self.assertEqual(batch["inputs"].shape, (4, 8))
      self.assertLen(np.split(batch["inputs"], 2, axis=0), 2)

  def test_uses_elastic_iter_dataset(self):
    def cfg(**kw):
      fields = {
          "grain_use_elastic_iterator": True,
          "packing": False,
          "grain_train_mixture_config_path": "",
          "grain_train_files": "a",
      }
      fields.update(kw)
      return SimpleNamespace(**fields)

    self.assertFalse(grain_data_processing.uses_elastic_iter_dataset(cfg()))
    self.assertFalse(
        grain_data_processing.uses_elastic_iter_dataset(cfg(grain_use_elastic_iterator=False, packing=True))
    )
    self.assertTrue(grain_data_processing.uses_elastic_iter_dataset(cfg(packing=True)))
    self.assertTrue(grain_data_processing.uses_elastic_iter_dataset(cfg(grain_train_files="a,1;b,2")))
    self.assertTrue(grain_data_processing.uses_elastic_iter_dataset(cfg(grain_train_mixture_config_path="m.json")))


class GrainElasticNumShardsAutoTest(parameterized.TestCase):
  """Tests auto-computation and explicit override of `grain_elastic_num_shards`."""

  @staticmethod
  def _fake_mesh(devices):
    return SimpleNamespace(devices=np.array(devices, dtype=object), size=len(devices))

  @staticmethod
  def _pathways_devices(slice_indices, hosts_per_slice, chips_per_host=4):
    """Builds controller-side Pathways devices where every device has `process_index == 0`."""
    return [
        SimpleNamespace(slice_index=s, logical_task_id=h, process_index=0, task_id=0)
        for s in slice_indices
        for h in range(hosts_per_slice)
        for _ in range(chips_per_host)
    ]

  @staticmethod
  def _resolve_cfg(**overrides):
    fields = {
        "grain_elastic_num_shards": 0,
        "colocated_python_data_input": False,
        "elastic_enabled": False,
        "num_data_replicas_per_process": 1,
        "data_replica_index": 0,
        "expansion_factor_real_data": -1,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)

  @staticmethod
  def _train_iter_cfg(**overrides):
    fields = {
        "global_batch_size_to_load": 16,
        "logical_global_batch_size_to_load": None,
        "max_target_length": 16,
        "grain_file_type": "arrayrecord",
        "grain_train_files": "/unused/data.array_record",
        "grain_train_mixture_config_path": "",
        "hf_path": "",
        "dataset_path": "",
        "dataset_name": "",
        "train_split": "",
        "enable_data_shuffling": False,
        "data_shuffle_seed": 0,
        "grain_shuffle_buffer_size": 1,
        "num_epoch": 1,
        "grain_worker_count": 0,
        "grain_per_worker_buffer_size": 1,
        "grain_num_threads": 2,
        "grain_prefetch_buffer_size": 4,
        "grain_data_source_max_workers": 2,
        "grain_index_storage_option": None,
        "grain_use_elastic_iterator": True,
        "grain_elastic_num_shards": 0,
        "packing": True,
        "hf_access_token": None,
        "train_data_columns": ["text"],
        "tokenize_train_data": False,
        "use_sft": False,
        "use_dpo": False,
        "use_multimodal": False,
        "colocated_python_data_input": False,
        "elastic_enabled": False,
        "checkpoint_dir": "",
        "expansion_factor_real_data": -1,
        "generate_padding_batch_train": False,
        "num_data_replicas_per_process": 1,
        "data_replica_index": 0,
        "steps": 0,
        "mmap_npy_split": "",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)

  def test_auto_non_colocated_uses_dataloading_shard_count(self):
    mesh = self._fake_mesh([SimpleNamespace(process_index=p, task_id=p) for p in range(4)])
    with (
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(grain_data_processing.max_logging, "log") as log,
    ):
      k_plain = grain_data_processing._resolve_elastic_num_shards(  # pylint: disable=protected-access
          self._resolve_cfg(), mesh, [0, 1, 2, 3]
      )
      k_replicas = grain_data_processing._resolve_elastic_num_shards(  # pylint: disable=protected-access
          self._resolve_cfg(num_data_replicas_per_process=2), mesh, [0, 1]
      )
    self.assertEqual(k_plain, 4)
    self.assertEqual(k_replicas, 4)
    self.assertIn("grain_elastic_num_shards=4", log.call_args_list[0].args[0])

  def test_auto_pathways_head_node_elastic_uses_controller_shard_count(self):
    # Pathways head-node loading (colocated=False, elastic_enabled=True): only the single controller loads data.
    mesh = self._fake_mesh(self._pathways_devices([0, 1, 2], hosts_per_slice=2))
    manager = SimpleNamespace(total_slice_count=3, active_slice_indices=frozenset({0, 1, 2}))
    cfg = self._resolve_cfg(colocated_python_data_input=False, elastic_enabled=True)
    with (
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(elastic_utils, "elastic_enabled", return_value=True),
        mock.patch.object(elastic_utils, "elastic_manager", manager),
    ):
      k = grain_data_processing._resolve_elastic_num_shards(cfg, mesh, [0])  # pylint: disable=protected-access
    self.assertEqual(k, 1)

  @parameterized.named_parameters(
      ("pathways_devices", "pathways"),
      ("process_index_devices", "process_index"),
  )
  def test_auto_colocated_non_elastic_uses_live_hosts(self, device_style):
    if device_style == "pathways":
      devices = self._pathways_devices([0], hosts_per_slice=2, chips_per_host=4)
    else:
      devices = [SimpleNamespace(process_index=h, task_id=h) for h in range(2) for _ in range(4)]
    mesh = self._fake_mesh(devices)
    cfg = self._resolve_cfg(colocated_python_data_input=True, elastic_enabled=False)
    with mock.patch.object(grain_data_processing.max_logging, "log") as log:
      k = grain_data_processing._resolve_elastic_num_shards(cfg, mesh, [0])  # pylint: disable=protected-access
    self.assertEqual(k, 2)
    self.assertIn("grain_elastic_num_shards=2", log.call_args.args[0])

  @parameterized.named_parameters(
      ("healthy_3_of_3_slices", [0, 1, 2], 3, 2, 6),
      ("degraded_boot_2_of_3_slices", [0, 2], 3, 2, 6),
      ("degraded_boot_1_of_4_slices", [2], 4, 2, 8),
      ("degraded_boot_single_host_slices", [0, 1], 3, 1, 3),
  )
  def test_auto_colocated_elastic_scales_to_total_jobset_slices(
      self, active_slices, total_slices, hosts_per_slice, expected_k
  ):
    mesh = self._fake_mesh(self._pathways_devices(active_slices, hosts_per_slice=hosts_per_slice))
    manager = SimpleNamespace(total_slice_count=total_slices, active_slice_indices=frozenset(active_slices))
    cfg = self._resolve_cfg(colocated_python_data_input=True, elastic_enabled=True)
    with (
        mock.patch.object(elastic_utils, "elastic_enabled", return_value=True),
        mock.patch.object(elastic_utils, "elastic_manager", manager),
        mock.patch.object(grain_data_processing.max_logging, "log") as log,
    ):
      k = grain_data_processing._resolve_elastic_num_shards(cfg, mesh, [0])  # pylint: disable=protected-access
    self.assertEqual(k, expected_k)
    self.assertIn(f"grain_elastic_num_shards={expected_k}", log.call_args.args[0])

  def test_auto_colocated_elastic_falls_back_to_repr_logical_task(self):
    class _ReprOnlyPathwaysDevice:

      def __init__(self, slice_index, logical_task):
        self.slice_index = slice_index
        self.process_index = 0
        self.task_id = 0
        self._logical_task = logical_task

      def __repr__(self):
        return f"device(0,TPU,logical_task={self._logical_task},slice={self.slice_index})"

    devices = [_ReprOnlyPathwaysDevice(s, h) for s in (0, 2) for h in (0, 1) for _ in range(4)]
    mesh = self._fake_mesh(devices)
    manager = SimpleNamespace(total_slice_count=3, active_slice_indices=frozenset({0, 2}))
    cfg = self._resolve_cfg(colocated_python_data_input=True, elastic_enabled=True)
    with (
        mock.patch.object(elastic_utils, "elastic_enabled", return_value=True),
        mock.patch.object(elastic_utils, "elastic_manager", manager),
    ):
      k = grain_data_processing._resolve_elastic_num_shards(cfg, mesh, [0])  # pylint: disable=protected-access
    self.assertEqual(k, 6)

  def test_explicit_grain_elastic_num_shards_overrides_auto(self):
    mesh = self._fake_mesh(self._pathways_devices([0, 2], hosts_per_slice=2))
    manager = SimpleNamespace(total_slice_count=3, active_slice_indices=frozenset({0, 2}))
    colocated_cfg = self._resolve_cfg(
        grain_elastic_num_shards=12, colocated_python_data_input=True, elastic_enabled=True
    )
    non_colocated_cfg = self._resolve_cfg(grain_elastic_num_shards=8, colocated_python_data_input=False)
    with (
        mock.patch.object(elastic_utils, "elastic_enabled", return_value=True),
        mock.patch.object(elastic_utils, "elastic_manager", manager),
        mock.patch.object(grain_data_processing.max_logging, "log") as log,
    ):
      self.assertEqual(
          grain_data_processing._resolve_elastic_num_shards(  # pylint: disable=protected-access
              colocated_cfg, mesh, [0]
          ),
          12,
      )
      self.assertEqual(
          grain_data_processing._resolve_elastic_num_shards(  # pylint: disable=protected-access
              non_colocated_cfg, mesh, [0, 1]
          ),
          8,
      )
    log.assert_not_called()

  def test_make_grain_train_iterator_auto_wires_degraded_colocated_elastic(self):
    # 2 of 3 slices live, 2 hosts/slice (16 chips): auto K must be 3 * 2 = 6, not 4.
    mesh = self._fake_mesh(self._pathways_devices([0, 2], hosts_per_slice=2, chips_per_host=4))
    manager = SimpleNamespace(total_slice_count=3, active_slice_indices=frozenset({0, 2}))
    cfg = self._train_iter_cfg(colocated_python_data_input=True, elastic_enabled=True, grain_elastic_num_shards=0)
    with (
        mock.patch.object(elastic_utils, "elastic_enabled", return_value=True),
        mock.patch.object(elastic_utils, "elastic_manager", manager),
        mock.patch.object(multihost_dataloading, "RemoteIteratorWrapper") as wrapper,
    ):
      grain_data_processing.make_grain_train_iterator(cfg, mesh, [0])
    loader = wrapper.call_args.args[0]
    self.assertEqual(loader._get_ds_fn.keywords["elastic_num_shards"], 6)  # pylint: disable=protected-access

  def test_make_grain_train_iterator_auto_wires_non_colocated_and_head_node(self):
    mesh = self._fake_mesh(self._pathways_devices([0, 1], hosts_per_slice=2, chips_per_host=4))
    manager = SimpleNamespace(total_slice_count=3, active_slice_indices=frozenset({0, 1}))
    for elastic_on, process_indices, expected_k in ((False, [0, 1, 2, 3], 4), (True, [0], 1)):
      cfg = self._train_iter_cfg(
          colocated_python_data_input=False, elastic_enabled=elastic_on, grain_elastic_num_shards=0
      )
      with (
          mock.patch.object(jax, "process_index", return_value=0),
          mock.patch.object(elastic_utils, "elastic_enabled", return_value=elastic_on),
          mock.patch.object(elastic_utils, "elastic_manager", manager if elastic_on else None),
          mock.patch.object(grain_data_processing, "get_datasets", return_value="ds") as get_ds,
          mock.patch.object(grain_data_processing, "_make_elastic_iterator", return_value="it"),
          mock.patch.object(multihost_dataloading, "MultiHostDataLoadIterator"),
      ):
        grain_data_processing.make_grain_train_iterator(cfg, mesh, process_indices)
      self.assertEqual(get_ds.call_args.kwargs["elastic_num_shards"], expected_k)

  def test_make_grain_train_iterator_keeps_unpacked_single_source_at_zero(self):
    mesh = self._fake_mesh(self._pathways_devices([0, 1], hosts_per_slice=2, chips_per_host=4))
    cfg = self._train_iter_cfg(
        packing=False,
        grain_train_files="/unused/data.array_record",
        grain_train_mixture_config_path="",
        grain_elastic_num_shards=0,
    )
    with (
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(grain_data_processing, "get_datasets", return_value="ds") as get_ds,
        mock.patch.object(grain_data_processing, "_make_elastic_iterator", return_value="it"),
        mock.patch.object(multihost_dataloading, "MultiHostDataLoadIterator"),
    ):
      grain_data_processing.make_grain_train_iterator(cfg, mesh, [0, 1])
    self.assertEqual(get_ds.call_args.kwargs["elastic_num_shards"], 0)


class GrainElasticColocatedWorkersTest(unittest.TestCase):
  """The colocated elastic path passes `grain_worker_count` to `ElasticIterator`, like the one-process-per-host path."""

  def test_colocated_elastic_iterator_gets_worker_options(self):
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        run_name="test_colocated_elastic_workers",
        base_output_directory=get_test_local_output_directory(),
        enable_checkpointing=False,
        enable_single_controller=True,
        colocated_python_data_input=True,
        per_device_batch_size=1.0,
        dataset_type="grain",
        grain_file_type="arrayrecord",
        grain_train_files="/unused/data.array_record",
        grain_use_elastic_iterator=True,
        grain_worker_count=3,
        grain_per_worker_buffer_size=2,
        packing=False,
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        max_target_length=16,
    )
    mesh = Mesh(mesh_utils.create_device_mesh((len(jax.devices()),)), ("data",))
    with mock.patch.object(multihost_dataloading, "RemoteIteratorWrapper") as wrapper:
      grain_data_processing.make_grain_train_iterator(config, mesh, [0])
    preprocessing_fn = wrapper.call_args.args[1]
    self.assertIs(
        preprocessing_fn.func, grain_data_processing._make_elastic_iterator  # pylint: disable=protected-access
    )
    self.assertEqual(preprocessing_fn.keywords["mp_opts"], grain.MultiprocessingOptions(3, 2))


if __name__ == "__main__":
  absltest.main()
