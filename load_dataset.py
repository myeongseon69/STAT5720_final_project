# Copyright 2018 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Data loader for NNGP experiments.

Loading MNIST dataset with train/valid/test split as numpy array.

Usage:
mnist_data = load_dataset.load_mnist(num_train=50000, use_float64=True,
                                     mean_subtraction=True)
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import numpy as np
import tensorflow as tf

try:
  from tensorflow.examples.tutorials.mnist import input_data
except (ImportError, ModuleNotFoundError):
  input_data = None

try:
  from tensorflow.keras.datasets import cifar10, mnist
except ImportError:
  cifar10, mnist = None, None

try:
  flags = tf.app.flags
except AttributeError:
  flags = tf.compat.v1.flags

FLAGS = flags.FLAGS

try:
  flags.DEFINE_string('data_dir', '/tmp/nngp/data/',
                      'Directory for data.')
except Exception:
  pass


class _DataSet(object):
  """Simple container matching input_data.DataSet attributes."""
  def __init__(self, images, labels):
    self.images = images
    self.labels = labels
    self.num_examples = images.shape[0]


class _Datasets(object):
  """Simple container matching input_data.read_data_sets return value."""
  def __init__(self, train, validation, test):
    self.train = train
    self.validation = validation
    self.test = test


def _load_mnist_via_keras(scale=1):
  """Fallback loader for MNIST using tf.keras.datasets.mnist."""
  # from tensorflow.keras.datasets import mnist as keras_mnist
  # (x_train_full, y_train_full), (x_test, y_test) = keras_mnist.load_data()

  x_train_full = np.load(f"./data/mnist/mnist_x{scale}_train_x.npy")
  x_test = np.load(f"./data/mnist/mnist_x{scale}_test_x.npy")

  y_train_full = np.load(f"./data/mnist/mnist_train_y.npy")
  y_test = np.load(f"./data/mnist/mnist_test_y.npy")

  x_train_full = x_train_full.reshape(x_train_full.shape[0], -1).astype(np.float32) / 255.0
  x_test = x_test.reshape(x_test.shape[0], -1).astype(np.float32) / 255.0

  def _one_hot(y, num_classes=10):
    y = y.reshape(-1)
    out = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    out[np.arange(y.shape[0]), y] = 1.0
    return out

  y_train_full = _one_hot(y_train_full)
  y_test = _one_hot(y_test)

  train_idx = np.linspace(0, 9998, 5000).astype(int)
  validation_idx = np.linspace(1,9999, 5000).astype(int)
  
  train_images = x_train_full[train_idx]
  train_labels = y_train_full[train_idx]
  valid_images = x_train_full[validation_idx]
  valid_labels = y_train_full[validation_idx]

  return _Datasets(
      train=_DataSet(train_images, train_labels),
      validation=_DataSet(valid_images, valid_labels),
      test=_DataSet(x_test, y_test))


def load_mnist(num_train=10000,
               scale=1,
               use_float64=False,
               mean_subtraction=False,
               random_rotated_labels=False,
               random_roated_labels=None,
               **kwargs):
  """Loads MNIST as numpy array."""
  if random_roated_labels is not None:
    random_rotated_labels = random_roated_labels
  elif 'random_roated_labels' in kwargs:
    random_rotated_labels = kwargs['random_roated_labels']

  data_dir = getattr(FLAGS, 'data_dir', '/tmp/nngp/data/')

  datasets = None
  if input_data is not None:
    try:
      datasets = _load_mnist_via_keras(scale=scale)
    #   datasets = input_data.read_data_sets(
    #       data_dir, False, validation_size=5000, one_hot=True)
    except Exception as e:
      tf.logging.warning('input_data.read_data_sets failed (%s), falling back to tf.keras.datasets.mnist', e)
      datasets = None

  if datasets is None:
    datasets = _load_mnist_via_keras(scale=scale)

  mnist_data = _select_mnist_subset(
      datasets,
      scale,
      num_train,
      use_float64=use_float64,
      mean_subtraction=mean_subtraction,
      random_rotated_labels=random_rotated_labels)

  return mnist_data


def _select_mnist_subset(datasets,
                         scale=1,
                         num_train=100,
                         digits=list(range(10)),
                         seed=9999,
                         sort_by_class=False,
                         use_float64=False,
                         mean_subtraction=False,
                         random_rotated_labels=False,
                         random_roated_labels=None,
                         **kwargs):
  """Select subset of MNIST and apply preprocessing."""
  if random_roated_labels is not None:
    random_rotated_labels = random_roated_labels
  elif 'random_roated_labels' in kwargs:
    random_rotated_labels = kwargs['random_roated_labels']

  np.random.seed(seed)
  digits.sort()
  subset = copy.deepcopy(datasets)

  num_class = len(digits)
  num_per_class = num_train // num_class

  idx_list = np.array([], dtype=np.int64)

  ys = np.argmax(subset.train.labels, axis=1)  # undo one-hot

  for digit in digits:
    digit_indices = np.where(ys == digit)[0]
    if datasets.train.num_examples == num_train:
      idx_list = np.concatenate((idx_list, digit_indices))
    else:
      idx_list = np.concatenate((idx_list, digit_indices[:num_per_class]))
  if not sort_by_class:
    np.random.shuffle(idx_list)

  data_precision = np.float64 if use_float64 else np.float32

  train_image = subset.train.images[idx_list][:num_train].astype(data_precision)
  train_label = subset.train.labels[idx_list][:num_train].astype(data_precision)
  valid_image = subset.validation.images.astype(data_precision)
  valid_label = subset.validation.labels.astype(data_precision)
  test_image = subset.test.images.astype(data_precision)
  test_label = subset.test.labels.astype(data_precision)

  if sort_by_class:
    train_idx = np.argsort(np.argmax(train_label, axis=1))
    train_image = train_image[train_idx]
    train_label = train_label[train_idx]

  if mean_subtraction:
    train_image_mean = np.mean(train_image)
    train_label_mean = np.mean(train_label)
    train_image -= train_image_mean
    train_label -= train_label_mean
    valid_image -= train_image_mean
    valid_label -= train_label_mean
    test_image -= train_image_mean
    test_label -= train_label_mean

  if random_rotated_labels:
    r, _ = np.linalg.qr(np.random.rand(10, 10))
    train_label = np.dot(train_label, r).astype(data_precision)
    valid_label = np.dot(valid_label, r).astype(data_precision)
    test_label = np.dot(test_label, r).astype(data_precision)

  return (train_image, train_label,
          valid_image, valid_label,
          test_image, test_label)


""" *********** Beginning of modification *************"""
def load_cifar10(num_train, 
                 scale,
                 use_float64=True,
                 mean_subtraction=True,
                 num_valid=5000,
                 **kwargs):
  """Loads CIFAR-10 as flattened, one-hot numpy arrays.

  Not part of the original repo's load_dataset.py (which only implements
  MNIST) -- added here so this file is a self-contained drop-in and doesn't
  require editing load_dataset.py. Mirrors load_dataset.load_mnist's
  signature and output shapes: [N, 3072] float inputs, [N, 10] one-hot
  labels, with train/valid/test splits.
  """
  # from tensorflow.keras.datasets import cifar10 as keras_cifar10

  # (x_train_full, y_train_full), (x_test, y_test) = keras_cifar10.load_data()

  x_full = np.load(f"./data/cifar10/cifar10_x{scale}.npy")
  y_full = np.load(f"./data/cifar10/cifar_labels_factorized.npy")

  # # print(y_full[:10])

  train_size = 10000
  x_train_full = x_full[:train_size]
  y_train_full = y_full[:train_size]
  x_test = x_full[train_size:]
  y_test = y_full[train_size:]

  data_precision = np.float64 if use_float64 else np.float32

  def _flatten(x):
    return x.reshape(x.shape[0], -1).astype(data_precision) / 255.0

  def _one_hot(y, num_classes=10):
    y = y.reshape(-1)
    out = np.zeros((y.shape[0], num_classes), dtype=data_precision)
    out[np.arange(y.shape[0]), y] = 1.0
    return out



  x_train_full = _flatten(x_train_full)
  x_test = _flatten(x_test)
  y_train_full = _one_hot(y_train_full)
  y_test = _one_hot(y_test)

  # 1. Flatten the 3D array to 2D
  # This keeps the first dimension and collapses the others into one long row
  # array_2d = array_3d.reshape(array_3d.shape[0], -1)

  # 2. Save to CSV or TXT
  # np.savetxt("array_data.csv", array_2d, delimiter=",")

  # 3. Load it back as 2D
  # loaded_2d = np.loadtxt("array_data.csv", delimiter=",")






  if num_train + num_valid > x_train_full.shape[0]:
    raise ValueError(
        'num_train (%d) + validation holdout (%d) exceeds the CIFAR-10 '
        'training set size (%d).' % (
            num_train, num_valid, x_train_full.shape[0]))

  train_image = x_train_full[:num_train]
  train_label = y_train_full[:num_train]
  valid_image = x_train_full[-num_valid:] if num_valid > 0 else x_train_full[:0]
  valid_label = y_train_full[-num_valid:] if num_valid > 0 else y_train_full[:0]

  if mean_subtraction:
    mean = train_image.mean(axis=0)
    train_image = train_image - mean
    valid_image = valid_image - mean
    x_test = x_test - mean

  return train_image, train_label, valid_image, valid_label, x_test, y_test


def load_cancer(num_train, scale, mean_subtraction=True, num_valid=5000):
  """Loads CIFAR-10 as flattened, one-hot numpy arrays.

  Not part of the original repo's load_dataset.py (which only implements
  MNIST) -- added here so this file is a self-contained drop-in and doesn't
  require editing load_dataset.py. Mirrors load_dataset.load_mnist's
  signature and output shapes: [N, 3072] float inputs, [N, 10] one-hot
  labels, with train/valid/test splits. """
  # Bundled with TF 1.15's Keras; downloads to ~/.keras/datasets on first
  # use, same as load_mnist downloading via input_data.read_data_sets.
  # from tensorflow.keras.datasets import cifar10  # pylint: disable=g-import-not-at-top
  # scale = int(scale)
  x_full = np.load(f"./data/cancer/cancer_x{scale}.npy")
  y_full = np.load(f"./data/cancer/cancer_labels.npy")

  # print(y_full[:10])

  train_size = 10000
  x_train_full = x_full[:train_size]
  y_train_full = y_full[:train_size]
  x_test = x_full[train_size:]
  y_test = y_full[train_size:]

  # print('x_train:', x_train_full[0], 'y train:', y_train_full[:10])
  def _flatten(x):
    return x.reshape(x.shape[0], -1).astype(np.float64) / 255.0

  def _one_hot(y, num_classes=10):
    y = y.reshape(-1)
    out = np.zeros((y.shape[0], num_classes), dtype=np.float64)
    out[np.arange(y.shape[0]), y] = 1.0
    return out

  x_train_full = _flatten(x_train_full)
  x_test = _flatten(x_test)
  y_train_full = _one_hot(y_train_full)
  y_test = _one_hot(y_test)

  if num_train + num_valid > x_train_full.shape[0]:
    raise ValueError(
        'num_train (%d) + validation holdout (%d) exceeds the CIFAR-10 '
        'training set size (%d).' % (
            num_train, num_valid, x_train_full.shape[0]))

  train_image = x_train_full[:num_train]
  train_label = y_train_full[:num_train]
  valid_image = x_train_full[-num_valid:]
  valid_label = y_train_full[-num_valid:]

  if mean_subtraction:
    mean = train_image.mean(axis=0)
    train_image = train_image - mean
    valid_image = valid_image - mean
    x_test = x_test - mean

  return train_image, train_label, valid_image, valid_label, x_test, y_test
""" ********* End of modification ************* """
