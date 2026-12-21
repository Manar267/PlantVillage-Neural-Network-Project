"""Neural-network architectures and the custom layers the saved models need.

Two layers inside the trained models are not Keras built-ins, so they have to
exist under the same class names before ``tf.keras.models.load_model`` can
rebuild the graphs:

* ``VGGPreprocess``       - Model B, ``models/model_b_seed42.keras``
* ``VGG16Preprocessing``  - Model C, ``models/model_c_224px_lr1e-05_seed42.keras``

Both sit between the input and the frozen or fine-tuned VGG16 base. ``src/data.py``
hands the model pixels in [0, 1]; the ImageNet VGG16 weights expect the 0-255
scale, RGB converted to BGR, with the per-channel mean subtracted. The layer does
that inside the graph, so training and inference cannot drift apart.

Both classes are registered under the package name ``plantvillage``, which is the
name the saved models were built with: the config inside a ``.keras`` file asks for
``plantvillage>VGGPreprocess``, and without that registration loading fails with
``Could not locate class 'VGGPreprocess'`` even when the class exists in this module.

The registration goes through ``_register_serializable`` rather than a decorator
written out twice: ``tf.keras.saving`` does not exist in every TensorFlow the
project runs on, and a missing attribute there used to raise at import time,
which took ``CUSTOM_OBJECTS`` down with it. The helper resolves whichever
registration function the installed Keras has and never raises.

``CUSTOM_OBJECTS`` is what ``src/evaluate.py`` and ``src/predict.py`` pass to
``load_model``, and it carries both the plain and the package-qualified name of
each class, so the lookup succeeds whether or not the registry was populated in
the process that loads the file.

The three ``build_*`` functions are placeholders: the architectures that were
actually trained are defined in ``notebooks/model_architect_B_C (1).ipynb`` and
``src/train_model_a.py`` (Model A). They are kept here so the module's public
names stay stable.
"""

import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import vgg16

try:  # Keras 3 ships as its own package; older TensorFlow only has tf.keras.
    import keras
except ImportError:  # pragma: no cover
    keras = None

# src/data.py feeds [0, 1]. VGG16's ImageNet preprocessing expects [0, 255].
INPUT_SCALE = 255.0

# The package the saved models were built with. The config inside a .keras file
# asks for "<package>><class>", so this name has to match exactly.
PACKAGE = "plantvillage"


def _saving_modules():
    """Every ``saving`` module this environment exposes, most specific first.

    ``tf.keras.saving`` only exists from TensorFlow 2.13 on, and the Colab image
    the models were built in does not always have it. Every lookup below is
    therefore optional, and none of them may raise while this module imports.
    """
    found = []
    for module in (keras, getattr(tf, "keras", None)):
        saving = getattr(module, "saving", None) if module is not None else None
        if saving is not None:
            found.append(saving)
    return found


def _register_serializable(cls):
    """Register a custom class under ``PACKAGE``, or return it untouched.

    Registration is what lets ``load_model`` rebuild the graph from the config
    stored in the file. It is best effort on purpose: if this Keras exposes no
    registration function, the class comes back undecorated instead of raising,
    because a module that fails to import is worse than a registry that is empty,
    and ``CUSTOM_OBJECTS`` below carries the same names for ``load_model``.
    """
    candidates = []
    for saving in _saving_modules():
        candidates.append(getattr(saving, "register_keras_serializable", None))
    utils = getattr(getattr(tf, "keras", None), "utils", None)
    candidates.append(getattr(utils, "register_keras_serializable", None))
    for register in candidates:
        if not callable(register):
            continue
        try:
            return register(package=PACKAGE)(cls)
        except Exception:
            return cls
    return cls


@_register_serializable
class VGGPreprocess(layers.Layer):
    """Scale to 0-255, then apply VGG16's ImageNet preprocessing, inside the graph.

    The layer carries no weights. It only has to reproduce the transform the
    model was trained with, which is why the scale is a plain attribute and not
    something learned.
    """

    def __init__(self, scale=INPUT_SCALE, **kwargs):
        # The saved configs carry "autocast", which older Keras 3 releases do not
        # accept. Drop it only when the installed Keras rejects it, so the layer
        # still rebuilds on a Colab image that ships a different Keras.
        try:
            super().__init__(**kwargs)
        except TypeError:
            kwargs.pop("autocast", None)
            super().__init__(**kwargs)
        self.scale = float(scale)

    def call(self, inputs):
        x = tf.cast(inputs, tf.float32) * self.scale
        return vgg16.preprocess_input(x)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        config = super().get_config()
        config["scale"] = self.scale
        return config


@_register_serializable
class VGG16Preprocessing(VGGPreprocess):
    """The same transform, under the class name Model C was saved with."""


CUSTOM_OBJECTS = {
    "VGGPreprocess": VGGPreprocess,
    "VGG16Preprocessing": VGG16Preprocessing,
    # The saved configs record the package-qualified name, and load_model checks
    # custom_objects before it consults the global registry. Offering both keys
    # means the lookup succeeds even in a process where the decorator above
    # never ran, which is the case whenever the module was already imported
    # before the file was edited.
    "plantvillage>VGGPreprocess": VGGPreprocess,
    "plantvillage>VGG16Preprocessing": VGG16Preprocessing,
}


def _fill_registry(getter):
    """Add every CUSTOM_OBJECTS name to one Keras registry, if it exists."""
    if not callable(getter):
        return
    try:
        registry = getter()
    except Exception:
        return
    if isinstance(registry, dict):
        for name, cls in CUSTOM_OBJECTS.items():
            registry.setdefault(name, cls)


def _register_custom_objects():
    """Also put every CUSTOM_OBJECTS name in the process-wide Keras registries."""
    for saving in _saving_modules():
        _fill_registry(getattr(saving, "get_custom_objects", None))
    utils = getattr(getattr(tf, "keras", None), "utils", None)
    _fill_registry(getattr(utils, "get_custom_objects", None))


_register_custom_objects()


def build_custom_cnn(*args, **kwargs):
    raise NotImplementedError(
        "Model A is built by src/train_model_a.py::build_model_a and saved as "
        "models/model_a_best.keras; this placeholder is kept for the module's "
        "public names."
    )


def build_frozen_vgg16(*args, **kwargs):
    raise NotImplementedError(
        "Model B was built in notebooks/model_architect_B_C (1).ipynb and is saved "
        "as models/model_b_seed42.keras."
    )


def build_finetuned_vgg16(*args, **kwargs):
    raise NotImplementedError(
        "Model C was built in notebooks/model_architect_B_C (1).ipynb and is saved "
        "as models/model_c_224px_lr1e-05_seed42.keras."
    )
