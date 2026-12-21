"""Custom preprocessing layers used by the saved VGG16 models."""

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="plantvillage")
class VGGPreprocess(tf.keras.layers.Layer):
    """Apply the VGG16 ImageNet preprocessing used in the training notebook."""

    def call(self, inputs):
        return tf.keras.applications.vgg16.preprocess_input(inputs)


@tf.keras.utils.register_keras_serializable(package="plantvillage")
class VGG16Preprocessing(VGGPreprocess):
    """Compatibility name used by the saved frozen VGG16 model."""


CUSTOM_OBJECTS = {
    "VGGPreprocess": VGGPreprocess,
    "plantvillage>VGGPreprocess": VGGPreprocess,
    "VGG16Preprocessing": VGG16Preprocessing,
    "plantvillage>VGG16Preprocessing": VGG16Preprocessing,
}
