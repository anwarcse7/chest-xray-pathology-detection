import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet121


NUM_CLASSES = 14
PATHOLOGIES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Consolidation", "Edema", "Emphysema", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "COVID-19",
    "Tuberculosis", "Fibrosis",
]


def build_chexnet(input_shape=(224, 224, 3), num_classes: int = NUM_CLASSES) -> Model:
    base = DenseNet121(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        pooling="avg",
    )
    # Fine-tune top DenseBlock
    for layer in base.layers[:-50]:
        layer.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="sigmoid", name="pathology_head")(x)
    return Model(inputs, outputs, name="CheXNet")


def weighted_binary_crossentropy(class_weights):
    def loss(y_true, y_pred):
        weights = tf.constant(class_weights, dtype=tf.float32)
        bce = tf.keras.backend.binary_crossentropy(y_true, y_pred)
        weighted = bce * (y_true * weights + (1 - y_true))
        return tf.reduce_mean(weighted)
    return loss


def get_class_activation_map(model, image_tensor, class_idx: int):
    cam_model = Model(
        inputs=model.input,
        outputs=[model.get_layer("conv5_block16_concat").output,
                 model.output],
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = cam_model(image_tensor)
        class_score = predictions[:, class_idx]

    grads = tape.gradient(class_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    cam = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    cam = tf.maximum(cam, 0) / (tf.math.reduce_max(cam) + 1e-8)
    return cam.numpy()
