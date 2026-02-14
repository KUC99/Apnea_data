import os
import pickle
import datetime
import numpy as np

from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_PATH = r"C:\Users\samsung\OneDrive\Desktop\Apnea\utils\dataset_balanced_balanced_5class.pkl"

# NUM_CLASSES = 5
NUM_CLASSES = 4

BATCH_SIZE = 64
EPOCHS = 100
BASE_LR = 1e-3
LOG_DIR_BASE = "./logs_4class_stage3_conv1d_residual"
os.makedirs(LOG_DIR_BASE, exist_ok=True)


def load_dataset(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    X_train, y_train = data["train"]
    X_val,   y_val   = data["val"]
    X_test,  y_test  = data["test"]

    X_train = X_train.astype("float32")
    X_val   = X_val.astype("float32")
    X_test  = X_test.astype("float32")

    y_train = y_train.astype("int32")
    y_val   = y_val.astype("int32")
    y_test  = y_test.astype("int32")

    # ★ 여기서 클래스 4 제거 (train/val/test 모두)
    mask_train = (y_train != 4)
    mask_val   = (y_val   != 4)
    mask_test  = (y_test  != 4)

    X_train, y_train = X_train[mask_train], y_train[mask_train]
    X_val,   y_val   = X_val[mask_val],   y_val[mask_val]
    X_test,  y_test  = X_test[mask_test], y_test[mask_test]

    X_train = X_train[:, None, :]
    X_val   = X_val[:,   None, :]
    X_test  = X_test[:,  None, :]

    print("After removing class 4:")
    print("X_train:", X_train.shape, "y_train:", y_train.shape, "labels:", np.unique(y_train))
    print("X_val  :", X_val.shape,   "y_val  :", y_val.shape,   "labels:", np.unique(y_val))
    print("X_test :", X_test.shape,  "y_test :", y_test.shape,  "labels:", np.unique(y_test))

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def get_class_weights(y_train, num_classes):
    classes = np.arange(num_classes)
    cw = compute_class_weight("balanced", classes=classes, y=y_train)
    cw = {int(c): float(w) for c, w in zip(classes, cw)}
    print("class weights:", cw)
    return cw


def res_block_1d(x, filters, kernel_size=3, dropout_rate=0.2, name_prefix="res1d"):
    shortcut = x

    x = layers.Conv1D(filters, kernel_size, padding="same",
                      activation="relu", name=f"{name_prefix}_conv1")(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn1")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name=f"{name_prefix}_drop1")(x)

    x = layers.Conv1D(filters, kernel_size, padding="same",
                      activation=None, name=f"{name_prefix}_conv2")(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn2")(x)

    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, padding="same",
                                 activation=None, name=f"{name_prefix}_proj")(shortcut)

    x = layers.Add(name=f"{name_prefix}_add")([x, shortcut])
    x = layers.Activation("relu", name=f"{name_prefix}_relu")(x)
    return x


# def build_model(input_shape, num_classes):
#     """
#     3단계: Conv1D + Residual
#     """
#     inp = layers.Input(shape=input_shape, name="input_yamnet")  # (T, D)

#     x = layers.Conv1D(128, kernel_size=3, padding="same",
#                       activation="relu", name="conv1")(inp)
#     x = layers.BatchNormalization(name="conv1_bn")(x)

#     x = res_block_1d(x, filters=128, kernel_size=3, dropout_rate=0.2, name_prefix="res1")
#     x = res_block_1d(x, filters=128, kernel_size=3, dropout_rate=0.2, name_prefix="res2")

#     x = layers.GlobalAveragePooling1D(name="gap")(x)
#     x = layers.Dense(256, activation="relu", name="dense_256")(x)
#     x = layers.Dropout(0.3, name="drop_dense")(x)
#     out = layers.Dense(num_classes, activation="softmax", name="output")(x)

#     model = models.Model(inp, out, name="Stage3_Conv1D_Residual")
#     return model

def build_model(input_shape, num_classes, num_transformer_blocks=4):
    """
    3단계: Conv1D + Residual
    Conv1D 이후에 res_block_1d를 num_transformer_blocks번 반복하는 구조
    num_transformer_blocks: res_block_1d 반복 횟수 (예: 2, 4, 18, 50 ...)
    """
    inp = layers.Input(shape=input_shape, name="input_yamnet")  # (T, D)

    # 첫 Conv1D + BN
    x = layers.Conv1D(
        128,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="conv1"
    )(inp)
    x = layers.BatchNormalization(name="conv1_bn")(x)

    # Residual 1D 블록 반복
    for i in range(num_transformer_blocks):
        x = res_block_1d(
            x,
            filters=128,
            kernel_size=3,
            dropout_rate=0.2,
            name_prefix=f"res{i+1}"
        )

    x = layers.GlobalAveragePooling1D(name="gap")(x)
    x = layers.Dense(256, activation="relu", name="dense_256")(x)
    x = layers.Dropout(0.3, name="drop_dense")(x)
    out = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = models.Model(inp, out, name="Stage3_Conv1D_Residual")
    return model


def make_callbacks(model_name):
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join(LOG_DIR_BASE, f"{model_name}_{ts}")
    os.makedirs(log_dir, exist_ok=True)
    ckpt_path = os.path.join(log_dir, "best_model.keras")

    cbs = [
        # callbacks.EarlyStopping(
        #     monitor="val_loss",
        #     patience=7,
        #     restore_best_weights=True,
        #     verbose=1,
        # ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            ckpt_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1),
    ]
    return cbs


def main():
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_dataset(DATA_PATH)

    class_weights = get_class_weights(y_train, NUM_CLASSES)

    model = build_model(input_shape=X_train.shape[1:], num_classes=NUM_CLASSES, num_transformer_blocks=4)
    model.summary()

    cbs = make_callbacks(model.name)

    model.compile(
        optimizer=optimizers.Adam(learning_rate=BASE_LR),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=cbs,
        verbose=1,
    )

    print("\n[Stage3] 최종 Test 평가")
    loss, acc = model.evaluate(X_test, y_test, batch_size=BATCH_SIZE, verbose=0)
    print(f"Test Loss: {loss:.4f}  |  Test Acc: {acc:.4f}")


if __name__ == "__main__":
    main()
