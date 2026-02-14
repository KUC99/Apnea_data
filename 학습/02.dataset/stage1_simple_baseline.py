import os
import pickle
import datetime
import numpy as np

from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

# =====================
# 기본 설정
# =====================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_PATH = r"C:\Users\samsung\OneDrive\Desktop\Apnea\utils\dataset_balanced_balanced_5class.pkl"

# NUM_CLASSES = 5
NUM_CLASSES = 4

BATCH_SIZE = 64
EPOCHS = 300
BASE_LR = 1e-3
LOG_DIR_BASE = "./logs_4class_stage1_baseline"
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

    # (N, 1024) → (N, 1, 1024) 시간축 추가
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


# def build_model(input_shape, num_classes):
#     """
#     1단계: Simple Baseline
#     YAMNet_emb(seq) -> GlobalAveragePooling1D -> Dense(512) -> Dense(5)
#     """
#     inp = layers.Input(shape=input_shape, name="input_yamnet")  # (T, D)

#     x = layers.GlobalAveragePooling1D(name="gap")(inp)
#     x = layers.Dense(512, activation="relu", name="dense_512")(x)
#     out = layers.Dense(num_classes, activation="softmax", name="output")(x)

#     model = models.Model(inp, out, name="Stage1_SimpleBaseline")
#     return model

# def build_model(input_shape, num_classes, num_transformer_blocks=4):
#     """
#     YAMNet_emb(seq) -> (proj) -> [Transformer block x N] -> GAP -> Dense
#     num_transformer_blocks: Transformer 블록 반복 횟수
#     """
#     inp = layers.Input(shape=input_shape, name="input_yamnet")  # (T, D)
#     d_model = input_shape[-1]

#     # 차원 정렬용 projection (이미 d_model이면 그냥 통과해도 됨)
#     x = layers.Dense(d_model, activation="relu", name="proj_dense")(inp)

#     for i in range(num_transformer_blocks):
#         # --- Multi-Head Self-Attention ---
#         attn = layers.MultiHeadAttention(
#             num_heads=4,
#             key_dim=d_model // 4,
#             name=f"mha_block_{i}"
#         )
#         attn_out = attn(x, x)  # self-attention
#         x = layers.Add(name=f"attn_add_{i}")([x, attn_out])
#         x = layers.LayerNormalization(name=f"attn_ln_{i}")(x)

#         # --- Position-wise Feed-Forward ---
#         ffn = layers.Dense(d_model * 4, activation="relu", name=f"ffn_dense1_{i}")(x)
#         ffn = layers.Dense(d_model, activation=None, name=f"ffn_dense2_{i}")(ffn)
#         x = layers.Add(name=f"ffn_add_{i}")([x, ffn])
#         x = layers.LayerNormalization(name=f"ffn_ln_{i}")(x)

#     x = layers.GlobalAveragePooling1D(name="gap")(x)
#     x = layers.Dropout(0.3, name="drop")(x)
#     out = layers.Dense(num_classes, activation="softmax", name="output")(x)

#     model = models.Model(inp, out, name="Stage1_Attention")
#     return model

def build_model(input_shape, num_classes, num_transformer_blocks=1):
    inp = layers.Input(shape=input_shape, name="input_yamnet")
    d_model = input_shape[-1]

    x = layers.Dense(d_model, activation="relu", name="proj_dense")(inp)

    for i in range(num_transformer_blocks):
        attn = layers.MultiHeadAttention(
            num_heads=2,
            key_dim=d_model // 2,
            name=f"mha_block_{i}",
        )
        attn_out = attn(x, x)
        x = layers.Add(name=f"attn_add_{i}")([x, attn_out])
        x = layers.LayerNormalization(name=f"attn_ln_{i}")(x)

        ffn = layers.Dense(d_model * 2, activation="relu", name=f"ffn_dense1_{i}")(x)
        ffn = layers.Dense(d_model, activation=None, name=f"ffn_dense2_{i}")(ffn)
        x = layers.Add(name=f"ffn_add_{i}")([x, ffn])
        x = layers.LayerNormalization(name=f"ffn_ln_{i}")(x)

    x = layers.GlobalAveragePooling1D(name="gap")(x)
    x = layers.Dropout(0.3, name="drop")(x)
    out = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = models.Model(inp, out, name="Stage1_Attention_shallow")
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
            mode="min",
            min_lr=1e-10,
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            ckpt_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1),
    ]
    return cbs


def main():
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_dataset(DATA_PATH)

    class_weights = get_class_weights(y_train, NUM_CLASSES)

    # model = build_model(input_shape=X_train.shape[1:], num_classes=NUM_CLASSES, num_transformer_blocks=4)
    model = build_model(input_shape=X_train.shape[1:], num_classes=NUM_CLASSES)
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

    print("\n[Stage1] 최종 Test 평가")
    loss, acc = model.evaluate(X_test, y_test, batch_size=BATCH_SIZE, verbose=0)
    print(f"Test Loss: {loss:.4f}  |  Test Acc: {acc:.4f}")


if __name__ == "__main__":
    main()
