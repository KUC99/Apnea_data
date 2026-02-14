import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet121   # ★ 여기만 변경
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    TensorBoard,
    LearningRateScheduler,
)
from tqdm.keras import TqdmCallback
from tensorflow.keras import mixed_precision
import gc

# ===========================================================
# 0. GPU 세팅 + mixed precision
# ===========================================================
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU memory growth enabled")

policy = mixed_precision.Policy("mixed_float16")
mixed_precision.set_global_policy(policy)
print("Mixed precision policy:", mixed_precision.global_policy())

# ===========================================================
# 1. 경로 / 상수 정의
# ===========================================================
base_dir = r"/tf/본프로젝트/balanced_data"

full_npz_path = os.path.join(base_dir, "balanced_10000.npz")

NUM_CLASSES = 5
MEL_BINS = 128
TIME_STEPS = 626

TRAIN_RATIO = 0.7
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

SEED = 42
np.random.seed(SEED)

# ===========================================================
# 2. 전체 npz 로딩 + 클래스 분포 확인
# ===========================================================
print("\n====== 전체 NPZ 로딩 ======")
data = np.load(full_npz_path)
X_all = data["X"]          # (N, 128, 626)
y_all = data["y"].astype("int32")

print("X_all:", X_all.shape, X_all.dtype)
print("y_all:", y_all.shape, y_all.dtype)

print("\n====== 전체 데이터 클래스 분포 ======")
classes, counts = np.unique(y_all, return_counts=True)
for c, cnt in zip(classes, counts):
    print(f"클래스 {c}: {cnt}개")

# ===========================================================
# 3. Stratified 0.7 / 0.15 / 0.15 Split
# ===========================================================
print("\n====== 클래스별 stratified split (0.7 / 0.15 / 0.15) ======")

train_idx_list = []
val_idx_list = []
test_idx_list = []

for c in classes:
    c_indices = np.where(y_all == c)[0]
    np.random.shuffle(c_indices)
    n_c = len(c_indices)

    n_train_c = int(n_c * TRAIN_RATIO)
    n_val_c   = int(n_c * VAL_RATIO)
    n_test_c  = n_c - n_train_c - n_val_c

    c_train_idx = c_indices[:n_train_c]
    c_val_idx   = c_indices[n_train_c:n_train_c + n_val_c]
    c_test_idx  = c_indices[n_train_c + n_val_c:]

    train_idx_list.append(c_train_idx)
    val_idx_list.append(c_val_idx)
    test_idx_list.append(c_test_idx)

    print(
        f"클래스 {c}: total={n_c}, "
        f"train={len(c_train_idx)}, val={len(c_val_idx)}, test={len(c_test_idx)}"
    )

train_indices = np.concatenate(train_idx_list)
val_indices   = np.concatenate(val_idx_list)
test_indices  = np.concatenate(test_idx_list)

np.random.shuffle(train_indices)
np.random.shuffle(val_indices)
np.random.shuffle(test_indices)

X_train = X_all[train_indices]
y_train = y_all[train_indices]

X_val   = X_all[val_indices]
y_val   = y_all[val_indices]

X_test  = X_all[test_indices]
y_test  = y_all[test_indices]

print("\n====== Split 결과 Shape ======")
print("X_train:", X_train.shape, "y_train:", y_train.shape)
print("X_val  :", X_val.shape,   "y_val  :", y_val.shape)
print("X_test :", X_test.shape,  "y_test :", y_test.shape)

print("\n====== Split 후 클래스 분포 ======")
for name, yy in [("train", y_train), ("val", y_val), ("test", y_test)]:
    cls, cnt = np.unique(yy, return_counts=True)
    print(f"\n[{name}]")
    for c, k in zip(cls, cnt):
        print(f"  클래스 {c}: {k}개")

del X_all, y_all
gc.collect()

# ===========================================================
# 4. train mean/std 계산 (chunk)
# ===========================================================
def compute_mean_std_from_array(X, chunk_size=1_000_000):
    total_sum = 0.0
    total_sq_sum = 0.0
    total_count = 0

    vals = X.ravel()
    n = vals.size

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = vals[start:end].astype("float32")
        total_sum += float(chunk.sum())
        total_sq_sum += float((chunk * chunk).sum())
        total_count += chunk.size

    mean = total_sum / total_count
    var  = (total_sq_sum / total_count) - mean**2
    std  = float(np.sqrt(var))
    return float(mean), std

print("\n====== train_mean/std 계산 중... ======")
train_mean, train_std = compute_mean_std_from_array(X_train)
print("train_mean:", train_mean)
print("train_std :", train_std)

# ===========================================================
# 5. 정규화 + float16 변환 (3D, chunk in-place)
# ===========================================================
def normalize_in_chunks_3d(X, mean, std, chunk_size=500):
    N = X.shape[0]
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        chunk = X[start:end].astype("float32")
        chunk = (chunk - mean) / std
        X[start:end] = chunk.astype("float16")
        print(f"정규화 진행: {end}/{N}", end="\r")
    print()
    return X

print("\n====== 정규화 + float16 변환 (train) ======")
X_train = normalize_in_chunks_3d(X_train, train_mean, train_std, chunk_size=500)

print("====== 정규화 + float16 변환 (val) ======")
X_val   = normalize_in_chunks_3d(X_val,   train_mean, train_std, chunk_size=500)

print("====== 정규화 + float16 변환 (test) ======")
X_test  = normalize_in_chunks_3d(X_test,  train_mean, train_std, chunk_size=500)

# ===========================================================
# 6. (옵션) train 샘플 수 줄이기 – GPU 메모리 절약
# ===========================================================
MAX_TRAIN = 10000

if X_train.shape[0] > MAX_TRAIN:
    np.random.seed(SEED)
    idx = np.random.choice(X_train.shape[0], MAX_TRAIN, replace=False)
    X_train = X_train[idx]
    y_train = y_train[idx]
    print(f"\n[주의] train 샘플을 {MAX_TRAIN}개로 축소함.")

print("\n축소 후 X_train:", X_train.shape, X_train.dtype)

# ===========================================================
# 7. 채널 차원 추가 (N, 128, 626, 1)
# ===========================================================
X_train = X_train[..., np.newaxis]
X_val   = X_val[..., np.newaxis]
X_test  = X_test[..., np.newaxis]

y_train = y_train.astype("int32")
y_val   = y_val.astype("int32")
y_test  = y_test.astype("int32")

print("\n채널 추가 후 X_train:", X_train.shape, X_train.dtype)
print("채널 추가 후 X_val  :", X_val.shape,   X_val.dtype)
print("채널 추가 후 X_test :", X_test.shape,  X_test.dtype)

# ===========================================================
# 8. 패딩 + 리사이즈: (128, 626, 1) -> (224, 224, 1)
# ===========================================================
TARGET_H = 224
TARGET_W = 224

def pad_and_resize_to_224(X, batch_size=256):
    N, H, W, C = X.shape
    assert H == 128, f"Expected height 128, got {H}"
    out = np.empty((N, TARGET_H, TARGET_W, C), dtype="float16")

    top = (TARGET_H - H) // 2
    bottom = TARGET_H - H - top

    print(f"\n패딩 설정: top={top}, bottom={bottom}, 원래 H={H}, TARGET_H={TARGET_H}")
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        chunk = X[start:end].astype("float32")

        paddings = tf.constant([
            [0, 0],
            [top, bottom],
            [0, 0],
            [0, 0],
        ])
        chunk_tf = tf.pad(chunk, paddings, mode="CONSTANT", constant_values=0.0)

        chunk_resized = tf.image.resize(
            chunk_tf,
            size=(TARGET_H, TARGET_W),
            method="bilinear"
        )

        out[start:end] = chunk_resized.numpy().astype("float16")
        print(f"리사이즈 진행: {end}/{N}", end="\r")
    print()
    return out

print("\n====== (128, 626) -> (224, 224) 패딩+리사이즈 (train) ======")
X_train = pad_and_resize_to_224(X_train, batch_size=256)

print("====== (128, 626) -> (224, 224) 패딩+리사이즈 (val) ======")
X_val   = pad_and_resize_to_224(X_val,   batch_size=256)

print("====== (128, 626) -> (224, 224) 패딩+리사이즈 (test) ======")
X_test  = pad_and_resize_to_224(X_test,  batch_size=256)

print("\n리사이즈 후 X_train:", X_train.shape, X_train.dtype)
print("리사이즈 후 X_val  :", X_val.shape,   X_val.dtype)
print("리사이즈 후 X_test :", X_test.shape,  X_test.dtype)

# ===========================================================
# 9. DenseNet 모델 정의 (입력: 224x224x1)
# ===========================================================
def create_densenet_model(num_classes):
    input_shape = (TARGET_H, TARGET_W, 1)
    print("Input shape:", input_shape)

    inputs = layers.Input(shape=input_shape, dtype="float16", name="mel_input")

    # 1채널 -> 3채널
    x = layers.Conv2D(
        filters=3,
        kernel_size=(1, 1),
        padding="same",
        activation=None,
        name="expand_to_3ch",
    )(inputs)

    # ImageNet weight 사용 안 함
    base_model = DenseNet121(
        include_top=False,
        weights=None,
        input_tensor=x
    )

    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="gap", dtype="float16")(x)
    x = layers.Dense(256, activation="relu", name="fc1", dtype="float16")(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="predictions",
        dtype="float32",
    )(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="DenseNet121_mel_224")
    return model

print("\n====== DenseNet 모델 생성 ======")
densenet_model = create_densenet_model(NUM_CLASSES)

def compile_model(model):
    model.compile(
        optimizer=Adam(),                      # 필요하면 lr=1e-4 같은 걸로 조정
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

compile_model(densenet_model)
densenet_model.summary()

# ===========================================================
# 10. 콜백 설정
# ===========================================================
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

checkpoint_densenet = ModelCheckpoint(
    "/tf/본프로젝트/densenet_best_from_single_npz_224x224.keras",
    monitor="val_loss",
    save_best_only=True,
    save_weights_only=False,
    verbose=1
)

tensorboard_densenet = TensorBoard(
    log_dir="/tf/본프로젝트/logs/densenet_from_single_npz_224x224",
    histogram_freq=0
)

tqdm_densenet = TqdmCallback()

def lr_schedule(epoch, lr):
    if epoch < 30:
        return lr
    elif epoch < 60:
        return lr * 0.1
    else:
        return lr * 0.01

lr_scheduler_densenet = LearningRateScheduler(lr_schedule)

# ===========================================================
# 11. 학습
# ===========================================================
print("\n====== DenseNet 학습 시작 ======")

batch_size = 2  # 메모리 보고 조절

history_densenet = densenet_model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=batch_size,
    validation_data=(X_val, y_val),
    callbacks=[
        # early_stopping,   # 원하면 주석 해제
        checkpoint_densenet,
        tensorboard_densenet,
        tqdm_densenet,
        lr_scheduler_densenet
    ],
    verbose=1
)

del X_train, y_train
gc.collect()

# ===========================================================
# 12. Test 평가
# ===========================================================
print("\n====== Test 평가 ======")
densenet_score = densenet_model.evaluate(X_test, y_test, verbose=1)
print("DenseNet Test Loss:", densenet_score[0])
print("DenseNet Test Accuracy:", densenet_score[1])
