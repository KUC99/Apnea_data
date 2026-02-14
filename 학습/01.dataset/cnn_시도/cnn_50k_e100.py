import os,zipfile
import math
import shutil
import datetime
import numpy as np
import tensorflow as tf
from tqdm.keras import TqdmCallback
from tensorflow.keras import layers, models

# ===========================================================
# 0. 저장된 npz 파일 불러오기
# ===========================================================
# 너가 npz 저장할 때 썼던 폴더/파일명에 맞춰서 수정
base_dir = r"/tf/본프로젝트/balanced_data"

train_path = os.path.join(base_dir, "train_balanced_50000.npz")
val_path   = os.path.join(base_dir, "val_balanced_50000.npz")
test_path  = os.path.join(base_dir, "test_balanced_50000.npz")

train_data = np.load(train_path)
val_data   = np.load(val_path)
test_data  = np.load(test_path)

X_train = train_data["X"]
y_train = train_data["y"]

X_val   = val_data["X"]
y_val   = val_data["y"]

X_test  = test_data["X"]
y_test  = test_data["y"]

print("X_train:", X_train.shape, X_train.dtype)
print("y_train:", y_train.shape)
print("X_val:",   X_val.shape,   X_val.dtype)
print("y_val:",   y_val.shape)
print("X_test:",  X_test.shape,  X_test.dtype)
print("y_test:",  y_test.shape)


# 필요하면 메모리 절약용 캐스팅 (이미 float16이면 생략)
# X_train = X_train.astype("float16")
# X_val   = X_val.astype("float16")
# X_test  = X_test.astype("float16")


# ===========================================================
# 1. 통계 / 제너레이터 / 모델 설정
# ===========================================================
NUM_CLASSES = 5
MEL_BINS = 128
TIME_STEPS = 626

def compute_mean_std_from_array(X, chunk_size=1_000_000):
    """
    X: (N, 128, 626)
    메모리 터지는 거 막으려고 1D로 펴서 chunk 단위로 mean/std 계산
    """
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

# --- train 기준 mean/std ---
train_mean, train_std = compute_mean_std_from_array(X_train)
print("\ntrain_mean:", train_mean)
print("train_std :", train_std)

# np.savez("mel_norm_stats_train_only.npz", mean=train_mean, std=train_std)  # 필요하면 저장


def mel_cnn_generator(X, y, mean, std, batch_size=64, shuffle=True):
    """
    X: (N, 128, 626)
    y: (N,)  정수 라벨
    """
    eps = 1e-8
    N = X.shape[0]
    indices = np.arange(N)

    while True:
        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            b_idx = indices[start:end]

            X_batch = X[b_idx].astype("float32")  # (B, 128, 626)
            X_batch = (X_batch - mean) / (std + eps)
            X_batch = X_batch[..., np.newaxis]    # (B, 128, 626, 1)

            y_batch = y[b_idx].astype("int32")
            y_batch = tf.keras.utils.to_categorical(y_batch, NUM_CLASSES)

            yield X_batch, y_batch

# ===========================================================
# 2. 로그 디렉토리 정리 (이전 충돌 방지)
# ===========================================================
targets = ["log", "log/cnn_ffnn", "log/cnn_ffnn_50000"]
for p in targets:
    print(
        p,
        "exists:", os.path.exists(p),
        "isfile:", os.path.isfile(p),
        "isdir:", os.path.isdir(p),
    )

target = "/tf/본프로젝트/log/cnn_ffnn_50000"
if os.path.exists(target):
    if os.path.isfile(target):
        os.remove(target)
        print("파일 삭제:", target)
    elif os.path.isdir(target):
        shutil.rmtree(target)
        print("폴더 삭제:", target)

target = "log"
if os.path.exists(target) and os.path.isfile(target):
    os.remove(target)
    print("파일 삭제:", target)

for p in ["log", "log/cnn_ffnn_50000"]:
    print(
        p,
        "exists:", os.path.exists(p),
        "isfile:", os.path.isfile(p),
        "isdir:", os.path.isdir(p),
    )


# ===========================================================
# 3. 콜백 / 모델 정의
# ===========================================================
# TensorBoard 콜백
log_base = "/tf/본프로젝트/log/cnn_ffnn_50000"
os.makedirs(log_base, exist_ok=True)

log_dir = os.path.join(
    log_base,
    datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
)

if os.path.exists(log_dir) and not os.path.isdir(log_dir):
    raise FileExistsError(f"경로가 파일로 존재합니다. 삭제하거나 이름을 변경하세요: {log_dir}")
elif not os.path.exists(log_dir):
    os.makedirs(log_dir, exist_ok=True)

tensorboard_cb = tf.keras.callbacks.TensorBoard(
    log_dir=log_dir,
    histogram_freq=1,
    write_graph=True,
    write_images=False,
)

print("새 TensorBoard log_dir =", tensorboard_cb.log_dir)

# tqdm 진행바 콜백
tqdm_cb = TqdmCallback(verbose=1)

# Learning Rate 스케줄러
lr_scheduler_cb = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1,
)

def build_cnn_ffnn(input_shape=(MEL_BINS, TIME_STEPS, 1), num_classes=NUM_CLASSES):
    model = models.Sequential([
        layers.Conv2D(32, (3, 5), activation="relu", padding="same",
                      input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 5), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 5), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# ===========================================================
# 4. 제너레이터 / 학습 / 평가
# ===========================================================
def count_samples_array(X):
    return X.shape[0]

n_train = count_samples_array(X_train)
n_val   = count_samples_array(X_val)
n_test  = count_samples_array(X_test)

print("Train 샘플 수:", n_train)
print("Val   샘플 수:", n_val)
print("Test  샘플 수:", n_test)

batch_cnn = 64

train_gen_cnn = mel_cnn_generator(
    X_train, y_train,
    mean=train_mean, std=train_std,
    batch_size=batch_cnn, shuffle=True
)

val_gen_cnn = mel_cnn_generator(
    X_val, y_val,
    mean=train_mean, std=train_std,
    batch_size=batch_cnn, shuffle=False
)

steps_per_epoch  = math.ceil(n_train / batch_cnn)
validation_steps = math.ceil(n_val   / batch_cnn)

cnn_model = build_cnn_ffnn()
cnn_model.summary()

# ModelCheckpoint
checkpoint_path = "/tf/본프로젝트/best_cnn_50K_e100.keras"

checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    monitor="val_loss",        # val_accuracy 쓰고 싶으면 변경
    mode="min",
    save_best_only=True,
    save_weights_only=False,
    verbose=1,
)

callbacks = [lr_scheduler_cb, tqdm_cb, checkpoint_cb, tensorboard_cb]

history = cnn_model.fit(
    train_gen_cnn,
    steps_per_epoch=steps_per_epoch,
    epochs=100,
    validation_data=val_gen_cnn,
    validation_steps=validation_steps,
    callbacks=callbacks,
    verbose = 1
)

# 테스트 제너레이터
test_gen_cnn = mel_cnn_generator(
    X_test, y_test,
    mean=train_mean, std=train_std,
    batch_size=batch_cnn, shuffle=False
)
test_steps = math.ceil(n_test / batch_cnn)

test_loss, test_acc = cnn_model.evaluate(
    test_gen_cnn,
    steps=test_steps,
)
print("CNN baseline test acc:", test_acc)
print("TensorBoard log dir:", log_dir)
print("Best model saved to:", checkpoint_path)




