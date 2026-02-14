import os
import math
import shutil
import datetime
import numpy as np
import tensorflow as tf
from tqdm.keras import TqdmCallback
from tensorflow.keras import layers, models
import gc

# ===========================================================
# 0. 환경 / 기본 설정
# ===========================================================
# 재현성(완벽하진 않지만) 위해 시드 고정
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

NUM_CLASSES = 5
MEL_BINS = 128
TIME_STEPS = 626
BATCH_SIZE = 8
EPOCHS = 100  

# GPU 메모리 그로스 옵션 (가능하면)
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception as e:
            print("GPU memory growth 설정 실패:", e)

# # ===========================================================
# # 1. 데이터 로딩 (balanced_data)
# # ===========================================================
# base_dir = r"/tf/본프로젝트/balanced_data"

# train_path = os.path.join(base_dir, "train_balanced_50000.npz")
# val_path   = os.path.join(base_dir, "val_balanced_50000.npz")
# test_path  = os.path.join(base_dir, "test_balanced_50000.npz")

# print("NPZ 로딩 중...")
# train_data = np.load(train_path)
# val_data   = np.load(val_path)
# test_data  = np.load(test_path)

# X_train = train_data["X"]  # (35000, 128, 626)
# y_train = train_data["y"]
# X_val   = val_data["X"]    # (7500, 128, 626)
# y_val   = val_data["y"]
# X_test  = test_data["X"]   # (7500, 128, 626)
# y_test  = test_data["y"]

# print("X_train:", X_train.shape, X_train.dtype)
# print("y_train:", y_train.shape)
# print("X_val  :", X_val.shape, X_val.dtype)
# print("y_val  :", y_val.shape)
# print("X_test :", X_test.shape, X_test.dtype)
# print("y_test :", y_test.shape)


# ===========================================================
# 1. 경로 / 상수 정의
# ===========================================================
base_dir = r"/tf/본프로젝트/balanced_data"

# TODO: 여기 파일명만 네 환경에 맞게 바꿔서 사용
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
# 2. train 기준 mean/std 계산 (chunk 방식)
# ===========================================================
def compute_mean_std_from_array(X, chunk_size=1_000_000):
    """
    X: (N, 128, 626)
    메모리 터지는 거 막으려고 1D로 펴서 chunk 단위로 mean/std 계산
    """
    total_sum = 0.0
    total_sq_sum = 0.0
    total_count = 0

    vals = X.ravel()  # view라 추가 메모리 거의 안 듦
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

print("\ntrain_mean/std 계산 중...")
train_mean, train_std = compute_mean_std_from_array(X_train)
print("train_mean:", train_mean)
print("train_std :", train_std)

# ===========================================================
# 3. 간단 SpecAugment (time/frequency masking)
# ===========================================================
def random_time_mask(mel, max_width=20):
    """
    mel: (128, 626)
    시간 축 일부를 0으로 마스킹
    """
    t = mel.shape[1]
    if t <= max_width:
        return mel
    w = np.random.randint(1, max_width + 1)
    t0 = np.random.randint(0, t - w)
    mel[:, t0:t0 + w] = 0.0
    return mel

def random_freq_mask(mel, max_width=10):
    """
    mel: (128, 626)
    주파수 축 일부를 0으로 마스킹
    """
    f = mel.shape[0]
    if f <= max_width:
        return mel
    w = np.random.randint(1, max_width + 1)
    f0 = np.random.randint(0, f - w)
    mel[f0:f0 + w, :] = 0.0
    return mel

# ===========================================================
# 4. 제너레이터 정의 (정규화 + (옵션) 증강)
# ===========================================================
def mel_cnn_generator(
    X, y, mean, std,
    batch_size=64,
    shuffle=True,
    augment=False,
    num_classes=NUM_CLASSES
):
    """
    X: (N, 128, 626), y: (N,)
    - mean/std 기준 정규화
    - augment=True면 SpecAugment (time/freq mask) 적용
    - one-hot 라벨 반환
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

            if augment:
                # 각 샘플 별로 확률적으로 마스킹
                for i in range(X_batch.shape[0]):
                    if np.random.rand() < 0.5:
                        X_batch[i] = random_time_mask(X_batch[i])
                    if np.random.rand() < 0.5:
                        X_batch[i] = random_freq_mask(X_batch[i])

            X_batch = X_batch[..., np.newaxis]  # (B, 128, 626, 1)

            y_batch = y[b_idx].astype("int32")
            y_batch = tf.keras.utils.to_categorical(
                y_batch, num_classes=num_classes
            )

            yield X_batch, y_batch

# ===========================================================
# 5. 로그 디렉토리 정리 (이전 충돌 방지)
# ===========================================================
log_root = "/tf/본프로젝트/log/cnn_ffnn_10000"

if os.path.exists(log_root) and os.path.isfile(log_root):
    os.remove(log_root)
    print("파일 삭제:", log_root)
elif os.path.exists(log_root) and os.path.isdir(log_root):
    shutil.rmtree(log_root)
    print("폴더 삭제:", log_root)

os.makedirs(log_root, exist_ok=True)

# 실제 run별 하위 폴더
run_log_dir = os.path.join(
    log_root,
    datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
)

os.makedirs(run_log_dir, exist_ok=True)
print("새 TensorBoard log_dir =", run_log_dir)

# ===========================================================
# 6. 모델 정의 (CNN + FFNN + BN + Dropout)
# ===========================================================
def build_cnn_ffnn(
    input_shape=(MEL_BINS, TIME_STEPS, 1),
    num_classes=NUM_CLASSES
):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3, 5), padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 5), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 5), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)  # 과적합 방지용

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="cnn_ffnn_baseline")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# ===========================================================
# 7. 제너레이터 / 콜백 / 학습
# ===========================================================
n_train = X_train.shape[0]
n_val   = X_val.shape[0]
n_test  = X_test.shape[0]

print("\n샘플 수:")
print("Train:", n_train)
print("Val  :", n_val)
print("Test :", n_test)

train_gen_cnn = mel_cnn_generator(
    X_train, y_train,
    mean=train_mean,
    std=train_std,
    batch_size=BATCH_SIZE,
    shuffle=True,
    augment=True,         # train만 증강 ON
)

val_gen_cnn = mel_cnn_generator(
    X_val, y_val,
    mean=train_mean,
    std=train_std,
    batch_size=BATCH_SIZE,
    shuffle=False,
    augment=False,        # val/test는 증강 X
)

steps_per_epoch   = math.ceil(n_train / BATCH_SIZE)
validation_steps  = math.ceil(n_val   / BATCH_SIZE)

cnn_model = build_cnn_ffnn()
cnn_model.summary()

# 콜백들
tensorboard_cb = tf.keras.callbacks.TensorBoard(
    log_dir=run_log_dir,
    histogram_freq=1,
    write_graph=True,
    write_images=False,
)

tqdm_cb = TqdmCallback(verbose=1)

lr_scheduler_cb = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1,
)

early_stopping_cb = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=7,
    restore_best_weights=True,
    verbose=1,
)

checkpoint_path = "/tf/본프로젝트/best_cnn_ver2_10K_e100.keras"
checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    monitor="val_loss",
    mode="min",
    save_best_only=True,
    save_weights_only=False,
    verbose=1,
)

callbacks = [
    lr_scheduler_cb,
    # early_stopping_cb,
    tqdm_cb,
    checkpoint_cb,
    tensorboard_cb,
]

print("\n====== CNN+FFNN 학습 시작 ======")
history = cnn_model.fit(
    train_gen_cnn,
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS,
    validation_data=val_gen_cnn,
    validation_steps=validation_steps,
    callbacks=callbacks,
    verbose=1,
)

# ===========================================================
# 8. 테스트 평가
# ===========================================================
print("\n====== CNN+FFNN 테스트 평가 ======")

test_gen_cnn = mel_cnn_generator(
    X_test, y_test,
    mean=train_mean,
    std=train_std,
    batch_size=BATCH_SIZE,
    shuffle=False,
    augment=False,
)

test_steps = math.ceil(n_test / BATCH_SIZE)

test_loss, test_acc = cnn_model.evaluate(
    test_gen_cnn,
    steps=test_steps,
    verbose=1,
)

print("CNN baseline test loss:", test_loss)
print("CNN baseline test acc :", test_acc)
print("TensorBoard log dir   :", run_log_dir)
print("Best model saved to   :", checkpoint_path)
