"""
dataset_wav
 ├── 0
 ├── 1
 ├── 2
 ├── 3
 └── 4

→ 4는 제외하고 0~3 폴더 안의 wav 파일만 노이즈 제거해서
   dataset_wav_denoised/0~3 폴더에 같은 이름으로 저장
   + 처리된 파일 중 하나를 골라 원본/노이즈 제거본 시각화 (파형 + STFT 스펙트로그램)
"""

import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import sounddevice as sd
from scipy.io import wavfile
import noisereduce as nr


# ===========================
# 설정
# ===========================
DATASET_ROOT = "/root/Apnea/dataset_wav"
OUTPUT_ROOT  = "/root/Apnea/dataset_wav_denoised"
CLASS_IDS    = [0, 1, 2, 3]
SAMPLE_RATE  = 16000


class AudioNoiseComparison:
    def __init__(self, sample_rate=SAMPLE_RATE):
        self.sample_rate = sample_rate

    def load_audio(self, file_path):
        """오디오 파일 로드"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        audio, sr = librosa.load(file_path, sr=self.sample_rate)
        return audio

    # def remove_noise(self, audio, method='noisereduce'):
    #     """
    #     노이즈 제거 (safe 버전)
    #     - 앞 0.5초를 노이즈 샘플로 사용
    #     - stationary=False
    #     - prop_decrease 완화
    #     """
    #     if method == 'noisereduce':
    #         noise_duration = 0.5  # seconds
    #         n_noise = int(self.sample_rate * noise_duration)
    #         noise_clip = audio[:n_noise] if len(audio) > n_noise else audio

    #         denoised = nr.reduce_noise(
    #             y=audio,
    #             y_noise=noise_clip,
    #             sr=self.sample_rate,
    #             stationary=False,
    #             prop_decrease=1.0,  # 0.3~0.7 사이에서 조절 가능
    #             time_mask_smooth_ms=64,
    #             freq_mask_smooth_hz=512,
    #         )

    #     elif method == 'spectral':
    #         stft = librosa.stft(audio)
    #         mag, phase = np.abs(stft), np.angle(stft)
    #         threshold = np.percentile(mag, 30)  # 20 → 30으로 약하게
    #         mask = mag > threshold
    #         mag_filtered = mag * mask
    #         stft_filtered = mag_filtered * np.exp(1j * phase)
    #         denoised = librosa.istft(stft_filtered)

    #     else:
    #         raise ValueError(f"Unknown method: {method}")

    #     return denoised

    def remove_noise(self, audio, method='noisereduce'):
        """
        노이즈 제거
        
        Args:
            audio: 오디오 신호
            method: 'noisereduce' 또는 'spectral'
            
        Returns:
            노이즈가 제거된 오디오
        """
        if method == 'noisereduce':
            # noisereduce 라이브러리 사용
            # 첫 1초를 노이즈 프로파일로 사용
            denoised = nr.reduce_noise(
                y=audio, 
                sr=self.sample_rate,
                stationary=True,
                prop_decrease=1.0
            )
        elif method == 'spectral':
            # spectral gating (librosa 기반)
            # STFT 수행
            stft = librosa.stft(audio)
            mag, phase = np.abs(stft), np.angle(stft)
            
            # 노이즈 게이트 적용 (magnitude 기준)
            threshold = np.percentile(mag, 20)  # 하위 20%를 노이즈로 간주
            mask = mag > threshold
            mag_filtered = mag * mask
            
            # ISTFT로 복원
            stft_filtered = mag_filtered * np.exp(1j * phase)
            denoised = librosa.istft(stft_filtered)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return denoised


# def postprocess_audio(y):
#     """
#     NaN/inf 정리 + 클리핑
#     - noisereduce 내부에서 생길 수 있는 NaN/inf를 안전하게 0으로 치환
#     - 진폭을 [-1.0, 1.0] 범위로 제한
#     """
#     y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
#     y = np.clip(y, -1.0, 1.0)
#     return y


def visualize_example(orig_path, denoised_path, sample_rate=SAMPLE_RATE):
    """
    원본/노이즈 제거본 1개를 골라
    - 위: 파형
    - 아래: STFT 스펙트로그램(로그 주파수)
    를 한 그림으로 저장
    """
    print("\n=== 예시 시각화 ===")
    print("Original :", orig_path)
    print("Denoised :", denoised_path)

    orig, _ = librosa.load(orig_path, sr=sample_rate)
    denoised, _ = librosa.load(denoised_path, sr=sample_rate)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # ---------- 파형 ----------
    librosa.display.waveshow(orig, sr=sample_rate, ax=axes[0, 0])
    axes[0, 0].set_title("Original Waveform")

    librosa.display.waveshow(denoised, sr=sample_rate, ax=axes[0, 1])
    axes[0, 1].set_title("Denoised Waveform (safe)")

    # ---------- 원본 STFT 스펙트로그램 ----------
    S_orig = librosa.stft(orig)
    S_orig_db = librosa.amplitude_to_db(np.abs(S_orig), ref=np.max)
    img1 = librosa.display.specshow(
        S_orig_db,
        sr=sample_rate,
        x_axis="time",
        y_axis="log",
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Original Spectrogram")
    fig.colorbar(img1, ax=axes[1, 0], format="%+2.0f dB")

    # ---------- 노이즈제거 STFT 스펙트로그램 ----------
    S_den = librosa.stft(denoised)
    S_den_db = librosa.amplitude_to_db(np.abs(S_den), ref=np.max)
    img2 = librosa.display.specshow(
        S_den_db,
        sr=sample_rate,
        x_axis="time",
        y_axis="log",
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Denoised Spectrogram (safe)")
    fig.colorbar(img2, ax=axes[1, 1], format="%+2.0f dB")

    plt.tight_layout()
    out_img = "/root/Apnea/noise_example_spectrogram.png"
    plt.savefig(out_img, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"시각화 이미지 저장: {out_img}")


def process_dataset():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    comparator = AudioNoiseComparison(sample_rate=SAMPLE_RATE)

    example_orig = None
    example_denoised = None

    for cid in CLASS_IDS:
        in_dir  = os.path.join(DATASET_ROOT, str(cid))
        out_dir = os.path.join(OUTPUT_ROOT, str(cid))

        if not os.path.isdir(in_dir):
            print(f"[경고] 입력 폴더 없음: {in_dir}")
            continue

        os.makedirs(out_dir, exist_ok=True)

        wav_files = [
            f for f in os.listdir(in_dir)
            if f.lower().endswith(".wav")
        ]

        print(f"\n=== 클래스 {cid} | 파일 {len(wav_files)}개 ===")

        for fname in wav_files:
            in_path  = os.path.join(in_dir, fname)
            out_path = os.path.join(out_dir, fname)

            try:
                print(f"  - 처리 중: {in_path}")
                audio = comparator.load_audio(in_path)
                denoised = comparator.remove_noise(audio, method='noisereduce')

                # NaN/inf 정리 + 클리핑
                # denoised = postprocess_audio(denoised)

                # float(-1~1)을 int16으로 변환해서 저장
                denoised_int16 = (denoised * 32767).astype(np.int16)
                wavfile.write(out_path, comparator.sample_rate, denoised_int16)

                if example_orig is None:
                    example_orig = in_path
                    example_denoised = out_path

            except Exception as e:
                print(f"    [에러] {fname} 처리 실패: {e}")

    print("\n>>> 모든 클래스(0–3) 노이즈 제거 및 저장 완료 <<<")

    if example_orig is not None and example_denoised is not None:
        visualize_example(example_orig, example_denoised, sample_rate=comparator.sample_rate)
    else:
        print("시각화할 예시 파일이 없습니다.")


if __name__ == "__main__":
    process_dataset()
