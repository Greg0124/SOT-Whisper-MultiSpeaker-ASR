import torchaudio.transforms as T

def speed_perturb(waveform, speed, device="cpu"):
    
    orig_freq = 16000  # 预设采样率 16 kHz

    if not isinstance(speed, (int, float)):
        raise ValueError("Speed must be an integer or float")

   
    new_freq = int(orig_freq * speed / 100)

   
    resampler = T.Resample(orig_freq=orig_freq, new_freq=new_freq)
    perturbed_waveform = resampler(waveform.to(device))

    return perturbed_waveform.to(waveform.device)
