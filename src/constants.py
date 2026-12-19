# merge stage 3, 4 as modern sleep staging (AASM N3)
DATA_LABELS = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
               "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4}
DATA_SLEEP_STAGES = {"Sleep stage 1", "Sleep stage 2", "Sleep stage 3", "Sleep stage 4", "Sleep stage R"}
CLASS_NAMES = ["W", "N1", "N2", "N3", "REM"]
N_CLASSES = len(CLASS_NAMES)

# Dataset processing Constants
DATA_SAMPLE_FREQ = 50                                 # Hz after downsampling 100 -> 50 (anti-alias at 25 Hz)
DATA_EPOCH_LEN = 30.0                                 # seconds per scored epoch
DATA_N_TIME = int(DATA_SAMPLE_FREQ * DATA_EPOCH_LEN)  # 1500 samples, time-branch input
DATA_N_FREQ = DATA_N_TIME // 2                        # 750 bins, 0-25 Hz at 1/30 Hz (Nyquist dropped), frequency-branch input
DATA_WAKE_MARGIN_SEC = 30 * 60                        # keep 30 min of wake before sleep onset / after sleep end

# Dataset Nature (Missing Subjects)
DATA_MISSING_SUBJECTS = {39, 68, 69, 78, 79} 
