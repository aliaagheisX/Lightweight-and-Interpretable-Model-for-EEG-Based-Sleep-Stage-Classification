# Preprocessing functions: written by the user.
# SleepEDFDataset class, amplitude_spectrum, and moving the functions into the class as static methods:
# written by Claude Opus 5.5 (claude-opus-5-5)
# User prompts: "see data_sleepedf_cassete in src suggest better name and add pytorch dataset
# with static functions of those public", "first move the functions to be inside class lol",
# "create new constants.py with those and make dataset use it and models" (constants moved to constants.py),
# "start sectionized by adding comments ... use header # ---- \n # ---------- Validation" (section headers),
# "move amplitude_spectrum to be inside preprocess fn and return X_freq"
# subject_ages + split_by_subject + train/test files in __main__: Claude Opus 5.5 (claude-opus-5-5), prompt:
# "inside Dataset add small function that sample by subjects and return two datasets and inside main return
# two one train and test" (held-out test ~20% of subjects, stratified by age)
# z_score option in __init__: Claude Opus 5.5 (claude-opus-5-5), prompt: "in dataset make it take optional
# z_score_normalization and do it inside __init__ if true the default false"
# night array + z_score "night" + read_night (loop body moved out of preprocess): Claude Opus 5.5 (claude-opus-5-5),
# prompt: "add per night w config and expriement and run experiement with logs inside logs folder"
# from_cfg + val npz in __main__: Claude Opus 5.5 (claude-opus-5-5), prompt: "make all training use validation without cv folds ... save it inside in data processed npz file like train and test
# And in config read val_path or val_pct"
import re
import mne
import torch
import numpy as np
from pathlib import Path
from tqdm.auto import tqdm
from torch.utils.data import Dataset
from mne.time_frequency import psd_array_multitaper

from src.constants import DATA_SAMPLE_FREQ, DATA_EPOCH_LEN, DATA_WAKE_MARGIN_SEC, DATA_LABELS, DATA_SLEEP_STAGES, DATA_MISSING_SUBJECTS


class SleepEDFDataset(Dataset):
    """Sleep-EDF Cassette epochs. Item: ((x_time (1,1500), x_freq (1,750)), label)."""
    # ==================================================================================
    # Pytorch Dataset Functions
    # ==================================================================================
    def __init__(self, x_time, x_freq, y, subject, night, z_score=False):
        """night: recording id per epoch (e.g. 4001 = subject 00, night 1); epochs of a night are stored in time order.
        z_score: false | "epoch" (or true) | "night". Statistics come from the input itself (one epoch or one
        recording night), never from train, so there is no leakage across splits."""
        self.x_time, self.x_freq = torch.as_tensor(x_time), torch.as_tensor(x_freq)
        self.y, self.subject, self.night = torch.as_tensor(y).long(), np.asarray(subject), np.asarray(night)
        if z_score in (True, "epoch"):  # each 30 s epoch on its own (removes absolute amplitude)
            self.x_time, self.x_freq = [(x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-8) for x in (self.x_time, self.x_freq)]
        if z_score == "night":  # one mean/std per recording night and input (removes amplifier gain, keeps stage amplitudes)
            for n in np.unique(self.night):
                m = torch.as_tensor(self.night == n)
                for x in (self.x_time, self.x_freq):
                    x[m] = (x[m] - x[m].mean()) / (x[m].std() + 1e-8)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (self.x_time[i], self.x_freq[i]), self.y[i]

    # ==================================================================================
    # Saving & Loading & Selecting Subsets Dataset
    # ==================================================================================
    @classmethod
    def from_npz(cls, path, z_score=False):
        d = np.load(path)
        return cls(d["x_time"], d["x_freq"], d["y"], d["subject"], d["night"], z_score)

    @classmethod
    def from_cfg(cls, data_cfg):
        """`data:` config -> (train, val). val = data.val npz if set, else data.val_pct of the train subjects
        (age-stratified, fixed split seed 0, so every run seed sees the same split)."""
        train = cls.from_npz(data_cfg["train"], data_cfg.get("z_score", False))
        if data_cfg.get("val"):
            return train, cls.from_npz(data_cfg["val"], data_cfg.get("z_score", False))
        return train.split_by_subject(cls.subject_ages(data_cfg.get("raw_dir", "data/raw/mne_data")), data_cfg["val_pct"], seed=0)

    def save(self, path):
        np.savez_compressed(path, x_time=self.x_time.numpy(), x_freq=self.x_freq.numpy(), y=self.y.numpy(), subject=self.subject, night=self.night)

 
    def subset(self, subjects):
        """New dataset with only these subjects (for subject-wise train/val/test splits)."""
        m = np.isin(self.subject, list(subjects))
        return SleepEDFDataset(self.x_time[m], self.x_freq[m], self.y[m], self.subject[m], self.night[m])

    def split_by_subject(self, ages: dict[int, int], test_frac=0.2, seed=42):
        """-> (train, test) with no shared subjects. Stratified by age: sort subjects by age,
        cut into chunks of round(1/test_frac), draw one test subject per chunk."""
        subjects = sorted(np.unique(self.subject), key=lambda s: ages[s])
        n, rng = round(1 / test_frac), np.random.default_rng(seed)
        test = {int(rng.choice(subjects[i:i + n])) for i in range(0, len(subjects), n)}
        return self.subset(set(subjects) - test), self.subset(test)

    # ==================================================================================
    # Raw Dataset Paths helpers + Preprocessers
    # ==================================================================================
    @staticmethod
    def subject_id(file_path: Path) -> int:
        return int(file_path.name[3:5])  # "SC4001E0-PSG.edf" -> 0

    @staticmethod
    def night_id(file_path: Path) -> int:
        return int(file_path.name[2:6])  # "SC4001E0-PSG.edf" -> 4001 (subject 00, night 1)

    @staticmethod
    def sample_id(file_path: Path) -> str:
        return file_path.name[:6]  # "SC4001E0-PSG.edf" -> "SC4001" (subject 00, night 1)


    @staticmethod
    def subject_ages(data_dir: Path | str) -> dict[int, int]:
        """Age per subject from the EDF header patient field, e.g. "X F X Female_33yr" -> 33."""
        ages = {}
        for p in Path(data_dir).rglob("*-PSG.edf"):
            with open(p, "rb") as f:
                ages[SleepEDFDataset.subject_id(p)] = int(re.search(rb"(\d+)yr", f.read(88)).group(1))
        return ages

    @staticmethod
    def download(output_path: str | Path = "data/mne_data"):
        subjects = [s for s in range(83) if s not in DATA_MISSING_SUBJECTS]   # 78 subjects
        return mne.datasets.sleep_physionet.age.fetch_data(subjects, recording=[1, 2], path=str(output_path), on_missing="warn")


    @staticmethod
    def preprocess(data_dir: Path | str, selected_subjects: set[int],
                   sample_freq=DATA_SAMPLE_FREQ, wake_margin_sec=DATA_WAKE_MARGIN_SEC, epoch_len=DATA_EPOCH_LEN, n_jobs=-1):
        """-> X_time (N,1,1500) µV, X_freq (N,1,750) dB, y (N,), subject (N,), night (N,)"""
        data_dir = Path(data_dir)
        psg_files = {SleepEDFDataset.sample_id(p): p for p in data_dir.rglob("*-PSG.edf") if SleepEDFDataset.subject_id(p) in selected_subjects}
        hyp_files = {SleepEDFDataset.sample_id(p): p for p in data_dir.rglob("*-Hypnogram.edf") if SleepEDFDataset.subject_id(p) in selected_subjects}

        # filter nights with no hypnogram (or no PSG)
        print("missing: ", sorted(psg_files.keys() ^ hyp_files.keys()))
        nights = sorted(psg_files.keys() & hyp_files.keys())

        X, y, subject, night_ids = [], [], [], []
        for night in tqdm(nights):
            x, labels = SleepEDFDataset.read_night(psg_files[night], hyp_files[night], sample_freq, wake_margin_sec, epoch_len)
            X.append(x)
            y.append(labels)
            subject.append(np.full(len(labels), SleepEDFDataset.subject_id(psg_files[night])))
            night_ids.append(np.full(len(labels), SleepEDFDataset.night_id(psg_files[night])))
        X = np.concatenate(X)

        # frequency input: multitaper spectrum in dB, 0-25 Hz at 1/30 Hz -> 751 bins, drop Nyquist -> 750
        psd, _ = psd_array_multitaper(X, sfreq=sample_freq, fmin=0, fmax=sample_freq / 2,
                                      normalization="full", n_jobs=n_jobs, verbose="error")
        X_freq = (10 * np.log10(psd[..., :-1] + 1e-12)).astype(np.float32)
        
        return X, X_freq, np.concatenate(y), np.concatenate(subject), np.concatenate(night_ids)

    @staticmethod
    def read_night(psg_file, hyp_file, sample_freq=DATA_SAMPLE_FREQ, wake_margin_sec=DATA_WAKE_MARGIN_SEC, epoch_len=DATA_EPOCH_LEN):
        """One recording night -> X (n,1,1500) µV, y (n,), epochs in time order."""
        raw = mne.io.read_raw_edf(psg_file, include=["EEG Fpz-Cz"], preload=False, verbose="error")
        raw.set_annotations(mne.read_annotations(hyp_file), emit_warning=False)

        # sleep stages only (no W, no ?)
        sleep = [a for a in raw.annotations if a["description"] in DATA_SLEEP_STAGES]
        # keep 30min before sleep - sleep - 30min after sleep
        start = sleep[0]["onset"] - raw.first_time - wake_margin_sec
        end = sleep[-1]["onset"] + sleep[-1]["duration"] - raw.first_time + wake_margin_sec
        raw.crop(max(0.0, start), min(raw.times[-1], end))

        # anti-alias + downsample: FFT resampling = brick-wall low-pass at new Nyquist (25 Hz), then 100 -> 50 Hz
        raw.load_data(verbose="error").resample(sample_freq, window="boxcar", verbose="error")

        events, _ = mne.events_from_annotations(raw, event_id=DATA_LABELS, chunk_duration=epoch_len, verbose="error")
        epochs = mne.Epochs(raw, events, tmin=0.0, tmax=epoch_len - 1.0 / sample_freq,
                            baseline=None, preload=True, verbose="error")
        return epochs.get_data(units="uV").astype(np.float32), epochs.events[:, 2]



if __name__ == "__main__":
    # Download and Process dataset
    data_dir = Path("data/raw/mne_data")
    SleepEDFDataset.download(data_dir)
    
    all_subjects = set(SleepEDFDataset.subject_id(p) for p in data_dir.rglob("*PSG*"))
    dataset = SleepEDFDataset(*SleepEDFDataset.preprocess(data_dir, all_subjects))
    # held-out test set (~20% subjects, age-stratified): touched once at the very end
    ages = SleepEDFDataset.subject_ages(data_dir)
    train, test = dataset.split_by_subject(ages, test_frac=0.2, seed=0)
    # validation (~15% of train subjects, age-stratified): early stopping + model selection
    train, val = train.split_by_subject(ages, test_frac=0.15, seed=0)
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    for name, d in [("train", train), ("val", val), ("test", test)]:
        d.save(out / f"sleep_edf_78_{name}.npz")
        print(f"{name}: {len(d)} epochs, subjects {sorted(np.unique(d.subject).tolist())}, classes {np.bincount(d.y, minlength=5)}")
    