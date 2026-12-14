"""Compute local AV/visual logits, negative controls and in-clip voice similarities. No reference inputs."""

import sys
import time

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import torch
from inputs import ASSETS, PEOPLE, features, file, samples, save
from python_speech_features import mfcc
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(ASSETS / "lr"))
from model.Model import ASD_Model


class Detector:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        weights = torch.load(
            ASSETS / "lr/weight/pretrain_AVA.model", map_location="cpu", weights_only=True
        )

        def load(module, prefix):
            module.load_state_dict(
                {k[len(prefix) :]: val for k, val in weights.items() if k.startswith(prefix)}
            )
            return module.eval().to(self.device)

        self.net = load(ASD_Model(), "model.")
        self.av = load(torch.nn.Linear(128, 2), "lossAV.FC.")
        self.visual = load(torch.nn.Linear(128, 2), "lossV.FC.")
        op = ort.SessionOptions()
        op.intra_op_num_threads = 2
        op.inter_op_num_threads = 1
        self.voice = ort.InferenceSession(
            str(ASSETS / "voice.onnx"), sess_options=op, providers=["CPUExecutionProvider"]
        )

    def embedding(self, wav):
        opts = knf.FbankOptions()
        opts.frame_opts.dither = 0.0
        opts.mel_opts.num_bins = 80
        stream = knf.OnlineFbank(opts)
        stream.accept_waveform(16000, wav.astype("f").tolist())
        stream.input_finished()
        if stream.num_frames_ready < 8:
            return np.zeros(256, dtype="f")
        f = np.stack([stream.get_frame(i) for i in range(stream.num_frames_ready)])
        x = f - f.mean(0)
        vec = self.voice.run(None, {"feats": x[None]})[0][0]
        return vec / max(float(np.linalg.norm(vec)), 1e-9)

    @torch.inference_mode()
    def run(self, j):
        t = time.monotonic()
        sr, x = wavfile.read(j["audio"])
        assert sr == 48000 and len(x) == j["N"] * 2000
        if x.ndim == 2:
            x = x.astype("f").mean(1)
        wav = np.clip(resample_poly(x.astype("f"), 1, 3), -32768, 32767).astype(np.int16)
        # LR-ASD expects 4 MFCC windows per 25 Hz video frame. Keep the native 24 Hz clock.
        n = int(np.ceil(j["dur"] * 25))
        idx = np.minimum(((np.arange(n) + 0.5) * j["fps"] / 25).astype(int), j["N"] - 1)
        data = np.load(features(j))["frames"].reshape(4, j["N"], 112, 112)
        visual = torch.from_numpy(np.ascontiguousarray(data[:, idx])).to(
            self.device, dtype=torch.float32
        )
        sound = mfcc(np.pad(wav, (0, 1024)), 16000, numcep=13, winlen=0.025, winstep=0.01)[: 4 * n]
        audio = torch.as_tensor(sound, dtype=torch.float32, device=self.device).unsqueeze(0)
        face = self.net.forward_visual_frontend(visual)
        mix = self.net.forward_audio_frontend(audio)

        def score(logits):
            # Two-class logit difference. A relative score, not calibrated confidence.
            scores = (logits[..., 1] - logits[..., 0]).view(-1, n).cpu().numpy()
            return scores

        def av(d=0):
            ix = (torch.arange(n, device=self.device) + d).clamp(0, n - 1)
            signal = mix[:, ix].expand(len(visual), -1, -1)
            return score(self.av(self.net.forward_audio_visual_backend(signal, face)))

        both = av()
        vis = score(self.visual(face))
        arrays = {
            "head_av": both[:2],
            "head_v": vis[:2],
            "face_av": both[2:],
            "face_v": vis[2:],
            "audio_late": av(-12)[2:],
            "audio_early": av(12)[2:],
        }
        # Voice embeddings never leave memory. Only within-clip similarities are saved.
        vecs = [
            self.embedding(wav[round(r["start_seconds"] * 16000) : round(r["end_seconds"] * 16000)])
            for r in j["turns"]
        ]
        sim = np.array(vecs) @ np.array(vecs).T if vecs else np.zeros((0, 0))
        values = {
            name: {p: np.round(a[k].astype("d"), 4).tolist() for k, p in enumerate(PEOPLE)}
            for name, a in arrays.items()
        }
        record = dict(
            source_id=j["id"],
            fps=25,
            curves=values,
            voice_similarity=np.round(sim.astype("d"), 4).tolist(),
            turn_clock=[[r["start_seconds"], r["end_seconds"]] for r in j["turns"]],
            seconds=round(time.monotonic() - t, 3),
        )
        save(file(j, "evidence"), record)
        print(j["case"], record["seconds"], flush=True)


if __name__ == "__main__":
    model = Detector()
    for j in samples():
        model.run(j)
