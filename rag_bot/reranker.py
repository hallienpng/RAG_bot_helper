"""Локальное переранжирование пар вопрос — текст с помощью mMARCO MiniLM."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REV = "1427fd652930e4ba29e8149678df786c240d8825"
DIRECTORY = Path(__file__).resolve().parents[1] / "data/reranker"
FILES = {
    "tokenizer.json": ("tokenizer.json", "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626"),
    "model.onnx": ("onnx/model_qint8_arm64.onnx", "1825907d6c1a9001ff78124780bbde20a614a8c3df3b63409cf3c72c6fe5c8b4"),
}


def prepare(download=False):
    for name, (remote, checksum) in FILES.items():
        path = DIRECTORY / name
        if not path.exists():
            if not download:
                raise RuntimeError("Выполните python -m rag_bot.reranker перед запуском.")
            DIRECTORY.mkdir(parents=True, exist_ok=True)
            with urlopen(f"https://huggingface.co/{MODEL}/resolve/{REV}/{remote}", timeout=120) as stream:
                data = stream.read()
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"Контрольная сумма {name} не совпадает")
            with NamedTemporaryFile(dir=DIRECTORY, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError(f"Контрольная сумма {name} не совпадает")


class CrossEncoder:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        prepare()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(DIRECTORY / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(DIRECTORY / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=384)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")

    def scores(self, query, texts):
        import numpy as np

        output = []
        for offset in range(0, len(texts), 8):
            batch = self.tokenizer.encode_batch([(query, text) for text in texts[offset:offset+8]])
            inputs = {"input_ids": np.asarray([t.ids for t in batch], dtype=np.int64),
                      "attention_mask": np.asarray([t.attention_mask for t in batch], dtype=np.int64)}
            output.extend(self.session.run(None, inputs)[0].ravel().tolist())
        return output


if __name__ == "__main__":
    prepare(download=True)
    print("Веса и токенизатор проверены.")
