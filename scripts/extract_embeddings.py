import argparse
import json
import os
import time

import requests
import torch
import torch.nn.functional as F


class OllamaEmbedder:
    def __init__(
        self,
        model: str = "qwen3-embedding:0.6b",
        base_url: str = "http://localhost:11434",
        timeout: int = 120,
    ):
        self.model = model
        self.url = f"{base_url.rstrip('/')}/api/embed"
        self.timeout = timeout

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        payload = {
            "model": self.model,
            "input": texts,
        }
        resp = requests.post(self.url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["embeddings"]

    def encode_all(
        self,
        texts: list[str],
        task_instruction: str = "",
        batch_size: int = 32,
        max_chars: int = 2000,
        normalize: bool = True,
        ckpt_path: str | None = None,
        save_every: int = 20,
        max_batches: int | None = None,
    ) -> tuple[torch.Tensor | None, int]:
        """
        批量提取节点文本 Embedding（支持断点续传）。
        支持 Task-Conditioned 指令注入：
          Instruct: {task_instruction}\\nQuery: {text}
        返回 (tensor_or_none_if_paused, encoded_count)。
        """
        formatted = []
        for t in texts:
            clean_t = str(t).strip()[:max_chars] if t is not None else ""
            if not clean_t:
                clean_t = "empty"
            if task_instruction:
                formatted.append(f"Instruct: {task_instruction}\nQuery: {clean_t}")
            else:
                formatted.append(clean_t)

        total = len(formatted)
        meta = {
            "model": self.model,
            "task_instruction": task_instruction,
            "max_chars": max_chars,
            "total": total,
        }

        all_embs: list[list[float]] = []
        start_offset = 0
        if ckpt_path and os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if ckpt.get("meta") == meta:
                prev_tensor = ckpt["embeddings"]
                all_embs = prev_tensor.tolist()
                start_offset = len(all_embs)
                print(
                    f"  [Resume] Loaded {start_offset}/{total} embeddings from {ckpt_path}"
                )

        t0 = time.time()
        batches_done = 0

        for start in range(start_offset, total, batch_size):
            if max_batches is not None and batches_done >= max_batches:
                break
            end = min(start + batch_size, total)
            batch = formatted[start:end]
            embs = self.encode_batch(batch)
            all_embs.extend(embs)
            batches_done += 1

            if batches_done == 1 or batches_done % 10 == 0 or end == total:
                elapsed = time.time() - t0
                print(f"  [Ollama] Encoded {end}/{total} nodes ({elapsed:.1f}s)")

            if ckpt_path and save_every > 0 and (batches_done % save_every == 0 or end == total):
                tmp_ckpt = f"{ckpt_path}.tmp"
                torch.save(
                    {
                        "meta": meta,
                        "embeddings": torch.tensor(all_embs, dtype=torch.float32),
                    },
                    tmp_ckpt,
                )
                os.replace(tmp_ckpt, ckpt_path)

        if len(all_embs) < total:
            if ckpt_path:
                tmp_ckpt = f"{ckpt_path}.tmp"
                torch.save(
                    {
                        "meta": meta,
                        "embeddings": torch.tensor(all_embs, dtype=torch.float32),
                    },
                    tmp_ckpt,
                )
                os.replace(tmp_ckpt, ckpt_path)
            return None, len(all_embs)

        tensor = torch.tensor(all_embs, dtype=torch.float32)
        if normalize:
            tensor = F.normalize(tensor, p=2, dim=-1)
        return tensor, total


def load_raw_texts(text_path: str) -> list[str]:
    """
    支持两种常见原始文本格式：
      1. .json : 字符串列表 ["node0 text", "node1 text", ...]
      2. .txt  : 每行对应一个节点的文本
    """
    if text_path.endswith(".json"):
        with open(text_path, "r", encoding="utf-8") as f:
            texts = json.load(f)
        if not isinstance(texts, list):
            raise ValueError(
                "JSON file must contain a list of strings ordered by node_id."
            )
        return texts
    elif text_path.endswith(".txt"):
        with open(text_path, "r", encoding="utf-8") as f:
            return [line.rstrip("\n") for line in f]
    else:
        raise ValueError(f"Unsupported file format: {text_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--text_path", type=str, required=True, help="节点原始文本路径 (.json 或 .txt)"
    )
    parser.add_argument("--out_path", type=str, required=True, help="输出 .pt 文件路径")
    parser.add_argument("--model", type=str, default="qwen3-embedding:0.6b")
    parser.add_argument("--base_url", type=str, default="http://localhost:11434")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_chars", type=int, default=2000)
    parser.add_argument(
        "--task_instruction",
        type=str,
        default="",
        help="任务条件化指令，例如：'Classify the university webpage role (student, faculty, course, project, staff).'",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=20,
        help="每隔多少个 batch 保存一次断点缓存 (0 表示不保存断点)",
    )
    parser.add_argument(
        "--max_batches",
        type=int,
        default=None,
        help="可选：本次最多处理的 batch 数（配合断点续传分段执行）",
    )
    args = parser.parse_args()

    texts = load_raw_texts(args.text_path)
    print(f"Loaded {len(texts)} node texts from {args.text_path}")

    os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
    ckpt_path = f"{args.out_path}.ckpt.pt" if args.save_every > 0 else None

    embedder = OllamaEmbedder(model=args.model, base_url=args.base_url)
    x_emb, encoded = embedder.encode_all(
        texts,
        task_instruction=args.task_instruction,
        batch_size=args.batch_size,
        max_chars=args.max_chars,
        normalize=True,
        ckpt_path=ckpt_path,
        save_every=args.save_every,
        max_batches=args.max_batches,
    )

    if x_emb is None:
        print(
            f"Paused at {encoded}/{len(texts)} nodes. Re-run to resume from {ckpt_path}."
        )
        return

    torch.save(x_emb, args.out_path)
    if ckpt_path and os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"Saved embeddings: shape={tuple(x_emb.shape)} -> {args.out_path}")


if __name__ == "__main__":
    main()
