"""Fine-tune BERT with a weighted loss (the paper's deep model). Needs a GPU."""
import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from common import TEXT, LABEL, load_data, split_data


def batches(texts, labels, tok, bs, max_len, shuffle, seed=0):
    idx = np.arange(len(texts))
    if shuffle:
        np.random.RandomState(seed).shuffle(idx)
    else:  # sort by length for fast inference
        idx = np.argsort([len(t) for t in texts])
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        enc = tok([texts[j] for j in b], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        yield b, enc, torch.tensor([labels[j] for j in b], dtype=torch.float)


@torch.no_grad()
def predict(model, texts, tok, dev, bs, max_len):
    model.eval()
    out = np.zeros(len(texts), dtype=np.float32)
    dummy = [0] * len(texts)
    for b, enc, _ in batches(texts, dummy, tok, bs * 2, max_len, shuffle=False):
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            logits = model(**enc).logits.squeeze(-1)
        out[b] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", default="mhs", choices=["mhs", "jigsaw"])
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--max-rows", type=int, default=None, help="subsample whole dataset before splitting")
    ap.add_argument("--train-rows", type=int, default=300_000, help="cap on training rows (Colab time budget)")
    ap.add_argument("--eval-rows", type=int, default=None, help="cap on test rows")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--pos-weight", type=float, default=None, help="weight for toxic class; default = neg/pos ratio")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df = load_data(a.data, a.max_rows, a.seed, a.dataset)
    train, val, test = split_data(df, a.seed)
    if len(train) > a.train_rows:
        train = train.sample(a.train_rows, random_state=a.seed).reset_index(drop=True)
    if a.eval_rows:
        val, test = val.head(a.eval_rows), test.head(a.eval_rows)
    pw = a.pos_weight or float((train[LABEL] == 0).sum() / max(1, (train[LABEL] == 1).sum()))
    print(f"train={len(train)} val={len(val)} test={len(test)} pos_weight={pw:.2f}")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=1).to(dev)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.batch_size - 1) // a.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    texts, labels = train[TEXT].tolist(), train[LABEL].tolist()
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        model.train()
        for _, enc, y in batches(texts, labels, tok, a.batch_size, a.max_len, True, a.seed + ep):
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits.float(), y.to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            step += 1
            if step % 200 == 0:
                print(f"ep {ep+1} step {step}/{steps} loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)

    for name, part in (("val", val), ("test", test)):
        p = predict(model, part[TEXT].tolist(), tok, dev, a.batch_size, a.max_len)
        pd.DataFrame({"id": part["id"], "prob": p}).to_csv(out / f"bert_{name}_preds.csv", index=False)
    model.save_pretrained(out / "bert_model"); tok.save_pretrained(out / "bert_model")
    print("done; saved predictions to", out)


if __name__ == "__main__":
    main()
