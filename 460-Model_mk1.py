#CS 460 Project
#Leave one event out, single model for both tasks
    # model takes in data then independently tests for veracity and rumor/non-rumor
    # Each of the 9 events takes a turn as the set being held out form training
#Reads pheme_threads.csv from cs460_project.py (run that one first!!)
import csv
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

SEED = 42 #preset seed to make it repeatable
np.random.seed(SEED)
torch.manual_seed(SEED)

CSV_PATH = Path(__file__).parent / "pheme_threads.csv"
#loeo = leav one event out (train on 8 of the events test on the 9th)
OUT_PATH = Path(__file__).parent / "loeo_results.csv"

# Veracity ids set to match convert_annotations.py (false is 0, true is 1, unverified is 2)
VERIF_IDS = {"false":0 , "true": 1, "unverified": 2}
VERIF_NAMES = ["false", "true", "unverified"]
RUMOR_NAMES = ["non-rumor", "rumor"]

#Settings (mess with these if you want IDK!)
MAX_FEATURES = 5000
HIDDEN = 256
EMBED = 64
DROPOUT = 0.3
LR = 0.001
BATCH_SIZE = 64
MAX_EPOCHS = 30
PATIENCE = 5 #stops if val loss hasn't improved for PATIENCE epochs
VAL_FRACTION = 0.15 #controls how much training data is set aside for the validation set
VER_LOSS_WEIGHT = 1.0 #How much veracity loss counts vs rumor loss when training the model
SMALL_EVENT = 50 #events smaller than this are left out of the mean at the bottom

                                            #Load data
if not CSV_PATH.exists():
    sys.exit(f"Missing {CSV_PATH}. Run cs460_project.py first :(.")
with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

events = np.array([r["event"] for r in rows])
texts = [r["text"] for r in rows]
#y_rumor: 0  =non-rumor, 1 = rumor
#y_ver = 0 for false, 1 = true, 2 = unverifedi, -1 = no label (non rumor)
y_rumor = np.array([int(r["label"]) for r in rows], dtype=np.int64)
#veracity: -1 for non rumors (they have no veracity label) so they can be ignored in the loss
y_ver = np.array([VERIF_IDS.get(r["veracity"], -1) for r in rows], dtype=np.int64)

print(f"Loaded {len(rows)} threads, {len(set(events))} events")
print("Rumors with a veracity label:", int((y_ver >= 0).sum()), "of", int(y_rumor.sum()))

                                            #Model
class MultiTaskNet(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        #Shared trunk, both tasks learn from the same representation
        #trunk is TF-IDF vector (5000 numbers) -> 256 -> 64, a compressed summary of the tweet
        # each head reads that 64 number summary and makes its own prediction
        self.trunk = nn.Sequential(
            nn.Linear(n_features, HIDDEN),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, EMBED),
            nn.ReLU(),
        )
        #two heads, one for rumor one for veracity
        self.rumor_head = nn.Linear(EMBED, 2)
        self.ver_head = nn.Linear(EMBED, 3)

    #Had to write my own forward since datapath splits into two heads at the end
    def forward(self, x):
        h = self.trunk(x)
        return self.rumor_head(h), self.ver_head(h)

def class_weights(labels, n_classes):
    #Class weights increase when smaller so rare ones count more
    #Classes missing from the training date get weight 1 so nothing divides by 0
    counts = np.bincount(labels[labels >= 0], minlength=n_classes).astype(np.float32)
    w = np.ones(n_classes, dtype=np.float32)
    present = counts > 0
    #weight = total / (num_classes * class_count), so a class with half the examples counts twice as much
    w[present] = counts[present].sum() / (present.sum() * counts[present])
    return torch.tensor(w)

def compute_loss(rumor_out, ver_out, yr, yv, rumor_loss_fn, ver_loss_fn):
    loss = rumor_loss_fn(rumor_out, yr)
    #non rumoprs have no veracity label (-1) so they're left out of the veracity loss 
    #They are still used to train the rumor head
    mask = yv >= 0
    if mask.any():
        loss = loss + VER_LOSS_WEIGHT * ver_loss_fn(ver_out[mask], yv[mask])
    return loss

                                #1 fold
def run_fold(held_out):
    test_idx = np.where(events == held_out)[0]
    train_all_idx = np.where(events != held_out)[0]

    #Validation slice comes only from the training events 
    #and validation set is only used to decide when to stop
    #Held out event isnt touched until final eval
    tr_idx, va_idx = train_test_split(
        train_all_idx, test_size=VAL_FRACTION, random_state=SEED, stratify=y_rumor[train_all_idx]
        )

    #TF-IDF is fit on training text only, so the held ouit event's vocab can't leak in
    vec = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2), min_df=2)
    x_tr = vec.fit_transform([texts[i] for i in tr_idx]).toarray().astype(np.float32)
    x_va = vec.transform([texts[i] for i in va_idx]).toarray().astype(np.float32)
    x_te = vec.transform([texts[i] for i in test_idx]).toarray().astype(np.float32)

    xtr, xva, xte = map(torch.tensor, (x_tr, x_va, x_te))
    yr_tr, yr_va = torch.tensor(y_rumor[tr_idx]), torch.tensor(y_rumor[va_idx])
    yv_tr, yv_va = torch.tensor(y_ver[tr_idx]), torch.tensor(y_ver[va_idx])

    model = MultiTaskNet(x_tr.shape[1])
    rumor_loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_rumor[tr_idx], 2))
    ver_loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_ver[tr_idx], 3))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    loader = DataLoader(TensorDataset(xtr, yr_tr, yv_tr), batch_size=BATCH_SIZE, shuffle=True)

    best_val, best_state, wait = float("inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        #model.train() turns dropout on, model.eval() turns it off for validation and testing
        model.train()
        for xb, yrb, yvb in loader:
            ro, vo = model(xb)
            loss = compute_loss(ro, vo, yrb, yvb, rumor_loss_fn, ver_loss_fn)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            ro, vo = model(xva)
            val_loss = compute_loss(ro, vo, yr_va, yv_va, rumor_loss_fn, ver_loss_fn).item()

        if val_loss < best_val:
            best_val, wait = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    
    model.load_state_dict(best_state) #go back to the best epoch
    model.eval()
    with torch.no_grad():
        ro, vo = model(xte)
    # argmax picks the class with highest score (scores are raw, np softmax needed)
    rumor_pred = ro.argmax(1).numpy()
    ver_pred = vo.argmax(1).numpy()

    return{
        "event": held_out,
        "idx": test_idx,
        "epochs": epoch + 1,
        "rumor_pred": rumor_pred,
        "ver_pred": ver_pred,
        }
                                            #Run all the folds
all_events = sorted(set(events), key=lambda e: -int((events == e).sum()))
results = []
for ev in all_events:
    print(f"\n Holding out: {ev} ")
    res = run_fold(ev)
    results.append(res)

    idx = res["idx"]
    yr_true, yv_true = y_rumor[idx], y_ver[idx]
    res["rumor_acc"] = accuracy_score(yr_true, res["rumor_pred"])
    # macro-F1 = average of each classes F1, so rare classes count as much as common ones
    res["rumor_f1"] = f1_score(yr_true, res["rumor_pred"], average="macro", labels=[0, 1], zero_division=0)
    #veracity is scored on rumor threads only, sicne they're the only ones with veracity values
    m = yv_true >= 0
    if m.any():
        res["ver_acc"] = accuracy_score(yv_true[m], res["ver_pred"][m])
        res["ver_f1"] = f1_score(yv_true[m], res["ver_pred"][m], average="macro", labels=[0, 1, 2], zero_division=0)
    else:
        res["ver_acc"] = res["ver_f1"] = float("nan")
    res["n"] = len(idx)
    res["n_rumors"] = int(m.sum())
    print(f" threads={res['n']} stopped at epoch {res['epochs']}")
    print(f" rumor detection : acc {res['rumor_acc']:.3f} macro-F1 {res['rumor_f1']:.3f}")
    print(f" veracity        : acc {res['ver_acc']:.3f} macro-F1 {res['ver_f1']:.3f}")

                                            #summary
print("\n\n" + "=" * 78)
print(f"{'event':20} {'n':>5} {'rum':>5} | {'rumor_acc':>9} {'rumor F1':>9} | {'ver acc':>8} {'ver F1':>7}")
print("-" * 78)
for r in results:
    print(f"{r['event']:20} {r['n']:5d} {r['n_rumors']:5d} | "
          f"{r['rumor_acc']:9.3f} {r['rumor_f1']:9.3f} | "
          f"{r['ver_acc']:8.3f} {r['ver_f1']:7.3f}")
#pooled = score every held out prediction together, a better than averaging 
# scores per eventbecause tiny events like ebola woiuld mess with the average
idx_all = np.concatenate([r["idx"] for r in results])
rp_all = np.concatenate([r["rumor_pred"] for r in results])
vp_all = np.concatenate([r["ver_pred"] for r in results])
yr_all, yv_all = y_rumor[idx_all], y_ver[idx_all]
m_all = yv_all >= 0

print("\n POOLED over all held out events")
print("Rumor detection:")
print(classification_report(yr_all, rp_all, target_names=RUMOR_NAMES, digits=3, zero_division=0))
print("Veracity (only rumor threads):")
print(classification_report(yv_all[m_all], vp_all[m_all], labels=[0, 1, 2], target_names=VERIF_NAMES, digits=3, zero_division=0))

big = [r for r in results if r["n"] >= SMALL_EVENT]
print(f"Mean over the {len(big)} events with >= {SMALL_EVENT} threads:")
print(f" rumor macro-F1 {np.mean([r['rumor_f1'] for r in big]):.3f}")
print(f" veracity macro-F1 {np.nanmean([r['ver_f1'] for r in big]):.3f}")

with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["event", "threads", "rumors", "rumor_acc", "rumor_macro_f1", "veracity_acc", "veracity_macro_f1", "epochs"])

    for r in results:
        w.writerow([r["event"], r["n"], r["n_rumors"], round(r["rumor_acc"], 4), round(r["rumor_f1"], 4), round(r["ver_acc"], 4), round(r["ver_f1"], 4), r["epochs"]])
print(f"\nSaved {OUT_PATH.name}")