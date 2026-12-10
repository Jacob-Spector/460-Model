#CS 460 Project - model v2
#Leave one event out (LOEO), each of the 9 events takes a turn as the held-out test set.
#Reads pheme_threads.csv from cs460_project.py (run that one first!!)
#
#new stuff
# uses reply text + relpy and source numeric features, not just the source tweet text, and vocabulary is filtered to words seen in several different EVENTS to lower event memorizing issues
#Smaller and more regularized network ,validation set = one whole training EVENTr
#SEPARATE_TASKS switch: shared multi-task net, or one net per task (mistly just for testing), mutliple seeds withj averaged probabilities
#can do rumor-threshold tuning on the validation event, logistic regression baseline on the same features, for comparison
import csv
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

CSV_PATH = Path(__file__).parent / "pheme_threads.csv"
OUT_PATH = Path(__file__).parent / "loeo_results_v2.csv"

VERIF_IDS = {"false": 0, "true": 1, "unverified": 2}
VERIF_NAMES = ["false", "true", "unverified"]
RUMOR_NAMES = ["non-rumor", "rumor"]

#Settings
#FOR TESTING PURPOSES DUH
MAX_SRC_FEATURES = 3000 #TF-IDF words kept from the source tweet
MAX_REPLY_FEATURES = 2000 #TF-IDF words kept from the replies
MIN_EVENTS = 3 #a word must show up in at least this many training events ->
MIN_DOCS_PER_EVENT = 2 # -> with at least this many threads each, to be kept
USE_REPLIES = False #set False to see how much the reply features matter
USE_NUMERIC = True #set false to drop the numeric features
SEPARATE_TASKS = False #False = one shared multi-task net, true = one net per task

HIDDEN = 64 #was 256 in old one
EMBED = 32 #was 64 in mk1
DROPOUT = 0.5 #was 0.3
WEIGHT_DECAY = 1e-3
LR = 0.0005
BATCH_SIZE = 64
MAX_EPOCHS = 40
PATIENCE = 5
N_SEEDS = 5 #numebr of seeds
VER_LOSS_WEIGHT = 1.0
TUNE_THRESHOLD = True #pick the rumor probability cutoff on the validation event
LR_C = 0.1 #logistic regression regularization (smaller = stronger)
SMALL_EVENT = 50

SRC_NUM = ["src_followers", "src_friends", "src_statuses", "src_verified",
           "src_account_age_days", "src_has_media", "src_n_urls", "src_n_mentions",
           "src_n_hashtags", "src_n_words", "src_has_question", "src_n_exclaim",
           "src_is_rt", "src_upper_ratio"]
REP_NUM = ["rep_n_replies", "rep_n_users", "rep_frac_question", "rep_frac_deny",
           "rep_frac_support", "rep_frac_verified", "rep_mean_followers",
           "rep_first_delay_s", "rep_median_delay_s", "rep_duration_s", "rep_max_depth"]
#columns with a few GINORMOUS values (follower counts, delays, etc.) get log1p so a few huge accounts don't dominate
LOG_COLS = {"src_followers", "src_friends", "src_statuses", "src_account_age_days",
            "src_n_urls", "src_n_mentions", "src_n_hashtags", "src_n_words", "src_n_exclaim",
            "rep_n_replies", "rep_n_users", "rep_mean_followers", "rep_first_delay_s",
            "rep_median_delay_s", "rep_duration_s", "rep_max_depth"}
NUM_COLS = SRC_NUM + (REP_NUM if USE_REPLIES else [])

#Load data
if not CSV_PATH.exists():
    sys.exit(f"Missing {CSV_PATH}. Run cs460_project.py first :(.")
with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
if "reply_text" not in rows[0]:
    sys.exit("pheme_threads.csv is from the old version. Re-run the new cs460_project.py first.")

events = np.array([r["event"] for r in rows])
texts = [r["text"] for r in rows]
reply_texts = [r["reply_text"] for r in rows]
y_rumor = np.array([int(r["label"]) for r in rows], dtype=np.int64)
y_ver = np.array([VERIF_IDS.get(r["veracity"], -1) for r in rows], dtype=np.int64)  # -1 = no label

#safely turns a CSV cell into a float (empty or bad values become 0.0)
def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0
#builds the mumeric feature matrix (one row per thread) and applies log1p to the columns with big values
#standardizing happens later, per fold, using only the training events
X_num = np.array([[_num(r[c]) for c in NUM_COLS] for r in rows], dtype=np.float64)
for j, c in enumerate(NUM_COLS):
    if c in LOG_COLS:
        X_num[:, j] = np.log1p(np.clip(X_num[:, j], 0, None))

print(f"Loaded {len(rows)} threads, {len(set(events))} events")
print("Rumors with a veracity label:", int((y_ver >= 0).sum()), "of", int(y_rumor.sum()))
print(f"Features: replies={USE_REPLIES} numeric={USE_NUMERIC} separate_tasks={SEPARATE_TASKS}")

#Feature building
#fits TF-IDF on training text only, then keeps only words that appear in at least MIN_EVENTS (currently 3) different training events
#these events must have MIN_DOCS_PER_EVENT threads each. 
#Words tied to one event can't transfer to an unseen event, so dropping them reduces memorizing
#Returns the fitted vectorizer and the column indexes to keep
def fit_text_block(train_texts, train_events, max_features):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(train_texts)
    present = (X > 0).tocsr()
    n_events_with_word = np.zeros(X.shape[1], dtype=int)
    for e in set(train_events):
        counts = np.asarray(present[train_events == e].sum(axis=0)).ravel()
        n_events_with_word += (counts >= MIN_DOCS_PER_EVENT)
    doc_freq = np.asarray(present.sum(axis=0)).ravel()
    keep = np.where(n_events_with_word >= MIN_EVENTS)[0]
    if len(keep) == 0: #safety net for tiny/odd data
        keep = np.arange(X.shape[1])
    if len(keep) > max_features: #most common surviving words
        keep = keep[np.argsort(-doc_freq[keep])[:max_features]]
    return vec, np.sort(keep)

#rarer classes get bigger loss weights, so the model doesn't just predict the majority class
#mmissing classes get 1 so nothing divides by 0.
def class_weights(labels, n_classes):
    counts = np.bincount(labels[labels >= 0], minlength=n_classes).astype(np.float32)
    w = np.ones(n_classes, dtype=np.float32)
    present = counts > 0
    w[present] = counts[present].sum() / (present.sum() * counts[present])
    return torch.tensor(w)
#Model
#small feed-forward net with a shared trunk and two output heads
#rumor head: 2 classes (non-rumor/rumor). veracity head: 3 classes (false/true/umnverified)
class MultiTaskNet(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        #Shared trunk -> compressed summary of the thread. Each head reads that summary.
        self.trunk = nn.Sequential(
            nn.Dropout(0.2), #light input dropout: randomly hides some inptu features so it stops leaning on single words
            nn.Linear(n_features, HIDDEN),
            #two hiddenlayers with ReLU and dropout, ending in a compressed summary of the thread
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, EMBED),
            nn.ReLU(),
        )
        self.rumor_head = nn.Linear(EMBED, 2)
        self.ver_head = nn.Linear(EMBED, 3)
    #runs the shared trunk once, then returns both heads raw scores as rumor_out and ver_out
    def forward(self, x):
        h = self.trunk(x)
        return self.rumor_head(h), self.ver_head(h)
#combine the two task losses, use_rumor/use_ver let one function serve the whole net and the separate-task nets if thats on
#Veracity loss only counts the rumor threads (label >= 0 ), since non-rumprs have none
def compute_loss(rumor_out, ver_out, yr, yv, rumor_fn, ver_fn, use_rumor, use_ver):
    loss = 0.0
    if use_rumor:
        loss = loss + rumor_fn(rumor_out, yr)
    if use_ver:
        mask = yv >= 0 #non-rumors have no veracity label
        if mask.any():
            loss = loss + VER_LOSS_WEIGHT * ver_fn(ver_out[mask], yv[mask])
    return loss
#trains on e network and returns it with how many epochs it ran
#validation loss is checked on each epoch and training stops after PATIENCE epochs without any improvement
#then the weights fromn the best performing epoch are restored
def train_net(xtr, yr_tr, yv_tr, xva, yr_va, yv_va, use_rumor, use_ver, seed):
    torch.manual_seed(seed)
    if not use_rumor: #veracity-only net: train on rumor threads only
        keep_tr, keep_va = yv_tr >= 0, yv_va >= 0
        xtr, yr_tr, yv_tr = xtr[keep_tr], yr_tr[keep_tr], yv_tr[keep_tr]
        xva, yr_va, yv_va = xva[keep_va], yr_va[keep_va], yv_va[keep_va]

    model = MultiTaskNet(xtr.shape[1])
    rumor_fn = nn.CrossEntropyLoss(weight=class_weights(yr_tr.numpy(), 2))
    ver_fn = nn.CrossEntropyLoss(weight=class_weights(yv_tr.numpy(), 3))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loader = DataLoader(TensorDataset(xtr, yr_tr, yv_tr), batch_size=BATCH_SIZE, shuffle=True)

    best_val, best_state, wait, epochs_run = float("inf"), None, 0, 0
    for epoch in range(MAX_EPOCHS):
        epochs_run = epoch + 1
        model.train()
        for xb, yrb, yvb in loader:
            ro, vo = model(xb)
            loss = compute_loss(ro, vo, yrb, yvb, rumor_fn, ver_fn, use_rumor, use_ver)
            if not torch.is_tensor(loss):
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            ro, vo = model(xva)
            val_loss = compute_loss(ro, vo, yr_va, yv_va, rumor_fn, ver_fn, use_rumor, use_ver)
            val_loss = float(val_loss)
        if val_loss < best_val:
            best_val, wait = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, epochs_run
#turns the net's raw scores into probabilities (softmax) as numpy arrays for both heads
def probs(model, x):
    with torch.no_grad():
        ro, vo = model(x)
    return torch.softmax(ro, 1).numpy(), torch.softmax(vo, 1).numpy()
#Chooses one whole mid-sized training event (with at least SMALL_EVENT threads) becomes the validation set
#Early stopping then reflects on a different event, like the final test
def pick_val_event(train_idx):
    ev, cnt = np.unique(events[train_idx], return_counts=True)
    order = np.argsort(-cnt)
    cands = [ev[i] for i in order if cnt[i] >= SMALL_EVENT] or [ev[order[0]]]
    return cands[len(cands) // 2]
#tries rumor-probability cutoffs from 0.3 to 0.7 and returns the one with the best macro-F1 on the validation event
def best_threshold(p_rumor, y_true):
    best_t, best_f = 0.5, -1.0
    for t in np.arange(0.30, 0.71, 0.05):
        f = f1_score(y_true, (p_rumor >= t).astype(int), average="macro", labels=[0, 1], zero_division=0)
        if f > best_f + 1e-9 or (abs(f - best_f) < 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_f = t, f
    return best_t

#1 fold
#runs  one LOEO fold: holds out an event for testing , one for validation, trains on the rest
#all feature fitting (TF-IDF, vocabulary filter, scaler) uses the training events only, so nothing leaks
def run_fold(held_out):
    test_idx = np.where(events == held_out)[0]
    train_all = np.where(events != held_out)[0]
    val_event = pick_val_event(train_all)
    va_idx = train_all[events[train_all] == val_event]
    tr_idx = train_all[events[train_all] != val_event]
    print(f"   validation event: {val_event} ({len(va_idx)} threads), training on {len(tr_idx)}")

    #Everything below is fit on the training events only (no leakage from val or test)
    src_vec, src_keep = fit_text_block([texts[i] for i in tr_idx], events[tr_idx], MAX_SRC_FEATURES)
    blocks = [("src", src_vec, src_keep, texts)]
    if USE_REPLIES:
        rep_vec, rep_keep = fit_text_block([reply_texts[i] for i in tr_idx], events[tr_idx], MAX_REPLY_FEATURES)
        blocks.append(("rep", rep_vec, rep_keep, reply_texts))
    scaler = StandardScaler().fit(X_num[tr_idx]) if USE_NUMERIC else None

    #turns a set of thread indexes into the final input matrix: source TF-IDF, reply TF-IDF (if on),
    #and scaled numeric features (if on). Scaled values are clipped to +/-5 to tame outliers
    def build(idx):
        parts = [vec.transform([src[i] for i in idx])[:, keep].toarray() for _, vec, keep, src in blocks]
        if USE_NUMERIC:
            parts.append(np.clip(scaler.transform(X_num[idx]), -5, 5))  #clip outliers
        return np.hstack(parts).astype(np.float32)

    x_tr, x_va, x_te = build(tr_idx), build(va_idx), build(test_idx)
    print(f"   feature count: {x_tr.shape[1]}")
    xtr, xva, xte = map(torch.tensor, (x_tr, x_va, x_te))
    yr_tr, yr_va = torch.tensor(y_rumor[tr_idx]), torch.tensor(y_rumor[va_idx])
    yv_tr, yv_va = torch.tensor(y_ver[tr_idx]), torch.tensor(y_ver[va_idx])

    #neural net ensemble
    pr_te, pv_te, pr_va, epochs = [], [], [], []
    #trains N_SEEDS networks (5 right now) with different seeds and averages their probabilities
    #this helpst o reduce the run-to-run randomness of a small network on small data
    for s in range(N_SEEDS):
        seed = SEED + s
        if SEPARATE_TASKS:
            m_r, e1 = train_net(xtr, yr_tr, yv_tr, xva, yr_va, yv_va, True, False, seed)
            m_v, e2 = train_net(xtr, yr_tr, yv_tr, xva, yr_va, yv_va, False, True, seed)
            pr_te.append(probs(m_r, xte)[0]); pr_va.append(probs(m_r, xva)[0]); pv_te.append(probs(m_v, xte)[1])
            epochs.append((e1 + e2) / 2)
        else:
            m, e = train_net(xtr, yr_tr, yv_tr, xva, yr_va, yv_va, True, True, seed)
            pr_te.append(probs(m, xte)[0]); pr_va.append(probs(m, xva)[0]); pv_te.append(probs(m, xte)[1])
            epochs.append(e)
    pr_te, pr_va, pv_te = np.mean(pr_te, 0), np.mean(pr_va, 0), np.mean(pv_te, 0)

    thr = best_threshold(pr_va[:, 1], y_rumor[va_idx]) if TUNE_THRESHOLD else 0.5
    mlp_rumor = (pr_te[:, 1] >= thr).astype(int)
    mlp_ver = pv_te.argmax(1)

    #logistic regression baseline (same features)
    # like iwth the above, veracity model is trained on rumor threads only
    #check if we're actually doing anything!
    lr_r = LogisticRegression(C=LR_C, class_weight="balanced", max_iter=2000).fit(x_tr, y_rumor[tr_idx])
    has_v = y_ver[tr_idx] >= 0
    lr_v = LogisticRegression(C=LR_C, class_weight="balanced", max_iter=2000).fit(x_tr[has_v], y_ver[tr_idx][has_v])

    return {
        "event": held_out, "idx": test_idx, "epochs": float(np.mean(epochs)), "thr": thr,
        "preds": {"mlp": (mlp_rumor, mlp_ver),
                  "logreg": (lr_r.predict(x_te), lr_v.predict(x_te))},
    }
#accuracy and macro-F1 for one event. Macro-F1 averages the classes equally,so rare classes count as much as common ones
#veracity is scored on  rumor threads only
def score(idx, rumor_pred, ver_pred):
    yr, yv = y_rumor[idx], y_ver[idx]
    out = {"rumor_acc": accuracy_score(yr, rumor_pred),
           "rumor_f1": f1_score(yr, rumor_pred, average="macro", labels=[0, 1], zero_division=0)}
    m = yv >= 0 #veracity scored on rumor threads only
    if m.any():
        out["ver_acc"] = accuracy_score(yv[m], ver_pred[m])
        out["ver_f1"] = f1_score(yv[m], ver_pred[m], average="macro", labels=[0, 1, 2], zero_division=0)
    else:
        out["ver_acc"] = out["ver_f1"] = float("nan")
    out["n"], out["n_rumors"] = len(idx), int(m.sum())
    return out

#Run all the folds
#runs every event as the held-out test set, largest event first, and prints the fold's scores
all_events = sorted(set(events), key=lambda e: -int((events == e).sum()))
results = []
for ev in all_events:
    print(f"\n Holding out: {ev} ")
    res = run_fold(ev)
    res["scores"] = {name: score(res["idx"], *p) for name, p in res["preds"].items()}
    results.append(res)
    for name, s in res["scores"].items():
        print(f"   {name:7} rumor acc {s['rumor_acc']:.3f} F1 {s['rumor_f1']:.3f} | "
              f"veracity acc {s['ver_acc']:.3f} F1 {s['ver_f1']:.3f}")
    print(f"   mlp avg epochs {res['epochs']:.1f}, rumor threshold {res['thr']:.2f}")

#give the summary
#table fro each event, then pooled results (all held-out predictions scored together), then the mean over
#events with at least SMALL_EVENT trheads. Pooled scoring keeps tiny events (like ebola-essien, which ahs only 14 events) from skewing results
for name in ["mlp", "logreg"]:
    print("\n\n" + "=" * 78)
    print(f"MODEL: {name}")
    print(f"{'event':20} {'n':>5} {'rum':>5} | {'rumor_acc':>9} {'rumor F1':>9} | {'ver acc':>8} {'ver F1':>7}")
    print("-" * 78)
    for r in results:
        s = r["scores"][name]
        print(f"{r['event']:20} {s['n']:5d} {s['n_rumors']:5d} | {s['rumor_acc']:9.3f} {s['rumor_f1']:9.3f} | "
              f"{s['ver_acc']:8.3f} {s['ver_f1']:7.3f}")

    idx_all = np.concatenate([r["idx"] for r in results])
    rp_all = np.concatenate([r["preds"][name][0] for r in results])
    vp_all = np.concatenate([r["preds"][name][1] for r in results])
    yr_all, yv_all = y_rumor[idx_all], y_ver[idx_all]
    m_all = yv_all >= 0
    print(f"\n POOLED over all held out events ({name})")
    print("Rumor detection:")
    print(classification_report(yr_all, rp_all, target_names=RUMOR_NAMES, digits=3, zero_division=0))
    print("Veracity (only rumor threads):")
    print(classification_report(yv_all[m_all], vp_all[m_all], labels=[0, 1, 2],
                                target_names=VERIF_NAMES, digits=3, zero_division=0))
    big = [r for r in results if r["scores"][name]["n"] >= SMALL_EVENT]
    print(f"Mean over the {len(big)} events with >= {SMALL_EVENT} threads:")
    print(f" rumor macro-F1     {np.mean([r['scores'][name]['rumor_f1'] for r in big]):.3f}")
    print(f" veracity macro-F1  {np.nanmean([r['scores'][name]['ver_f1'] for r in big]):.3f}")

#saves one row per model per event to loeo_results_v2.csv. 
#Rename or copy the file between runs so it doesn't get overwritten by the current run!!!
with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "event", "threads", "rumors", "rumor_acc", "rumor_macro_f1",
                "veracity_acc", "veracity_macro_f1"])
    for name in ["mlp", "logreg"]:
        for r in results:
            s = r["scores"][name]
            w.writerow([name, r["event"], s["n"], s["n_rumors"], round(s["rumor_acc"], 4),
                        round(s["rumor_f1"], 4), round(s["ver_acc"], 4), round(s["ver_f1"], 4)])
print(f"\nSaved {OUT_PATH.name}")
