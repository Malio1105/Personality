"""KuaiRec small-matrix confirmation. CPU only. Run from this directory."""
import os
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"
import argparse
import csv
import hashlib
import json
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "private"
FAMILIES = ("item-bias", "MF", "ELM")
SEEDS = (17, 43, 101)
GRID = (0., .5, 1., 1.5, 2.)
METRICS = ("M", "G", "BA", "no_history", "swapped", "matched", "G_matched")
HEADER = ["split", "family", "weight", "seed", "users", "pairs", "selected_by"]
HEADER += [s for m in METRICS for s in (m, m+"_lo", m+"_hi")]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, data, exclusive=False):
    with path.open("x" if exclusive else "w", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def structure(path, audit, real=True):
    df = pd.read_csv(path, usecols=["user_id", "video_id", "timestamp"])
    require(not df[["user_id","video_id"]].isna().any().any(), "Missing ID")
    require(all(pd.api.types.is_integer_dtype(df[k]) for k in ("user_id","video_id")), "Invalid keys")
    users, u = np.unique(df.user_id, return_inverse=True)
    videos, i = np.unique(df.video_id, return_inverse=True)
    u, i = u.ravel().astype('int32'), i.ravel().astype('int32')
    shape = len(users), len(videos)
    raw = df.timestamp.to_numpy()
    divisor = 1000 if np.nanmin(raw) > 10**12 else 1
    ts = raw.astype(float)/divisor
    dated = np.isfinite(ts)
    require(dated.any() and not np.isinf(ts).any(), "Invalid timestamps")
    dup = int(df.duplicated(["user_id", "video_id"]).sum())
    audit.update(users=len(users), videos=len(videos), rows=len(u), duplicate_keys=dup,
                 density=len(u)/(shape[0]*shape[1]), timestamp_divisor=divisor,
                 excluded_undated=int((~dated).sum()),dated_rows=int(dated.sum()),
                 utc_range=[str(pd.Timestamp(t, unit="s", tz="UTC")) for t in (ts[dated].min(), ts[dated].max())])
    require(dup == 0, "Repeated interaction keys")
    if real:
        require(shape == (1411, 3327) and len(u) == 4676570, "Check release counts before proceeding")
        require(ts[dated].min() >= 1577836800 and ts[dated].max() < 1609459200, "Unexpected date range")
    n = len(users)
    train, bank, val, test = np.split(np.random.default_rng(20261226).permutation(n),
                                      [n//2, 3*n//5, 4*n//5])
    groups = dict(train=train, bank=bank, validation=val, test=test)
    require(len(np.unique(np.concatenate(list(groups.values())))) == n, "Overlapping split")
    cut = int(np.median(ts[dated & np.isin(u, train)])//86400*86400)
    audit.update(cutoff_utc=str(pd.Timestamp(cut, unit='s', tz='UTC')), cutoff_seconds=cut,
                 allocated={g:len(v) for g,v in groups.items()})
    return u, i, ts, groups, videos, cut


def feedback(path, meta, confirm):
    u, i, ts, groups, videos, cut = meta
    shape = sum(map(len, groups.values())), len(videos)
    hist, future = (np.full(shape, np.nan) for _ in range(2))
    times = np.zeros(shape)
    # Discard test outcomes at the input boundary during development.
    eval_ids = groups["test" if confirm else "validation"]
    permitted = np.isin(u, eval_ids)
    cursor = 0
    cols = ["watch_ratio", "play_duration", "video_duration"]
    allowed = (ts < cut-86400) | ((ts >= cut) & permitted)
    index = np.flatnonzero(allowed)
    for chunk in pd.read_csv(path, usecols=cols, chunksize=100000,
                             skiprows=lambda line: line > 0 and not allowed[line-1]):
        sl = index[cursor:cursor+len(chunk)]
        cursor += len(chunk)
        t = ts[sl]
        keep = (t < cut-86400) | ((t >= cut) & permitted[sl])
        chunk = chunk.loc[keep]
        a, b, t = u[sl][keep], i[sl][keep], t[keep]
        w, play, duration = (chunk[k].to_numpy(float) for k in cols)
        good = np.isfinite(w+play+duration) & (w >= 0) & (play >= 0) & (duration > 0)
        early = good & (t < cut-86400) & (t+play/1000 < cut)
        later = good & (t >= cut)
        hist[a[early], b[early]] = np.log1p(np.minimum(w[early], 5))
        times[a[early], b[early]] = t[early]
        future[a[later], b[later]] = w[later]
    require(cursor == len(index), "File changed between reads")
    return hist, times, future


def prepare(meta, arrays, audit, frozen=None):
    _, _, ts, groups, videos, cut = meta
    hist, times, future = arrays
    tr, va = groups["train"], groups["validation"]
    if frozen is None:
        a = np.isfinite(hist[tr]).sum(0)
        b = np.isfinite(future[va]).sum(0)
        ok = np.flatnonzero((a >= 30) & (b >= 20))
        targets = sorted(ok.tolist(), key=lambda j:(-min(a[j], b[j]), j))[:64]
        audit.update(eligible_videos=len(ok), candidate_pool=len(targets),
                     pre_max_seconds=float(times.max()), pre_events=int(np.isfinite(hist).sum()))
    else:
        targets = frozen["targets"]
    h = hist.copy()
    h[:, targets] = np.nan
    times[:, targets] = 0
    count = np.isfinite(h).sum(1)
    ids = {k:v[count[v] >= 20] for k,v in groups.items()}
    if frozen is None:
        audit["eligible_history"] = {k:len(v) for k,v in ids.items()}
        post_test = (ts >= cut) & np.isin(meta[0], groups["test"])
        coverage = np.bincount(meta[1][post_test], minlength=len(videos))
        audit["target_coverage"] = [
            dict(video=int(videos[j]), train_pre=int(a[j]), validation_post=int(b[j]),
                 test_post_metadata=int(coverage[j]))
            for j in targets]
        combos = []
        f = future[ids["validation"]]
        for j,k in combinations(sorted(targets), 2):
            diff = f[:, j]-f[:, k]
            p, q = int((diff > .01).sum()), int((diff < -.01).sum())
            if min(p,q) >= 5 and p+q >= 20:
                combos.append((-(p+q),j,k))
        pairs, degree = [], np.zeros(len(videos), int)
        for _,j,k in sorted(combos):
            if max(degree[j], degree[k]) < 4:
                pairs.append([j,k])
                degree[[j,k]] += 1
            if len(pairs) == 64:
                break
        audit.update(qualified_pairs=len(combos), frozen_pairs=len(pairs))
        require(len(pairs) >= 8, "Fewer than eight covered validation pairs")
    else:
        pairs = frozen["pairs"]
    require(len(ids["train"]) >= 100 and len(ids["bank"]) >= 20, "Training/donor coverage failed")
    group = "validation" if frozen is None else "test"
    a, b = np.array(pairs).T
    ev = ids[group]
    diff = future[ev][:,a]-future[ev][:,b]
    valid = np.abs(diff) > .01
    answered = valid.any(1)
    ids["eval"] = ev[answered]
    valid, diff = valid[answered], diff[answered]
    label = np.where(valid, np.sign(diff), 0)
    audit[group] = dict(users=len(label), valid_answers=int(valid.sum()),
                        per_pair_counts=valid.sum(0).tolist(),
                        positive_counts=(label>0).sum(0).tolist(),
                        missing_direction=bool(((label>0).sum(0)==0).any() or
                                               ((label<0).sum(0)==0).any()))
    if frozen is None:
        require(len(label)>=50, "Fewer than fifty validation users")
    require(len(label)>0, "No evaluable users")
    features = np.c_[np.log(np.maximum(count,1)), times.max(1)/86400]
    scale = features[ids["bank"]].std(0)
    dist = (features[ids["eval"],None]-features[ids["bank"]])/np.where(scale>0,scale,1)
    matched = np.argsort((dist**2).sum(2),axis=1,kind="stable")[:,:10]
    return (hist, h, ids, np.array(targets), (a,b), label, matched), dict(
        targets=targets, pairs=pairs, video_pairs=videos[np.array(pairs)].tolist())


def ridge(x, y, penalty):
    return np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]), x.T@y)


def regress(x, scores, penalty):
    out = np.zeros((len(scores),x.shape[1]))
    for j, row in enumerate(scores):
        use = np.isfinite(row)
        if use.any():
            out[j] = ridge(x[use],row[use],penalty)
    return out


def predictions(data):
    hist, h, ids, targets, (a,b), label, matched = data
    tr = ids["train"]
    use = np.r_[ids["eval"],ids["bank"]]
    train = hist[tr]
    bias = np.nansum(train,axis=0)/np.maximum(np.isfinite(train).sum(0),1)
    require(np.isfinite(train[:,targets]).any(0).all(), "Unfitted target intercept")
    fit = train-bias
    past = h-bias
    x = np.nan_to_num(past)
    x /= np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    base = bias[a]-bias[b]
    for family in FAMILIES:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            if family == 'MF':
                v = rng.normal(0,.1,(fit.shape[1],12))
                for _ in range(5):
                    z = regress(v, fit, 5)
                    v = regress(z, fit.T, 5)
                delta = regress(v, past[use], 5)@(v[a]-v[b]).T
            elif family == 'ELM':
                hidden = np.tanh(x@rng.normal(size=(x.shape[1],128)))
                coef = np.zeros((fit.shape[1],128))
                coef[targets] = regress(hidden[tr],fit[:,targets].T,1)
                delta = hidden[use]@(coef[a]-coef[b]).T
            else:
                delta = np.zeros((len(use),len(base)))
            for w in GRID:
                gap = base+w*delta
                sign = np.where(abs(gap)<=1e-10,0.,np.sign(gap))
                real, bank = sign[:len(label)], sign[len(label):]
                yield (family,w,seed), (.5+.5*label*real,
                    .5+.5*label*bank.mean(0), .5+.5*label*bank[matched].mean(1))


def evaluate(data):
    y = data[5]
    valid = (y != 0)
    rng = np.random.default_rng(20261227)
    weights = np.vstack([np.ones(len(y)),rng.exponential(size=(2000,len(y)))])
    weights /= weights.sum(1,keepdims=True)
    directions = [(y>0).astype(float),(y<0).astype(float)]
    denominators = [weights@side for side in directions]
    no_ba = any((d == 0).any() for d in denominators)
    output = {}
    for key, (real, swapped, matched) in predictions(data):
        values = weights@np.column_stack([(x*valid).sum(1)/valid.sum(1)
                                        for x in (real,swapped,matched)])
        if key[1] == 0:
            baseline = values[:,0]
        ba = (np.full(len(weights),np.nan) if no_ba else
              sum((weights@(real*side)/den).mean(1)
                  for side,den in zip(directions,denominators))/2)
        m,s,r = values.T
        output[key] = np.column_stack([m,m-s,ba,baseline,s,r,m-r])
    for family in FAMILIES:
        for w in GRID:
            output[family,w,"avg"] = np.mean([output[family,w,s] for s in SEEDS],axis=0)
    return output


def select(out):
    chosen = {}
    for family in (*FAMILIES,"global"):
        candidates = [k for k in out if k[2]=="avg" and family in ("global",k[0])]
        for j,m in enumerate(METRICS[:3]):
            require(all(np.isfinite(out[k][0,j]) for k in candidates), "Validation metric undefined")
            chosen[family+"/"+m] = list(max(candidates,key=lambda k:out[k][0,j]))
    return chosen


def tabulate(split,out,chosen,audit):
    rows = []
    for key,arr in out.items():
        entry = [split,*key,audit[split]["users"],audit["frozen_pairs"],
                 "|".join(k for k,v in chosen.items() if tuple(v)==key)]
        for a in arr.T:
            entry.extend([float(a[0]),*np.quantile(a[1:],[.025,.975])] if np.isfinite(a[0])
                         else ["","",""])
        rows.append(entry)
    return rows


def contrasts(out,choices):
    result = {}
    for f in (*FAMILIES,"global"):
        for a,b in combinations(METRICS[:3],2):
            left,right = (tuple(choices[f+"/"+z]) for z in (a,b))
            diff = out[left]-out[right]
            summary = {}
            for j,m in enumerate(METRICS):
                x = diff[:,j]
                if not np.isfinite(x[0]):
                    summary[m] = None
                    continue
                summary[m] = dict(delta=float(x[0]),ci95=np.quantile(x[1:],[.025,.975]).tolist())
                if f in ("MF","ELM") and (a,b)==("M","G") and m in ("M","G"):
                    summary[m]["ci9875"] = np.quantile(x[1:],[.00625,.99375]).tolist()
            result[f+"/"+a+"-"+b] = summary
    return result


def gates(diffs, choices, audit):
    passed = []
    for f in ("MF","ELM"):
        r = diffs[f+"/M-G"]
        if (r["M"]["ci9875"][0]>0 and r["G"]["ci9875"][1]<0
                and r["G_matched"]["delta"]<0):
            passed.append(f)
    if audit["test"]["users"]<50 or audit["test"]["missing_direction"]:
        return "覆盖不足，不能强确认。"
    if len(passed)==2:
        return "两族通过反转门槛。需核对相对 BA 的增量价值和参会条件，方能决定是否准备长文。"
    if passed:
        return "仅 "+passed[0]+" 通过，按单族证据收窄论断。"
    return "两族均未完整通过，不支持长文强结论。若只有 BA 差异且无实际增量，应停止此主线。"


def record(path, lines):
    with path.open("a",encoding="utf8") as file:
        file.write("\n\n"+"\n".join(lines)+"\n")


def run(stage, path, root, real=True):
    lock = root/"development.json"
    guard = root/"private"/"test.started"
    audit_path = root/"data_audit.json"
    audit = json.loads(audit_path.read_text("utf8"))
    stamp = {p.name:digest(p) for p in (ROOT/"protocol.md",ROOT/"reproduce.py")}
    confirmed = stage=="confirm"
    if real:
        require(path.is_relative_to(PRIVATE.resolve()), "Use the local private folder only")
        require(audit.get("license_reviewed") is True, "Source and license review pending")
    require(not guard.exists() and not (root/"confirmation.json").exists(), "Test already opened")
    if confirmed:
        frozen = json.loads(lock.read_text("utf8"))
        require(frozen["sha256"]==stamp and frozen["data_sha256"]==digest(path),
                "Frozen data, code or protocol differs")
        require(frozen["validation_csv"]==digest(root/"results.csv"), "Validation results changed")
    else:
        require(not lock.exists(), "Development already frozen")
        frozen = None
    try:
        audit["data_sha256"] = digest(path)
        audit["sha256"] = stamp
        meta = structure(path, audit, real)
        if confirmed:
            require(frozen["cutoff"]==meta[-1], "Cutoff changed")
            write(guard,dict(lock=digest(lock)),True)
            audit["test_opened"] = True
            audit["status"] = "confirmation_started"
            write(audit_path,audit)
        arrays = feedback(path,meta,confirmed)
        data,plan = prepare(meta,arrays,audit,frozen)
        if stage=="audit":
            audit["status"]="feasible_on_validation"
            write(audit_path,audit)
            return
        out = evaluate(data)
        chosen = frozen["chosen"] if confirmed else select(out)
        split = "test" if confirmed else "validation"
        rows = tabulate(split,out,chosen,audit)
        delta = contrasts(out,chosen)
        name = root/"results.csv"
        with name.open("a" if confirmed else "w",encoding="utf8",newline="") as file:
            writer = csv.writer(file,lineterminator="\n")
            if not confirmed:
                writer.writerow(HEADER)
            writer.writerows(rows)
        notes = ["## "+split+" · "+str(audit[split]["users"])+" users",
                 "", "|选择范围|M 选择|G 选择|BA 选择|ΔM|ΔG|ΔG 匹配|", "|---|---|---|---|---:|---:|---:|"]
        for fam in (*FAMILIES,"global"):
            selected = [chosen[fam+"/"+m] for m in METRICS[:3]]
            row = delta[fam+"/M-G"]
            entries = [fam]+[str(k[0])+" "+str(k[1]) for k in selected]
            entries += [format(row[m]["delta"],".6f") for m in ("M","G","G_matched")]
            notes.append("|"+"|".join(entries)+"|")
        notes.extend(["","差值按 M 选择减 G 选择。完整配对区间和 BA 对照见对应 JSON。"])
        if confirmed:
            verdict = gates(delta,chosen,audit)
            notes.append(verdict)
            validation = frozen["differences"]
            ordering = {k:{m:[int(np.sign(validation[k][m]["delta"])),int(np.sign(v["delta"]))]
                            for m,v in row.items() if v is not None} for k,row in delta.items()}
            write(root/"confirmation.json",dict(selection_sha256=digest(lock),differences=delta,
                  signs_validation_test=ordering,decision=verdict,results_sha256=digest(name)),True)
            audit["status"]="confirmed_once"
        else:
            write(lock,dict(**plan,sha256=stamp,data_sha256=audit["data_sha256"],cutoff=meta[-1],
                            validation_csv=digest(name),chosen=chosen,differences=delta),True)
            audit["status"]="development_frozen"
        write(audit_path,audit)
        record(root/"report.md",notes)
    except Exception as e:
        audit.update(status="stopped_"+stage,error=str(e))
        write(audit_path,audit)
        record(root/"report.md",["## 运行中止 · "+stage, str(e)])
        raise


def smoke():
    # Temporary synthetic data cannot create real-data results or a real test lock.
    import tempfile
    with tempfile.TemporaryDirectory(dir=PRIVATE) as tmp:
        root = Path(tmp)
        (root/"private").mkdir()
        rng = np.random.default_rng(20)
        n,v = 420,180
        u,i = np.indices((n,v))
        t = 1593907200+rng.integers(0,55*86400,(n,v))
        w = rng.uniform(.1,2.,(n,v))
        path = root/"private"/"synthetic.csv"
        pd.DataFrame(dict(user_id=u.ravel(),video_id=i.ravel(),timestamp=t.ravel(),
                          play_duration=np.rint(w.ravel()*1000),video_duration=1000,
                          watch_ratio=w.ravel())).to_csv(path,index=False)
        write(root/"data_audit.json",{})
        for stage in ("audit","develop","confirm"):
            run(stage,path,root,False)
        results = pd.read_csv(root/"results.csv")
        require(len(results)==120, "Unexpected number of results")
        require((results.loc[results.family=="item-bias","G"].abs()<1e-12).all(), "Control failed")
        try:
            run("confirm",path,root,False)
        except ValueError as e:
            require(str(e)=="Test already opened", "Wrong lock exception")
        else:
            raise AssertionError("Test guard failed")
        print("PASS synthetic pipeline, 120 rows, null control and test guard. No empirical results.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["audit","develop","confirm","smoke"])
    args = parser.parse_args()
    PRIVATE.mkdir(exist_ok=True)
    if args.stage=="smoke":
        smoke()
    else:
        run(args.stage,(PRIVATE/"small_matrix.csv").resolve(),ROOT)

