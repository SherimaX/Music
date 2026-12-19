"""Measure the same receiver on short, repeatable inputs."""
from pathlib import Path
import sys
import statistics
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pearl_studio import Studio, score


def passage(kind):
    notes = []
    for i in range(7 if kind == 'dense' else 1):
        t = .15 + i*.2
        for j, k in enumerate([36, 43, 52, 60, 64, 67, 74, 79][:8 if kind == 'dense' else 3]):
            notes.append(dict(bar=1, beat=i, hand=int(k < 60), key=k,
                              on=t+.002*j, end=t+(1.65 if kind == 'held' else .14),
                              velocity=50+(j*5+i*3)%25))
    return dict(title=kind, intention='Keep every decay through the last partial block',
                seconds=2.413, notes=notes, damper=[] if kind=='held' else [[.1,1.82]])



def run(dest, cache):
    out = score.output(dest)
    out.mkdir(parents=True)
    studio = Studio(cache)
    for kind in ("dense", "held"):
        take = studio.score(passage(kind))
        studio.render(take)
        times = []
        for i in range(3):
            signal, report = studio.render(take)
            report["sha256"] = score.digest(signal)
            score.save(out / f"{kind}-{i}.json", report)
            times.append(report["render"])
        print(kind, "median seconds", round(statistics.median(times), 3))


if __name__ == "__main__":
    run(*sys.argv[1:])
