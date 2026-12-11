"""Summarize the three verified Native-rate CNN-1D runs."""
import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.research_journal import write_journal
from src.utils.config import ROOT
from src.utils.tracking import read_json

NAME = "native_rate_cnn1d_window_zscore_grouped5fold_v1"
GROUPS = {42: "20261129T143112Z_8c9f8bcf", 43: "20261211T044417Z_cd8b20f6", 44: "20261211T053157Z_9887c10d"}
METRICS = ("macro_f1", "balanced_accuracy", "accuracy", "stress_recall")

def main():
    out = ROOT / "results" / NAME / "seeds_42_43_44"
    out.mkdir(exist_ok=True)
    records, subjects, hashes, systems = [], {}, {}, {}
    reference_config = reference_split = reference_windows = None
    for seed, group in GROUPS.items():
        folder = ROOT / "results" / NAME / group
        manifest = read_json(folder / "experiment_manifest.json")
        config = manifest["effective_config"]
        assert config["training"].pop("seeds") == [seed]
        if reference_config is None:
            reference_config = config
            reference_split = manifest.get("manifest_checksum")
        else:
            assert config == reference_config, "Scientific configuration differs"
            assert manifest.get("manifest_checksum") == reference_split
        summary = read_json(folder / "summary.json")
        verify = read_json(folder / "verification.json")
        assert summary["status"] == "completed" and summary["completed_folds"] == 5
        assert verify["status"] == "passed" and verify["verified_folds"] == 5
        with (folder / "subject_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 15 and {int(r["training_seed"]) for r in rows} == {seed}
        subjects[seed] = {r["subject_id"]: r for r in rows}
        assert len(subjects[seed]) == 15
        with (folder / "oof_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            oof = list(csv.DictReader(stream))
        identity = sorted(tuple(r[k] for k in ("subject_id", "window_id", "fold_id", "true_label")) for r in oof)
        assert len(identity) == 2134 and len(set(identity)) == 2134
        if reference_windows is None:
            reference_windows = identity
        assert identity == reference_windows
        for metric in METRICS:
            values = [float(r[metric]) for r in rows]
            mean, sd = float(np.mean(values)), float(np.std(values, ddof=1))
            saved = summary["per_seed"][str(seed)]["subject_level"][metric]
            assert np.isclose(mean, saved["mean"], atol=1e-12, rtol=0)
            assert np.isclose(sd, saved["std"], atol=1e-12, rtol=0)
            records.append(dict(seed=seed, group_id=group, metric=metric, subject_mean=mean, subject_sd=sd, subjects=15))
        systems[str(seed)] = read_json(ROOT / "runs" / NAME / group / "system.json")
        for name in ("summary.json", "verification.json", "subject_metrics.csv", "oof_predictions.csv", "experiment_manifest.json"):
            path = folder / name
            hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()

    aggregate = {}
    for metric in METRICS:
        values = [r["subject_mean"] for r in records if r["metric"] == metric]
        aggregate[metric] = dict(mean=float(np.mean(values)), seed_sd=float(np.std(values, ddof=1)), min=min(values), max=max(values), seeds=3)
    def write_csv(name, rows):
        with (out / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_csv("seed_metrics.csv", records)
    write_csv("aggregate_metrics.csv", [dict(metric=k, **v) for k, v in aggregate.items()])
    paired = []
    for subject in sorted(subjects[42], key=lambda s: int(s[1:])):
        values = [float(subjects[s][subject]["macro_f1"]) for s in GROUPS]
        paired.append(dict(subject=subject, seed_42=values[0], seed_43=values[1], seed_44=values[2],
                           mean=float(np.mean(values)), seed_sd=float(np.std(values, ddof=1))))
    write_csv("subject_seed_macro_f1.csv", paired)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for ax, metric, title in zip(axes, ("macro_f1", "stress_recall"), ("Subject-mean Macro-F1", "Subject-mean Stress recall")):
        values = [r["subject_mean"] for r in records if r["metric"] == metric]
        ax.plot(list(GROUPS), values, "o-", linewidth=2)
        for seed, value in zip(GROUPS, values):
            ax.annotate(f"{value:.4f}", (seed, value), xytext=(0, 8), textcoords="offset points", ha="center")
        ax.set(xticks=list(GROUPS), xlabel="Training seed", ylabel=title, ylim=(0, 1))
        ax.grid(alpha=.25)
    fig.savefig(out / "seed_metrics.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    values = np.array([[p[f"seed_{s}"] for s in GROUPS] for p in paired])
    im = ax.imshow(values.T, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set(xticks=range(15), xticklabels=[p["subject"] for p in paired], yticks=range(3), yticklabels=list(GROUPS), xlabel="Test subject", ylabel="Training seed")
    fig.colorbar(im, ax=ax, label="Macro-F1")
    fig.savefig(out / "subject_seed_macro_f1.png", dpi=180)
    plt.close(fig)
    lines = ["# Native-rate CNN-1D — Tổng hợp seed 42, 43 và 44", "",
             "Ba lượt hoàn tất 15/15 fold và có hậu kiểm đạt. Cấu hình khoa học khớp khi bỏ trường training seed. Phép chia giữ split seed 42, với cùng 15 người và 2.134 cửa sổ OOF mỗi seed. Đã đối chiếu ID cửa sổ, fold, người và nhãn giữa các lượt.", "",
             "| Chỉ số | Seed 42 | Seed 43 | Seed 44 | Trung bình ± SD giữa 3 seed |",
             "|---|---:|---:|---:|---:|"]
    for metric in METRICS:
        values = [r["subject_mean"] for r in records if r["metric"] == metric]
        a = aggregate[metric]
        lines.append("| " + metric + " | " + " | ".join(f"{v:.4f}" for v in values) + f" | {a['mean']:.4f} ± {a['seed_sd']:.4f} |")
    spread = aggregate["macro_f1"]["max"] - aggregate["macro_f1"]["min"]
    lines += ["", "Mỗi điểm là trung bình đều trên 15 người. SD ở cột cuối dùng ddof=1 trên ba trung bình theo seed. CSV seed_metrics.csv còn lưu SD giữa người cho từng seed.",
              "", f"Macro-F1 dao động trong khoảng {aggregate['macro_f1']['min']:.4f}–{aggregate['macro_f1']['max']:.4f}, biên độ {spread:.4f}. Seed 44 có Macro-F1 cao nhất trong ba lượt. Stress recall cần được xem cùng Macro-F1 khi diễn giải kết quả.",
              "", "Ba seed dùng lại cùng cohort. Kết quả mô tả độ nhạy khởi tạo trên 15 người WESAD và có phạm vi exploratory. Thiết bị và phiên bản Python của seed 42 khác máy chạy seed 43–44, do đó mức biến thiên quan sát còn có thể chịu ảnh hưởng môi trường. Thông tin môi trường từng lượt được lưu trong summary.json.",
              "", "![Kết quả theo seed](seed_metrics.png)", "", "![Macro-F1 theo người và seed](subject_seed_macro_f1.png)",
              "", "[CSV từng seed](seed_metrics.csv) · [CSV tổng hợp](aggregate_metrics.csv) · [CSV theo người](subject_seed_macro_f1.csv) · [Thông tin kiểm tra và nguồn](summary.json)", ""]
    for seed, group in GROUPS.items():
        lines.append(f"- Seed {seed}, GROUP_ID {group}. [Kết quả](../{group}/summary.json) · [Hậu kiểm](../{group}/verification.json)")
    (out / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    payload = dict(status="verified_summary", groups=GROUPS, aggregate=aggregate, source_sha256=hashes, systems=systems,
                   checks=dict(configurations_match=True, oof_identity_match=True, subject_metrics_recomputed=True),
                   scope="Aggregation of stored results; checkpoint replay reports were read.")
    (out / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    stamp = datetime.now(timezone(timedelta(hours=7))).isoformat()
    evidence = "../../results/" + NAME + "/seeds_42_43_44/report.md"
    write_journal(ROOT / "experiments" / NAME, {
        "activity_log.csv": [["", stamp, "phtzone", "NativeCNN1D seeds 42–44", "Tổng hợp kết quả lưu, kiểm tra cấu hình và OOF, tạo CSV và biểu đồ.", f"Macro-F1 {aggregate['macro_f1']['mean']:.4f} ± {aggregate['macro_f1']['seed_sd']:.4f} giữa seed.", evidence, "Tích hợp kết quả vào báo cáo RQ3."]],
        "figures.csv": [["", "NativeCNN1D seeds 42–44", "Chỉ số theo seed", "../../results/"+NAME+"/seeds_42_43_44/seed_metrics.png"],
                        ["", "NativeCNN1D seeds 42–44", "Macro-F1 theo người và seed", "../../results/"+NAME+"/seeds_42_43_44/subject_seed_macro_f1.png"]]
    })
    print(json.dumps(aggregate, indent=2))
    print(out)

if __name__ == "__main__":
    main()