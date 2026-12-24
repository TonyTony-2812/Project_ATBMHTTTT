"""Export reproducible figures and a summary table from completed runs."""
import argparse
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mpl-cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import RESULTS, SEEDS

COLORS = ["#1565a0", "#d56a22"]


def check_matrix(records):
    fields = ("source", "target", "seed", "model", "variant")
    expected = set(product((2017, 2018), (2017, 2018), SEEDS,
                           ("forest", "logistic"), ("port", "no_port")))
    actual = [tuple(record.get(field) for field in fields) for record in records]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Expected one evaluation for every year, seed, model and variant (48 total).")


def export(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / (name + ".png"), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_findings(root, summary, gaps, data):
    lines = ["# Kết quả thực nghiệm DT018", "",
             "Trung bình và độ lệch chuẩn của ba seed 11, 22 và 33. "
             "Macro-F1 theo họ, FPR và ECE trong bảng đều tính theo phần trăm.", "",
             "| Train → test | Mô hình | Cổng | Macro-F1 | FPR | ECE |",
             "|---|---|---|---:|---:|---:|"]
    for row in summary.itertuples():
        values = [f"{100 * getattr(row, m + '_mean'):.2f} ± {100 * getattr(row, m + '_std'):.2f}"
                  for m in ("macro_f1", "fpr", "ece")]
        port = "Bỏ" if row.variant == "no_port" else "Có"
        lines.append(f"| {row.source} → {row.target} | {row.model} | {port} | " + " | ".join(values) + " |")
    lines += ["", "## Chuyển miền và ảnh hưởng của cổng", ""]
    for source, rows in gaps.reset_index().groupby("source"):
        forest = rows.loc[rows.model.eq("forest")].groupby("variant").macro_f1.mean() * 100
        delta = forest["no_port"] - forest["port"]
        lines.append(f"- Random Forest {source} → {4035-source}. Chênh lệch macro-F1 chéo so với "
                     f"cùng năm là {forest['port']:+.2f} điểm phần trăm khi có cổng và "
                     f"{forest['no_port']:+.2f} điểm khi bỏ cổng. "
                     f"Việc bỏ cổng thay đổi mức chênh {delta:+.2f} điểm.")
    lines += ["", "## Nhãn và chi phí chạy demo", ""]
    for row in data.loc[(data.source != data.target) & data.seed.eq(11) &
                        data.model.eq("forest") & data.variant.eq("no_port")].itertuples():
        low, high = row.interval
        lines.append(f"- {row.source} → {row.target}. Có {row.rows:,} luồng test. "
                     f"Khoảng bootstrap 95% của macro-F1 theo họ là {low:.3f}–{high:.3f}. "
                     f"Huấn luyện {row.fit_seconds:.1f} giây, dự đoán {row.predict_seconds:.2f} giây, "
                     f"artifact {row.model_bytes / 1024**2:.2f} MiB.")
        for name, item in row.novel.items():
            lines.append(f"  - Họ {name} vắng mặt trong train, có {item['rows']:,} luồng test. "
                         f"{item['detection']:.1%} được cảnh báo.")
        errors = []
        matrix = np.asarray(row.matrix)
        for index, name in enumerate(row.matrix_labels):
            support = matrix[index].sum()
            wrong = matrix[index].copy()
            wrong[index] = 0
            predicted = int(wrong.argmax())
            if support >= 10 and wrong[predicted]:
                errors.append((wrong[predicted] / support, name, row.matrix_labels[predicted],
                               wrong[predicted], support))
        for rate, actual, predicted, count, support in sorted(errors, reverse=True)[:3]:
            lines.append(f"  - {actual} bị dự đoán thành {predicted} ở {count:,}/{support:,} "
                         f"luồng ({rate:.1%}).")
    lines += ["", "[Bảng chỉ số](figures/01-chi-so.png) · "
              "[Hiệu chuẩn](figures/02-hieu-chuan.png) · "
              "[Mức suy giảm và seed](figures/05-suy-giam-va-seed.png) · "
              "[Thay đổi đặc trưng](figures/06-thay-doi-dac-trung.png)", ""]
    (root / "KET_QUA.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    root = args.results
    records = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    check_matrix(records)
    data = pd.DataFrame(records)
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    ids = ["source", "target", "model", "variant"]
    metrics = ["macro_f1", "fpr", "ece", "attack_macro_f1", "auroc"]
    summary = data.groupby(ids)[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(root / "summary.csv")
    paired = data.assign(domain=np.where(data.source == data.target, "within", "cross")).pivot(
        index=["source", "seed", "model", "variant"], columns="domain", values=metrics)
    gaps = pd.DataFrame({name: paired[name]["cross"] - paired[name]["within"] for name in metrics})
    gaps.to_csv(root / "domain-gap.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    summary = summary.reset_index()
    labels = [f"{s}→{t} · {m}" for s, t, m in summary[["source", "target", "model"]]
              .drop_duplicates().itertuples(index=False, name=None)]
    for ax, metric, title in zip(axes, metrics, ["Macro-F1 theo họ", "Tỷ lệ báo động giả", "Sai số hiệu chuẩn"]):
        for offset, variant, color in zip([-.16, .16], ["no_port", "port"], COLORS):
            view = summary.loc[summary.variant.eq(variant)]
            ax.barh(np.arange(len(labels)) + offset, view[f"{metric}_mean"],
                    xerr=view[f"{metric}_std"], height=.3, color=color,
                    label="Bỏ cổng" if variant == "no_port" else "Có cổng", capsize=2)
        ax.set_title(title)
        ax.set_xlim(0, 1.05)
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    axes[-1].legend(loc="lower right")
    export(fig, figures, "01-chi-so")

    cross = data.loc[(data.source != data.target) & data.seed.eq(11) & data.model.eq("forest")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (source, rows) in zip(axes, cross.groupby("source")):
        ax.plot([0, 1], [0, 1], "--", color="#697787")
        for (_, row), color in zip(rows.sort_values("variant").iterrows(), COLORS):
            _, _, score, rate = np.asarray(row.calibration).T
            ax.plot(score, rate, "o-", color=color, label="Bỏ cổng" if row.variant == "no_port" else "Có cổng")
        ax.set(title=f"{source} → {4035-source}", xlabel="Điểm cảnh báo trung bình",
               ylabel="Tỷ lệ tấn công quan sát được", xlim=(0, 1), ylim=(0, 1))
        ax.legend()
    export(fig, figures, "02-hieu-chuan")

    for row in cross.loc[cross.variant.eq("no_port")].itertuples():
        fig, ax = plt.subplots(figsize=(8.5, 6.4))
        matrix = np.asarray(row.matrix)
        support = matrix.sum(axis=1)
        norm = np.divide(matrix, support[:, None], where=support[:, None] > 0,
                         out=np.zeros_like(matrix, dtype=float))
        image = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        fig.colorbar(image, ax=ax, label="Tỷ lệ theo nhãn thật")
        ax.set_xticks(range(len(row.matrix_labels)), row.matrix_labels, rotation=40, ha="right")
        ax.set_yticks(range(len(row.matrix_labels)), [f"{name} ({count:,})" for name, count in zip(row.matrix_labels, support)])
        for i, j in np.argwhere(matrix > 0):
            ax.text(j, i, f"{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > .55 else "#16334a", fontsize=8)
        ax.set(title=f"Random Forest bỏ cổng · {row.source} → {row.target}",
               xlabel="Họ dự đoán", ylabel="Họ thật và số mẫu")
        export(fig, figures, f"03-nham-lan-{row.source}-{row.target}")

    counts = pd.read_csv(root / "coverage.csv").groupby(["family", "year"])["rows"].sum().unstack(fill_value=0)
    ax = counts.plot.barh(figsize=(8, 5), color=COLORS, logx=True)
    ax.set(title="Phân bố họ sau loại trùng", xlabel="Số luồng (thang log)", ylabel="")
    export(ax.figure, figures, "04-phan-bo-nhan")

    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, color, (source, values) in zip([-.12, .12], COLORS, gaps.reset_index().groupby("source")):
        for index, ((model, variant), group) in enumerate(values.groupby(["model", "variant"])):
            ax.scatter(group.macro_f1, [index + offset] * len(group), color=color,
                       label=str(source) if index == 0 else None)
    ax.set_yticks(range(4), ["Forest bỏ cổng", "Forest có cổng", "Logistic bỏ cổng", "Logistic có cổng"])
    ax.axvline(0, color="#697787", linewidth=1)
    ax.set(title="Thay đổi macro-F1 khi chuyển sang bộ dữ liệu khác",
           xlabel="Macro-F1 chéo trừ macro-F1 cùng năm", ylabel="")
    ax.legend(title="Năm huấn luyện")
    export(fig, figures, "05-suy-giam-va-seed")

    shift = pd.read_csv(root / "feature_shift.csv").sort_values("ks")
    ax = shift.plot.barh(x="feature", y="ks", legend=False, color=COLORS[0], figsize=(8, 6))
    ax.set(title="Mức thay đổi phân phối đặc trưng giữa hai bộ dữ liệu",
           xlabel="Khoảng cách Kolmogorov–Smirnov", ylabel="", xlim=(0, 1))
    export(ax.figure, figures, "06-thay-doi-dac-trung")
    write_findings(root, summary, gaps, data)


if __name__ == "__main__":
    main()
