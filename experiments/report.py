"""Build the seven-page research note from public aggregate files. No raw inputs."""

import json
from pathlib import Path
from statistics import mean, stdev

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = ROOT / "output/pdf"
INK, TEAL, MUTED, RULE, TINT = "#122A3D", "#006D66", "#475E70", "#C7D7DD", "#E8F5F2"
W, H = 595, 842
L, R = 49, 546
BOLD, SANS, SERIF = "Helvetica-Bold", "Helvetica", "Times-Roman"
URL = "https://github.com/snsididjdjsjsj/cxr-study-classification"


def read(file):
    return json.loads((DOCS / file).read_bytes())


class Paper:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.c = Canvas(str(OUT / "cxr-study-report.pdf"), pagesize=(W, H), invariant=1)
        self.c.setAuthor("snsididjdjsjsj")
        self.c.setTitle("Training with fewer views in multi-label chest X-ray classification")
        self.page = 0

    def text(self, x, y, msg, size=10, font=SANS, color=INK, right=False):
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        if right:
            self.c.drawRightString(x, y, msg)
        else:
            self.c.drawString(x, y, msg)

    def line(self, x, y, x2, y2, color=RULE, width=0.75):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.line(x, y, x2, y2)

    def rect(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, y, w, h, stroke=0, fill=1)

    def start(self, section, title):
        if self.page:
            self.finish()
        self.page += 1
        self.c.bookmarkPage(str(self.page))
        self.c.addOutlineEntry(section, str(self.page))
        self.text(
            L,
            801,
            "CXR   /   RESEARCH NOTE                                            DECEMBER 2026",
            9,
            BOLD,
            TEAL,
        )
        self.text(R, 801, section.upper(), 9, BOLD, MUTED, True)
        self.line(L, 786, R, 786, TEAL, 1.2)
        self.y = 746
        for row in title.split("|"):
            self.text(L, self.y, row, 26, "Times-Bold")
            self.y -= 30
        self.y += 4

    def finish(self):
        print("Page", self.page, "bottom", round(self.y))
        if self.y < 48:
            raise ValueError("Page overflow")
        self.line(L, 49, R, 49)
        self.text(L, 30, "github.com/snsididjdjsjsj/cxr-study-classification", 9, SANS, TEAL)
        self.c.linkURL(URL, (L, 25, L + 240, 42))
        self.text(R, 30, f"{self.page:02d}   /   07", 9, BOLD, MUTED, True)
        self.c.showPage()

    def paragraph(self, s, caption=False):
        style = ParagraphStyle(
            "body",
            fontName=SANS if caption else SERIF,
            fontSize=9.8 if caption else 12.1,
            leading=14 if caption else 16.9,
            textColor=HexColor(MUTED if caption else INK),
        )
        block = Paragraph(s, style)
        _, height = block.wrap(R - L, 750)
        self.y -= height
        block.drawOn(self.c, L, self.y)
        self.y -= 13

    def head(self, s):
        self.y -= 17
        self.text(L, self.y, s, 13, BOLD, TEAL)
        self.y -= 9

    def table(self, headers, rows, stops, highlight=-1, height=23):
        def row(items, emphasis=False, heading=False):
            for i, (s, x) in enumerate(zip(items, stops, strict=True)):
                font = BOLD if emphasis or heading else SANS
                size = 9 if heading else 10
                maxw = (x - stops[i - 1] - 8) if i > 1 else 240
                if i and self.c.stringWidth(str(s), font, size) > maxw:
                    raise ValueError(str(items))
                self.text(
                    x,
                    self.y - height * 0.66,
                    str(s),
                    size,
                    font,
                    "#FFFFFF" if heading else TEAL if emphasis else INK,
                    right=i > 0,
                )
            self.y -= height

        self.rect(L, self.y - height, R - L, height, INK)
        row(headers, heading=True)
        for j, items in enumerate(rows):
            if j == highlight:
                self.rect(L, self.y - height, R - L, height, TINT)
            row(items, j == highlight)
            self.line(L, self.y, R, self.y)
        self.y -= 10

    def plot(self, stats):
        a = stats["primary"]
        rows = [
            (label, a[k]["delta"], a[k]["ci95"])
            for label, k in [
                ("Overall", "overall"),
                ("One image", "single"),
                ("Multiple images", "multi"),
            ]
        ]
        joint = stats["joint_contrast"]
        rows.append(("Multi minus single", joint["delta_multi_minus_single"], joint["ci95"]))
        x = lambda value: L + 120 + value * 6800 + 100
        y = self.y
        for value in [-0.01, 0, 0.01, 0.02, 0.03]:
            self.line(x(value), y, x(value), y - 118, MUTED if value == 0 else RULE)
            self.text(
                x(value) - 10, y - 131, "0" if value == 0 else f"{value:+.2f}", 9, SANS, MUTED
            )
        for i, (name, delta, (lo, hi)) in enumerate(rows):
            z = y - 14 - 30 * i
            col = TEAL if i >= 2 else MUTED
            self.text(L, z - 3, name, 10, BOLD, col)
            self.line(x(lo), z, x(hi), z, col, 1.8)
            for endpoint in (lo, hi):
                self.line(x(endpoint), z - 4, x(endpoint), z + 4, col, 1.3)
            self.c.setFillColor(HexColor(col))
            self.c.circle(x(delta), z, 4, stroke=0, fill=1)
            self.text(R, z - 3, f"{delta:+.5f}", 10, BOLD, col, True)
        self.y -= 143


def main():
    a = read("subgroups.json")
    ctx = read("context.json")
    b = read("chestmnist.json")
    t = Paper()
    p, h, table = t.paragraph, t.head, t.table
    t.start("Overview", "Training with fewer views in multi-label|chest X-ray classification")
    p(
        "Technical report   /   snsididjdjsjsj   /   Exploratory study and open CPU benchmark   /   Not peer reviewed",
        True,
    )
    h("Abstract")
    p(
        "Can a classifier learn to handle a single radiograph by occasionally losing the other images during training? Two ConvNeXt V2 models were compared on 859 chest radiography studies from 228 patients. For one model, each multi-image training study had a 50% chance of being reduced to one randomly selected image. Both models received all available images at evaluation."
    )
    p(
        "Ten-label macro AUROC rose from <b>0.82959 to 0.83398</b>. The estimated gain was negative for single-image studies and positive for multi-image studies. A joint patient bootstrap estimated a 0.01450 difference between these gains. The original prediction of better single-image performance was unsupported. The interval for overall improvement also included zero."
    )
    h("How did the change vary with image count?")
    t.plot(a)
    p(
        "<b>Figure 1.</b> Change in macro AUROC relative to the control. Bars show 95% percentile intervals. The last row is a difference of gains, estimated using shared patient draws across both groups.",
        True,
    )
    h("Two sources of evidence")
    p(
        "The main analysis uses historical study-level predictions. Only aggregates are distributed. A separate, fully runnable ChestMNIST experiment compares two loss functions using 112,120 public frontal images. It tests whether the loss ranking persists in another setting. It cannot establish the effect of removing views."
    )
    p(
        "<b>Scope.</b> All conclusions concern ranking performance on the specified datasets. The study does not establish clinical utility, calibrated probabilities or transportability to another hospital.",
        True,
    )

    t.start("Design", "What does a missing image change?")
    p(
        "An examination may have one frontal radiograph or several exposures. Labels describe the examination as a whole. Copying them to every image gives extra influence to studies with more exposures and assumes that each image shows the same evidence. This project pools image scores first. Each study contributes one prediction per label to the loss."
    )
    h("Related work and hypothesis")
    p(
        "Hashir, Bertrand and Cohen [1] investigated how a lateral projection affects chest X-ray predictions. The question here concerns training exposure. If a model learns to rely too heavily on a second image, randomly withholding that image during training should help on naturally single-image studies. Image count alone does not identify which projections are present."
    )
    h("Patient separation and cohort composition")
    table(
        ["Partition", "Patients", "Studies", "Purpose"],
        [
            ["Fit", "8,844", "14,798", "Update model parameters"],
            ["Development", "2,211", "3,715", "Choose training epoch"],
            ["Validation", "228", "859", "Compare archived predictions"],
        ],
        [57, 243, 317, 537],
        2,
    )
    p(
        "The fit and development pool contained 30,344 images. Its 11,055 patient identifiers were disjoint from the validation group. Validation contained 1,422 images. Of 859 studies, 391 had one image, 380 had two, 81 had three and seven had four. The historical loader capped studies at four images. Twelve studies in the training pool exceeded that limit."
    )
    p(
        "A positive label means that the finding was listed. A zero can also represent an unmentioned finding. The ten targets include No Finding. Each label contributes equally to macro AUROC, regardless of its prevalence. All ten must vary within the evaluation group."
    )
    h("What was held fixed?")
    p(
        "The paired runs shared CXR-LT initialization, 512-pixel full-field inputs, four epochs, seed 20261017 and the same development rule. The selection score weighted single-image AUROC by 0.548 and multi-image AUROC by 0.452, using an anticipated target mix. This weighted criterion was used only to select an epoch. Reported overall AUROC was computed directly from all validation studies."
    )
    p(
        "The validation cohort was revisited in other experiments. The analyses are exploratory. Patient overlap with the upstream CXR-LT pretraining data could not be independently excluded.",
        True,
    )

    t.start("Methods", "From image features to study scores")
    h("Shared encoder and class-specific attention")
    p(
        "A ConvNeXt V2-Base encoder [2] produces a spatial feature map for every image. A batch normalization layer precedes a head adapted from class-specific residual attention [3]. A learned 1 x 1 convolution generates one spatial score map per label. A spatial softmax defines the weighted feature vector for that label. The global and attended features share classification weights."
    )
    t.rect(L, t.y - 67, R - L, 67, TINT)
    t.text(L + 13, t.y - 20, "Image logit", 10, BOLD, TEAL)
    t.text(L + 121, t.y - 20, "global score + 0.1 x class-specific attention score", 11, SANS)
    t.text(L + 13, t.y - 45, "Study probability", 10, BOLD, TEAL)
    t.text(L + 121, t.y - 45, "sigmoid( mean of image logits for this study and label )", 11, SANS)
    t.y -= 81
    p(
        "Each study has one prediction per label. The order of its images does not affect inference. A study with two images and logits of +4 and -2 receives sigmoid(1), about 0.731. Averaging the two probabilities instead would give about 0.551."
    )
    h("Training intervention")
    p(
        "The control uses all retained images. For a multi-image study, the intervention samples a fair coin each time the study is loaded. On heads, one image is chosen uniformly. On tails, all images remain. Single-image studies are untouched. The historical runs processed eight studies per batch in chunks of four images and accumulated gradients for two batches. Initial learning rates were 0.00001 for the encoder and 0.001 for the head."
    )
    h("Loss and uncertainty")
    p(
        "The asymmetric loss variant [4] normalizes the sum of positive log losses by the positive count, floored at one. The negative term averages over all entries, multiplying the negative log loss by the fourth power of the predicted probability. The argument of the negative logarithm is floored at 0.05. This differs from the original asymmetric loss recipe."
    )
    p(
        "For each patient draw, both models receive identical study multiplicities. Weighted AUROC counts tied positive-negative pairs as half. A draw with a single-valued class is discarded in full. The 2,000 draws for each reported interval were all valid. Intervals condition on the trained models and exclude variability from refitting."
    )
    p(
        "The public training interface uses a simpler schedule and selects on overall development AUROC. The archived predictions are the source of the historical estimates.",
        True,
    )

    t.start("Paired results", "Gains varied with image count")
    table(
        ["Cohort", "Control", "Single50", "Change", "95% interval"],
        [
            [
                label,
                f"{r['reference']:.5f}",
                f"{r['candidate']:.5f}",
                f"{r['delta']:+.5f}",
                f"[{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}]",
            ]
            for label, r in zip(
                ["All 859", "Single (391)", "Multiple (468)"],
                [a["primary"][k] for k in ["overall", "single", "multi"]],
                strict=True,
            )
        ],
        [57, 215, 302, 377, 537],
        2,
    )
    p(
        "<b>Table 1.</b> Single50 retains one random image with probability 0.5 during training. Overall AUROC includes positive-negative pairs across groups and cannot be reconstructed from the two subgroup means.",
        True,
    )
    h("A direct comparison of gains")
    p(
        "Of 228 patients, 94 had a single-image examination and 198 had a multi-image examination. The 64 patients who appear in both groups create dependence. The subgroup intervals above resample patients within each group. For a direct comparison, the joint analysis instead draws 228 patients from the complete cohort, then applies those same frequencies to both groups."
    )
    p(
        "Subtracting the single-image gain from the multi-image gain gives <b>+0.01450</b> (95% interval <b>+0.00302 to +0.02992</b>). This post hoc contrast measures heterogeneity under the observed case mix. It cannot isolate the causal effect of receiving another projection. No adjustment was made for multiple exploratory comparisons."
    )
    h("Which labels moved?")
    names = [
        "Enlarged cardiomediastinum",
        "Pneumothorax",
        "Consolidation",
        "Pneumonia",
        "Edema",
        "Cardiomegaly",
        "Atelectasis",
        "Lung opacity",
        "Pleural effusion",
        "No finding",
    ]
    rows = []
    for i, name in enumerate(names, 1):
        key = str(i)
        ref, new = [a["methods"][m]["per_label"][key] for m in ("control", "single50")]
        rows.append(
            [name, str(a["positive_counts"][key]), f"{ref:.4f}", f"{new:.4f}", f"{new - ref:+.4f}"]
        )
    table(
        ["Label", "Positives", "Control", "Single50", "Change"],
        rows,
        [57, 286, 365, 446, 537],
        height=18,
    )
    p(
        "<b>Table 2.</b> Whole-cohort AUROCs. The largest point gain occurred in the rarest label, with only 24 positives. These per-label estimates are descriptive and were not used to choose fusion weights.",
        True,
    )

    t.start("Ablations", "Alternative explanations and controls")
    h("Would a different sampling rule rescue single images?")
    keys = ["control", "single50", "ap50", "independent50", "distill"]
    methods = [
        "Control",
        "One random image",
        "Prefer AP",
        "Independent removal",
        "Full-study teacher",
    ]
    table(
        ["Training rule", "Overall", "Single", "Multiple"],
        [
            [name, *[f"{a['methods'][key][col]:.5f}" for col in ("overall", "single", "multi")]]
            for key, name in zip(keys, methods, strict=True)
        ],
        [57, 315, 426, 537],
        1,
    )
    p(
        "<b>Table 3.</b> Five sets of saved predictions rescored against identical targets. AP denotes anteroposterior. The AP rule preferentially kept AP images on half the draws. Independent removal dropped each image with probability 0.5, retaining at least one. The teacher variant added single-image supervision and a soft target from the full study, each weighted by 0.5.",
        True,
    )
    p(
        "All four interventions had higher multi-image point estimates and lower single-image estimates than the control. A common direction across related runs motivates a follow-up, but the runs share data and initialization. They are not independent replications."
    )
    h("How much does the representation matter?")
    p(
        "Earlier frozen ConvNeXt V2-B probes produced validation AUROCs of 0.71143 for ImageNet initialization and 0.81825 for CXR-LT. This large contrast combines different training data and objectives. It does not isolate which pretraining choice mattered. In separate end-to-end runs the binary cross-entropy model reached 0.82422 and the asymmetric variant reached 0.82833. A set-attention head trained on the latter's frozen features reached 0.83422."
    )
    h("Which changes failed to carry over?")
    p(
        "A replay of the random-image checkpoint produced 0.83381 with mean logits, 0.83319 with mean probabilities and 0.82949 with max pooling. The replay differs by 0.00017 from the archived training prediction. The pooling comparison uses the replay as its reference."
    )
    p(
        "In a separate 12-model pool, a greedy 25-step weighting scheme selected in five patient-grouped folds yielded 0.82754 on pooled out-of-fold predictions. Equal probability averaging yielded 0.83660. This checks the weighting step only. The base models had already been explored on the cohort."
    )
    p(
        "The probe, pooling and weighting numbers are historical summaries. The public archive contains aggregate records for inspection. It does not include the underlying predictions.",
        True,
    )

    t.start("Public benchmark", "A reproducible test of the loss function")
    p(
        "ChestMNIST [5] provides frontal radiographs with fourteen text-derived labels. The public experiment asks a narrower question. When the network, initialization, minibatch order and training budget match, does the asymmetric loss variant improve image-level ranking over binary cross-entropy (BCE)? No pretrained features or private images enter this experiment."
    )
    h("Fixed protocol")
    p(
        "The 28 x 28 release contains 78,468 training images, 11,219 validation images and 22,433 test images. Pixel intensities are mapped to [-1, 1]. The single-channel encoder uses two stride-two convolutions (16 and 32 channels), GELU activations, batch normalization and the same attention head adapted to 14 outputs. Training uses AdamW, learning rate 0.003, weight decay 0.01 and batches of 256 on four CPU threads."
    )
    p(
        "Each seed starts both arms from identical parameters. Validation macro AUROC selects the best of three epochs. All six runs selected epoch three. Scores are arithmetic means over labels. Average precision (AP) uses the stepwise precision-recall definition implemented by scikit-learn."
    )
    runs = b["runs"]
    vals = lambda k, loss: [r["test"][k] for r in runs if r["loss"] == loss]
    metrics = [vals(k, m) for k in ["macro_auc", "macro_ap"] for m in ["bce", "asl"]]
    rows = [[str(seed), *[f"{v[i]:.5f}" for v in metrics]] for i, seed in enumerate([17, 29, 43])]
    rows.extend(
        [
            [label, *[f"{func(v):.5f}" for v in metrics]]
            for label, func in [("Mean", mean), ("Sample SD", stdev)]
        ]
    )
    table(["Seed", "BCE AUROC", "ASL AUROC", "BCE AP", "ASL AP"], rows, [57, 234, 340, 438, 537], 3)
    p(
        "<b>Table 4.</b> Test results on the supplied ChestMNIST splits. ASL here refers to the project variant. The standard deviation is across initialization seeds, not a patient confidence interval.",
        True,
    )
    h("What generalizes?")
    p(
        "The asymmetric variant led on both metrics in all three pairs. Mean AUROC increased by 0.01599 and mean AP by 0.00422. These results describe a short, low-resolution training budget. The experiment gives no estimate of the multi-image effect because every input contains just one image. Neither the labels nor the scoring unit match the ten-label study cohort."
    )
    p(
        "Run <b>python -m experiments.chestmnist</b> from the repository root. The script checks the official archive checksum and saves all validation trajectories and per-label test metrics. The report uses the aggregate file in docs/chestmnist.json.",
        True,
    )

    t.start("Discussion", "What to measure next")
    h("Separate case mix from missing evidence")
    p(
        "A natural single-image study can differ from a multi-image study in projection and patient characteristics. Of 391 single-image examinations, 381 included an AP view. To isolate sensitivity to omission, a follow-up should take held-out paired examinations, retain the same frontal image in both conditions, and compare predictions with and without the second image. Repeating the paired training runs across seeds would address a different source of uncertainty."
    )
    h("Engineering note on latency")
    p(
        "Separate W8A16 ONNX models ran on a Tesla T4 with two CPU cores and TensorRT 10.9. Each run used five warm-ups and 100 timed studies with zero reported failures. The end-to-end mean includes reading, preprocessing, inference and pooling. Engine construction is excluded."
    )
    table(
        ["Configuration", "MiB", "Inference + pool", "End to end"],
        [
            [
                x["model"],
                f"{x['MiB']:.2f}",
                f"{x['forward_and_pool_ms']:.3f} ms",
                f"{x['end_to_end_ms']:.3f} ms",
            ]
            for x in ctx["runtime"]["models"]
        ],
        [57, 300, 430, 537],
        height=19,
    )
    p(
        "<b>Table 5.</b> A ConvNeXt-B, ConvNeXt V2-B and DINOv2-B ensemble took 116.880 ms, exceeding a 100 ms target. The four individual examples met it on average. These timings belong to a separate runtime and model series. They are not benchmarks of the CPU demo.",
        True,
    )
    h("References and data access")
    refs = [
        (
            "Hashir M, Bertrand H, Cohen JP. Quantifying the Value of Lateral Views in Deep Learning for Chest X-rays. 2020.",
            "https://arxiv.org/abs/2002.02582",
        ),
        (
            "Woo S et al. ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders. 2023.",
            "https://arxiv.org/abs/2301.00808",
        ),
        (
            "Zhu K, Wu J. Residual Attention: A Simple but Effective Method for Multi-Label Recognition. 2021.",
            "https://arxiv.org/abs/2108.02456",
        ),
        (
            "Ben-Baruch E et al. Asymmetric Loss for Multi-Label Classification. arXiv:2009.14119, version 4. 2021.",
            "https://arxiv.org/abs/2009.14119",
        ),
        (
            "Yang J et al. MedMNIST v2. Scientific Data 10, 41 (2023). doi:10.1038/s41597-022-01721-8.",
            "https://doi.org/10.1038/s41597-022-01721-8",
        ),
    ]
    for i, (text, url) in enumerate(refs, 1):
        p(f'<link href="{url}" color="{TEAL}">[{i}] {text}</link>', True)
        t.y += 4
    p(
        '<link href="https://zenodo.org/records/10519652" color="#006D66">ChestMNIST on Zenodo</link> (MedMNIST team, CC BY 4.0). Private study data and model weights are excluded. AI assistance was used for implementation, analysis and writing. This report has no clinical application.',
        True,
    )
    t.finish()
    t.c.save()


if __name__ == "__main__":
    main()
