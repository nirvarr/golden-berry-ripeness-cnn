# MDPI *Processes* submission package

This folder contains the golden-berry ripeness study reformatted as a journal
article for MDPI **Processes**, following the structure of the paper the
supervisor supplied:

> De-la-Torre, M.; Zatarain, O.; Avila-George, H.; Muñoz, M.; Oblitas, J.;
> Lozada, R.; Mejía, J.; Castro, W. *Multivariate Analysis and Machine Learning
> for Ripeness Classification of Cape Gooseberry Fruits.* **Processes** 2019,
> 7, 928. doi:10.3390/pr7120928
> (`../processes-07-00928.pdf`)

That paper is on **the same species** — Cape gooseberry *is* golden berry
(*Physalis peruviana*) — and on the same sorting task, so it is not merely a
formatting template. It is the closest prior art, and the manuscript now
engages with it directly (Sections 2.3 and 4.7).

## Contents

| Path | What it is |
|---|---|
| `goldenberry.tex` | The manuscript. This is the file you edit. |
| `references.bib` | Bibliography, MDPI numeric style. |
| `goldenberry.pdf` | Built output (17 pages). |
| `Definitions/` | Official MDPI LaTeX class (`mdpi.cls`), bib style (`mdpi.bst`) and logos. Do not edit. |
| `figures/` | All figures, copied from the thesis. |
| `Makefile` | `make` builds the PDF; `make clean` removes artefacts. |

## Building

**Overleaf (recommended for submission).** Upload this whole folder as a new
project, set the compiler to **pdfLaTeX** (Menu → Compiler), and compile.
Nothing else is required — the MDPI class ships in `Definitions/`.

**Locally.** You need a TeX distribution with `pdflatex` and `bibtex`
(TeX Live / MacTeX). Then:

```sh
make
```

Note that `mdpi.cls` requires genuine **pdfLaTeX**. It will *not* build under
XeLaTeX or Tectonic, because it forces the pdfTeX colour driver.

## Structure, and how it maps to the reference paper

The manuscript mirrors the section layout of `processes-07-00928.pdf`:

| Reference paper | This manuscript |
|---|---|
| 1. Introduction | 1. Introduction |
| 2. Ripeness Classification | 2. Ripeness Classification (incl. the CNN literature and the prior Cape gooseberry work) |
| 3. Materials and Methods | 3. Materials and Methods |
| 4. Experimental Results | 4. Results and Discussion |
| 5. Conclusions and Future Work | 5. Conclusions and Future Work |

MDPI's own guidance for *Processes* prescribes Introduction → Materials and
Methods → Results → Discussion → Conclusions. The reference paper deviates
slightly from that (it puts related work in Section 2) and was published
anyway, so the layout above is safe. If a handling editor objects, the fix is
to renumber Section 2 into the Introduction — no content needs to move.

## Before you submit — items needing your decision

These are marked with `% TODO:` in `goldenberry.tex`:

1. **Authorship.** The manuscript currently lists Nirvar Roy Vaskar (first,
   corresponding) and Norjihan Abdul Ghani (supervisor). Confirm this with your
   supervisor — including author order and who is corresponding — before
   submitting. Nothing here should be taken as her agreement to be listed.
2. **ORCID iDs.** Placeholders (`0000-0000-0000-0000`). Insert the real iDs or
   delete the `\orcidA{}` / `\orcidB{}` commands.
3. **Corresponding e-mail.** Currently a personal address; an institutional
   address (`@um.edu.my`) is normally expected.
4. **Author contributions.** The CRediT statement is a reasonable default;
   adjust it to the real division of labour.
5. **Data availability.** Currently "available on request". MDPI strongly
   prefers a public deposit, and for a paper whose *first claimed contribution
   is a dataset*, a reviewer is very likely to insist. Consider depositing the
   917 images plus the split manifests on Zenodo and citing the DOI. This is
   the single change most likely to affect the review outcome.

## Things I changed from the thesis, and why

- **Parameter counts corrected.** The thesis reports ResNet50 at "≈25 M" and
  MobileNetV2 at "≈3.5 M" parameters. Those are the *ImageNet 1000-way* figures.
  The models you actually trained have 2-way heads: **23,512,130** and
  **2,226,434** respectively (custom CNN: **241,090**). Verified by loading the
  models from `src/golden_berry/models/architectures.py`. The paper uses the
  correct numbers, and this is worth fixing in the thesis too.

- **Literature table figures corrected.** An early draft of Table 1 had wrong
  accuracies for three studies; they now match the verified numbers in your own
  literature review (Chaikaew 98.4%, Huang 96.1%, Chuquimarca 91.7%).

- **The two closest prior papers are now cited.** The thesis never cites
  Castro et al. (IEEE Access 2019) or De-la-Torre et al. (Processes 2019, the
  reference paper) even though both classify ripeness *of this exact fruit*.
  A reviewer would have caught this immediately. All three Cape gooseberry
  references were verified against CrossRef.

- **The comparison is framed honestly.** The manuscript does **not** claim that
  99.3% accuracy beats their 72% F-measure. Those numbers are not comparable:
  their task is a 7-level ordinal scale, ours is binary, and their acquisition
  (fixed camera, controlled light, five expert annotators) is *better* than our
  web-scraped corpus. The claim made instead is narrower and defensible — that
  for the binary safety boundary, the nine-channel-mean bottleneck is
  unnecessary, because a CNN learns the representation from raw pixels. Please
  keep this framing; overclaiming here is the most likely route to a rejection.

## Honest assessment of publication readiness

The strongest parts of the submission are the joint accuracy/latency benchmark
(genuinely absent from the golden-berry literature), the multi-seed protocol,
and the treatment of error *direction* as the safety-relevant quantity.

The weakest part, by a wide margin, is that **the dataset is web-scraped**.
Some ripe-class images carry stock-photo watermarks, which a CNN could exploit
as a shortcut, and the corpus contains none of the motion blur, occlusion or
packhouse lighting a real sorting line produces. Section 4.8 states this
plainly and frames the accuracies as an upper bound, which is the right thing
to do — but expect a reviewer to press on it. The most effective response, if
you have time before submitting, is to photograph even a small held-out set of
real fruit under realistic conditions and report performance on it. A few
hundred field images would convert the paper's main weakness into a strength.
