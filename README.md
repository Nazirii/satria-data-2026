# Satria Data 2026: waste classification and e-waste discovery

Our work for the Big Data Challenge (BDC) of Satria Data 2026: sorting waste photos into three classes, then finding groups of electronic waste without labels.

**Result:** 1st place

**Team:** Adib, Radistha and Andi, Universitas Gadjah Mada. We did the work together.

![Map of the visual groups found in e-waste photos](docs/images/cluster_map.jpg)

## The competition

| Round | Task | What we built |
|---|---|---|
| Preliminary | Classify photos as Recyclable, Electronic or Organic | Model ensemble and an offline inference bundle |
| Semifinal | Group the Electronic photos without labels and explain the groups | A paper and a discovery pipeline |
| Final | Present the semifinal work | Presentation and an app prototype ([frontend](https://github.com/Nazirii/sipilah-frontend), [backend](https://github.com/Nazirii/sipilah-backend)) |

Data: 26,527 training photos (Recyclable 9,999, Electronic 3,961, Organic 12,567) and 1,458 test photos. The dataset belongs to the competition and is not in this repository.

## Preliminary round: classify waste

How one photo is classified:

```mermaid
flowchart TD
    A[Photo] --> B["Several views<br/>original, flip, center crop"]
    B --> C["DINOv3 and SigLIP2<br/>frozen encoders"]
    C --> D{Electronic?}
    D -- yes --> E([Electronic])
    D -- no --> F["Recyclable vs Organic head"]
    F --> G["Nearest-neighbour vote"]
    G --> H["Texture check"]
    H --> I([Recyclable or Organic])
```

What we did to get good results:

| Problem | What we did |
|---|---|
| Copies of one photo can leak from train into validation | MD5 and perceptual hashes; copies stay in the same fold |
| Some test photos are identical to training photos | Exact matches take the training label |
| Noisy and ambiguous labels | Compared original labels, removing ambiguous photos, and manual curation; kept the curated labels |
| Uneven class sizes | Class weights and label smoothing; compared sampling strategies |
| Choosing a backbone | Started from a ResNet50 baseline, compared DINOv2, DINOv3, SigLIP2 and PE-Core, kept them frozen and trained small heads |
| Recyclable and Organic look alike | A specialist head, a nearest-neighbour vote and texture features (colour histograms, edges, local binary patterns, frequency bands) |
| One view can mislead | Test-time augmentation |
| Many candidate models | Optuna search and a weighted ensemble, with weights chosen inside nested folds |
| Small gains can be noise | Kept a change only if a paired bootstrap test supported it; extra tuning and calibration were rejected |

Speed: about 157 ms per photo (batch of 1, RTX 5080).

## Semifinal: find groups without labels

```mermaid
flowchart TD
    A["3,961 e-waste photos"] --> B["Remove identical copies"]
    B --> C["DINOv3 embeddings"]
    C --> D["HDBSCAN clustering"]
    D --> E{Quality gate}
    E -- pass --> F["Trusted groups"]
    E -- fail or noise --> G["Quarantine"]
    G -- "enough consistent evidence" --> F
    F --> H["Handling documents<br/>TF-IDF search"]
```

Results reported in our semifinal paper:

| Measure | Value |
|---|---|
| Photos after removing identical copies | 3,931 |
| Groups found | 22 (20 passed the quality gate, 2 sent to review) |
| Silhouette, before and after the gate | 0.398 to 0.462 |
| Davies-Bouldin index, before and after the gate | 1.467 to 1.358 |
| Photos left ungrouped on purpose | 43.47% |
| Stability (ARI of co-grouped photos, 5 subsamples) | 0.919 ± 0.036 |
| Hidden-group test | 3 of 3 groups rebuilt, purity 1.000, recall 0.942, no false groups (a simple rule made 27) |
| Document search, 10 queries we wrote | Hit@5 1.000, MRR@5 0.883 (sanity check only) |

Main choices:
- **HDBSCAN** can leave unclear photos unassigned. K-Means forces every photo into a group.
- **The quality gate** checks group size, silhouette, compactness and distance to the nearest group.
- **Group names** were written by us after clustering and were not used to form the groups.

Three groups that were hidden on purpose and then found again:

![Three rebuilt groups: wall switches, record players, keyboards](docs/images/new_groups.jpg)

Trusted groups, groups that need review, and ungrouped photos:

![Examples of trusted, review and ungrouped photos](docs/images/trusted_review_ungrouped.jpg)

## Repository

```
01_preliminary/
  01_features_and_ensemble.ipynb     data audit, duplicate-aware folds, DINOv2 + SigLIP2, Optuna, ensemble
  02_recyclable_organic_head.ipynb   specialist head on DINOv3, used in the final model
  03_build_model_bundle.ipynb        collect model files into an offline bundle
  04_embed_images.ipynb              photos to features
  05_classify.ipynb                  features to predictions
02_semifinal/
  01_discover_groups.ipynb           clustering, quality gate, self-growth, document search
  data/handling_docs.csv             48 short passages from 7 public sources
docs/images/                         figures from our semifinal paper
```

Notebook text and comments are in Indonesian.

## Run

Needs Python 3.12 and an NVIDIA GPU.

```bash
pip install -r requirements.txt
cp .env.example .env    # set BDC_DATA_ROOT and HF_TOKEN
```

- Dataset layout: `data/BDC2026/train/{0_Recyclable,1_Electronic,2_Organic}`, `data/BDC2026/test`, `data/BDC2026/submission.csv`.
- DINOv3 weights need access approval from Meta on Hugging Face.
- Notebooks 03 to 05 also need the trained classifier files and the [official DINOv3 code](https://github.com/facebookresearch/dinov3) in `results/dinov3_official`.

## Limitations

- These are cleaned copies of our competition notebooks. Outputs and private paths were removed, and they have not been run again since.
- The training code for the final ensemble, Electronic classifier and texture model is not included, so notebooks 03 to 05 cannot run from this repository alone.
- The semifinal notebook is the later presentation version. Its stability and hidden-group tests are simpler than the ones in the paper, so those two results differ.
- Group names were checked by the team only, not by e-waste experts, and all photos come from one dataset.
