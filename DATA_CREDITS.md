# Data, models and code this work stands on

**Scans.** Every picture, mesh, layer stack and ink map here is made from the Vesuvius Challenge's open data and is shared under the same licence, CC BY-NC 4.0. The scrolls used (PHerc. 1545, 0841, 0139, 1203, 0009B and the fifteen scrolls of the first looks) are all part of:

> Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri.* Vesuvius Challenge. https://scrollprize.org/data

No volume, raw frame or surface prediction is copied into this repository. The scripts read them from the open bucket `s3://vesuvius-challenge-open-data/`.

**Ink models.** reader-v4 and Reader V5 (domenicor046 on Hugging Face; Reader V5 code github.com/DomRusso2/reader-v5, CC BY-NC 4.0) and argus-v3 (ruiconte on Hugging Face), fetched from Hugging Face by the scripts and always loaded with `weights_only=True`. None of their weights are stored here.

**Code.** The organisers' `villa` repository (MIT): its `vesuvius` package for the ink models, its sheet grower from the published container, and `vc_tomography` for measuring a scan's geometry. OpenVINO for running argus-v3 on a CPU.

**Ours.** The code in this repository is under the MIT licence (`LICENSE`). The two small crack nets in `search/pipeline/extract/crack_finder/` were trained by us and are under the same licence.
