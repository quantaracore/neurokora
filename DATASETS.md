# Datasets (DRAFT — no licence is asserted until the primary sources are read)

This project's examples and historical records refer to public datasets. **None of them is redistributed in
this repository** (no dataset files are tracked). The table says what is recorded today and what still has to be
verified from the primary source before any notice text is finalised. Primary-source checks are tracked privately; unresolved items are listed in `docs/THIRD_PARTY_LICENSES.md`.

| Dataset | Used for | Citation to give | Licence / terms | Status |
|---|---|---|---|---|
| MNIST | MLP examples and historical records | LeCun, Cortes, Burges, "The MNIST database of handwritten digits" | A third party (Keras documentation) states CC BY-SA 3.0 and attributes the copyright to the first two authors. The primary source has not been checked; the data derives from NIST data whose terms have not been read | **UNVERIFIED** |
| CIFAR-10 | CNN/ResNet examples and historical records | Krizhevsky, "Learning Multiple Layers of Features from Tiny Images" (2009) | Not checked | **UNVERIFIED** |
| N-MNIST | event-camera examples and historical records | Orchard et al., "Converting Static Image Datasets to Spiking Neuromorphic Datasets Using Saccades" (2015) | Not checked | **UNVERIFIED** |
| CartPole-v1 | reinforcement-learning examples | Gymnasium environment | Gymnasium is declared MIT in PyPI metadata; environment terms not separately checked | **UNVERIFIED** |

Rules until verification is complete:

1. No file derived from MNIST (spike-train inputs, trained weights, recorded responses) is added to a public
   distribution.
2. Model cards and README tables that quote results on these datasets are labelled historical records.
3. Hardware-job inputs built from MNIST stay in the private research archive.
