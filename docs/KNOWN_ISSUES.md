# Known issues

These are defects in our software. They say nothing about how well spiking networks or conversion methods work.

**Affected versions:** 0.3.0rc4 (`neurokora` and `neurocuda`) and 0.2.0 (`neurocuda`), as marked in each table. **No published version contains a fix yet.** A corrected pre-release, 0.3.0rc5, is planned.

## Warning: the `spinnaker` target can send your model's weights to an outside service
In 0.3.0rc4, `run()` on the `spinnaker` target sends the generated script to the EBRAINS job service **unless you pass `submit=False`**. The script contains your model's weights.

**`compile()` can send it too.** With `validate=True` and a `test_loader`, `compile()` calls `run()` for you, with sending switched on. If the loader returns NumPy arrays, the script is sent. The call then stops with an error that does not mention this. With PyTorch tensors the call stops before anything is sent. Do not rely on that.

- **It happens when all of these are true:** version 0.3.0rc4; the separate `nmpi` package is installed and accepts your login; the target is `spinnaker` or `spinnaker1`; you call `run()` without `submit=False`, or `compile()` with `validate=True` and a `test_loader`.
- **It does not happen** through `compile()` without `validate=True`, `export_script()`, `benchmark()` or `verify()`. Version 0.2.0 has no such code.
- On Windows with default text settings, another defect stops the upload, but the `nmpi` client, which handles your login, is still started. Do not rely on this.
- If the upload works but the later status request fails, the result says "submission failed" although the script was sent.

**What to do:** do not call `run()` on this target, and never use `validate=True` with it. To get only the script, call `run()` with `submit=False`. If you called `run()`, or `compile()` with `validate=True`, while `nmpi` was installed, check your job list at the service. In 0.3.0rc5 `run()` is planned to refuse submission.

We tested this with a local stand-in for the client, never with the real service.

## Generated scripts and exported files
| Issue | 0.2.0 | 0.3.0rc4 |
|---|---|---|
| Names of layers, graphs and modules, and some settings given as text, are copied into generated SpiNNaker, BrainScaleS-2 and Verilog files without enough cleaning. An unusual name can change the generated code | Verilog | yes |
| `export_fpga_rtl()` uses `module_name` as a file name without checking it. A name that contains a path can write files outside the folder you chose, and can replace existing files | yes | yes |
| Exports replace files of the same name without asking. If the output folder already holds a link with that name, the export writes through the link and changes the file it leads to, even outside your folder. We tested this with hard links on Windows, not with symbolic links | yes | yes |

**What to do:**
- Export only models that you built yourself or fully trust.
- Use plain names for layers, graphs and modules: letters, digits and underscores. Give numbers as numbers, not as text.
- Never take `module_name` from a file, a web form or another person without checking it.
- Read a generated script before you run it.
- Export into a new, empty folder that only you can write to.

## Recording the Git state
| Issue with `neurokora.evaluation.provenance()` | 0.2.0 | 0.3.0rc4 |
|---|---|---|
| On Windows it can start a program called `git.exe` from the **current folder** instead of the Git you installed | no such function | yes |
| If the package is installed inside another Git repository, for example in a virtual environment in a project folder, it runs Git in that repository. The record then shows that repository's commit, not ours. The settings of that repository can also start other programs | no such function | yes |

No other function of the package calls `provenance()`.

**What to do:**
- Do not call it while the current folder came from somebody else, for example an unpacked archive, a download folder or a shared folder. Change to a folder of your own first.
- Do not call it if your Python environment lies inside such a folder.
- On Windows you can also set the environment variable `NoDefaultCurrentDirectoryInExePath` to `1` before you start Python. In our test this stopped the first problem. It does not stop the second.
- Unless you run the package from its own source folder, do not read `git_commit` as the commit of this package. Record the version number instead.

## Accuracy and sparsity
| Issue | 0.2.0 | 0.3.0rc4 |
|---|---|---|
| `validate_snn()` runs one time step and carries neuron state from batch to batch. The result depends on the batch size and can be far too low or too high. It can also stop with an error on a smaller last batch | yes | yes |
| `measure_sparsity()` runs one time step on data without a frame axis | yes | yes |
| The `cpu`, `gpu` and `loihi` backends ignore `T` in `run()` and run one time step | yes | no |
| `evaluate()` and the backends do not always reset neurons between batches: snnTorch neurons in some positions, and models that run their own time loop | not checked | yes |
| `evaluate()` gives a meaningless value, even above 100%, if labels are not one-dimensional, and 0% for an empty loader | no such function | yes |

**What to do in 0.3.0rc4.** Use the code below **only if all of these are true**. We checked models of this kind against independent calculations.
- The only spiking neurons are `IFNeuron` and `LIFNeuron` from this package, unchanged.
- One call of the model is one time step. The model has no time loop of its own and does not take a whole frame sequence.
- The loader is not empty. Labels have shape `(batch,)`. The model returns `(batch, classes)` with at least two classes.

**A model made by `convert()` is not automatically safe.** It fits only if the original network also takes one image or one frame per call.

```python
from neurokora.evaluation import evaluate
from neurokora.temporal import run_snn

# Accuracy in percent for static data (batch, ...): the same input is shown at every step. Always state T.
result = evaluate(snn, test_loader, T=16)
if result["total"] == 0:
    raise ValueError("the test loader is empty")
accuracy = result["accuracy"]

# Sparsity in percent over all time steps, for one batch x of static data.
snn.eval()
spikes = list(run_snn(snn, x, T=16, record=True).spikes.values())
recorded = sum(s.numel() for s in spikes)
if recorded == 0:
    raise ValueError("no IFNeuron or LIFNeuron was recorded")
sparsity = 100 * (1 - sum(s.sum().item() for s in spikes) / recorded)
```

**Frame sequences.** If the data has shape `(batch, frames, ...)` and the model takes **one frame per call**, pass `input_mode="temporal"` to `evaluate()` and `run_snn()` and leave out `T`. The number of frames is then the number of steps. Without `input_mode="temporal"` the whole sequence is taken as one static input: the result can be wrong without a message, or the call stops with an error.

For any other model, including models with snnTorch neurons, a neuron class of your own or their own time loop, **we have no safe replacement in 0.3.0rc4**. Reset all neuron state yourself before every batch and count the correct answers in your own loop.

`convert()` uses 16 time steps by default and the model does not remember this. Pass the same number as `T` if you want to compare.

**0.2.0:** do not use its accuracy, sparsity or backend results for a spiking model.

## Folding BatchNorm layers
| Issue with `fold_batchnorm()` | 0.2.0 | 0.3.0rc4 |
|---|---|---|
| Drops the bias of a convolution, so the model output changes. Folding twice also damages convolutions without a bias | yes | yes |
| Pairs layers in the order they are declared, not the order they run. A class that declares `conv1, conv2, bn1, bn2` gives a wrong model without a message | yes | yes |
| Gives a wrong model for convolutions with `weight_norm`, `spectral_norm` or pruning | not checked | yes |

**What to do:** do not fold, or fold one pair at a time with PyTorch's `torch.nn.utils.fusion.fuse_conv_bn_eval(conv, bn)`, and compare the model output before and after.

## Checks between backends
| Issue | 0.2.0 | 0.3.0rc4 |
|---|---|---|
| `verify()` does not run the `cpu` and `gpu` backends. It repeats one calculation, and reports `ok` even for a backend name that does not exist | no such function | yes |

**What to do:** do not use `verify()` as evidence that backends agree.

## Energy, benchmark and hardware labels
**All energy, power and NeuroBench figures from this package are unvalidated estimates. Do not report them as measurements or as savings.**

| Issue | 0.2.0 | 0.3.0rc4 |
|---|---|---|
| Energy figures use assumed constants and a fixed 20% activity, not your model's real activity. The "ratio" to a GPU has no measurement behind it | yes | yes |
| The SpiNNaker power value is wrong by a factor of 1000 | no such target | yes |
| The NeuroBench reporter times your own computer, but can label the result `physical_silicon`. Its activation sparsity is a constant | yes | yes |
| `loihi` rounds weights to 8 bits. The 24-bit membrane and 12-bit threshold settings have no effect | yes | yes |
| `loihi2_hw` can describe itself as hardware while a software simulation runs | no such target | yes |

**What we do and do not claim about hardware.** This repository contains the record of a historical access test on SpiNNaker-1. It used a small hand-written network, not a model converted by this package, and the original logs were not available to the audit ([EVIDENCE_STATUS.md](EVIDENCE_STATUS.md), section 3). It shows access, not performance. We publish **no validated accuracy, speed or energy result from neuromorphic hardware**. The energy table on the 0.2.0 package page is an analytical estimate, although that page says "Measured".

## Not known
- Whether results on Linux, macOS or a GPU differ. We tested on Windows with a CPU.
- How the real `nmpi` client logs in, and whether the service accepts the job.
- How far the energy constants are from published values.
- Whether anyone has been affected.

## Report a problem
Open an issue at https://github.com/quantaracore/neurokora/issues. Please do not include credentials, private models or job details.
