"""
Neurokora (formerly NeuroCUDA): Multi-Backend Neuromorphic Compiler
===================================================================
Experimental toolkit for PyTorch → spiking-network conversion, with software backends and experimental deployment-script generators.

Usage:
    import neurokora as nc

    # Convert trained ANN to SNN
    snn, meta = nc.convert(model, calib_loader)

    # Fine-tune for better accuracy
    snn = nc.finetune(snn, train_loader, epochs=3)

    # Compile for target hardware
    result = nc.compile(snn, target="loihi")
    output = result["backend"].run(result["compiled_model"], input_data)

    # Check all available targets
    print(nc.list_backends())

Targets (names accepted by compile(); the README says what is and is not validated for each):
  gpu, cpu, loihi, loihi2_lava, loihi2_hw, spinnaker, brainscales2
"""

from ._conflicts import warn_if_old_neurocuda

warn_if_old_neurocuda()

from .converter import convert, Calibrator, measure_sparsity
from .finetune import finetune, FineTuner
from .compiler import compile, list_backends, benchmark
from .verify import verify, verify_to_json
from .utils import energy_estimate, fold_batchnorm, validate_snn
from .export.nir_exporter import to_nir, to_sc_neurocore, to_hls_cpp
from . import backends
from . import hub

__version__ = "0.3.0rc3"
__all__ = [
    "convert", "finetune", "compile", "list_backends", "benchmark",
    "verify", "verify_to_json",
    "to_nir", "to_sc_neurocore", "to_hls_cpp",
    "Calibrator", "FineTuner", "measure_sparsity",
    "energy_estimate", "fold_batchnorm", "validate_snn",
    "backends",
]
