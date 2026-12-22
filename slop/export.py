"""Write a saved adapter in the standard PEFT layout, for use outside this study."""

from pathlib import Path

from safetensors.torch import save_file

from .data import MODEL, REV, require, save
from .weights import load_adapter


def export(adapters, source, fit, out):
    """Loading the result with PEFT adds the learned style. Nothing is subtracted."""
    factors = load_adapter(adapters, source, fit)
    folder = Path(out) / source
    folder.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, (a, b) in factors.items():
        require(a.shape[0] == b.shape[1] == fit["rank"], "Unexpected rank")
        tensors[f"base_model.model.{name}.lora_A.weight"] = a.contiguous()
        tensors[f"base_model.model.{name}.lora_B.weight"] = b.contiguous()
    save_file(tensors, str(folder / "adapter_model.safetensors"), metadata={"format": "pt"})
    save(
        folder / "adapter_config.json",
        dict(
            peft_type="LORA",
            task_type="CAUSAL_LM",
            base_model_name_or_path=MODEL,
            revision=REV,
            r=fit["rank"],
            # The study uses unit scaling, so alpha equals the rank.
            lora_alpha=fit["rank"],
            lora_dropout=0.0,
            bias="none",
            fan_in_fan_out=False,
            inference_mode=True,
            target_modules=fit["targets"],
        ),
    )
    print("Exported", source, "to", folder)
