import torch
from qwen_asr import Qwen3ASRModel
from peft import LoraConfig, TaskType, get_peft_model

wrapper = Qwen3ASRModel.from_pretrained('Qwen/Qwen3-ASR-1.7B', revision='7278e1e70fe206f11671096ffdd38061171dd6e5', dtype=torch.bfloat16)
model = wrapper.model

audio_params = sum(p.numel() for n, p in model.named_parameters() if 'audio_tower' in n)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total model params: {total_params:,}")
print(f"Audio tower params: {audio_params:,} ({audio_params/total_params*100:.2f}%)")

# Now let's apply LoRA to decoder only
DECODER_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
target_modules = [name for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear) and name.startswith("thinker.model.layers.") and name.rsplit(".", 1)[-1] in DECODER_LEAVES]
print(f"Found {len(target_modules)} decoder target modules")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=target_modules,
)
peft_model = get_peft_model(model, lora_config)

# Unfreeze entire audio tower
unfrozen_audio = 0
for name, param in peft_model.named_parameters():
    if "audio_tower" in name:
        param.requires_grad = True
        unfrozen_audio += param.numel()

print(f"Unfrozen audio params: {unfrozen_audio:,}")
peft_model.print_trainable_parameters()
